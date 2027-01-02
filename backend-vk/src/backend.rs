//! Hardware-neutral [`engine_backend::Backend`] implementation for native dense
//! Vulkan 1.2 tensor execution (Runtime Milestone 6B, `0` unsafe blocks).
//!
//! # Implemented in Runtime 6B
//! - Device-resident FP32 activation tensors (`VkTensor`) and dense `F32`/`F16`/`BF16`
//!   weights (`VkWeight`) with preserved canonical payloads (zero persistent FP32 expansion).
//! - Explicit execution scopes (`VkExecutionScopeGuard`) and bounded command batching.
//! - Native GPU dense operators: `upload_dense_weight`, `upload_shared_weight`,
//!   `embedding_lookup`, `matvec`, `matmul`, `linear`, `linear_exact`, `linear_grouped`,
//!   `linear_batch`, `rms_norm`, `rope_split_half`, `swiglu`, `add`, metadata-only
//!   `reshape`, zero-copy/device-local `slice_last_row`, `zeros`, and explicit
//!   synchronized host readback (`tensor_to_f32_vec`).
//!
//! # Explicitly Fail-Closed Until Runtime 6C+
//! - `VkBackend::capabilities()` continues to advertise empty full-model dtype slices
//!   (`&[]`), `max_context_len = 0`, and `max_kv_cache_bytes = 0` so `DecoderPreflight`
//!   cannot admit a complete transformer model prematurely before GPU attention and
//!   GPU KV cache are implemented and qualified in Runtime 6C.
//! - Quantized block encodings, `causal_gqa`, `KvCache` operations, and MoE row scatter/gather
//!   return structured errors and NEVER silently fall back to CPU.

use crate::buffer::VkBuffer;
use crate::capabilities::{VkApiVersion, VkDeviceKind};
use crate::command::VkSubmission;
use crate::config::VkBackendConfig;
use crate::descriptor::VkStorageBinding;
use crate::device::VkDeviceId;
use crate::diagnostics::VkDeviceContext;
use crate::error::{VkBackendError, VkResult};
use crate::memory::{VkBufferRole, VkMemoryStats};
use crate::pipeline::{compute_dispatch_grid_2d, validate_dispatch_groups, VkPushConstants};
use crate::profiler::VkExecutionStats;
use crate::scope::{VkExecutionScopeGuard, VkExecutionScopeManager, VkExecutionScopeStats};
use crate::shader::DenseShader;
use crate::staging::VkStagingKind;
use crate::sync::VkBarrierKind;
use crate::tensor::{
    checked_f32_byte_len, checked_tensor_numel, compute_dense_weight_physical_bytes,
    VkActivationPool, VkActivationPoolStats, VkTensor, VkTensorLayout, VkTensorSyncState, VkWeight,
};
use engine_backend::{
    Backend, BackendError, BatchLinearOp, ExecutionCapabilities, KvCache, KvCacheConfig,
    KvCacheMemoryStats, KvCacheSpec, LinearProjection, Result as BackendResult, SequenceId,
    SharedWeightBytes, WeightEncoding,
};
use engine_tensor::{BlockEncoding, DType};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Maximum distinct `(theta, head_dim)` device-local `inv_freq` buffers cached per backend.
const MAX_ROPE_INV_FREQ_ENTRIES: usize = 64;
/// Hard byte cap for device-local `inv_freq` buffers cached per backend (`1 MiB`).
const MAX_ROPE_INV_FREQ_BYTES: u64 = 1024 * 1024;
/// Small-M threshold switching tiled matmul from `16x64` (`m <= 24`) to `64x64` (`m > 24`).
const MATMUL_SMALL_M_THRESHOLD: usize = 24;

/// Placeholder opaque GPU KV cache handle (Runtime 6C will attach device-private GPU KV buffers).
pub struct VkKvCache {
    sequence_id: SequenceId,
    spec: KvCacheSpec,
    config: KvCacheConfig,
    max_capacity_tokens: usize,
}

impl KvCache for VkKvCache {
    fn sequence_id(&self) -> SequenceId {
        self.sequence_id
    }

    fn spec(&self) -> KvCacheSpec {
        self.spec
    }

    fn config(&self) -> KvCacheConfig {
        self.config
    }

    fn seq_len(&self) -> usize {
        0
    }

    fn capacity_tokens(&self) -> usize {
        0
    }

    fn max_capacity_tokens(&self) -> usize {
        self.max_capacity_tokens
    }

    fn memory_stats(&self) -> KvCacheMemoryStats {
        KvCacheMemoryStats {
            seq_len: 0,
            capacity_tokens: 0,
            max_capacity_tokens: self.max_capacity_tokens,
            utilized_bytes: 0,
            allocated_bytes: 0,
            budget_bytes: self.config.max_memory_bytes,
            max_possible_bytes: 0,
        }
    }

    fn reset(&mut self) {}

    fn reset_for_sequence(&mut self, sequence_id: SequenceId) {
        self.sequence_id = sequence_id;
    }
}

#[derive(Default)]
struct RopeInvFreqCache {
    entries: HashMap<(u32, usize), VkBuffer>,
    total_bytes: u64,
}

/// Summary report produced by [`VkBackend::run_dense_ops_self_test`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VkDenseSelfTestReport {
    pub passed: bool,
    pub device_index: usize,
    pub device_name: String,
    pub device_kind: VkDeviceKind,
    pub api_version: VkApiVersion,
    pub driver_info: Option<String>,
    pub activation_dtype: String,
    pub accumulation_dtype: String,
    pub shader_path: String,
    pub subgroup_matvec_enabled: bool,
    pub tested_weight_dtypes: Vec<String>,
    pub chain_max_abs_error: f32,
    pub rope_chain_max_abs_error: f32,
    pub non_finite_count: usize,
    pub host_readbacks_during_chain: u64,
    pub host_readback_bytes_during_chain: u64,
    pub no_intermediate_readback_proven: bool,
    pub chain_submissions: u64,
    pub chain_dispatches: u64,
    pub chain_barriers: u64,
    pub chain_wall_ns: u64,
    pub chain_gpu_ns: Option<u64>,
    pub validation_enabled: bool,
    pub validation_errors: usize,
    pub validation_warnings: usize,
    pub memory_stats_post: VkMemoryStats,
    pub execution_stats_post: VkExecutionStats,
    pub scope_stats_post: VkExecutionScopeStats,
}

/// Native dense Vulkan 1.2 [`Backend`] implementation (Runtime Milestone 6B).
pub struct VkBackend {
    context: Arc<VkDeviceContext>,
    scope_mgr: Arc<VkExecutionScopeManager>,
    activation_pool: Arc<VkActivationPool>,
    dummy_zero_buffer: Mutex<Option<VkBuffer>>,
    rope_inv_freq_cache: Mutex<RopeInvFreqCache>,
}

impl VkBackend {
    /// Initialize Vulkan and create a Runtime 6B dense [`VkBackend`].
    pub fn try_new(config: VkBackendConfig) -> VkResult<Self> {
        let context = Arc::new(VkDeviceContext::new(config)?);
        Ok(Self::from_context(context))
    }

    /// Wrap an existing initialized [`VkDeviceContext`].
    pub fn from_context(context: Arc<VkDeviceContext>) -> Self {
        let max_pool = context.config().max_activation_pool_bytes;
        let scope_mgr = VkExecutionScopeManager::new(Arc::clone(&context));
        let activation_pool = VkActivationPool::new(max_pool);
        Self {
            context,
            scope_mgr,
            activation_pool,
            dummy_zero_buffer: Mutex::new(None),
            rope_inv_freq_cache: Mutex::new(RopeInvFreqCache::default()),
        }
    }

    #[inline]
    pub fn context(&self) -> &Arc<VkDeviceContext> {
        &self.context
    }

    #[inline]
    pub fn device_id(&self) -> VkDeviceId {
        self.context.device_id()
    }

    /// Open an explicit Vulkan execution scope.
    ///
    /// At most one explicit scope may be active per `VkBackend` instance; calling
    /// `begin_execution_scope` while another is active returns `ExecutionScopeConflict`.
    pub fn begin_execution_scope(&self) -> VkResult<VkExecutionScopeGuard> {
        self.scope_mgr.begin_explicit_scope()
    }

    /// Submit any recorded-but-unsubmitted commands in the active batch without
    /// waiting on the host (unless cross-submission fallback synchronization applies).
    pub fn flush(&self) -> VkResult<Option<VkSubmission>> {
        self.scope_mgr.flush()
    }

    /// Submit any pending commands and wait until all GPU work on this backend completes.
    pub fn synchronize(&self) -> VkResult<()> {
        self.scope_mgr.synchronize()
    }

    /// Clear cached idle activation/staging/RoPE-inv-freq buffers and empty memory slabs.
    pub fn reclaim_idle_memory(&self) {
        let _ = self.synchronize();
        self.activation_pool.clear();
        if let Ok(mut guard) = self.rope_inv_freq_cache.lock() {
            guard.entries.clear();
            guard.total_bytes = 0;
        }
        if let Ok(mut guard) = self.dummy_zero_buffer.lock() {
            *guard = None;
        }
        self.context.reclaim_idle_memory();
    }

    pub fn scope_stats(&self) -> VkExecutionScopeStats {
        self.scope_mgr.stats()
    }

    pub fn activation_pool_stats(&self) -> VkActivationPoolStats {
        self.activation_pool.stats()
    }

    pub fn has_active_explicit_scope(&self) -> bool {
        self.scope_mgr.has_active_explicit_scope()
    }

    pub fn has_pending_unsubmitted_work(&self) -> bool {
        self.scope_mgr.has_pending_unsubmitted_work()
    }

    /// Upload a host FP32 slice into a device-resident [`VkTensor`] (for conformance
    /// tests, benchmarks, and standalone dense operator pipelines).
    pub fn upload_f32_tensor(&self, shape: Vec<usize>, values: &[f32]) -> BackendResult<VkTensor> {
        let op = "vulkan.upload_f32_tensor";
        let expected_elems = checked_tensor_numel(&shape, op)?;
        if values.len() != expected_elems {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!(
                    "shape {shape:?} expects {expected_elems} elements, got {}",
                    values.len()
                ),
            });
        }
        let byte_len = checked_f32_byte_len(&shape, op)?;
        if byte_len == 0 {
            let empty_buf = self
                .context
                .create_device_local_buffer_with_role(0, VkBufferRole::Activation)
                .map_err(BackendError::from)?;
            return VkTensor::new_validated(
                op,
                empty_buf,
                shape,
                DType::F32,
                0,
                0,
                VkTensorLayout::ContiguousRowMajor,
                VkTensorSyncState::ready(),
                None,
            );
        }
        let buf = self
            .activation_pool
            .acquire(&self.context, byte_len)
            .map_err(BackendError::from)?;
        self.context
            .upload_f32_slice(&buf, 0, values)
            .map_err(BackendError::from)?;
        VkTensor::new_validated(
            op,
            buf,
            shape,
            DType::F32,
            0,
            byte_len,
            VkTensorLayout::ContiguousRowMajor,
            VkTensorSyncState::ready(),
            Some(Arc::downgrade(&self.activation_pool)),
        )
    }

    /// Download raw logical bytes stored inside a [`VkWeight`] for packed-storage
    /// conformance verification (never called during ordinary operator execution).
    pub fn download_weight_logical_bytes(&self, weight: &VkWeight) -> VkResult<Vec<u8>> {
        weight.validate_device("download_weight_logical_bytes", self.device_id())?;
        let logical = usize::try_from(weight.logical_byte_len()).map_err(|_| {
            VkBackendError::ArithmeticOverflow {
                op: "download_weight_logical_bytes",
            }
        })?;
        if logical == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0u8; logical];
        let _ = self.context.download_bytes(weight.buffer(), 0, &mut out)?;
        Ok(out)
    }

    /// Run the dedicated GPU dense decoding verification shader (`dense_decode_verify.comp`)
    /// over `count` elements starting at `start_elem` of `weight` to qualify F16/BF16 decoding
    /// independently from downstream arithmetic.
    pub fn decode_weight_on_gpu(
        &self,
        weight: &VkWeight,
        start_elem: usize,
        count: usize,
    ) -> VkResult<Vec<f32>> {
        let op = "decode_weight_on_gpu";
        weight.validate_device(op, self.device_id())?;
        let dtype_code = dense_dtype_code(weight.dtype())?;
        let total_elems = weight
            .shape()
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or(VkBackendError::ArithmeticOverflow { op })?;
        let end = start_elem
            .checked_add(count)
            .ok_or(VkBackendError::ArithmeticOverflow { op })?;
        if end > total_elems {
            return Err(VkBackendError::InvalidBufferRange {
                op,
                message: format!(
                    "decode range [{start_elem}, {end}) exceeds weight element count {total_elems}"
                ),
            });
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        let count_u32 =
            u32::try_from(count).map_err(|_| VkBackendError::ArithmeticOverflow { op })?;
        let start_u32 =
            u32::try_from(start_elem).map_err(|_| VkBackendError::ArithmeticOverflow { op })?;

        let limits = &self.context.capabilities().limits;
        let out_bytes = u64::from(count_u32) * 4;
        let w_binding =
            weight.storage_binding(op, 0, u64::from(limits.max_storage_buffer_range))?;
        let out_buf = self
            .context
            .create_device_local_buffer_with_role(out_bytes, VkBufferRole::Scratch)?;
        let out_binding = VkStorageBinding::range(1, out_buf.clone(), 0, out_bytes);

        let pipeline = self.context.dense_pipeline(DenseShader::DecodeVerify)?;
        let total_wg = u64::from(count_u32).div_ceil(256);
        let grid = compute_dispatch_grid_2d(total_wg, limits.max_compute_work_group_count)?;
        let mut pc = VkPushConstants::new();
        pc.push_u32(count_u32)
            .push_u32(dtype_code)
            .push_u32(start_u32)
            .push_u32(grid[0]);

        let mut batch = self.context.begin_batch()?;
        batch.dispatch_compute(&pipeline, &[w_binding, out_binding], &pc, grid)?;
        batch.buffer_barrier(&out_buf, 0, out_bytes, VkBarrierKind::ComputeToReadback)?;
        batch.submit()?.wait()?;

        let (decoded, _) = self.context.download_f32_vec(&out_buf, 0, count)?;
        Ok(decoded)
    }

    /// Execute the Runtime 6B dense operator self-test suite across `F32`, `F16`, and `BF16`
    /// weights (synthetic chained transformer MLP + vocab head + QKV/RoPE chain), proving
    /// zero intermediate host readbacks and numerical parity against independent FP32 reference.
    pub fn run_dense_ops_self_test(&self) -> VkResult<VkDenseSelfTestReport> {
        let wall_start = Instant::now();
        let pre_val_errors = self.context.validation_error_count();

        // Synthetic transformer-like dimensions (non-trivial, odd/non-power-of-two safe).
        let vocab = 128usize;
        let hidden = 128usize;
        let inter = 256usize;
        let q_heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 32usize;
        let tokens: &[u32] = &[3, 17, 42, 127, 17, 0];
        let seq_len = tokens.len();
        let eps = 1e-5f32;
        let theta = 10_000.0f32;

        let mut chain_max_abs = 0.0f32;
        let mut rope_max_abs = 0.0f32;
        let mut total_non_finite = 0usize;

        let mut chain_readbacks = 0u64;
        let mut chain_readback_bytes = 0u64;
        let mut chain_submissions = 0u64;
        let mut chain_dispatches = 0u64;
        let mut chain_barriers = 0u64;
        let mut chain_gpu_ns_acc: Option<u64> = None;

        let dtypes = [DType::F32, DType::F16, DType::BF16];
        for (dt_idx, &dtype) in dtypes.iter().enumerate() {
            let emb_f32 = deterministic_matrix(vocab * hidden, 100 + dt_idx as u64);
            let norm_f32 = deterministic_positive(hidden, 200 + dt_idx as u64);
            let gate_f32 = deterministic_matrix(inter * hidden, 300 + dt_idx as u64);
            let up_f32 = deterministic_matrix(inter * hidden, 400 + dt_idx as u64);
            let down_f32 = deterministic_matrix(hidden * inter, 500 + dt_idx as u64);
            let q_f32 = deterministic_matrix(q_heads * head_dim * hidden, 600 + dt_idx as u64);
            let k_f32 = deterministic_matrix(kv_heads * head_dim * hidden, 700 + dt_idx as u64);
            let v_f32 = deterministic_matrix(kv_heads * head_dim * hidden, 800 + dt_idx as u64);
            let q_bias_f32 = deterministic_matrix(q_heads * head_dim, 900 + dt_idx as u64);

            // Round reference inputs through exact target dense storage dtype so CPU reference
            // operates on the EXACT same stored values as the GPU weights!
            let (emb_bytes, emb_ref) = encode_dense_and_ref(dtype, &emb_f32);
            let (norm_bytes, norm_ref) = encode_dense_and_ref(dtype, &norm_f32);
            let (gate_bytes, gate_ref) = encode_dense_and_ref(dtype, &gate_f32);
            let (up_bytes, up_ref) = encode_dense_and_ref(dtype, &up_f32);
            let (down_bytes, down_ref) = encode_dense_and_ref(dtype, &down_f32);
            let (q_bytes, q_ref) = encode_dense_and_ref(dtype, &q_f32);
            let (k_bytes, k_ref) = encode_dense_and_ref(dtype, &k_f32);
            let (v_bytes, _v_ref) = encode_dense_and_ref(dtype, &v_f32);
            let (qb_bytes, qb_ref) = encode_dense_and_ref(dtype, &q_bias_f32);

            let w_emb = self
                .upload_dense_weight(dtype, vec![vocab, hidden], emb_bytes)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let w_vocab = w_emb.clone(); // Tied weight sharing check!
            assert!(w_emb.ptr_eq(&w_vocab));
            let w_norm = self
                .upload_dense_weight(dtype, vec![hidden], norm_bytes)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let w_gate = self
                .upload_dense_weight(dtype, vec![inter, hidden], gate_bytes)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let w_up = self
                .upload_dense_weight(dtype, vec![inter, hidden], up_bytes)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let w_down = self
                .upload_dense_weight(dtype, vec![hidden, inter], down_bytes)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let w_q = self
                .upload_dense_weight(dtype, vec![q_heads * head_dim, hidden], q_bytes)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let w_k = self
                .upload_dense_weight(dtype, vec![kv_heads * head_dim, hidden], k_bytes)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let w_v = self
                .upload_dense_weight(dtype, vec![kv_heads * head_dim, hidden], v_bytes)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let w_qb = self
                .upload_dense_weight(dtype, vec![q_heads * head_dim], qb_bytes)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;

            // Measure ONLY the chained GPU execution (excluding weight uploads).
            let pre_scope = self.scope_stats();
            let pre_exec = self.context.execution_stats();

            let scope = self.begin_execution_scope()?;
            let x = self
                .embedding_lookup(&w_emb, tokens)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let normed = self
                .rms_norm(&x, &w_norm, eps)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let gu = self
                .linear_grouped(
                    &normed,
                    &[
                        LinearProjection::new(&w_gate, None),
                        LinearProjection::new(&w_up, None),
                    ],
                )
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let gated = self
                .swiglu(&gu[0], &gu[1])
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let down = self
                .linear(&gated, &w_down, None)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let resid = self
                .add(&x, &down)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let last = self
                .slice_last_row(&resid)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let logits = self
                .linear(&last, &w_vocab, None)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let gpu_logits = self
                .tensor_to_f32_vec(&logits)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            scope.finish_and_wait()?;

            let post_scope = self.scope_stats();
            let post_exec = self.context.execution_stats();
            chain_readbacks += post_scope
                .host_readback_count
                .saturating_sub(pre_scope.host_readback_count);
            chain_readback_bytes += post_scope
                .host_readback_bytes
                .saturating_sub(pre_scope.host_readback_bytes);
            chain_submissions += post_exec
                .submission_count
                .saturating_sub(pre_exec.submission_count);
            chain_dispatches += post_exec
                .dispatch_count
                .saturating_sub(pre_exec.dispatch_count);
            chain_barriers += post_exec
                .barrier_count
                .saturating_sub(pre_exec.barrier_count);
            if let Some(after_gpu) = post_exec.total_gpu_execution_ns {
                let before_gpu = pre_exec.total_gpu_execution_ns.unwrap_or(0);
                let delta = after_gpu.saturating_sub(before_gpu);
                chain_gpu_ns_acc = Some(chain_gpu_ns_acc.unwrap_or(0).saturating_add(delta));
            }

            // Independent pure-Rust scalar reference for MLP + vocab chain.
            let ref_x = ref_embedding(&emb_ref, hidden, tokens);
            let ref_norm = ref_rmsnorm(&ref_x, &norm_ref, hidden, eps);
            let ref_g = ref_matmul(&ref_norm, &gate_ref, seq_len, inter, hidden, None);
            let ref_u = ref_matmul(&ref_norm, &up_ref, seq_len, inter, hidden, None);
            let ref_sw: Vec<f32> = ref_g
                .iter()
                .zip(ref_u.iter())
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let ref_d = ref_matmul(&ref_sw, &down_ref, seq_len, hidden, inter, None);
            let ref_r: Vec<f32> = ref_x
                .iter()
                .zip(ref_d.iter())
                .map(|(&a, &b)| a + b)
                .collect();
            let ref_last = &ref_r[(seq_len - 1) * hidden..seq_len * hidden];
            let ref_logits = ref_matmul(ref_last, &emb_ref, 1, vocab, hidden, None);

            for (&a, &e) in gpu_logits.iter().zip(ref_logits.iter()) {
                if !a.is_finite() {
                    total_non_finite += 1;
                } else {
                    chain_max_abs = chain_max_abs.max((a - e).abs());
                }
            }

            // Separate QKV + split-half RoPE chain.
            let qkv_scope = self.begin_execution_scope()?;
            let x2 = self
                .embedding_lookup(&w_emb, tokens)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let qkv = self
                .linear_grouped(
                    &x2,
                    &[
                        LinearProjection::new(&w_q, Some(&w_qb)),
                        LinearProjection::new(&w_k, None),
                        LinearProjection::new(&w_v, None),
                    ],
                )
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let q3 = self
                .reshape(&qkv[0], vec![seq_len, q_heads, head_dim])
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let k3 = self
                .reshape(&qkv[1], vec![seq_len, kv_heads, head_dim])
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let q_rot = self
                .rope_split_half(&q3, theta, 13)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let k_rot = self
                .rope_split_half(&k3, theta, 13)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let gpu_q = self
                .tensor_to_f32_vec(&q_rot)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            let gpu_k = self
                .tensor_to_f32_vec(&k_rot)
                .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
            qkv_scope.finish_and_wait()?;

            let ref_q_lin = ref_matmul(
                &ref_x,
                &q_ref,
                seq_len,
                q_heads * head_dim,
                hidden,
                Some(&qb_ref),
            );
            let ref_k_lin = ref_matmul(&ref_x, &k_ref, seq_len, kv_heads * head_dim, hidden, None);
            let ref_q_rot = ref_rope(&ref_q_lin, seq_len, q_heads, head_dim, theta, 13);
            let ref_k_rot = ref_rope(&ref_k_lin, seq_len, kv_heads, head_dim, theta, 13);
            for (&a, &e) in gpu_q
                .iter()
                .zip(ref_q_rot.iter())
                .chain(gpu_k.iter().zip(ref_k_rot.iter()))
            {
                if !a.is_finite() {
                    total_non_finite += 1;
                } else {
                    rope_max_abs = rope_max_abs.max((a - e).abs());
                }
            }
        }

        self.reclaim_idle_memory();
        let post_mem = self.context.memory_stats();
        let post_exec = self.context.execution_stats();
        let post_scope = self.scope_stats();
        let new_val_errors = self
            .context
            .validation_error_count()
            .saturating_sub(pre_val_errors);
        let expected_chain_bytes = (dtypes.len() * vocab * 4) as u64;
        let no_intermediate_readback_proven =
            chain_readbacks == dtypes.len() as u64 && chain_readback_bytes == expected_chain_bytes;
        let passed = total_non_finite == 0
            && chain_max_abs <= 1e-3
            && rope_max_abs <= 1e-4
            && no_intermediate_readback_proven
            && new_val_errors == 0
            && post_mem.live_allocation_bytes == 0;

        let info = self.context.device_info();
        let subgroup_enabled = self.context.enabled_features().subgroup_arithmetic_compute;
        let report = VkDenseSelfTestReport {
            passed,
            device_index: info.index,
            device_name: info.name.clone(),
            device_kind: info.kind,
            api_version: info.api_version,
            driver_info: info.driver_info.clone(),
            activation_dtype: "F32".into(),
            accumulation_dtype: "F32".into(),
            shader_path: if subgroup_enabled {
                "vulkan_1_2_subgroup_assisted".into()
            } else {
                "vulkan_1_2_portable_baseline".into()
            },
            subgroup_matvec_enabled: subgroup_enabled,
            tested_weight_dtypes: vec!["F32".into(), "F16".into(), "BF16".into()],
            chain_max_abs_error: chain_max_abs,
            rope_chain_max_abs_error: rope_max_abs,
            non_finite_count: total_non_finite,
            host_readbacks_during_chain: chain_readbacks,
            host_readback_bytes_during_chain: chain_readback_bytes,
            no_intermediate_readback_proven,
            chain_submissions,
            chain_dispatches,
            chain_barriers,
            chain_wall_ns: wall_start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            chain_gpu_ns: chain_gpu_ns_acc,
            validation_enabled: self.context.enabled_features().validation_layers,
            validation_errors: new_val_errors,
            validation_warnings: self.context.validation_warning_count(),
            memory_stats_post: post_mem,
            execution_stats_post: post_exec,
            scope_stats_post: post_scope,
        };

        if !passed {
            if new_val_errors > 0 {
                self.context.check_validation_errors()?;
            }
            return Err(VkBackendError::InternalState(format!(
                "dense GPU self-test failed: chain_max_abs={chain_max_abs}, rope_max_abs={rope_max_abs}, \
                 non_finite={total_non_finite}, no_intermediate_readback={no_intermediate_readback_proven}, \
                 post_live_bytes={}",
                report.memory_stats_post.live_allocation_bytes
            )));
        }
        Ok(report)
    }

    // ---- Internal helpers ----

    fn unsupported(&self, op: &'static str) -> BackendError {
        let info = self.context.device_info();
        BackendError::Execution {
            op,
            message: format!(
                "Vulkan dense operators (Runtime 6B) are available on device #{} ({:?}, Vulkan {}), \
                 but operator {op:?} is not yet implemented (attention/KV cache belong to Runtime 6C; \
                 quantized/MoE GPU shaders belong to later milestones). \
                 Refusing silent CPU fallback; use `--backend cpu` for full model generation.",
                info.index, info.name, info.api_version
            ),
        }
    }

    fn get_or_create_dummy_zero_buffer(&self) -> VkResult<VkBuffer> {
        let mut guard = self
            .dummy_zero_buffer
            .lock()
            .map_err(|_| VkBackendError::InternalState("dummy buffer mutex poisoned".into()))?;
        if let Some(buf) = guard.as_ref() {
            return Ok(buf.clone());
        }
        let buf = self
            .context
            .create_device_local_buffer_with_role(16, VkBufferRole::General)?;
        self.context.upload_bytes(&buf, 0, &[0u8; 16])?;
        *guard = Some(buf.clone());
        Ok(buf)
    }

    fn get_or_upload_rope_inv_freq(&self, theta: f32, head_dim: usize) -> VkResult<VkBuffer> {
        let key = (theta.to_bits(), head_dim);
        {
            let guard = self
                .rope_inv_freq_cache
                .lock()
                .map_err(|_| VkBackendError::InternalState("rope cache mutex poisoned".into()))?;
            if let Some(buf) = guard.entries.get(&key) {
                return Ok(buf.clone());
            }
        }

        let half = head_dim / 2;
        let byte_len = (half as u64)
            .checked_mul(4)
            .ok_or(VkBackendError::ArithmeticOverflow {
                op: "rope_split_half.inv_freq",
            })?;
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            inv_freq.push(1.0f32 / theta.powf((2 * i) as f32 / (head_dim as f32)));
        }

        let buf = self
            .context
            .create_device_local_buffer_with_role(byte_len, VkBufferRole::Scratch)?;
        self.context.upload_f32_slice(&buf, 0, &inv_freq)?;

        let mut guard = self
            .rope_inv_freq_cache
            .lock()
            .map_err(|_| VkBackendError::InternalState("rope cache mutex poisoned".into()))?;
        if guard.entries.len() >= MAX_ROPE_INV_FREQ_ENTRIES
            || guard.total_bytes.saturating_add(byte_len) > MAX_ROPE_INV_FREQ_BYTES
        {
            guard.entries.clear();
            guard.total_bytes = 0;
        }
        if byte_len <= MAX_ROPE_INV_FREQ_BYTES {
            guard.total_bytes = guard.total_bytes.saturating_add(byte_len);
            guard.entries.insert(key, buf.clone());
        }
        Ok(buf)
    }

    fn upload_dense_weight_slice(
        &self,
        op: &'static str,
        dtype: DType,
        shape: Vec<usize>,
        raw_le_bytes: &[u8],
    ) -> BackendResult<VkWeight> {
        if !dtype.is_dense_float() {
            return Err(BackendError::UnsupportedDType { op, dtype });
        }
        let expected_bytes =
            dtype
                .checked_storage_bytes(&shape)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op,
                    message: format!("shape {shape:?} overflows byte size for {dtype}"),
                })?;
        if raw_le_bytes.len() != expected_bytes {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!(
                    "shape {shape:?} ({dtype}) expects {expected_bytes} bytes, got {}",
                    raw_le_bytes.len()
                ),
            });
        }

        let logical_bytes = expected_bytes as u64;
        let (physical_bytes, padding_bytes) =
            compute_dense_weight_physical_bytes(dtype, logical_bytes)
                .map_err(BackendError::from)?;

        if physical_bytes == 0 {
            let empty = self
                .context
                .create_device_local_buffer_with_role(0, VkBufferRole::ResidentWeight)
                .map_err(BackendError::from)?;
            return Ok(VkWeight::new(
                empty,
                shape,
                WeightEncoding::Dense(dtype),
                0,
                0,
            ));
        }

        let max_range = u64::from(self.context.capabilities().limits.max_storage_buffer_range);
        if physical_bytes > max_range {
            return Err(BackendError::ResourceLimit(format!(
                "{op}: dense weight physical storage ({physical_bytes} bytes) exceeds device maxStorageBufferRange ({max_range} bytes)"
            )));
        }

        let buffer = self
            .context
            .create_device_local_buffer_with_role(physical_bytes, VkBufferRole::ResidentWeight)
            .map_err(BackendError::from)?;

        if padding_bytes == 0 {
            self.context
                .upload_bytes(&buffer, 0, raw_le_bytes)
                .map_err(BackendError::from)?;
        } else {
            // Avoid duplicating the whole host payload: upload any large prefix directly,
            // then zero-pad only a small tail chunk (<= 4 KiB) with the 2 trailing padding bytes.
            let tail_prefix_len = raw_le_bytes.len().min(4094);
            let split = raw_le_bytes.len() - tail_prefix_len;
            if split > 0 {
                self.context
                    .upload_bytes(&buffer, 0, &raw_le_bytes[..split])
                    .map_err(BackendError::from)?;
            }
            let mut padded_tail = Vec::with_capacity(tail_prefix_len + padding_bytes as usize);
            padded_tail.extend_from_slice(&raw_le_bytes[split..]);
            padded_tail.resize(tail_prefix_len + padding_bytes as usize, 0u8);
            self.context
                .upload_bytes(&buffer, split as u64, &padded_tail)
                .map_err(BackendError::from)?;
        }

        Ok(VkWeight::new(
            buffer,
            shape,
            WeightEncoding::Dense(dtype),
            logical_bytes,
            physical_bytes,
        ))
    }

    fn alloc_output_tensor_vk(
        &self,
        op: &'static str,
        shape: Vec<usize>,
        byte_len: u64,
        batch_id: u64,
    ) -> VkResult<(VkTensor, Arc<VkTensorSyncState>)> {
        let buf = self.activation_pool.acquire(&self.context, byte_len)?;
        let sync = if byte_len == 0 {
            VkTensorSyncState::ready()
        } else {
            VkTensorSyncState::recorded(batch_id)
        };
        let tensor = VkTensor::new_validated(
            op,
            buf,
            shape,
            DType::F32,
            0,
            byte_len,
            VkTensorLayout::ContiguousRowMajor,
            Arc::clone(&sync),
            Some(Arc::downgrade(&self.activation_pool)),
        )
        .map_err(|e| VkBackendError::InvalidArgument {
            op,
            message: e.to_string(),
        })?;
        Ok((tensor, sync))
    }

    fn empty_f32_tensor(&self, op: &'static str, shape: Vec<usize>) -> BackendResult<VkTensor> {
        let buf = self
            .context
            .create_device_local_buffer_with_role(0, VkBufferRole::Activation)
            .map_err(BackendError::from)?;
        VkTensor::new_validated(
            op,
            buf,
            shape,
            DType::F32,
            0,
            0,
            VkTensorLayout::ContiguousRowMajor,
            VkTensorSyncState::ready(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_linear_validated(
        &self,
        op: &'static str,
        input: &VkTensor,
        weight: &VkWeight,
        bias: Option<&VkWeight>,
        m: usize,
        n: usize,
        k: usize,
    ) -> BackendResult<VkTensor> {
        if m == 0 || n == 0 {
            return self.empty_f32_tensor(op, vec![m, n]);
        }
        if k == 0 && bias.is_none() {
            return self.zeros(vec![m, n]);
        }

        let WeightEncoding::Dense(w_dtype) = weight.encoding() else {
            return Err(BackendError::UnsupportedEncoding {
                op,
                encoding: weight.encoding(),
            });
        };
        let bias_dtype_code = match bias {
            None => 0u32,
            Some(b) => match b.encoding() {
                WeightEncoding::Dense(bd) => dense_dtype_code(bd)
                    .map_err(|_| BackendError::UnsupportedDType { op, dtype: bd })?,
                other => {
                    return Err(BackendError::UnsupportedEncoding {
                        op,
                        encoding: other,
                    })
                }
            },
        };

        // Validate 32-bit shader index bounds cleanly BEFORE recording.
        let m_u32 = u32::try_from(m).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: format!("m ({m}) exceeds 32-bit GPU shader index range"),
        })?;
        let n_u32 = u32::try_from(n).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: format!("n ({n}) exceeds 32-bit GPU shader index range"),
        })?;
        let k_u32 = u32::try_from(k).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: format!("k ({k}) exceeds 32-bit GPU shader index range"),
        })?;
        let _ = n_u32.checked_mul(k_u32).ok_or_else(|| {
            BackendError::ResourceLimit(format!(
                "{op}: weight element count ({n} x {k}) exceeds 32-bit shader address space"
            ))
        })?;
        let _ = m_u32.checked_mul(k_u32).ok_or_else(|| {
            BackendError::ResourceLimit(format!(
                "{op}: input element count ({m} x {k}) exceeds 32-bit shader address space"
            ))
        })?;
        let _ = m_u32.checked_mul(n_u32).ok_or_else(|| {
            BackendError::ResourceLimit(format!(
                "{op}: output element count ({m} x {n}) exceeds 32-bit shader address space"
            ))
        })?;

        let limits = &self.context.capabilities().limits;
        let max_range = u64::from(limits.max_storage_buffer_range);
        let min_align = limits.min_storage_buffer_offset_alignment;
        let out_bytes = checked_f32_byte_len(&[m, n], op)?;
        if out_bytes > max_range {
            return Err(BackendError::ResourceLimit(format!(
                "{op}: output tensor size ({out_bytes} bytes) exceeds device maxStorageBufferRange ({max_range} bytes)"
            )));
        }

        let (x_binding, x_offset) = if k == 0 {
            let dummy = self
                .get_or_create_dummy_zero_buffer()
                .map_err(BackendError::from)?;
            (VkStorageBinding::range(0, dummy, 0, 16), 0u32)
        } else {
            let (b, off) = input
                .aligned_storage_binding(op, 0, min_align, max_range)
                .map_err(BackendError::from)?;
            let _ = off.checked_add(m_u32 * k_u32).ok_or_else(|| {
                BackendError::ResourceLimit(format!(
                    "{op}: input offset ({off}) + elements exceeds 32-bit shader index space"
                ))
            })?;
            (b, off)
        };

        let w_binding = if k == 0 {
            let dummy = self
                .get_or_create_dummy_zero_buffer()
                .map_err(BackendError::from)?;
            VkStorageBinding::range(1, dummy, 0, 16)
        } else {
            weight
                .storage_binding(op, 1, max_range)
                .map_err(BackendError::from)?
        };

        let bias_binding = match bias {
            Some(b) => b
                .storage_binding(op, 3, max_range)
                .map_err(BackendError::from)?,
            None => {
                let dummy = self
                    .get_or_create_dummy_zero_buffer()
                    .map_err(BackendError::from)?;
                VkStorageBinding::range(3, dummy, 0, 16)
            }
        };

        let use_subgroup = self.context.enabled_features().subgroup_arithmetic_compute;
        let (shader, grid, pc) = if m == 1 {
            let shader = match (w_dtype, use_subgroup) {
                (DType::F32, true) => DenseShader::OptMatvecSubgroupF32,
                (DType::F16, true) => DenseShader::OptMatvecSubgroupF16,
                (DType::BF16, true) => DenseShader::OptMatvecSubgroupBf16,
                (DType::F32, false) => DenseShader::MatvecF32,
                (DType::F16, false) => DenseShader::MatvecF16,
                (DType::BF16, false) => DenseShader::MatvecBf16,
                _ => return Err(BackendError::UnsupportedDType { op, dtype: w_dtype }),
            };
            // Both portable and subgroup matvec process 4 output rows per workgroup.
            let total_wgs = u64::from(n_u32).div_ceil(4);
            let grid = compute_dispatch_grid_2d(total_wgs, limits.max_compute_work_group_count)
                .map_err(BackendError::from)?;
            let mut pc = VkPushConstants::new();
            pc.push_u32(n_u32)
                .push_u32(k_u32)
                .push_u32(x_offset)
                .push_u32(bias_dtype_code)
                .push_u32(grid[0])
                .push_u32(0);
            (shader, grid, pc)
        } else {
            let small_m = m <= MATMUL_SMALL_M_THRESHOLD;
            let shader = match (w_dtype, small_m) {
                (DType::F32, true) => DenseShader::Matmul16x64F32,
                (DType::F16, true) => DenseShader::Matmul16x64F16,
                (DType::BF16, true) => DenseShader::Matmul16x64Bf16,
                (DType::F32, false) => DenseShader::Matmul64x64F32,
                (DType::F16, false) => DenseShader::Matmul64x64F16,
                (DType::BF16, false) => DenseShader::Matmul64x64Bf16,
                _ => return Err(BackendError::UnsupportedDType { op, dtype: w_dtype }),
            };
            let bm: u32 = if small_m { 16 } else { 64 };
            let bn: u32 = 64;
            let gx = n_u32.div_ceil(bn);
            let gy = m_u32.div_ceil(bm);
            let grid = [gx, gy, 1];
            validate_dispatch_groups(grid, limits.max_compute_work_group_count)
                .map_err(BackendError::from)?;
            let mut pc = VkPushConstants::new();
            pc.push_u32(m_u32)
                .push_u32(n_u32)
                .push_u32(k_u32)
                .push_u32(x_offset)
                .push_u32(bias_dtype_code)
                .push_u32(0);
            (shader, grid, pc)
        };

        let pipeline = self
            .context
            .dense_pipeline(shader)
            .map_err(BackendError::from)?;

        let read_bufs: Vec<&VkBuffer> = if k == 0 {
            Vec::new()
        } else {
            vec![input.buffer()]
        };

        let out_tensor = self
            .scope_mgr
            .record_with_batch(1, out_bytes, &read_bufs, |rec| {
                let (out_t, sync) =
                    self.alloc_output_tensor_vk(op, vec![m, n], out_bytes, rec.batch_id())?;
                let out_binding = VkStorageBinding::range(2, out_t.buffer().clone(), 0, out_bytes);
                rec.batch_mut().dispatch_compute(
                    &pipeline,
                    &[x_binding, w_binding, out_binding, bias_binding],
                    &pc,
                    grid,
                )?;
                rec.register_compute_output(out_t.buffer(), 0, out_bytes, sync);
                Ok(out_t)
            })
            .map_err(BackendError::from)?;

        Ok(out_tensor)
    }
}

impl Backend for VkBackend {
    type Weight = VkWeight;
    type Tensor = VkTensor;
    type KvCache = VkKvCache;

    fn capabilities(&self) -> ExecutionCapabilities {
        // CRITICAL INVARIANT (Section 36): Dense tensor operators are implemented and
        // qualified in Runtime 6B (advertised in `VkImplementedCapabilities::runtime_6b()`),
        // but GPU attention and GPU KV cache belong to Runtime 6C. Keep full-model
        // `ExecutionCapabilities` fail-closed (`&[]`, `max_context_len = 0`,
        // `max_kv_cache_bytes = 0`) so `DecoderPreflight` cannot admit a full model prematurely.
        ExecutionCapabilities {
            supported_dense_dtypes: &[],
            supported_embedding_block_encodings: &[],
            supported_linear_block_encodings: &[],
            supported_norm_block_encodings: &[],
            max_weight_bytes: self.context.config().memory_budget.max_device_local_bytes,
            max_context_len: 0,
            max_kv_cache_bytes: 0,
        }
    }

    fn create_kv_cache(
        &self,
        _spec: KvCacheSpec,
        _config: KvCacheConfig,
    ) -> BackendResult<Self::KvCache> {
        Err(self.unsupported("create_kv_cache"))
    }

    fn reserve_kv_cache(
        &self,
        _cache: &mut Self::KvCache,
        _target_tokens: usize,
    ) -> BackendResult<()> {
        Err(self.unsupported("reserve_kv_cache"))
    }

    fn cached_causal_gqa(
        &self,
        _cache: &mut Self::KvCache,
        _layer: usize,
        _q: &Self::Tensor,
        _k: &Self::Tensor,
        _v: &Self::Tensor,
        _start_pos: usize,
        _scale: f32,
    ) -> BackendResult<Self::Tensor> {
        Err(self.unsupported("cached_causal_gqa"))
    }

    fn commit_kv_cache(
        &self,
        _cache: &mut Self::KvCache,
        _new_seq_len: usize,
    ) -> BackendResult<()> {
        Err(self.unsupported("commit_kv_cache"))
    }

    fn rollback_kv_cache(&self, _cache: &mut Self::KvCache) {
        // No-op while GPU KV cache execution is unimplemented (Runtime 6C).
    }

    fn upload_dense_weight(
        &self,
        dtype: DType,
        shape: Vec<usize>,
        raw_le_bytes: Vec<u8>,
    ) -> BackendResult<Self::Weight> {
        self.upload_dense_weight_slice("upload_dense_weight", dtype, shape, &raw_le_bytes)
    }

    fn upload_quantized_weight(
        &self,
        encoding: BlockEncoding,
        _shape: Vec<usize>,
        _packed_bytes: Vec<u8>,
    ) -> BackendResult<Self::Weight> {
        Err(BackendError::UnsupportedEncoding {
            op: "vulkan.upload_quantized_weight",
            encoding: WeightEncoding::Block(encoding),
        })
    }

    fn upload_shared_weight(
        &self,
        encoding: WeightEncoding,
        shape: Vec<usize>,
        payload_bytes: SharedWeightBytes,
    ) -> BackendResult<Self::Weight> {
        match encoding {
            WeightEncoding::Dense(dtype) => self.upload_dense_weight_slice(
                "upload_shared_weight",
                dtype,
                shape,
                payload_bytes.as_slice(),
            ),
            WeightEncoding::Block(block) => Err(BackendError::UnsupportedEncoding {
                op: "upload_shared_weight",
                encoding: WeightEncoding::Block(block),
            }),
        }
    }

    fn supports_zero_copy_shared_weights(&self) -> bool {
        false
    }

    fn weight_encoding(&self, weight: &Self::Weight) -> WeightEncoding {
        weight.encoding()
    }

    fn weight_shape<'a>(&self, weight: &'a Self::Weight) -> &'a [usize] {
        weight.shape()
    }

    fn weight_byte_len(&self, weight: &Self::Weight) -> usize {
        weight.logical_byte_len() as usize
    }

    fn tensor_shape<'a>(&self, tensor: &'a Self::Tensor) -> &'a [usize] {
        tensor.shape()
    }

    fn tensor_to_f32_vec(&self, tensor: &Self::Tensor) -> BackendResult<Vec<f32>> {
        let _wait_ns = self
            .scope_mgr
            .prepare_for_readback(tensor, "Backend::tensor_to_f32_vec")
            .map_err(BackendError::from)?;

        let byte_len = tensor.logical_byte_len();
        if byte_len == 0 {
            self.scope_mgr.record_readback_transfer(0, 0);
            return Ok(Vec::new());
        }

        let numel = tensor.numel();
        let t0 = Instant::now();
        let (values, _receipt) = self
            .context
            .download_f32_vec(tensor.buffer(), tensor.byte_offset(), numel)
            .map_err(BackendError::from)?;
        let transfer_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.scope_mgr
            .record_readback_transfer(byte_len, transfer_ns);
        Ok(values)
    }

    fn embedding_lookup(
        &self,
        table: &Self::Weight,
        token_ids: &[u32],
    ) -> BackendResult<Self::Tensor> {
        let op = "embedding_lookup";
        table
            .validate_device(op, self.device_id())
            .map_err(BackendError::from)?;
        let [vocab_size, hidden_size] = table.shape() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!(
                    "expected rank-2 table [vocab, hidden], got {:?}",
                    table.shape()
                ),
            });
        };
        let (vocab_size, hidden_size) = (*vocab_size, *hidden_size);
        let WeightEncoding::Dense(dtype) = table.encoding() else {
            return Err(BackendError::UnsupportedEncoding {
                op,
                encoding: table.encoding(),
            });
        };
        let _ =
            dense_dtype_code(dtype).map_err(|_| BackendError::UnsupportedDType { op, dtype })?;

        let total = token_ids.len().checked_mul(hidden_size).ok_or_else(|| {
            BackendError::ShapeMismatch {
                op,
                message: "output element count overflow".into(),
            }
        })?;

        // Validate ALL token IDs upfront BEFORE touching GPU (even if hidden_size == 0).
        for &token_id in token_ids {
            if (token_id as usize) >= vocab_size {
                return Err(BackendError::TokenOutOfBounds {
                    token_id,
                    vocab_size,
                });
            }
        }

        if total == 0 {
            return self.empty_f32_tensor(op, vec![token_ids.len(), hidden_size]);
        }

        let seq_u32 = u32::try_from(token_ids.len()).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "sequence length exceeds 32-bit GPU index space".into(),
        })?;
        let hidden_u32 = u32::try_from(hidden_size).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "hidden_size exceeds 32-bit GPU index space".into(),
        })?;
        let vocab_u32 = u32::try_from(vocab_size).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "vocab_size exceeds 32-bit GPU index space".into(),
        })?;
        let _ = vocab_u32
            .checked_mul(hidden_u32)
            .ok_or_else(|| BackendError::ResourceLimit(format!(
                "{op}: embedding table elements ({vocab_size} x {hidden_size}) exceed 32-bit shader index space"
            )))?;
        let total_u32 =
            seq_u32
                .checked_mul(hidden_u32)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op,
                    message: "embedding output elements exceed 32-bit shader index space".into(),
                })?;

        let limits = &self.context.capabilities().limits;
        let max_range = u64::from(limits.max_storage_buffer_range);
        let out_bytes = u64::from(total_u32) * 4;
        if out_bytes > max_range {
            return Err(BackendError::ResourceLimit(format!(
                "{op}: output size ({out_bytes} B) exceeds device maxStorageBufferRange ({max_range} B)"
            )));
        }
        let token_bytes = u64::from(seq_u32) * 4;
        if token_bytes > max_range {
            return Err(BackendError::ResourceLimit(format!(
                "{op}: token ID buffer ({token_bytes} B) exceeds device maxStorageBufferRange ({max_range} B)"
            )));
        }

        let table_binding = table
            .storage_binding(op, 0, max_range)
            .map_err(BackendError::from)?;
        let token_buf = self
            .context
            .create_device_local_buffer_with_role(token_bytes, VkBufferRole::Scratch)
            .map_err(BackendError::from)?;
        let mut token_le = Vec::with_capacity(token_bytes as usize);
        for &id in token_ids {
            token_le.extend_from_slice(&id.to_le_bytes());
        }

        let inline_staging = if token_bytes <= self.context.staging_pool().chunk_bytes() {
            let stg = self
                .context
                .staging_pool()
                .acquire(VkStagingKind::Upload, token_bytes)
                .map_err(BackendError::from)?;
            stg.write_bytes(0, &token_le).map_err(BackendError::from)?;
            Some(stg)
        } else {
            self.context
                .upload_bytes(&token_buf, 0, &token_le)
                .map_err(BackendError::from)?;
            None
        };

        let shader = match dtype {
            DType::F32 => DenseShader::EmbeddingF32,
            DType::F16 => DenseShader::EmbeddingF16,
            DType::BF16 => DenseShader::EmbeddingBf16,
            _ => return Err(BackendError::UnsupportedDType { op, dtype }),
        };
        let pipeline = self
            .context
            .dense_pipeline(shader)
            .map_err(BackendError::from)?;
        let total_wg = u64::from(total_u32).div_ceil(256);
        let grid = compute_dispatch_grid_2d(total_wg, limits.max_compute_work_group_count)
            .map_err(BackendError::from)?;
        let mut pc = VkPushConstants::new();
        pc.push_u32(seq_u32)
            .push_u32(hidden_u32)
            .push_u32(vocab_u32)
            .push_u32(grid[0]);

        let token_binding = VkStorageBinding::range(1, token_buf.clone(), 0, token_bytes);

        let out = self
            .scope_mgr
            .record_with_batch(1, out_bytes + token_bytes, &[], |rec| {
                if let Some(stg) = inline_staging {
                    rec.batch_mut()
                        .copy_buffer(stg.buffer(), &token_buf, 0, 0, token_bytes)?;
                    rec.batch_mut().buffer_barrier(
                        &token_buf,
                        0,
                        token_bytes,
                        VkBarrierKind::UploadToCompute,
                    )?;
                    rec.batch_mut().retain_staging(stg)?;
                }
                rec.track_transient_buffer(&token_buf);
                let (out_t, sync) = self.alloc_output_tensor_vk(
                    op,
                    vec![token_ids.len(), hidden_size],
                    out_bytes,
                    rec.batch_id(),
                )?;
                let out_binding = VkStorageBinding::range(2, out_t.buffer().clone(), 0, out_bytes);
                rec.batch_mut().dispatch_compute(
                    &pipeline,
                    &[table_binding, token_binding, out_binding],
                    &pc,
                    grid,
                )?;
                rec.register_compute_output(out_t.buffer(), 0, out_bytes, sync);
                Ok(out_t)
            })
            .map_err(BackendError::from)?;
        Ok(out)
    }

    fn rms_norm(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        eps: f32,
    ) -> BackendResult<Self::Tensor> {
        let op = "rms_norm";
        input
            .validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;
        weight
            .validate_device(op, self.device_id())
            .map_err(BackendError::from)?;

        if !eps.is_finite() || eps <= 0.0 {
            return Err(BackendError::InvalidArgument {
                op,
                message: format!("eps must be positive and finite, got {eps}"),
            });
        }
        let Some(&last_dim) = input.shape().last() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: "input must have rank >= 1".into(),
            });
        };
        if last_dim == 0 {
            return Err(BackendError::ShapeMismatch {
                op,
                message: "innermost dimension must be nonzero".into(),
            });
        }
        if weight.shape() != [last_dim] {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!(
                    "weight shape {:?} does not match input last dim [{last_dim}]",
                    weight.shape()
                ),
            });
        }
        let WeightEncoding::Dense(dtype) = weight.encoding() else {
            return Err(BackendError::UnsupportedEncoding {
                op,
                encoding: weight.encoding(),
            });
        };
        let _ =
            dense_dtype_code(dtype).map_err(|_| BackendError::UnsupportedDType { op, dtype })?;

        let total_elems = input.numel();
        if total_elems == 0 {
            return self.empty_f32_tensor(op, input.shape().to_vec());
        }
        let num_rows = total_elems / last_dim;
        let num_rows_u32 = u32::try_from(num_rows).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "rms_norm row count exceeds 32-bit shader index space".into(),
        })?;
        let last_dim_u32 = u32::try_from(last_dim).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "rms_norm last_dim exceeds 32-bit shader index space".into(),
        })?;
        let total_u32 =
            num_rows_u32
                .checked_mul(last_dim_u32)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op,
                    message: "rms_norm element count exceeds 32-bit shader index space".into(),
                })?;

        let limits = &self.context.capabilities().limits;
        let max_range = u64::from(limits.max_storage_buffer_range);
        let out_bytes = u64::from(total_u32) * 4;
        if out_bytes > max_range {
            return Err(BackendError::ResourceLimit(format!(
                "{op}: output size ({out_bytes} B) exceeds maxStorageBufferRange ({max_range} B)"
            )));
        }

        let (x_binding, x_offset) = input
            .aligned_storage_binding(op, 0, limits.min_storage_buffer_offset_alignment, max_range)
            .map_err(BackendError::from)?;
        let _ = x_offset.checked_add(total_u32).ok_or_else(|| {
            BackendError::ResourceLimit(format!(
                "{op}: input offset + elements exceeds 32-bit shader index space"
            ))
        })?;
        let w_binding = weight
            .storage_binding(op, 1, max_range)
            .map_err(BackendError::from)?;

        let shader = match dtype {
            DType::F32 => DenseShader::RmsNormF32,
            DType::F16 => DenseShader::RmsNormF16,
            DType::BF16 => DenseShader::RmsNormBf16,
            _ => return Err(BackendError::UnsupportedDType { op, dtype }),
        };
        let pipeline = self
            .context
            .dense_pipeline(shader)
            .map_err(BackendError::from)?;
        let grid =
            compute_dispatch_grid_2d(u64::from(num_rows_u32), limits.max_compute_work_group_count)
                .map_err(BackendError::from)?;
        let mut pc = VkPushConstants::new();
        pc.push_u32(num_rows_u32)
            .push_u32(last_dim_u32)
            .push_u32(x_offset)
            .push_f32(eps)
            .push_u32(grid[0]);

        let out_shape = input.shape().to_vec();
        let out = self
            .scope_mgr
            .record_with_batch(1, out_bytes, &[input.buffer()], |rec| {
                let (out_t, sync) =
                    self.alloc_output_tensor_vk(op, out_shape, out_bytes, rec.batch_id())?;
                let out_binding = VkStorageBinding::range(2, out_t.buffer().clone(), 0, out_bytes);
                rec.batch_mut().dispatch_compute(
                    &pipeline,
                    &[x_binding, w_binding, out_binding],
                    &pc,
                    grid,
                )?;
                rec.register_compute_output(out_t.buffer(), 0, out_bytes, sync);
                Ok(out_t)
            })
            .map_err(BackendError::from)?;
        Ok(out)
    }

    fn matvec(&self, input: &Self::Tensor, weight: &Self::Weight) -> BackendResult<Self::Tensor> {
        let op = "matvec";
        input
            .validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;
        weight
            .validate_device(op, self.device_id())
            .map_err(BackendError::from)?;

        let [m, k] = input.shape() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!("expected rank-2 input [1, k], got {:?}", input.shape()),
            });
        };
        if *m != 1 {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!("matvec requires m == 1, got [{m}, {k}]"),
            });
        }
        let [n, wk] = weight.shape() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!("expected rank-2 weight [n, k], got {:?}", weight.shape()),
            });
        };
        if *k != *wk {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!("inner dimension mismatch: input k={k}, weight k={wk}"),
            });
        }
        self.dispatch_linear_validated(op, input, weight, None, 1, *n, *k)
    }

    fn matmul(&self, input: &Self::Tensor, weight: &Self::Weight) -> BackendResult<Self::Tensor> {
        let op = "matmul";
        input
            .validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;
        weight
            .validate_device(op, self.device_id())
            .map_err(BackendError::from)?;

        let [m, k] = input.shape() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!("expected rank-2 input [m, k], got {:?}", input.shape()),
            });
        };
        let [n, wk] = weight.shape() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!("expected rank-2 weight [n, k], got {:?}", weight.shape()),
            });
        };
        if *k != *wk {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!("inner dimension mismatch: input k={k}, weight k={wk}"),
            });
        }
        let _ = m
            .checked_mul(*n)
            .ok_or_else(|| BackendError::ShapeMismatch {
                op,
                message: "output size overflow".into(),
            })?;
        self.dispatch_linear_validated(op, input, weight, None, *m, *n, *k)
    }

    fn linear(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        bias: Option<&Self::Weight>,
    ) -> BackendResult<Self::Tensor> {
        let op = "linear";
        input
            .validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;
        weight
            .validate_device(op, self.device_id())
            .map_err(BackendError::from)?;
        let [m, k] = input.shape() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!("expected rank-2 input [m, k], got {:?}", input.shape()),
            });
        };
        let [n, wk] = weight.shape() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!("expected rank-2 weight [n, k], got {:?}", weight.shape()),
            });
        };
        if *k != *wk {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!("inner dimension mismatch: input k={k}, weight k={wk}"),
            });
        }
        if let Some(b) = bias {
            b.validate_device(op, self.device_id())
                .map_err(BackendError::from)?;
            let WeightEncoding::Dense(_) = b.encoding() else {
                return Err(BackendError::UnsupportedEncoding {
                    op,
                    encoding: b.encoding(),
                });
            };
            if b.shape() != [*n] {
                return Err(BackendError::ShapeMismatch {
                    op,
                    message: format!(
                        "bias shape {:?} does not match output width [{n}]",
                        b.shape()
                    ),
                });
            }
        }
        let _ = m
            .checked_mul(*n)
            .ok_or_else(|| BackendError::ShapeMismatch {
                op,
                message: "output size overflow".into(),
            })?;
        self.dispatch_linear_validated(op, input, weight, bias, *m, *n, *k)
    }

    fn linear_exact(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        bias: Option<&Self::Weight>,
    ) -> BackendResult<Self::Tensor> {
        // Baseline Vulkan dense linear uses FP32 activations, FP32 arithmetic, and FP32
        // accumulation throughout. Future approximate GPU modes must never alter this path.
        self.linear(input, weight, bias)
    }

    fn linear_grouped(
        &self,
        input: &Self::Tensor,
        projections: &[LinearProjection<'_, Self::Weight>],
    ) -> BackendResult<Vec<Self::Tensor>> {
        let op = "linear_grouped";
        input
            .validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;
        if projections.is_empty() {
            return Ok(Vec::new());
        }

        let [m, k] = input.shape() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!("expected rank-2 input [m, k], got {:?}", input.shape()),
            });
        };
        let (m, k) = (*m, *k);

        // Upfront atomic validation across ALL sibling projections before recording any GPU work.
        let mut widths = Vec::with_capacity(projections.len());
        for proj in projections {
            proj.weight
                .validate_device(op, self.device_id())
                .map_err(BackendError::from)?;
            let WeightEncoding::Dense(_) = proj.weight.encoding() else {
                return Err(BackendError::UnsupportedEncoding {
                    op,
                    encoding: proj.weight.encoding(),
                });
            };
            let [n_p, wk_p] = proj.weight.shape() else {
                return Err(BackendError::ShapeMismatch {
                    op,
                    message: format!(
                        "expected rank-2 weight [n, k], got {:?}",
                        proj.weight.shape()
                    ),
                });
            };
            if *wk_p != k {
                return Err(BackendError::ShapeMismatch {
                    op,
                    message: format!("inner dimension mismatch: input k={k}, weight k={wk_p}"),
                });
            }
            let _ = m
                .checked_mul(*n_p)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op,
                    message: "output size overflow".into(),
                })?;
            if let Some(b) = proj.bias {
                b.validate_device(op, self.device_id())
                    .map_err(BackendError::from)?;
                let WeightEncoding::Dense(_) = b.encoding() else {
                    return Err(BackendError::UnsupportedEncoding {
                        op,
                        encoding: b.encoding(),
                    });
                };
                if b.shape() != [*n_p] {
                    return Err(BackendError::ShapeMismatch {
                        op,
                        message: format!(
                            "bias shape {:?} does not match output width [{n_p}]",
                            b.shape()
                        ),
                    });
                }
            }
            widths.push(*n_p);
        }

        // Record sibling dispatches into the active execution scope / command batch.
        // Because `scope_mgr` removes `input.buffer()` from `pending_writes` on the first
        // sibling dispatch, only ONE ComputeToCompute barrier is emitted on `input`, and
        // zero redundant barriers are inserted between sibling projections!
        let mut outputs = Vec::with_capacity(projections.len());
        for (proj, n_p) in projections.iter().zip(widths) {
            outputs.push(self.dispatch_linear_validated(
                op,
                input,
                proj.weight,
                proj.bias,
                m,
                n_p,
                k,
            )?);
        }
        Ok(outputs)
    }

    fn linear_batch(
        &self,
        ops: &[BatchLinearOp<'_, Self::Tensor, Self::Weight>],
    ) -> BackendResult<Vec<Self::Tensor>> {
        let op_name = "linear_batch";
        if ops.is_empty() {
            return Ok(Vec::new());
        }

        // Upfront atomic validation across ALL independent ops before recording any GPU work.
        let mut shapes = Vec::with_capacity(ops.len());
        for item in ops {
            item.input
                .validate_device_and_usable(op_name, self.device_id())
                .map_err(BackendError::from)?;
            item.weight
                .validate_device(op_name, self.device_id())
                .map_err(BackendError::from)?;
            let WeightEncoding::Dense(_) = item.weight.encoding() else {
                return Err(BackendError::UnsupportedEncoding {
                    op: op_name,
                    encoding: item.weight.encoding(),
                });
            };
            let [m_i, k_i] = item.input.shape() else {
                return Err(BackendError::ShapeMismatch {
                    op: op_name,
                    message: format!("expected rank-2 input [m, k], got {:?}", item.input.shape()),
                });
            };
            let [n_i, wk_i] = item.weight.shape() else {
                return Err(BackendError::ShapeMismatch {
                    op: op_name,
                    message: format!(
                        "expected rank-2 weight [n, k], got {:?}",
                        item.weight.shape()
                    ),
                });
            };
            if *wk_i != *k_i {
                return Err(BackendError::ShapeMismatch {
                    op: op_name,
                    message: format!("inner dimension mismatch: input k={k_i}, weight k={wk_i}"),
                });
            }
            let _ = m_i
                .checked_mul(*n_i)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op: op_name,
                    message: "output size overflow".into(),
                })?;
            if let Some(b) = item.bias {
                b.validate_device(op_name, self.device_id())
                    .map_err(BackendError::from)?;
                let WeightEncoding::Dense(_) = b.encoding() else {
                    return Err(BackendError::UnsupportedEncoding {
                        op: op_name,
                        encoding: b.encoding(),
                    });
                };
                if b.shape() != [*n_i] {
                    return Err(BackendError::ShapeMismatch {
                        op: op_name,
                        message: format!(
                            "bias shape {:?} does not match output width [{n_i}]",
                            b.shape()
                        ),
                    });
                }
            }
            shapes.push((*m_i, *n_i, *k_i));
        }

        // Record each op inside the active bounded command batch (automatically flushing
        // at dispatch/descriptor/memory watermarks if the batch is large) while preserving order.
        let mut outputs = Vec::with_capacity(ops.len());
        for (item, (m_i, n_i, k_i)) in ops.iter().zip(shapes) {
            outputs.push(self.dispatch_linear_validated(
                op_name,
                item.input,
                item.weight,
                item.bias,
                m_i,
                n_i,
                k_i,
            )?);
        }
        Ok(outputs)
    }

    fn reshape(&self, input: &Self::Tensor, shape: Vec<usize>) -> BackendResult<Self::Tensor> {
        input
            .validate_device_and_usable("reshape", self.device_id())
            .map_err(BackendError::from)?;
        // Metadata-only shared-buffer view: zero GPU allocation, zero transfer, zero shader!
        input.reshape_view(shape)
    }

    fn rope_split_half(
        &self,
        input: &Self::Tensor,
        theta: f32,
        start_pos: usize,
    ) -> BackendResult<Self::Tensor> {
        let op = "rope_split_half";
        input
            .validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;
        if !theta.is_finite() || theta <= 0.0 {
            return Err(BackendError::InvalidArgument {
                op,
                message: format!("theta must be positive and finite, got {theta}"),
            });
        }
        let [seq_len, num_heads, head_dim] = input.shape() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!(
                    "expected rank-3 input [seq_len, num_heads, head_dim], got {:?}",
                    input.shape()
                ),
            });
        };
        let (seq_len, num_heads, head_dim) = (*seq_len, *num_heads, *head_dim);
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!("head_dim must be positive and even, got {head_dim}"),
            });
        }
        let end_pos =
            start_pos
                .checked_add(seq_len)
                .ok_or_else(|| BackendError::InvalidArgument {
                    op,
                    message: format!(
                        "start_pos ({start_pos}) + seq_len ({seq_len}) overflows usize"
                    ),
                })?;
        // Ensure positions are representable in 32-bit unsigned shader arithmetic.
        let start_pos_u32 =
            u32::try_from(start_pos).map_err(|_| BackendError::InvalidArgument {
                op,
                message: format!("start_pos ({start_pos}) exceeds 32-bit GPU position range"),
            })?;
        let _ = u32::try_from(end_pos).map_err(|_| BackendError::InvalidArgument {
            op,
            message: format!("end_pos ({end_pos}) exceeds 32-bit GPU position range"),
        })?;

        if seq_len == 0 || num_heads == 0 {
            return self.empty_f32_tensor(op, input.shape().to_vec());
        }

        let seq_u32 = u32::try_from(seq_len).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "seq_len exceeds 32-bit shader index space".into(),
        })?;
        let heads_u32 = u32::try_from(num_heads).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "num_heads exceeds 32-bit shader index space".into(),
        })?;
        let dim_u32 = u32::try_from(head_dim).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "head_dim exceeds 32-bit shader index space".into(),
        })?;
        let total_elems_u32 = seq_u32
            .checked_mul(heads_u32)
            .and_then(|v| v.checked_mul(dim_u32))
            .ok_or_else(|| BackendError::ShapeMismatch {
                op,
                message: "rope tensor element count exceeds 32-bit shader index space".into(),
            })?;
        let total_pairs_u32 = total_elems_u32 / 2;

        let limits = &self.context.capabilities().limits;
        let max_range = u64::from(limits.max_storage_buffer_range);
        let out_bytes = u64::from(total_elems_u32) * 4;
        if out_bytes > max_range {
            return Err(BackendError::ResourceLimit(format!(
                "{op}: output size ({out_bytes} B) exceeds maxStorageBufferRange ({max_range} B)"
            )));
        }

        let (x_binding, x_offset) = input
            .aligned_storage_binding(op, 0, limits.min_storage_buffer_offset_alignment, max_range)
            .map_err(BackendError::from)?;
        let _ = x_offset.checked_add(total_elems_u32).ok_or_else(|| {
            BackendError::ResourceLimit(format!(
                "{op}: input offset + elements exceeds 32-bit shader index space"
            ))
        })?;

        let inv_freq_buf = self
            .get_or_upload_rope_inv_freq(theta, head_dim)
            .map_err(BackendError::from)?;
        let inv_freq_bytes = inv_freq_buf.len_bytes();
        let inv_binding = VkStorageBinding::range(1, inv_freq_buf, 0, inv_freq_bytes);

        let pipeline = self
            .context
            .dense_pipeline(DenseShader::RopeSplitHalf)
            .map_err(BackendError::from)?;
        let total_wg = u64::from(total_pairs_u32).div_ceil(256);
        let grid = compute_dispatch_grid_2d(total_wg, limits.max_compute_work_group_count)
            .map_err(BackendError::from)?;
        let mut pc = VkPushConstants::new();
        pc.push_u32(seq_u32)
            .push_u32(heads_u32)
            .push_u32(dim_u32)
            .push_u32(start_pos_u32)
            .push_u32(x_offset)
            .push_u32(grid[0]);

        let out_shape = input.shape().to_vec();
        let out = self
            .scope_mgr
            .record_with_batch(1, out_bytes, &[input.buffer()], |rec| {
                let (out_t, sync) =
                    self.alloc_output_tensor_vk(op, out_shape, out_bytes, rec.batch_id())?;
                let out_binding = VkStorageBinding::range(2, out_t.buffer().clone(), 0, out_bytes);
                rec.batch_mut().dispatch_compute(
                    &pipeline,
                    &[x_binding, inv_binding, out_binding],
                    &pc,
                    grid,
                )?;
                rec.register_compute_output(out_t.buffer(), 0, out_bytes, sync);
                Ok(out_t)
            })
            .map_err(BackendError::from)?;
        Ok(out)
    }

    fn causal_gqa(
        &self,
        _q: &Self::Tensor,
        _k: &Self::Tensor,
        _v: &Self::Tensor,
        _scale: f32,
    ) -> BackendResult<Self::Tensor> {
        Err(self.unsupported("causal_gqa"))
    }

    fn add(&self, a: &Self::Tensor, b: &Self::Tensor) -> BackendResult<Self::Tensor> {
        let op = "add";
        a.validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;
        b.validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;
        if a.shape() != b.shape() {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!("shape mismatch: {:?} vs {:?}", a.shape(), b.shape()),
            });
        }
        let numel = a.numel();
        if numel == 0 {
            return self.empty_f32_tensor(op, a.shape().to_vec());
        }
        let numel_u32 = u32::try_from(numel).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "add element count exceeds 32-bit shader index space".into(),
        })?;

        let limits = &self.context.capabilities().limits;
        let max_range = u64::from(limits.max_storage_buffer_range);
        let out_bytes = u64::from(numel_u32) * 4;
        if out_bytes > max_range {
            return Err(BackendError::ResourceLimit(format!(
                "{op}: output size ({out_bytes} B) exceeds maxStorageBufferRange ({max_range} B)"
            )));
        }

        let (a_binding, a_offset) = a
            .aligned_storage_binding(op, 0, limits.min_storage_buffer_offset_alignment, max_range)
            .map_err(BackendError::from)?;
        let (b_binding, b_offset) = b
            .aligned_storage_binding(op, 1, limits.min_storage_buffer_offset_alignment, max_range)
            .map_err(BackendError::from)?;
        let _ = a_offset
            .checked_add(numel_u32)
            .ok_or_else(|| BackendError::ResourceLimit("add input A offset overflow".into()))?;
        let _ = b_offset
            .checked_add(numel_u32)
            .ok_or_else(|| BackendError::ResourceLimit("add input B offset overflow".into()))?;

        let pipeline = self
            .context
            .dense_pipeline(DenseShader::Add)
            .map_err(BackendError::from)?;
        let total_wg = u64::from(numel_u32).div_ceil(256);
        let grid = compute_dispatch_grid_2d(total_wg, limits.max_compute_work_group_count)
            .map_err(BackendError::from)?;
        let mut pc = VkPushConstants::new();
        pc.push_u32(numel_u32)
            .push_u32(a_offset)
            .push_u32(b_offset)
            .push_u32(grid[0]);

        let out_shape = a.shape().to_vec();
        let out = self
            .scope_mgr
            .record_with_batch(1, out_bytes, &[a.buffer(), b.buffer()], |rec| {
                let (out_t, sync) =
                    self.alloc_output_tensor_vk(op, out_shape, out_bytes, rec.batch_id())?;
                let out_binding = VkStorageBinding::range(2, out_t.buffer().clone(), 0, out_bytes);
                rec.batch_mut().dispatch_compute(
                    &pipeline,
                    &[a_binding, b_binding, out_binding],
                    &pc,
                    grid,
                )?;
                rec.register_compute_output(out_t.buffer(), 0, out_bytes, sync);
                Ok(out_t)
            })
            .map_err(BackendError::from)?;
        Ok(out)
    }

    fn swiglu(&self, gate: &Self::Tensor, up: &Self::Tensor) -> BackendResult<Self::Tensor> {
        let op = "swiglu";
        gate.validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;
        up.validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;
        if gate.shape() != up.shape() {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!("shape mismatch: {:?} vs {:?}", gate.shape(), up.shape()),
            });
        }
        let numel = gate.numel();
        if numel == 0 {
            return self.empty_f32_tensor(op, gate.shape().to_vec());
        }
        let numel_u32 = u32::try_from(numel).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "swiglu element count exceeds 32-bit shader index space".into(),
        })?;

        let limits = &self.context.capabilities().limits;
        let max_range = u64::from(limits.max_storage_buffer_range);
        let out_bytes = u64::from(numel_u32) * 4;
        if out_bytes > max_range {
            return Err(BackendError::ResourceLimit(format!(
                "{op}: output size ({out_bytes} B) exceeds maxStorageBufferRange ({max_range} B)"
            )));
        }

        let (g_binding, g_offset) = gate
            .aligned_storage_binding(op, 0, limits.min_storage_buffer_offset_alignment, max_range)
            .map_err(BackendError::from)?;
        let (u_binding, u_offset) = up
            .aligned_storage_binding(op, 1, limits.min_storage_buffer_offset_alignment, max_range)
            .map_err(BackendError::from)?;
        let _ = g_offset
            .checked_add(numel_u32)
            .ok_or_else(|| BackendError::ResourceLimit("swiglu gate offset overflow".into()))?;
        let _ = u_offset
            .checked_add(numel_u32)
            .ok_or_else(|| BackendError::ResourceLimit("swiglu up offset overflow".into()))?;

        let pipeline = self
            .context
            .dense_pipeline(DenseShader::Swiglu)
            .map_err(BackendError::from)?;
        let total_wg = u64::from(numel_u32).div_ceil(256);
        let grid = compute_dispatch_grid_2d(total_wg, limits.max_compute_work_group_count)
            .map_err(BackendError::from)?;
        let mut pc = VkPushConstants::new();
        pc.push_u32(numel_u32)
            .push_u32(g_offset)
            .push_u32(u_offset)
            .push_u32(grid[0]);

        let out_shape = gate.shape().to_vec();
        let out = self
            .scope_mgr
            .record_with_batch(1, out_bytes, &[gate.buffer(), up.buffer()], |rec| {
                let (out_t, sync) =
                    self.alloc_output_tensor_vk(op, out_shape, out_bytes, rec.batch_id())?;
                let out_binding = VkStorageBinding::range(2, out_t.buffer().clone(), 0, out_bytes);
                rec.batch_mut().dispatch_compute(
                    &pipeline,
                    &[g_binding, u_binding, out_binding],
                    &pc,
                    grid,
                )?;
                rec.register_compute_output(out_t.buffer(), 0, out_bytes, sync);
                Ok(out_t)
            })
            .map_err(BackendError::from)?;
        Ok(out)
    }

    fn slice_last_row(&self, input: &Self::Tensor) -> BackendResult<Self::Tensor> {
        let op = "slice_last_row";
        input
            .validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;
        let [rows, cols] = input.shape() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!(
                    "expected rank-2 tensor [rows, cols], got {:?}",
                    input.shape()
                ),
            });
        };
        let (rows, cols) = (*rows, *cols);
        if rows == 0 {
            return Err(BackendError::ShapeMismatch {
                op,
                message: "cannot slice last row of an empty [0, cols] tensor".into(),
            });
        }
        if cols == 0 {
            return self.empty_f32_tensor(op, vec![1, 0]);
        }
        if rows == 1 {
            return input.reshape_view(vec![1, cols]);
        }

        let row_bytes =
            (cols as u64)
                .checked_mul(4)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op,
                    message: "row byte length overflow".into(),
                })?;
        let rel_offset = ((rows - 1) as u64).checked_mul(row_bytes).ok_or_else(|| {
            BackendError::ShapeMismatch {
                op,
                message: "last-row byte offset overflow".into(),
            }
        })?;

        // Prefer a validated zero-copy view using aligned storage binding + shader offset.
        let view = input.slice_view(op, vec![1, cols], rel_offset, row_bytes)?;
        let limits = &self.context.capabilities().limits;
        if view
            .aligned_storage_binding(
                op,
                0,
                limits.min_storage_buffer_offset_alignment,
                u64::from(limits.max_storage_buffer_range),
            )
            .is_ok()
        {
            return Ok(view);
        }

        // Fallback: device-local vkCmdCopyBuffer inside the active execution scope (zero CPU readback!).
        let src_offset = view.byte_offset();
        let copied = self
            .scope_mgr
            .record_with_batch(0, row_bytes, &[input.buffer()], |rec| {
                // Ensure source compute writes are visible to transfer read before copying!
                rec.batch_mut().buffer_barrier(
                    input.buffer(),
                    src_offset,
                    row_bytes,
                    VkBarrierKind::ComputeToReadback,
                )?;
                let (out_t, sync) =
                    self.alloc_output_tensor_vk(op, vec![1, cols], row_bytes, rec.batch_id())?;
                rec.batch_mut().copy_buffer(
                    input.buffer(),
                    out_t.buffer(),
                    src_offset,
                    0,
                    row_bytes,
                )?;
                rec.register_transfer_output(out_t.buffer(), 0, row_bytes, sync);
                Ok(out_t)
            })
            .map_err(BackendError::from)?;
        Ok(copied)
    }

    fn zeros(&self, shape: Vec<usize>) -> BackendResult<Self::Tensor> {
        let op = "zeros";
        let byte_len = checked_f32_byte_len(&shape, op)?;
        if byte_len == 0 {
            return self.empty_f32_tensor(op, shape);
        }
        let out = self
            .scope_mgr
            .record_with_batch(0, byte_len, &[], |rec| {
                let (out_t, sync) =
                    self.alloc_output_tensor_vk(op, shape, byte_len, rec.batch_id())?;
                rec.batch_mut()
                    .fill_buffer(out_t.buffer(), 0, byte_len, 0u32)?;
                rec.register_transfer_output(out_t.buffer(), 0, byte_len, sync);
                Ok(out_t)
            })
            .map_err(BackendError::from)?;
        Ok(out)
    }
}

impl Drop for VkBackend {
    fn drop(&mut self) {
        let _ = self.scope_mgr.synchronize();
        self.activation_pool.clear();
        if let Ok(mut guard) = self.rope_inv_freq_cache.lock() {
            guard.entries.clear();
            guard.total_bytes = 0;
        }
        if let Ok(mut guard) = self.dummy_zero_buffer.lock() {
            *guard = None;
        }
    }
}

fn dense_dtype_code(dtype: DType) -> VkResult<u32> {
    match dtype {
        DType::F32 => Ok(1),
        DType::F16 => Ok(2),
        DType::BF16 => Ok(3),
        other => Err(VkBackendError::InvalidArgument {
            op: "dense_dtype_code",
            message: format!("unsupported dense dtype {other}"),
        }),
    }
}

// ---- Independent self-test reference helpers (pure Rust, zero GPU code sharing) ----

fn deterministic_matrix(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * 0.25);
    }
    out
}

fn deterministic_positive(len: usize, seed: u64) -> Vec<f32> {
    deterministic_matrix(len, seed)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect()
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let unb = exp - 127 + 15;
    if unb >= 31 {
        return sign | 0x7C00;
    }
    if unb <= 0 {
        if unb < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - unb) as u32;
        return sign | ((m >> shift) as u16);
    }
    sign | ((unb as u16) << 10) | ((frac >> 13) as u16)
}

fn encode_dense_and_ref(dtype: DType, values: &[f32]) -> (Vec<u8>, Vec<f32>) {
    match dtype {
        DType::F32 => {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for &v in values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            (bytes, values.to_vec())
        }
        DType::F16 => {
            let mut bytes = Vec::with_capacity(values.len() * 2);
            let mut decoded = Vec::with_capacity(values.len());
            for &v in values {
                let h = f32_to_f16_bits(v);
                bytes.extend_from_slice(&h.to_le_bytes());
                decoded.push(engine_tensor::f16_bits_to_f32(h));
            }
            (bytes, decoded)
        }
        DType::BF16 => {
            let mut bytes = Vec::with_capacity(values.len() * 2);
            let mut decoded = Vec::with_capacity(values.len());
            for &v in values {
                let b = (v.to_bits() >> 16) as u16;
                bytes.extend_from_slice(&b.to_le_bytes());
                decoded.push(engine_tensor::bf16_bits_to_f32(b));
            }
            (bytes, decoded)
        }
        _ => unreachable!(),
    }
}

fn ref_embedding(table: &[f32], hidden: usize, tokens: &[u32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(tokens.len() * hidden);
    for &t in tokens {
        let off = (t as usize) * hidden;
        out.extend_from_slice(&table[off..off + hidden]);
    }
    out
}

fn ref_rmsnorm(x: &[f32], w: &[f32], last_dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (xr, yr) in x.chunks_exact(last_dim).zip(out.chunks_exact_mut(last_dim)) {
        let mut s = 0.0f32;
        for &v in xr {
            s += v * v;
        }
        let inv = 1.0f32 / (s / (last_dim as f32) + eps).sqrt();
        for ((&xv, &wv), yv) in xr.iter().zip(w.iter()).zip(yr.iter_mut()) {
            *yv = (xv * inv) * wv;
        }
    }
    out
}

fn ref_matmul(
    x: &[f32],
    w: &[f32],
    m: usize,
    n: usize,
    k: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        for o in 0..n {
            let wr = &w[o * k..(o + 1) * k];
            let mut acc = 0.0f32;
            for j in 0..k {
                acc += wr[j] * xr[j];
            }
            if let Some(b) = bias {
                acc += b[o];
            }
            out[r * n + o] = acc;
        }
    }
    out
}

fn ref_rope(
    x: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    theta: f32,
    start_pos: usize,
) -> Vec<f32> {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / theta.powf((2 * i) as f32 / (head_dim as f32)))
        .collect();
    let mut out = vec![0.0f32; x.len()];
    for t in 0..seq_len {
        let pos = (start_pos + t) as f32;
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            for i in 0..half {
                let ang = pos * inv_freq[i];
                let (s, c) = ang.sin_cos();
                let x0 = x[base + i];
                let x1 = x[base + i + half];
                out[base + i] = x0 * c - x1 * s;
                out[base + i + half] = x1 * c + x0 * s;
            }
        }
    }
    out
}
