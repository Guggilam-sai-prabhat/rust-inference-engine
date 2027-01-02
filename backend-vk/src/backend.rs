//! Hardware-neutral [`engine_backend::Backend`] implementation for native dense
//! Vulkan 1.2 transformer execution (Runtime Milestones 6B & 6C, `0` unsafe blocks).
//!
//! # Implemented in Runtime 6B & 6C
//! - Device-resident FP32 activation tensors (`VkTensor`) and dense `F32`/`F16`/`BF16`
//!   weights (`VkWeight`) with preserved canonical payloads (zero persistent FP32 expansion).
//! - Explicit execution scopes (`VkExecutionScopeGuard`) and bounded command batching.
//! - Native GPU dense operators: `upload_dense_weight`, `upload_shared_weight`,
//!   `embedding_lookup`, `matvec`, `matmul`, `linear`, `linear_exact`, `linear_grouped`,
//!   `linear_batch`, `rms_norm`, `rope_split_half`, `swiglu`, `add`, metadata-only
//!   `reshape`, zero-copy/device-local `slice_last_row`, `zeros`, and explicit
//!   synchronized host readback (`tensor_to_f32_vec`).
//! - Native GPU bounded-memory online-softmax attention (`causal_gqa`, `cached_causal_gqa`)
//!   supporting MHA, GQA, and MQA with zero global attention score matrix materialization.
//! - Device-resident FP32 GPU KV cache (`VkKvCache`) with head-major storage, bounded
//!   device-local `vkCmdCopyBuffer` growth migration, completion-verified commit, and
//!   safe rollback / timeout quarantine.
//! - Full dense `DecoderModel<VkBackend>` admission for qualified dense profiles (`F32`/`F16`/`BF16`).
//!
//! # Explicitly Fail-Closed Until Runtime 6D+
//! - Packed quantized block encodings (`Q4_0`..`Q6_K`), sparse MoE profiles (`DhirMoeV1`/`OlmoeV1`),
//!   non-resident weight streaming/hybrid/mapped policies, and `head_dim > 256` fail closed at
//!   preflight and runtime with zero silent CPU fallback.

use crate::buffer::{VkBuffer, VkBufferUsage};
use crate::capabilities::{VkApiVersion, VkDeviceKind};
use crate::command::VkSubmission;
use crate::config::VkBackendConfig;
use crate::descriptor::VkStorageBinding;
use crate::device::VkDeviceId;
use crate::diagnostics::VkDeviceContext;
use crate::error::{VkBackendError, VkResult};
use crate::kvcache::{
    checked_kv_head_byte_offset, checked_kv_layer_buffer_bytes, VkKvCache, VkKvTransactionState,
    ATTN_PREFILL_TILE_BQ, MAX_ATTN_HEAD_DIM,
};
use crate::memory::{VkBufferRole, VkMemoryLocation, VkMemoryStats};
use crate::pipeline::{compute_dispatch_grid_2d, validate_dispatch_groups, VkPushConstants};
use crate::profiler::VkExecutionStats;
use crate::scope::{VkExecutionScopeGuard, VkExecutionScopeManager, VkExecutionScopeStats};
use crate::shader::{AttentionShader, DenseShader};
use crate::staging::VkStagingKind;
use crate::sync::VkBarrierKind;
use crate::tensor::{
    checked_f32_byte_len, checked_tensor_numel, compute_dense_weight_physical_bytes,
    VkActivationPool, VkActivationPoolStats, VkTensor, VkTensorLayout, VkTensorSyncState, VkWeight,
};
use engine_backend::{
    Backend, BackendError, BatchLinearOp, ExecutionCapabilities, KvCache, KvCacheConfig,
    KvCacheError, KvCacheSpec, LinearProjection, Result as BackendResult, SharedWeightBytes,
    WeightEncoding,
};
use engine_tensor::{BlockEncoding, DType};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Dense weight dtypes admitted natively on Vulkan in Runtime 6C.
const SUPPORTED_VULKAN_DENSE_DTYPES: &[DType] = &[DType::F32, DType::F16, DType::BF16];

/// Maximum distinct `(theta, head_dim)` device-local `inv_freq` buffers cached per backend.
const MAX_ROPE_INV_FREQ_ENTRIES: usize = 64;
/// Hard byte cap for device-local `inv_freq` buffers cached per backend (`1 MiB`).
const MAX_ROPE_INV_FREQ_BYTES: u64 = 1024 * 1024;
/// Small-M threshold switching tiled matmul from `16x64` (`m <= 24`) to `64x64` (`m > 24`).
const MATMUL_SMALL_M_THRESHOLD: usize = 24;

/// Conservative preflight memory breakdown for loading and executing a resident dense
/// decoder model on Vulkan (Runtime 6C Section 33).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkModelMemoryEstimate {
    pub unique_resident_weight_logical_bytes: u64,
    pub weight_padding_bytes: u64,
    pub allocator_backing_overhead_bytes: u64,
    pub kv_cache_bytes: u64,
    pub peak_activation_bytes: u64,
    pub attention_scratch_bytes: u64,
    pub in_flight_retention_bytes: u64,
    pub host_staging_bytes: u64,
    pub estimated_peak_device_bytes: u64,
    pub configured_device_budget_bytes: u64,
    pub configured_weight_budget_bytes: u64,
    pub device_local_heap_bytes: u64,
    pub advisory_driver_budget_bytes: Option<u64>,
    pub is_uma: bool,
    pub fits_configured_budget: bool,
}

/// Cumulative attention kernel dispatch counters on a [`VkBackend`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkAttentionDispatchStats {
    pub decode_gqa_dispatches: u64,
    pub prefill_token_major_dispatches: u64,
    pub prefill_head_major_dispatches: u64,
    pub kv_append_dispatches: u64,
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

/// Native dense Vulkan 1.2 [`Backend`] implementation (Runtime Milestones 6B & 6C).
pub struct VkBackend {
    context: Arc<VkDeviceContext>,
    scope_mgr: Arc<VkExecutionScopeManager>,
    activation_pool: Arc<VkActivationPool>,
    dummy_zero_buffer: Mutex<Option<VkBuffer>>,
    uncached_attn_status_buf: Mutex<Option<VkBuffer>>,
    rope_inv_freq_cache: Mutex<RopeInvFreqCache>,
    attn_decode_dispatches: AtomicU64,
    attn_prefill_token_dispatches: AtomicU64,
    attn_prefill_head_dispatches: AtomicU64,
    attn_kv_append_dispatches: AtomicU64,
}

impl VkBackend {
    /// Initialize Vulkan and create a Runtime 6C dense [`VkBackend`].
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
            uncached_attn_status_buf: Mutex::new(None),
            rope_inv_freq_cache: Mutex::new(RopeInvFreqCache::default()),
            attn_decode_dispatches: AtomicU64::new(0),
            attn_prefill_token_dispatches: AtomicU64::new(0),
            attn_prefill_head_dispatches: AtomicU64::new(0),
            attn_kv_append_dispatches: AtomicU64::new(0),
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

    /// Return the hardware-neutral [`ExecutionCapabilities`] advertised by this Vulkan backend.
    pub fn execution_capabilities(&self) -> ExecutionCapabilities {
        <Self as Backend>::capabilities(self)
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
        if let Ok(mut guard) = self.uncached_attn_status_buf.lock() {
            *guard = None;
        }
        self.context.reclaim_idle_memory();
    }

    pub fn attention_dispatch_stats(&self) -> VkAttentionDispatchStats {
        VkAttentionDispatchStats {
            decode_gqa_dispatches: self.attn_decode_dispatches.load(Ordering::Relaxed),
            prefill_token_major_dispatches: self
                .attn_prefill_token_dispatches
                .load(Ordering::Relaxed),
            prefill_head_major_dispatches: self
                .attn_prefill_head_dispatches
                .load(Ordering::Relaxed),
            kv_append_dispatches: self.attn_kv_append_dispatches.load(Ordering::Relaxed),
        }
    }

    /// Qualification-only activation readback tracked separately from normal inference
    /// host readback counters (for layerwise parity diagnostics).
    pub fn diagnostic_tensor_to_f32_vec(&self, tensor: &VkTensor) -> BackendResult<Vec<f32>> {
        let _wait_ns = self
            .scope_mgr
            .prepare_for_readback(tensor, "VkBackend::diagnostic_tensor_to_f32_vec")
            .map_err(BackendError::from)?;
        let byte_len = tensor.logical_byte_len();
        if byte_len == 0 {
            self.scope_mgr.record_diagnostic_readback(0);
            return Ok(Vec::new());
        }
        let (values, _receipt) = self
            .context
            .download_f32_vec(tensor.buffer(), tensor.byte_offset(), tensor.numel())
            .map_err(BackendError::from)?;
        self.scope_mgr.record_diagnostic_readback(byte_len);
        Ok(values)
    }

    /// Inspect GPU-side numerical status flags accumulated by completed uncached `causal_gqa`
    /// dispatches since the last read/clear, resetting the status word back to `0` once read.
    pub fn last_uncached_attention_status_flags(&self) -> VkResult<u32> {
        self.synchronize()?;
        let guard = self.uncached_attn_status_buf.lock().map_err(|_| {
            VkBackendError::InternalState("uncached attention status mutex poisoned".into())
        })?;
        let Some(buf) = guard.as_ref() else {
            return Ok(0);
        };
        let mut raw = [0u8; 4];
        buf.read_host_bytes(0, &mut raw)?;
        self.scope_mgr.record_status_readback(4);
        if !buf.is_recorded() && !buf.is_in_flight() {
            let _ = buf.write_host_bytes(0, &[0u8; 4]);
        }
        Ok(u32::from_le_bytes(raw))
    }

    /// Explicitly synchronize and reset the uncached attention GPU numerical status word to `0`.
    pub fn clear_uncached_attention_status(&self) -> VkResult<()> {
        self.synchronize()?;
        let guard = self.uncached_attn_status_buf.lock().map_err(|_| {
            VkBackendError::InternalState("uncached attention status mutex poisoned".into())
        })?;
        if let Some(buf) = guard.as_ref() {
            if !buf.is_recorded() && !buf.is_in_flight() {
                buf.write_host_bytes(0, &[0u8; 4])?;
            }
        }
        Ok(())
    }

    /// Qualification-only inspection: read back committed logical FP32 keys for `layer`
    /// flattened in token-major order `[seq_len, kv_heads, head_dim]` to compare directly
    /// against `CpuKvCache::layer_keys`. Never called during ordinary inference.
    pub fn read_kv_cache_layer_keys(&self, cache: &VkKvCache, layer: usize) -> VkResult<Vec<f32>> {
        self.read_kv_cache_layer_tensor(cache, layer, false)
    }

    /// Qualification-only inspection: read back committed logical FP32 values for `layer`
    /// flattened in token-major order `[seq_len, kv_heads, head_dim]`.
    pub fn read_kv_cache_layer_values(
        &self,
        cache: &VkKvCache,
        layer: usize,
    ) -> VkResult<Vec<f32>> {
        self.read_kv_cache_layer_tensor(cache, layer, true)
    }

    /// Qualification-only inspection: read back exact raw committed bytes for one `(layer, kv_head)`
    /// (`[0..committed_seq_len * head_dim * 4]`) to verify byte-for-byte cache growth migration.
    pub fn read_kv_cache_layer_head_raw_bytes(
        &self,
        cache: &VkKvCache,
        layer: usize,
        kv_head: usize,
        is_value: bool,
    ) -> VkResult<Vec<u8>> {
        cache
            .validate_usable("read_kv_cache_layer_head_raw_bytes", self.device_id())
            .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
        let spec = cache.spec();
        if layer >= spec.layer_count || kv_head >= spec.kv_heads {
            return Err(VkBackendError::InvalidArgument {
                op: "read_kv_cache_layer_head_raw_bytes",
                message: format!(
                    "layer {layer} / kv_head {kv_head} out of range (layers={}, kv_heads={})",
                    spec.layer_count, spec.kv_heads
                ),
            });
        }
        let seq_len = cache.seq_len();
        if seq_len == 0 {
            return Ok(Vec::new());
        }
        self.synchronize()?;
        let Some((k_buf, v_buf)) = cache.layer_buffers(layer) else {
            return Ok(Vec::new());
        };
        let buf = if is_value { v_buf } else { k_buf };
        let offset =
            checked_kv_head_byte_offset(kv_head, cache.capacity_tokens(), 0, spec.head_dim)
                .map_err(|e| VkBackendError::InvalidArgument {
                    op: "read_kv_cache_layer_head_raw_bytes",
                    message: e.to_string(),
                })?;
        let byte_len = seq_len * spec.head_dim * 4;
        let mut raw = vec![0u8; byte_len];
        let _ = self.context.download_bytes(buf, offset, &mut raw)?;
        self.scope_mgr.record_diagnostic_readback(byte_len as u64);
        Ok(raw)
    }

    fn read_kv_cache_layer_tensor(
        &self,
        cache: &VkKvCache,
        layer: usize,
        is_value: bool,
    ) -> VkResult<Vec<f32>> {
        cache
            .validate_usable("read_kv_cache_layer_tensor", self.device_id())
            .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
        let spec = cache.spec();
        if layer >= spec.layer_count {
            return Err(VkBackendError::InvalidArgument {
                op: "read_kv_cache_layer_tensor",
                message: format!("layer {layer} out of range 0..{}", spec.layer_count),
            });
        }
        let seq_len = cache.seq_len();
        if seq_len == 0 {
            return Ok(Vec::new());
        }
        let kv_width = spec.kv_heads * spec.head_dim;
        let mut out = vec![0.0f32; seq_len * kv_width];
        for kvh in 0..spec.kv_heads {
            let raw = self.read_kv_cache_layer_head_raw_bytes(cache, layer, kvh, is_value)?;
            for t in 0..seq_len {
                for d in 0..spec.head_dim {
                    let byte_idx = (t * spec.head_dim + d) * 4;
                    let val = f32::from_le_bytes([
                        raw[byte_idx],
                        raw[byte_idx + 1],
                        raw[byte_idx + 2],
                        raw[byte_idx + 3],
                    ]);
                    out[t * kv_width + kvh * spec.head_dim + d] = val;
                }
            }
        }
        Ok(out)
    }

    /// Estimate full resident GPU memory requirements for a dense decoder model
    /// BEFORE uploading weights (Runtime 6C Section 33).
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_dense_model_memory(
        &self,
        unique_weight_logical_bytes: u64,
        unique_owner_count: usize,
        layer_count: usize,
        hidden_size: usize,
        intermediate_size: usize,
        vocab_size: usize,
        kv_heads: usize,
        head_dim: usize,
        target_context_tokens: usize,
        prefill_tokens: usize,
    ) -> VkModelMemoryEstimate {
        let cfg = self.context.config();
        let info = self.context.device_info();
        let is_uma = info.capabilities.unified_memory_architecture;
        let slab = cfg.memory_budget.slab_size_bytes;

        // Worst-case 2 bytes of tail padding per odd 16-bit owner.
        let weight_padding_bytes = (unique_owner_count as u64).saturating_mul(2);
        // Conservative allocator slab + alignment overhead (~2% + 1 slab granule).
        let allocator_backing_overhead_bytes =
            (unique_weight_logical_bytes / 50).saturating_add(slab.min(16 * 1024 * 1024));

        // Logical FP32 KV cache for `target_context_tokens`.
        let kv_cache_bytes = (layer_count as u64)
            .saturating_mul(kv_heads as u64)
            .saturating_mul(head_dim as u64)
            .saturating_mul(target_context_tokens as u64)
            .saturating_mul(2)
            .saturating_mul(4);

        // Peak concurrent device activations during prefill/decode:
        // residual + normed + gate + up + swiglu + vocab logits ([1, vocab_size]).
        let seq = prefill_tokens.max(1) as u64;
        let layer_act = seq
            .saturating_mul(
                (hidden_size as u64)
                    .saturating_mul(4)
                    .saturating_add((intermediate_size as u64).saturating_mul(3)),
            )
            .saturating_mul(4);
        let logits_act = (vocab_size as u64).saturating_mul(4);
        let peak_activation_bytes = layer_act.max(logits_act).saturating_add(logits_act);

        // Bounded online softmax uses 0 B global score matrix; only tiny RoPE inv_freq + status + token IDs.
        let attention_scratch_bytes = (head_dim as u64 * 4)
            .saturating_add(seq.saturating_mul(4))
            .saturating_add(64);
        let in_flight_retention_bytes =
            peak_activation_bytes.min(cfg.memory_budget.max_in_flight_bytes);
        let host_staging_bytes = cfg
            .memory_budget
            .staging_chunk_bytes
            .min(cfg.memory_budget.max_staging_bytes);

        let base_device_bytes = unique_weight_logical_bytes
            .saturating_add(weight_padding_bytes)
            .saturating_add(allocator_backing_overhead_bytes)
            .saturating_add(kv_cache_bytes)
            .saturating_add(peak_activation_bytes)
            .saturating_add(attention_scratch_bytes);
        // On UMA devices, host staging shares the same physical heap as device-local memory!
        let estimated_peak_device_bytes = if is_uma {
            base_device_bytes.saturating_add(host_staging_bytes)
        } else {
            base_device_bytes
        };

        let configured_device_budget = cfg.memory_budget.max_device_local_bytes;
        let configured_weight_budget = self.capabilities().max_weight_bytes;
        let device_local_heap_bytes = info.total_device_local_heap_bytes();
        let mem_stats = self.context.memory_stats();
        let advisory_driver_budget_bytes = mem_stats
            .per_heap
            .iter()
            .find(|h| h.device_local)
            .and_then(|h| h.advisory_driver_budget_bytes);

        let fits_configured_budget = unique_weight_logical_bytes <= configured_weight_budget
            && estimated_peak_device_bytes <= configured_device_budget
            && estimated_peak_device_bytes < device_local_heap_bytes;

        VkModelMemoryEstimate {
            unique_resident_weight_logical_bytes: unique_weight_logical_bytes,
            weight_padding_bytes,
            allocator_backing_overhead_bytes,
            kv_cache_bytes,
            peak_activation_bytes,
            attention_scratch_bytes,
            in_flight_retention_bytes,
            host_staging_bytes,
            estimated_peak_device_bytes,
            configured_device_budget_bytes: configured_device_budget,
            configured_weight_budget_bytes: configured_weight_budget,
            device_local_heap_bytes,
            advisory_driver_budget_bytes,
            is_uma,
            fits_configured_budget,
        }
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
                "Vulkan dense LLM inference (Runtime 6C) is available on device #{} ({:?}, Vulkan {}), \
                 but operator {op:?} is not implemented on Vulkan (packed quantized GPU operators belong \
                 to Runtime 6D and sparse GPU MoE routing/expert execution belongs to Runtime 6G). \
                 Refusing silent CPU fallback; use `--backend cpu` for models requiring {op:?}.",
                info.index, info.name, info.api_version
            ),
        }
    }

    fn get_or_create_uncached_attn_status_buf(&self) -> VkResult<VkBuffer> {
        let mut guard = self.uncached_attn_status_buf.lock().map_err(|_| {
            VkBackendError::InternalState("uncached attention status mutex poisoned".into())
        })?;
        if let Some(buf) = guard.as_ref() {
            return Ok(buf.clone());
        }
        let buf = self.context.create_buffer_with_role(
            16,
            VkBufferUsage::compute_storage(),
            VkMemoryLocation::HostVisibleCompute,
            VkBufferRole::Scratch,
        )?;
        buf.write_host_bytes(0, &[0u8; 16])?;
        *guard = Some(buf.clone());
        Ok(buf)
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
        let limits = &self.context.capabilities().limits;
        let cfg = self.context.config();
        let attn_ready = limits.max_per_stage_descriptor_storage_buffers >= 5
            && limits.max_compute_shared_memory_size >= 16_384
            && limits.max_push_constants_size >= 64;
        if !attn_ready {
            return ExecutionCapabilities {
                supported_dense_dtypes: &[],
                supported_embedding_block_encodings: &[],
                supported_linear_block_encodings: &[],
                supported_norm_block_encodings: &[],
                max_weight_bytes: 0,
                max_context_len: 0,
                max_kv_cache_bytes: 0,
                supports_moe: false,
                supports_streaming_residency: false,
                max_head_dim: 0,
                max_storage_buffer_bytes: u64::from(limits.max_storage_buffer_range),
            };
        }

        // Conservative device-local weight admission headroom: never assume 100% of
        // configured `max_device_local_bytes` (or physical VRAM) can go to weights alone;
        // reserve explicit execution headroom for KV cache, activations, slab overhead,
        // and UMA shared staging.
        let dl_budget = cfg.memory_budget.max_device_local_bytes;
        let is_uma = self.context.capabilities().unified_memory_architecture;
        let phys_heap = self.context.device_info().total_device_local_heap_bytes();
        let effective_dl_cap = if is_uma {
            dl_budget.min(phys_heap.saturating_sub(cfg.memory_budget.max_staging_bytes))
        } else {
            dl_budget.min(phys_heap)
        };
        let execution_headroom = (effective_dl_cap / 8).min(256 * 1024 * 1024);
        let max_weight_bytes = effective_dl_cap.saturating_sub(execution_headroom);
        let max_kv_cache_bytes = cfg.max_kv_cache_bytes.min(effective_dl_cap);

        ExecutionCapabilities {
            supported_dense_dtypes: SUPPORTED_VULKAN_DENSE_DTYPES,
            supported_embedding_block_encodings: &[],
            supported_linear_block_encodings: &[],
            supported_norm_block_encodings: &[],
            max_weight_bytes,
            max_context_len: cfg.max_context_len,
            max_kv_cache_bytes,
            supports_moe: false,
            supports_streaming_residency: false,
            max_head_dim: MAX_ATTN_HEAD_DIM,
            max_storage_buffer_bytes: u64::from(limits.max_storage_buffer_range),
        }
    }

    fn create_kv_cache(
        &self,
        spec: KvCacheSpec,
        config: KvCacheConfig,
    ) -> BackendResult<Self::KvCache> {
        let caps = self.capabilities();
        VkKvCache::new(
            Arc::clone(&self.context.core),
            Arc::clone(&self.context.memory),
            spec,
            config,
            caps.max_kv_cache_bytes,
            caps.max_context_len,
        )
    }

    fn reserve_kv_cache(
        &self,
        cache: &mut Self::KvCache,
        target_tokens: usize,
    ) -> BackendResult<()> {
        cache.reserve_device_local(target_tokens, &self.scope_mgr, &self.context)
    }

    fn cached_causal_gqa(
        &self,
        cache: &mut Self::KvCache,
        layer: usize,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        start_pos: usize,
        scale: f32,
    ) -> BackendResult<Self::Tensor> {
        let op = "cached_causal_gqa";
        cache.validate_usable(op, self.device_id())?;
        q.validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;
        k.validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;
        v.validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;

        if !scale.is_finite() || scale <= 0.0 {
            return Err(BackendError::InvalidArgument {
                op,
                message: format!("scale must be positive and finite, got {scale}"),
            });
        }
        let spec = cache.spec();
        if layer >= spec.layer_count {
            return Err(KvCacheError::InvalidLayer {
                layer,
                layer_count: spec.layer_count,
            }
            .into());
        }
        let [q_seq, q_heads, head_dim] = q.shape() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!(
                    "expected rank-3 q [q_seq, q_heads, head_dim], got {:?}",
                    q.shape()
                ),
            });
        };
        let [k_seq, kv_heads, k_dim] = k.shape() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!(
                    "expected rank-3 k [q_seq, kv_heads, head_dim], got {:?}",
                    k.shape()
                ),
            });
        };
        let [v_seq, v_heads, v_dim] = v.shape() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!(
                    "expected rank-3 v [q_seq, kv_heads, head_dim], got {:?}",
                    v.shape()
                ),
            });
        };
        let (q_seq, q_heads, kv_heads, head_dim) = (*q_seq, *q_heads, *kv_heads, *head_dim);
        if q_seq == 0 || q_heads == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(BackendError::ShapeMismatch {
                op,
                message: "attention dimensions must all be nonzero".into(),
            });
        }
        if *k_seq != q_seq
            || *v_seq != q_seq
            || *v_heads != kv_heads
            || *k_dim != head_dim
            || *v_dim != head_dim
        {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!(
                    "incompatible q={:?}, k={:?}, v={:?} shapes",
                    q.shape(),
                    k.shape(),
                    v.shape()
                ),
            });
        }
        if kv_heads != spec.kv_heads || head_dim != spec.head_dim {
            return Err(KvCacheError::ShapeMismatch {
                expected: format!("[*, {}, {}]", spec.kv_heads, spec.head_dim),
                actual: format!("[{q_seq}, {kv_heads}, {head_dim}]"),
            }
            .into());
        }
        if q_heads % kv_heads != 0 {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!("q_heads ({q_heads}) must be divisible by kv_heads ({kv_heads})"),
            });
        }
        if head_dim > MAX_ATTN_HEAD_DIM {
            return Err(BackendError::InvalidArgument {
                op,
                message: format!(
                    "head_dim ({head_dim}) exceeds maximum supported Vulkan attention head_dim ({MAX_ATTN_HEAD_DIM})"
                ),
            });
        }
        if start_pos != cache.seq_len() {
            return Err(KvCacheError::InvalidPosition {
                expected_pos: cache.seq_len(),
                actual_pos: start_pos,
            }
            .into());
        }
        let layer_len = cache.layer_written_len(layer).expect("validated layer");
        if layer_len != start_pos {
            return Err(KvCacheError::InvalidPosition {
                expected_pos: layer_len,
                actual_pos: start_pos,
            }
            .into());
        }

        let end_pos = start_pos
            .checked_add(q_seq)
            .ok_or(KvCacheError::Overflow("cached sequence length"))?;
        if end_pos > spec.max_seq_len {
            return Err(KvCacheError::ContextLimitExceeded {
                requested_tokens: end_pos,
                max_seq_len: spec.max_seq_len,
            }
            .into());
        }

        // Grow automatically when invoked directly before `reserve_kv_cache` on a Ready cache.
        if end_pos > cache.capacity_tokens() {
            if matches!(cache.transaction_state(), VkKvTransactionState::Ready) {
                cache.reserve_device_local(end_pos, &self.scope_mgr, &self.context)?;
            } else {
                return Err(KvCacheError::InconsistentState {
                    layer,
                    layer_len,
                    expected_len: cache.capacity_tokens(),
                }
                .into());
            }
        }

        // Validate/start transaction target length across layers.
        let is_first_layer_in_tx = cache.ensure_transaction_target(end_pos)?;

        let cap = cache.capacity_tokens();
        let (_, kv_layer_bytes) = checked_kv_layer_buffer_bytes(kv_heads, cap, head_dim)?;
        let (k_cache_buf, v_cache_buf) =
            cache
                .layer_buffers(layer)
                .ok_or_else(|| BackendError::Execution {
                    op,
                    message: format!("layer {layer} KV cache buffers are not allocated"),
                })?;
        let k_cache_buf = k_cache_buf.clone();
        let v_cache_buf = v_cache_buf.clone();
        let status_buf = cache.status_buffer().clone();

        // Checked 32-bit shader geometry.
        let q_seq_u32 = u32::try_from(q_seq).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "q_seq exceeds 32-bit shader index space".into(),
        })?;
        let q_heads_u32 = u32::try_from(q_heads).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "q_heads exceeds 32-bit shader index space".into(),
        })?;
        let kv_heads_u32 = u32::try_from(kv_heads).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "kv_heads exceeds 32-bit shader index space".into(),
        })?;
        let head_dim_u32 = u32::try_from(head_dim).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "head_dim exceeds 32-bit shader index space".into(),
        })?;
        let start_pos_u32 = u32::try_from(start_pos).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "start_pos exceeds 32-bit shader index space".into(),
        })?;
        let end_pos_u32 = u32::try_from(end_pos).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "end_pos exceeds 32-bit shader index space".into(),
        })?;
        let cap_u32 = u32::try_from(cap).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "capacity_tokens exceeds 32-bit shader index space".into(),
        })?;
        let q_elems_u32 = q_seq_u32
            .checked_mul(q_heads_u32)
            .and_then(|v| v.checked_mul(head_dim_u32))
            .ok_or_else(|| BackendError::ShapeMismatch {
                op,
                message: "Q element count exceeds 32-bit shader index space".into(),
            })?;
        let kv_in_elems_u32 = q_seq_u32
            .checked_mul(kv_heads_u32)
            .and_then(|v| v.checked_mul(head_dim_u32))
            .ok_or_else(|| BackendError::ShapeMismatch {
                op,
                message: "K/V append element count exceeds 32-bit shader index space".into(),
            })?;

        let limits = &self.context.capabilities().limits;
        let max_range = u64::from(limits.max_storage_buffer_range);
        let min_align = limits.min_storage_buffer_offset_alignment;
        let out_bytes = u64::from(q_elems_u32) * 4;
        if out_bytes > max_range || kv_layer_bytes > max_range {
            return Err(BackendError::ResourceLimit(format!(
                "{op}: buffer size exceeds device maxStorageBufferRange ({max_range} bytes)"
            )));
        }

        let (q_bind, q_off) = q
            .aligned_storage_binding(op, 0, min_align, max_range)
            .map_err(BackendError::from)?;
        let (k_in_bind, k_in_off) = k
            .aligned_storage_binding(op, 0, min_align, max_range)
            .map_err(BackendError::from)?;
        let (v_in_bind, v_in_off) = v
            .aligned_storage_binding(op, 1, min_align, max_range)
            .map_err(BackendError::from)?;
        let _ = q_off
            .checked_add(q_elems_u32)
            .ok_or_else(|| BackendError::ResourceLimit("Q offset overflow".into()))?;
        let _ = k_in_off
            .checked_add(kv_in_elems_u32)
            .ok_or_else(|| BackendError::ResourceLimit("K input offset overflow".into()))?;
        let _ = v_in_off
            .checked_add(kv_in_elems_u32)
            .ok_or_else(|| BackendError::ResourceLimit("V input offset overflow".into()))?;

        // Pipeline 1: KV append into uncommitted tail [start_pos, end_pos).
        let append_pipe = self
            .context
            .attention_pipeline(AttentionShader::KvAppend)
            .map_err(BackendError::from)?;
        let append_wgs = u64::from(kv_in_elems_u32).div_ceil(256);
        let append_grid = compute_dispatch_grid_2d(append_wgs, limits.max_compute_work_group_count)
            .map_err(BackendError::from)?;
        let mut append_pc = VkPushConstants::new();
        append_pc
            .push_u32(q_seq_u32)
            .push_u32(kv_heads_u32)
            .push_u32(head_dim_u32)
            .push_u32(start_pos_u32)
            .push_u32(cap_u32)
            .push_u32(k_in_off)
            .push_u32(v_in_off)
            .push_u32(append_grid[0]);

        // Pipeline 2: shape-aware cached causal GQA (decode q_seq==1 vs tiled prefill q_seq>1).
        let (attn_shader, attn_grid, attn_pc) = if q_seq == 1 {
            let grid = compute_dispatch_grid_2d(
                u64::from(q_heads_u32),
                limits.max_compute_work_group_count,
            )
            .map_err(BackendError::from)?;
            let mut pc = VkPushConstants::new();
            pc.push_u32(q_heads_u32)
                .push_u32(kv_heads_u32)
                .push_u32(head_dim_u32)
                .push_u32(end_pos_u32)
                .push_u32(cap_u32)
                .push_f32(scale)
                .push_u32(q_off)
                .push_u32(0u32)
                .push_u32(0u32)
                .push_u32(grid[0])
                .push_u32(0u32);
            (AttentionShader::DecodeGqa, grid, pc)
        } else {
            let num_q_blocks = u64::from(q_seq_u32).div_ceil(ATTN_PREFILL_TILE_BQ as u64);
            let total_wgs = u64::from(q_heads_u32)
                .checked_mul(num_q_blocks)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op,
                    message: "prefill workgroup count overflow".into(),
                })?;
            let grid = compute_dispatch_grid_2d(total_wgs, limits.max_compute_work_group_count)
                .map_err(BackendError::from)?;
            let mut pc = VkPushConstants::new();
            pc.push_u32(q_seq_u32)
                .push_u32(q_heads_u32)
                .push_u32(kv_heads_u32)
                .push_u32(head_dim_u32)
                .push_u32(start_pos_u32)
                .push_u32(cap_u32)
                .push_f32(scale)
                .push_u32(q_off)
                .push_u32(0u32)
                .push_u32(0u32)
                .push_u32(grid[0])
                .push_u32(0u32);
            (AttentionShader::PrefillHeadMajor, grid, pc)
        };
        let attn_pipe = self
            .context
            .attention_pipeline(attn_shader)
            .map_err(BackendError::from)?;

        let k_cache_dst_bind = VkStorageBinding::range(2, k_cache_buf.clone(), 0, kv_layer_bytes);
        let v_cache_dst_bind = VkStorageBinding::range(3, v_cache_buf.clone(), 0, kv_layer_bytes);
        let k_cache_read_bind = VkStorageBinding::range(1, k_cache_buf.clone(), 0, kv_layer_bytes);
        let v_cache_read_bind = VkStorageBinding::range(2, v_cache_buf.clone(), 0, kv_layer_bytes);
        let status_bind = VkStorageBinding::range(4, status_buf.clone(), 0, 16);

        let out_shape = vec![q_seq, q_heads, head_dim];
        let (out_tensor, sync_state) = self
            .scope_mgr
            .record_with_batch(
                2,
                out_bytes,
                &[q.buffer(), k.buffer(), v.buffer(), &status_buf],
                |rec| {
                    // Zero GPU status word on the first layer of a fresh step transaction.
                    if is_first_layer_in_tx {
                        rec.batch_mut().fill_buffer(&status_buf, 0, 4, 0u32)?;
                        rec.batch_mut().buffer_barrier(
                            &status_buf,
                            0,
                            4,
                            VkBarrierKind::FillToComputeAndTransfer,
                        )?;
                    }

                    // 1. Append new rotated K/V rows into [start_pos, end_pos).
                    rec.batch_mut().dispatch_compute(
                        &append_pipe,
                        &[k_in_bind, v_in_bind, k_cache_dst_bind, v_cache_dst_bind],
                        &append_pc,
                        append_grid,
                    )?;
                    // 2. Establish strict compute visibility on this layer's K and V buffers.
                    rec.batch_mut().buffer_barrier(
                        &k_cache_buf,
                        0,
                        kv_layer_bytes,
                        VkBarrierKind::ComputeToCompute,
                    )?;
                    rec.batch_mut().buffer_barrier(
                        &v_cache_buf,
                        0,
                        kv_layer_bytes,
                        VkBarrierKind::ComputeToCompute,
                    )?;

                    // 3. Execute causal grouped-query attention over [0..start_pos + q + 1).
                    let (out_t, sync) =
                        self.alloc_output_tensor_vk(op, out_shape, out_bytes, rec.batch_id())?;
                    let out_bind = VkStorageBinding::range(3, out_t.buffer().clone(), 0, out_bytes);
                    rec.batch_mut().dispatch_compute(
                        &attn_pipe,
                        &[
                            q_bind,
                            k_cache_read_bind,
                            v_cache_read_bind,
                            out_bind,
                            status_bind,
                        ],
                        &attn_pc,
                        attn_grid,
                    )?;
                    rec.register_compute_output(out_t.buffer(), 0, out_bytes, Arc::clone(&sync));
                    rec.register_host_status_write(&status_buf);
                    Ok((out_t, sync))
                },
            )
            .map_err(BackendError::from)?;

        self.attn_kv_append_dispatches
            .fetch_add(1, Ordering::Relaxed);
        if q_seq == 1 {
            self.attn_decode_dispatches.fetch_add(1, Ordering::Relaxed);
        } else {
            self.attn_prefill_head_dispatches
                .fetch_add(1, Ordering::Relaxed);
        }

        // Advance ONLY this layer's uncommitted length; `committed_seq_len` stays unchanged
        // until `commit_kv_cache` verifies all layers and GPU completion!
        cache.record_layer_write(layer, end_pos, sync_state);
        Ok(out_tensor)
    }

    fn commit_kv_cache(&self, cache: &mut Self::KvCache, new_seq_len: usize) -> BackendResult<()> {
        cache.commit_verified(new_seq_len, &self.scope_mgr, &self.context)
    }

    fn rollback_kv_cache(&self, cache: &mut Self::KvCache) {
        cache.rollback_safe(&self.scope_mgr, &self.context);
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
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        scale: f32,
    ) -> BackendResult<Self::Tensor> {
        let op = "causal_gqa";
        q.validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;
        k.validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;
        v.validate_device_and_usable(op, self.device_id())
            .map_err(BackendError::from)?;

        if !scale.is_finite() || scale <= 0.0 {
            return Err(BackendError::InvalidArgument {
                op,
                message: format!("scale must be positive and finite, got {scale}"),
            });
        }
        let [seq_len, q_heads, head_dim] = q.shape() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!(
                    "expected rank-3 q [seq, q_heads, head_dim], got {:?}",
                    q.shape()
                ),
            });
        };
        let [k_seq, kv_heads, k_dim] = k.shape() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!(
                    "expected rank-3 k [seq, kv_heads, head_dim], got {:?}",
                    k.shape()
                ),
            });
        };
        let [v_seq, v_heads, v_dim] = v.shape() else {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!(
                    "expected rank-3 v [seq, kv_heads, head_dim], got {:?}",
                    v.shape()
                ),
            });
        };
        let (seq_len, q_heads, kv_heads, head_dim) = (*seq_len, *q_heads, *kv_heads, *head_dim);
        if seq_len == 0 || q_heads == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(BackendError::ShapeMismatch {
                op,
                message: "attention dimensions must all be nonzero".into(),
            });
        }
        if *k_seq != seq_len
            || *v_seq != seq_len
            || *v_heads != kv_heads
            || *k_dim != head_dim
            || *v_dim != head_dim
        {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!(
                    "incompatible q={:?}, k={:?}, v={:?} shapes",
                    q.shape(),
                    k.shape(),
                    v.shape()
                ),
            });
        }
        if q_heads % kv_heads != 0 {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!("q_heads ({q_heads}) must be divisible by kv_heads ({kv_heads})"),
            });
        }
        if head_dim > MAX_ATTN_HEAD_DIM {
            return Err(BackendError::InvalidArgument {
                op,
                message: format!(
                    "head_dim ({head_dim}) exceeds maximum supported Vulkan attention head_dim ({MAX_ATTN_HEAD_DIM})"
                ),
            });
        }

        let seq_u32 = u32::try_from(seq_len).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "seq_len exceeds 32-bit shader index space".into(),
        })?;
        let q_heads_u32 = u32::try_from(q_heads).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "q_heads exceeds 32-bit shader index space".into(),
        })?;
        let kv_heads_u32 = u32::try_from(kv_heads).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "kv_heads exceeds 32-bit shader index space".into(),
        })?;
        let head_dim_u32 = u32::try_from(head_dim).map_err(|_| BackendError::ShapeMismatch {
            op,
            message: "head_dim exceeds 32-bit shader index space".into(),
        })?;
        let q_elems_u32 = seq_u32
            .checked_mul(q_heads_u32)
            .and_then(|v| v.checked_mul(head_dim_u32))
            .ok_or_else(|| BackendError::ShapeMismatch {
                op,
                message: "Q element count exceeds 32-bit shader index space".into(),
            })?;
        let kv_elems_u32 = seq_u32
            .checked_mul(kv_heads_u32)
            .and_then(|v| v.checked_mul(head_dim_u32))
            .ok_or_else(|| BackendError::ShapeMismatch {
                op,
                message: "K/V element count exceeds 32-bit shader index space".into(),
            })?;

        let limits = &self.context.capabilities().limits;
        let max_range = u64::from(limits.max_storage_buffer_range);
        let min_align = limits.min_storage_buffer_offset_alignment;
        let out_bytes = u64::from(q_elems_u32) * 4;
        if out_bytes > max_range {
            return Err(BackendError::ResourceLimit(format!(
                "{op}: output size ({out_bytes} B) exceeds device maxStorageBufferRange ({max_range} B)"
            )));
        }

        let (q_bind, q_off) = q
            .aligned_storage_binding(op, 0, min_align, max_range)
            .map_err(BackendError::from)?;
        let (k_bind, k_off) = k
            .aligned_storage_binding(op, 1, min_align, max_range)
            .map_err(BackendError::from)?;
        let (v_bind, v_off) = v
            .aligned_storage_binding(op, 2, min_align, max_range)
            .map_err(BackendError::from)?;
        let _ = q_off
            .checked_add(q_elems_u32)
            .ok_or_else(|| BackendError::ResourceLimit("Q offset overflow".into()))?;
        let _ = k_off
            .checked_add(kv_elems_u32)
            .ok_or_else(|| BackendError::ResourceLimit("K offset overflow".into()))?;
        let _ = v_off
            .checked_add(kv_elems_u32)
            .ok_or_else(|| BackendError::ResourceLimit("V offset overflow".into()))?;

        let status_buf = self
            .get_or_create_uncached_attn_status_buf()
            .map_err(BackendError::from)?;
        let status_bind = VkStorageBinding::range(4, status_buf.clone(), 0, 16);

        let (shader, grid, pc) = if seq_len == 1 {
            // For seq_len == 1, token-major [1, kv_heads, head_dim] is layout-identical
            // to head-major [kv_heads, 1, head_dim] with kv_stride_tokens = 1.
            let grid = compute_dispatch_grid_2d(
                u64::from(q_heads_u32),
                limits.max_compute_work_group_count,
            )
            .map_err(BackendError::from)?;
            let mut pc = VkPushConstants::new();
            pc.push_u32(q_heads_u32)
                .push_u32(kv_heads_u32)
                .push_u32(head_dim_u32)
                .push_u32(1u32)
                .push_u32(1u32)
                .push_f32(scale)
                .push_u32(q_off)
                .push_u32(k_off)
                .push_u32(v_off)
                .push_u32(grid[0])
                .push_u32(0u32);
            (AttentionShader::DecodeGqa, grid, pc)
        } else {
            let num_q_blocks = u64::from(seq_u32).div_ceil(ATTN_PREFILL_TILE_BQ as u64);
            let total_wgs = u64::from(q_heads_u32)
                .checked_mul(num_q_blocks)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op,
                    message: "prefill workgroup count overflow".into(),
                })?;
            let grid = compute_dispatch_grid_2d(total_wgs, limits.max_compute_work_group_count)
                .map_err(BackendError::from)?;
            let mut pc = VkPushConstants::new();
            pc.push_u32(seq_u32)
                .push_u32(q_heads_u32)
                .push_u32(kv_heads_u32)
                .push_u32(head_dim_u32)
                .push_u32(0u32)
                .push_u32(seq_u32)
                .push_f32(scale)
                .push_u32(q_off)
                .push_u32(k_off)
                .push_u32(v_off)
                .push_u32(grid[0])
                .push_u32(0u32);
            (AttentionShader::PrefillTokenMajor, grid, pc)
        };

        let pipeline = self
            .context
            .attention_pipeline(shader)
            .map_err(BackendError::from)?;
        let out_shape = vec![seq_len, q_heads, head_dim];

        let out = self
            .scope_mgr
            .record_with_batch(
                1,
                out_bytes,
                &[q.buffer(), k.buffer(), v.buffer(), &status_buf],
                |rec| {
                    let (out_t, sync) =
                        self.alloc_output_tensor_vk(op, out_shape, out_bytes, rec.batch_id())?;
                    let out_bind = VkStorageBinding::range(3, out_t.buffer().clone(), 0, out_bytes);
                    rec.batch_mut().dispatch_compute(
                        &pipeline,
                        &[q_bind, k_bind, v_bind, out_bind, status_bind],
                        &pc,
                        grid,
                    )?;
                    rec.register_compute_output(out_t.buffer(), 0, out_bytes, sync);
                    rec.register_host_status_write(&status_buf);
                    Ok(out_t)
                },
            )
            .map_err(BackendError::from)?;

        if seq_len == 1 {
            self.attn_decode_dispatches.fetch_add(1, Ordering::Relaxed);
        } else {
            self.attn_prefill_token_dispatches
                .fetch_add(1, Ordering::Relaxed);
        }
        Ok(out)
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

    fn gather_rows(
        &self,
        _input: &Self::Tensor,
        _row_indices: &[usize],
    ) -> BackendResult<Self::Tensor> {
        Err(self.unsupported("gather_rows"))
    }

    fn scatter_add_weighted_rows(
        &self,
        _dst: &mut Self::Tensor,
        _src: &Self::Tensor,
        _row_indices: &[usize],
        _weights: &[f32],
    ) -> BackendResult<()> {
        Err(self.unsupported("scatter_add_weighted_rows"))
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
        if let Ok(mut guard) = self.uncached_attn_status_buf.lock() {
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
