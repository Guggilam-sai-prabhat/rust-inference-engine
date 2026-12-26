//! Independent CPU backend (`#![forbid(unsafe_code)]`) supporting both the
//! bit-exact scalar reference implementation (`CpuReferenceBackend` /
//! `CpuExecutionMode::ScalarReference`) and runtime-dispatched single-threaded
//! optimized SIMD kernels (`CpuBackend` / `CpuExecutionMode::Auto` /
//! `CpuExecutionMode::Optimized`) over canonical dense (`F32`/`F16`/`BF16`) and
//! RIF 1.1 block-quantized (`Q4_0`..`Q6_K`) weights.
#![forbid(unsafe_code)]

pub mod dispatch;
pub mod features;
mod kvcache;
pub mod profiler;
mod quant;

pub use dispatch::{CpuExecutionMode, CpuKernelReport};
pub use features::{Aarch64Features, CpuArch, CpuCapabilities, SimdTier, X86Features};
pub use kvcache::CpuKvCache;
pub use profiler::{
    CpuProfileSnapshot, CpuProfiler, EncodingOpStats, OpTimingStats, ProfileOp, ProfilingMode,
};

use dispatch::CpuKernelDispatcher;
use engine_backend::{
    Backend, BackendError, BlockEncoding, ExecutionCapabilities, KvCache, KvCacheConfig,
    KvCacheSpec, Result, WeightEncoding, DEFAULT_MAX_KV_CACHE_BYTES,
};
use engine_tensor::{bf16_bits_to_f32, f16_bits_to_f32, DType};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const SUPPORTED_DENSE_DTYPES: &[DType] = &[DType::F32, DType::F16, DType::BF16];
const SUPPORTED_BLOCK_ENCODINGS: &[BlockEncoding] = &BlockEncoding::ALL;

/// Resource budgets for the scalar CPU reference backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuReferenceConfig {
    /// Maximum aggregate unique weight bytes permitted during preflight.
    pub max_weight_bytes: u64,
    /// Maximum sequence length permitted for a forward pass.
    pub max_context_len: usize,
    /// Maximum aggregate KV cache bytes permitted for a single sequence cache.
    pub max_kv_cache_bytes: u64,
}

impl Default for CpuReferenceConfig {
    fn default() -> Self {
        Self {
            max_weight_bytes: 8 << 30,
            max_context_len: 16_384,
            max_kv_cache_bytes: DEFAULT_MAX_KV_CACHE_BYTES,
        }
    }
}

/// Configuration for the dispatching [`CpuBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuBackendConfig {
    /// Maximum aggregate unique weight bytes permitted during preflight.
    pub max_weight_bytes: u64,
    /// Maximum sequence length permitted for a forward pass.
    pub max_context_len: usize,
    /// Maximum aggregate KV cache bytes permitted for a single sequence cache.
    pub max_kv_cache_bytes: u64,
    /// Kernel execution mode (`Auto`, `ScalarReference`, or `Optimized`).
    pub execution_mode: CpuExecutionMode,
    /// Optional explicit SIMD tier override (resolved with scalar fallback if unsupported).
    pub tier_override: Option<SimdTier>,
}

impl Default for CpuBackendConfig {
    fn default() -> Self {
        let base = CpuReferenceConfig::default();
        Self {
            max_weight_bytes: base.max_weight_bytes,
            max_context_len: base.max_context_len,
            max_kv_cache_bytes: base.max_kv_cache_bytes,
            execution_mode: CpuExecutionMode::Auto,
            tier_override: None,
        }
    }
}

impl From<CpuReferenceConfig> for CpuBackendConfig {
    fn from(cfg: CpuReferenceConfig) -> Self {
        Self {
            max_weight_bytes: cfg.max_weight_bytes,
            max_context_len: cfg.max_context_len,
            max_kv_cache_bytes: cfg.max_kv_cache_bytes,
            execution_mode: CpuExecutionMode::ScalarReference,
            tier_override: Some(SimdTier::Scalar),
        }
    }
}

impl CpuBackendConfig {
    pub const fn with_mode(mut self, mode: CpuExecutionMode) -> Self {
        self.execution_mode = mode;
        self
    }

    pub const fn with_tier_override(mut self, tier: SimdTier) -> Self {
        self.tier_override = Some(tier);
        self
    }
}

type RopeFreqCache = Arc<Mutex<HashMap<(u32, usize), Arc<[f32]>>>>;

/// Runtime-dispatching single-threaded CPU backend supporting both
/// `ExactFp32Simd` optimized kernels (`AVX2 + FMA + F16C` / `AVX2 + FMA` /
/// `NEON`) and the bit-exact `ScalarReference` implementation.
#[derive(Debug, Clone)]
pub struct CpuBackend {
    config: CpuBackendConfig,
    dispatcher: CpuKernelDispatcher,
    profiler: Option<Arc<CpuProfiler>>,
    scratch_a_pack: Arc<Mutex<Vec<f32>>>,
    peak_temp_buffer_bytes: Arc<AtomicU64>,
    rope_inv_freq_cache: RopeFreqCache,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::with_config(CpuBackendConfig::default())
    }
}

impl CpuBackend {
    /// Create a CPU backend with `CpuExecutionMode::Auto` (runtime-dispatched
    /// SIMD with automatic scalar fallback).
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a CPU backend explicitly locked to `CpuExecutionMode::ScalarReference`.
    pub fn scalar() -> Self {
        Self::with_config(CpuBackendConfig::default().with_mode(CpuExecutionMode::ScalarReference))
    }

    /// Create a CPU backend explicitly requesting `CpuExecutionMode::Optimized`.
    pub fn optimized() -> Self {
        Self::with_config(CpuBackendConfig::default().with_mode(CpuExecutionMode::Optimized))
    }

    pub fn with_config(config: CpuBackendConfig) -> Self {
        let dispatcher = CpuKernelDispatcher::new(config.execution_mode, config.tier_override);
        Self {
            config,
            dispatcher,
            profiler: None,
            scratch_a_pack: Arc::new(Mutex::new(Vec::new())),
            peak_temp_buffer_bytes: Arc::new(AtomicU64::new(0)),
            rope_inv_freq_cache: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Create a CPU backend with optional operator profiling instrumentation.
    pub fn with_profiler(config: CpuBackendConfig, profiler: Arc<CpuProfiler>) -> Self {
        let mut backend = Self::with_config(config);
        backend.profiler = Some(profiler);
        backend
    }

    pub fn config(&self) -> CpuBackendConfig {
        self.config
    }

    pub fn execution_mode(&self) -> CpuExecutionMode {
        self.dispatcher.mode()
    }

    pub fn active_tier(&self) -> SimdTier {
        self.dispatcher.active_tier()
    }

    pub fn profiler(&self) -> Option<&Arc<CpuProfiler>> {
        self.profiler.as_ref()
    }

    /// Return host CPU capabilities with `active_tier` reflecting this backend's
    /// resolved execution tier.
    pub fn cpu_capabilities(&self) -> &CpuCapabilities {
        self.dispatcher.capabilities()
    }

    /// Report active CPU features, selected per-encoding/per-operation kernel
    /// implementations, transformed-weight memory (0 bytes), and peak temporary
    /// scratch buffer bytes.
    pub fn kernel_report(&self) -> CpuKernelReport {
        self.dispatcher.report(self.peak_temp_buffer_bytes())
    }

    /// Peak temporary scratch buffer memory (e.g. `A_pack`) allocated by this backend.
    pub fn peak_temp_buffer_bytes(&self) -> u64 {
        self.peak_temp_buffer_bytes.load(Ordering::Relaxed)
    }

    /// Reset the tracked temporary-buffer high-water mark to current capacity.
    pub fn reset_temp_buffer_peak(&self) {
        let cur = self
            .scratch_a_pack
            .lock()
            .map_or(0, |v| (v.capacity() * std::mem::size_of::<f32>()) as u64);
        self.peak_temp_buffer_bytes.store(cur, Ordering::Relaxed);
    }

    fn record_temp_buffer_bytes(&self, bytes: u64) {
        self.peak_temp_buffer_bytes
            .fetch_max(bytes, Ordering::Relaxed);
    }

    fn get_or_compute_rope_inv_freq(&self, theta: f32, head_dim: usize) -> Arc<[f32]> {
        let key = (theta.to_bits(), head_dim);
        if let Ok(guard) = self.rope_inv_freq_cache.lock() {
            if let Some(existing) = guard.get(&key) {
                return Arc::clone(existing);
            }
        }
        let half = head_dim / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            inv_freq.push(1.0f32 / theta.powf((2 * i) as f32 / (head_dim as f32)));
        }
        let arc: Arc<[f32]> = Arc::from(inv_freq);
        if let Ok(mut guard) = self.rope_inv_freq_cache.lock() {
            guard.insert(key, Arc::clone(&arc));
        }
        arc
    }
}

/// Scalar CPU reference backend targeting dense (`F32`, `F16`, `BF16`) and
/// canonical RIF 1.1 block-quantized (`Q4_0`..`Q6_K`) weights with exact `FP32`
/// sequential reference computation.
///
/// Always executes in [`CpuExecutionMode::ScalarReference`] and serves as the
/// permanent bit-exact correctness oracle.
#[derive(Debug, Clone)]
pub struct CpuReferenceBackend {
    ref_config: CpuReferenceConfig,
    inner: CpuBackend,
}

impl Default for CpuReferenceBackend {
    fn default() -> Self {
        Self::with_config(CpuReferenceConfig::default())
    }
}

impl CpuReferenceBackend {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_config(config: CpuReferenceConfig) -> Self {
        Self {
            ref_config: config,
            inner: CpuBackend::with_config(CpuBackendConfig::from(config)),
        }
    }

    /// Create a reference backend with optional operator profiling instrumentation.
    pub fn with_profiler(config: CpuReferenceConfig, profiler: Arc<CpuProfiler>) -> Self {
        Self {
            ref_config: config,
            inner: CpuBackend::with_profiler(CpuBackendConfig::from(config), profiler),
        }
    }

    pub fn config(&self) -> CpuReferenceConfig {
        self.ref_config
    }

    pub fn profiler(&self) -> Option<&Arc<CpuProfiler>> {
        self.inner.profiler()
    }

    /// Return the runtime-detected host CPU capability snapshot.
    pub fn cpu_capabilities(&self) -> &'static CpuCapabilities {
        CpuCapabilities::detect()
    }

    pub fn kernel_report(&self) -> CpuKernelReport {
        self.inner.kernel_report()
    }
}

#[derive(Debug)]
struct CpuWeightInner {
    encoding: WeightEncoding,
    shape: Vec<usize>,
    data: Vec<u8>,
}

/// Shared handle to an immutable CPU weight stored in canonical little-endian
/// dense (`F32`, `F16`, `BF16`) or RIF 1.1 packed block (`Q4_0`..`Q6_K`) bytes
/// without expanding the weight buffer to `FP32`.
#[derive(Debug, Clone)]
pub struct CpuWeight {
    inner: Arc<CpuWeightInner>,
}

impl CpuWeight {
    pub fn encoding(&self) -> WeightEncoding {
        self.inner.encoding
    }

    /// Logical scalar dtype (`F32`/`F16`/`BF16` for dense weights; `F32` for
    /// canonical RIF 1.1 block-quantized weights).
    pub fn dtype(&self) -> DType {
        self.inner.encoding.logical_dtype()
    }

    pub fn block_encoding(&self) -> Option<BlockEncoding> {
        self.inner.encoding.block_encoding()
    }

    pub fn is_quantized(&self) -> bool {
        self.inner.encoding.is_block()
    }

    pub fn shape(&self) -> &[usize] {
        &self.inner.shape
    }

    pub fn byte_len(&self) -> usize {
        self.inner.data.len()
    }

    /// Read-only view of the preserved canonical weight bytes (dense or packed).
    pub fn packed_bytes(&self) -> &[u8] {
        &self.inner.data
    }

    /// Returns `true` when two weight handles point to the same underlying
    /// immutable weight allocation (e.g. tied embedding and output head).
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

/// Contiguous row-major FP32 activation tensor on the CPU.
///
/// Backed by `Arc<[f32]>` so `Backend::reshape` executes in `O(1)` with zero
/// data copy and zero heap allocation.
#[derive(Debug, Clone, PartialEq)]
pub struct CpuTensor {
    shape: Vec<usize>,
    data: Arc<[f32]>,
}

impl CpuTensor {
    pub fn from_vec(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let expected = checked_numel(&shape, "CpuTensor::from_vec")?;
        if data.len() != expected {
            return Err(BackendError::ShapeMismatch {
                op: "CpuTensor::from_vec",
                message: format!(
                    "shape {shape:?} expects {expected} elements, got {}",
                    data.len()
                ),
            });
        }
        Ok(Self {
            shape,
            data: Arc::from(data),
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }
}

impl Backend for CpuBackend {
    type Weight = CpuWeight;
    type Tensor = CpuTensor;
    type KvCache = CpuKvCache;

    fn capabilities(&self) -> ExecutionCapabilities {
        ExecutionCapabilities {
            supported_dense_dtypes: SUPPORTED_DENSE_DTYPES,
            supported_embedding_block_encodings: SUPPORTED_BLOCK_ENCODINGS,
            supported_linear_block_encodings: SUPPORTED_BLOCK_ENCODINGS,
            supported_norm_block_encodings: &[],
            max_weight_bytes: self.config.max_weight_bytes,
            max_context_len: self.config.max_context_len,
            max_kv_cache_bytes: self.config.max_kv_cache_bytes,
        }
    }

    fn create_kv_cache(&self, spec: KvCacheSpec, config: KvCacheConfig) -> Result<Self::KvCache> {
        CpuKvCache::new(spec, config, self.config.max_kv_cache_bytes)
    }

    fn reserve_kv_cache(&self, cache: &mut Self::KvCache, target_tokens: usize) -> Result<()> {
        let t0 = self.profiler.as_ref().map(|_| Instant::now());
        let before_cap = cache.capacity_tokens();
        let res = cache.reserve(target_tokens);
        if let Some(p) = self.profiler.as_deref() {
            let ns = t0.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let after_cap = cache.capacity_tokens();
            let grown_bytes = if after_cap > before_cap {
                let bpt = cache.spec().bytes_per_token().unwrap_or(0);
                ((after_cap - before_cap) as u64).saturating_mul(bpt)
            } else {
                0
            };
            let (alloc_ns, alloc_count) = if grown_bytes > 0 {
                (ns, (cache.spec().layer_count * 2) as u64)
            } else {
                (0, 0)
            };
            p.record_op(
                ProfileOp::KvCacheReserve,
                ns,
                0,
                alloc_ns,
                alloc_count,
                grown_bytes,
                target_tokens as u64,
                grown_bytes,
            );
        }
        res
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
    ) -> Result<Self::Tensor> {
        cache.append_and_attend(layer, q, k, v, start_pos, scale, self.profiler.as_deref())
    }

    fn commit_kv_cache(&self, cache: &mut Self::KvCache, new_seq_len: usize) -> Result<()> {
        let t0 = self.profiler.as_ref().map(|_| Instant::now());
        let res = cache.commit(new_seq_len);
        if let Some(p) = self.profiler.as_deref() {
            let ns = t0.map_or(0, |t| t.elapsed().as_nanos() as u64);
            p.record_op(
                ProfileOp::KvCacheCommit,
                ns,
                0,
                0,
                0,
                0,
                new_seq_len as u64,
                0,
            );
        }
        res
    }

    fn rollback_kv_cache(&self, cache: &mut Self::KvCache) {
        let t0 = self.profiler.as_ref().map(|_| Instant::now());
        cache.rollback();
        if let Some(p) = self.profiler.as_deref() {
            let ns = t0.map_or(0, |t| t.elapsed().as_nanos() as u64);
            p.record_op(ProfileOp::KvCacheRollback, ns, 0, 0, 0, 0, 0, 0);
        }
    }

    fn upload_dense_weight(
        &self,
        dtype: DType,
        shape: Vec<usize>,
        raw_le_bytes: Vec<u8>,
    ) -> Result<Self::Weight> {
        if !dtype.is_dense_float() {
            return Err(BackendError::UnsupportedDType {
                op: "upload_dense_weight",
                dtype,
            });
        }
        let expected_bytes =
            dtype
                .checked_storage_bytes(&shape)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op: "upload_dense_weight",
                    message: format!("shape {shape:?} overflows byte size for {dtype}"),
                })?;
        if raw_le_bytes.len() != expected_bytes {
            return Err(BackendError::ShapeMismatch {
                op: "upload_dense_weight",
                message: format!(
                    "shape {shape:?} ({dtype}) expects {expected_bytes} bytes, got {}",
                    raw_le_bytes.len()
                ),
            });
        }
        Ok(CpuWeight {
            inner: Arc::new(CpuWeightInner {
                encoding: WeightEncoding::Dense(dtype),
                shape,
                data: raw_le_bytes,
            }),
        })
    }

    fn upload_quantized_weight(
        &self,
        encoding: BlockEncoding,
        shape: Vec<usize>,
        packed_bytes: Vec<u8>,
    ) -> Result<Self::Weight> {
        let spec = encoding.spec();
        let expected_bytes =
            encoding
                .checked_payload_bytes(&shape)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op: "upload_quantized_weight",
                    message: format!(
                        "shape {shape:?} is invalid or not aligned to {} block size {}",
                        spec.name, spec.elements
                    ),
                })?;
        if packed_bytes.len() != expected_bytes {
            return Err(BackendError::ShapeMismatch {
                op: "upload_quantized_weight",
                message: format!(
                    "shape {shape:?} ({}) expects {expected_bytes} packed bytes, got {}",
                    spec.name,
                    packed_bytes.len()
                ),
            });
        }
        for (block_idx, block) in packed_bytes.chunks_exact(spec.bytes).enumerate() {
            spec.validate_block(block)
                .map_err(|err| BackendError::InvalidArgument {
                    op: "upload_quantized_weight",
                    message: format!("invalid {} block {block_idx}: {err}", spec.name),
                })?;
        }
        Ok(CpuWeight {
            inner: Arc::new(CpuWeightInner {
                encoding: WeightEncoding::Block(encoding),
                shape,
                data: packed_bytes,
            }),
        })
    }

    fn weight_encoding(&self, weight: &Self::Weight) -> WeightEncoding {
        weight.encoding()
    }

    fn weight_shape<'a>(&self, weight: &'a Self::Weight) -> &'a [usize] {
        weight.shape()
    }

    fn weight_byte_len(&self, weight: &Self::Weight) -> usize {
        weight.byte_len()
    }

    fn tensor_shape<'a>(&self, tensor: &'a Self::Tensor) -> &'a [usize] {
        &tensor.shape
    }

    fn tensor_to_f32_vec(&self, tensor: &Self::Tensor) -> Result<Vec<f32>> {
        let t0 = self.profiler.as_ref().map(|_| Instant::now());
        let out = tensor.data.to_vec();
        if let Some(p) = self.profiler.as_deref() {
            let ns = t0.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let bytes = (out.len() * 4) as u64;
            p.record_op(
                ProfileOp::TensorToF32Vec,
                ns,
                0,
                ns,
                1,
                bytes,
                out.len() as u64,
                bytes,
            );
        }
        Ok(out)
    }

    fn embedding_lookup(&self, table: &Self::Weight, token_ids: &[u32]) -> Result<Self::Tensor> {
        let profiler = self.profiler.as_deref();
        let t_total = profiler.map(|_| Instant::now());
        let [vocab_size, hidden_size] = table.shape() else {
            return Err(BackendError::ShapeMismatch {
                op: "embedding_lookup",
                message: format!(
                    "expected rank-2 table [vocab, hidden], got {:?}",
                    table.shape()
                ),
            });
        };
        let (vocab_size, hidden_size) = (*vocab_size, *hidden_size);
        let total = token_ids.len().checked_mul(hidden_size).ok_or_else(|| {
            BackendError::ShapeMismatch {
                op: "embedding_lookup",
                message: "output element count overflow".into(),
            }
        })?;
        let t_alloc = profiler.map(|_| Instant::now());
        let mut out = vec![0.0f32; total];
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let mut decode_ns = 0u64;
        let mut blocks_decoded = 0u64;
        let bytes_read: u64;

        match table.encoding() {
            WeightEncoding::Dense(dtype) => {
                let elem_bytes = elem_byte_width(dtype, "embedding_lookup")?;
                let row_bytes = hidden_size.checked_mul(elem_bytes).ok_or_else(|| {
                    BackendError::ShapeMismatch {
                        op: "embedding_lookup",
                        message: "row byte stride overflow".into(),
                    }
                })?;
                bytes_read = (token_ids.len() * row_bytes) as u64;
                for (pos, &token_id) in token_ids.iter().enumerate() {
                    let idx = token_id as usize;
                    if idx >= vocab_size {
                        return Err(BackendError::TokenOutOfBounds {
                            token_id,
                            vocab_size,
                        });
                    }
                    let src = &table.inner.data[idx * row_bytes..(idx + 1) * row_bytes];
                    let dst = &mut out[pos * hidden_size..(pos + 1) * hidden_size];
                    decode_slice(dtype, src, dst);
                }
            }
            WeightEncoding::Block(block_enc) => {
                let row_bytes = block_enc.checked_row_bytes(hidden_size).ok_or_else(|| {
                    BackendError::ShapeMismatch {
                        op: "embedding_lookup",
                        message: format!(
                            "embedding hidden_size {hidden_size} is not aligned to {} block size {}",
                            block_enc.name(),
                            block_enc.block_elements()
                        ),
                    }
                })?;
                bytes_read = (token_ids.len() * row_bytes) as u64;
                let time_blocks =
                    profiler.is_some_and(|p| p.mode() == ProfilingMode::OperatorWithBlockDecode);
                for (pos, &token_id) in token_ids.iter().enumerate() {
                    let idx = token_id as usize;
                    if idx >= vocab_size {
                        return Err(BackendError::TokenOutOfBounds {
                            token_id,
                            vocab_size,
                        });
                    }
                    let src = &table.inner.data[idx * row_bytes..(idx + 1) * row_bytes];
                    let dst = &mut out[pos * hidden_size..(pos + 1) * hidden_size];
                    if time_blocks {
                        let (blks, ns) = quant::decode_row_timed(block_enc, src, dst);
                        blocks_decoded += blks;
                        decode_ns += ns;
                    } else {
                        blocks_decoded += (hidden_size / block_enc.block_elements()) as u64;
                        quant::decode_row(block_enc, src, dst);
                    }
                }
            }
        }
        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let alloc_bytes = (total * 4) as u64;
            if blocks_decoded > 0 {
                p.record_substage(
                    ProfileOp::QuantizedBlockDecode,
                    blocks_decoded,
                    decode_ns,
                    total as u64,
                    bytes_read,
                );
            }
            p.record_op(
                ProfileOp::EmbeddingLookup,
                inclusive_ns,
                decode_ns,
                alloc_ns,
                1,
                alloc_bytes,
                total as u64,
                bytes_read,
            );
            p.record_encoding(
                "embedding",
                table.encoding(),
                inclusive_ns,
                decode_ns,
                alloc_ns,
                blocks_decoded,
                bytes_read,
                0,
            );
        }
        Ok(CpuTensor {
            shape: vec![token_ids.len(), hidden_size],
            data: Arc::from(out),
        })
    }

    fn rms_norm(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        eps: f32,
    ) -> Result<Self::Tensor> {
        let profiler = self.profiler.as_deref();
        let t_total = profiler.map(|_| Instant::now());
        if !eps.is_finite() || eps <= 0.0 {
            return Err(BackendError::InvalidArgument {
                op: "rms_norm",
                message: format!("eps must be positive and finite, got {eps}"),
            });
        }
        let Some(&last_dim) = input.shape.last() else {
            return Err(BackendError::ShapeMismatch {
                op: "rms_norm",
                message: "input must have rank >= 1".into(),
            });
        };
        if last_dim == 0 {
            return Err(BackendError::ShapeMismatch {
                op: "rms_norm",
                message: "innermost dimension must be nonzero".into(),
            });
        }
        if weight.shape() != [last_dim] {
            return Err(BackendError::ShapeMismatch {
                op: "rms_norm",
                message: format!(
                    "weight shape {:?} does not match input last dim [{last_dim}]",
                    weight.shape()
                ),
            });
        }
        let WeightEncoding::Dense(dtype) = weight.encoding() else {
            return Err(BackendError::UnsupportedEncoding {
                op: "rms_norm",
                encoding: weight.encoding(),
            });
        };
        let t_alloc = profiler.map(|_| Instant::now());
        let mut out = vec![0.0f32; input.data.len()];
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let w_bytes = &weight.inner.data;
        for (src_row, dst_row) in input
            .data
            .chunks_exact(last_dim)
            .zip(out.chunks_exact_mut(last_dim))
        {
            let mut sum_sq = 0.0f32;
            for &x in src_row {
                sum_sq += x * x;
            }
            let inv_rms = 1.0f32 / (sum_sq / (last_dim as f32) + eps).sqrt();
            match dtype {
                DType::F32 => {
                    for ((&x, w), y) in src_row
                        .iter()
                        .zip(w_bytes.chunks_exact(4))
                        .zip(dst_row.iter_mut())
                    {
                        let g = f32::from_le_bytes([w[0], w[1], w[2], w[3]]);
                        *y = (x * inv_rms) * g;
                    }
                }
                DType::F16 => {
                    for ((&x, w), y) in src_row
                        .iter()
                        .zip(w_bytes.chunks_exact(2))
                        .zip(dst_row.iter_mut())
                    {
                        let g = f16_bits_to_f32(u16::from_le_bytes([w[0], w[1]]));
                        *y = (x * inv_rms) * g;
                    }
                }
                DType::BF16 => {
                    for ((&x, w), y) in src_row
                        .iter()
                        .zip(w_bytes.chunks_exact(2))
                        .zip(dst_row.iter_mut())
                    {
                        let g = bf16_bits_to_f32(u16::from_le_bytes([w[0], w[1]]));
                        *y = (x * inv_rms) * g;
                    }
                }
                other => {
                    return Err(BackendError::UnsupportedDType {
                        op: "rms_norm",
                        dtype: other,
                    });
                }
            }
        }
        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let alloc_bytes = (out.len() * 4) as u64;
            p.record_op(
                ProfileOp::RmsNorm,
                inclusive_ns,
                0,
                alloc_ns,
                1,
                alloc_bytes,
                out.len() as u64,
                alloc_bytes + w_bytes.len() as u64,
            );
        }
        Ok(CpuTensor {
            shape: input.shape.clone(),
            data: Arc::from(out),
        })
    }

    fn matvec(&self, input: &Self::Tensor, weight: &Self::Weight) -> Result<Self::Tensor> {
        let profiler = self.profiler.as_deref();
        let t_total = profiler.map(|_| Instant::now());
        let [m, k] = input.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "matvec",
                message: format!("expected rank-2 input [1, k], got {:?}", input.shape),
            });
        };
        if *m != 1 {
            return Err(BackendError::ShapeMismatch {
                op: "matvec",
                message: format!("matvec requires m == 1, got [{m}, {k}]"),
            });
        }
        let [n, wk] = weight.shape() else {
            return Err(BackendError::ShapeMismatch {
                op: "matvec",
                message: format!("expected rank-2 weight [n, k], got {:?}", weight.shape()),
            });
        };
        if *k != *wk {
            return Err(BackendError::ShapeMismatch {
                op: "matvec",
                message: format!("inner dimension mismatch: input k={k}, weight k={wk}"),
            });
        }
        let (n, k) = (*n, *k);
        let t_alloc = profiler.map(|_| Instant::now());
        let mut out = vec![0.0f32; n];
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let x = &input.data;
        let w_data = &weight.inner.data;
        let mut q_metrics = quant::QuantKernelMetrics::default();
        let is_quant = weight.is_quantized();
        match weight.encoding() {
            WeightEncoding::Dense(dtype) => {
                self.dispatcher
                    .dense_matvec(dtype, w_data, x, &mut out, k)?;
            }
            WeightEncoding::Block(block_enc) => {
                let time_blocks =
                    profiler.is_some_and(|p| p.mode() == ProfilingMode::OperatorWithBlockDecode);
                q_metrics =
                    self.dispatcher
                        .quant_matvec(block_enc, w_data, x, &mut out, k, time_blocks)?;
            }
        }
        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let is_vocab = p.is_output_weight(weight);
            let op = if is_vocab {
                ProfileOp::VocabOutputProjection
            } else if is_quant {
                ProfileOp::QuantizedMatvec
            } else {
                ProfileOp::DenseMatvec
            };
            let role_kind = if is_vocab {
                "vocab_matvec"
            } else {
                "layer_matvec"
            };
            let macs = (n as u64) * (k as u64);
            let w_bytes = w_data.len() as u64;
            if q_metrics.blocks_decoded > 0 {
                p.record_substage(
                    ProfileOp::QuantizedBlockDecode,
                    q_metrics.blocks_decoded,
                    q_metrics.decode_ns,
                    macs,
                    w_bytes,
                );
            }
            p.record_op(
                op,
                inclusive_ns,
                q_metrics.decode_ns,
                alloc_ns,
                1,
                (n * 4) as u64,
                macs,
                w_bytes,
            );
            p.record_encoding(
                role_kind,
                weight.encoding(),
                inclusive_ns,
                q_metrics.decode_ns,
                alloc_ns,
                q_metrics.blocks_decoded,
                w_bytes,
                macs,
            );
        }
        Ok(CpuTensor {
            shape: vec![1, n],
            data: Arc::from(out),
        })
    }

    fn matmul(&self, input: &Self::Tensor, weight: &Self::Weight) -> Result<Self::Tensor> {
        let profiler = self.profiler.as_deref();
        let t_total = profiler.map(|_| Instant::now());
        let [m, k] = input.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "matmul",
                message: format!("expected rank-2 input [m, k], got {:?}", input.shape),
            });
        };
        let [n, wk] = weight.shape() else {
            return Err(BackendError::ShapeMismatch {
                op: "matmul",
                message: format!("expected rank-2 weight [n, k], got {:?}", weight.shape()),
            });
        };
        if *k != *wk {
            return Err(BackendError::ShapeMismatch {
                op: "matmul",
                message: format!("inner dimension mismatch: input k={k}, weight k={wk}"),
            });
        }
        let (m, n, k) = (*m, *n, *k);
        let total = m
            .checked_mul(n)
            .ok_or_else(|| BackendError::ShapeMismatch {
                op: "matmul",
                message: "output size overflow".into(),
            })?;
        let t_alloc = profiler.map(|_| Instant::now());
        let mut out = vec![0.0f32; total];
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let w_data = &weight.inner.data;
        let mut q_metrics = quant::QuantKernelMetrics::default();
        let is_quant = weight.is_quantized();
        let blocked_dense = self.dispatcher.uses_blocked_dense_matmul();

        let mut scratch_guard = self
            .scratch_a_pack
            .lock()
            .expect("cpu scratch buffer mutex poisoned");

        match weight.encoding() {
            WeightEncoding::Dense(dtype) => {
                self.dispatcher.dense_matmul(
                    dtype,
                    w_data,
                    &input.data,
                    &mut out,
                    m,
                    n,
                    k,
                    &mut scratch_guard,
                )?;
            }
            WeightEncoding::Block(block_enc) => {
                let time_blocks =
                    profiler.is_some_and(|p| p.mode() == ProfilingMode::OperatorWithBlockDecode);
                q_metrics = self.dispatcher.quant_matmul(
                    block_enc,
                    w_data,
                    &input.data,
                    &mut out,
                    m,
                    n,
                    k,
                    &mut scratch_guard,
                    profiler.is_some(),
                    time_blocks,
                )?;
            }
        }
        let temp_bytes = (scratch_guard.capacity() * std::mem::size_of::<f32>()) as u64;
        drop(scratch_guard);
        self.record_temp_buffer_bytes(temp_bytes);

        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let is_vocab = p.is_output_weight(weight);
            let op = if is_vocab {
                ProfileOp::VocabOutputProjection
            } else if is_quant {
                ProfileOp::QuantizedMatmul
            } else {
                ProfileOp::DenseMatmul
            };
            let role_kind = if is_vocab {
                "vocab_matmul"
            } else {
                "layer_matmul"
            };
            let macs = (m as u64) * (n as u64) * (k as u64);
            let w_passes = if !is_quant && !blocked_dense {
                m as u64
            } else if blocked_dense {
                m.div_ceil(engine_cpu_kernels::GEMM_MC) as u64
            } else {
                1u64
            };
            let w_bytes = (w_data.len() as u64).saturating_mul(w_passes);
            if q_metrics.blocks_decoded > 0 {
                p.record_substage(
                    ProfileOp::QuantizedBlockDecode,
                    q_metrics.blocks_decoded,
                    q_metrics.decode_ns,
                    (n as u64) * (k as u64),
                    w_bytes,
                );
            }
            let total_alloc_ns = alloc_ns + q_metrics.scratch_alloc_ns;
            let total_alloc_count = 1 + q_metrics.scratch_alloc_count;
            let total_alloc_bytes = (total * 4) as u64 + q_metrics.scratch_alloc_bytes;
            p.record_op(
                op,
                inclusive_ns,
                q_metrics.decode_ns,
                total_alloc_ns,
                total_alloc_count,
                total_alloc_bytes,
                macs,
                w_bytes,
            );
            p.record_encoding(
                role_kind,
                weight.encoding(),
                inclusive_ns,
                q_metrics.decode_ns,
                total_alloc_ns,
                q_metrics.blocks_decoded,
                w_bytes,
                macs,
            );
        }
        Ok(CpuTensor {
            shape: vec![m, n],
            data: Arc::from(out),
        })
    }

    fn linear(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        bias: Option<&Self::Weight>,
    ) -> Result<Self::Tensor> {
        let [m, _] = input.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "linear",
                message: format!("expected rank-2 input [m, k], got {:?}", input.shape),
            });
        };
        let mut out = if *m == 1 {
            self.matvec(input, weight)?
        } else {
            self.matmul(input, weight)?
        };
        if let Some(bias) = bias {
            let profiler = self.profiler.as_deref();
            let t_bias = profiler.map(|_| Instant::now());
            let WeightEncoding::Dense(bias_dtype) = bias.encoding() else {
                return Err(BackendError::UnsupportedEncoding {
                    op: "linear",
                    encoding: bias.encoding(),
                });
            };
            let n = out.shape[1];
            if bias.shape() != [n] {
                return Err(BackendError::ShapeMismatch {
                    op: "linear",
                    message: format!(
                        "bias shape {:?} does not match output width [{n}]",
                        bias.shape()
                    ),
                });
            }
            let t_alloc = profiler.map(|_| Instant::now());
            let mut decoded_bias = vec![0.0f32; n];
            let mut out_vec = out.data.to_vec();
            let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);
            decode_slice(bias_dtype, &bias.inner.data, &mut decoded_bias);
            for row in out_vec.chunks_exact_mut(n) {
                for (y, &b) in row.iter_mut().zip(decoded_bias.iter()) {
                    *y += b;
                }
            }
            out.data = Arc::from(out_vec);
            if let Some(p) = profiler {
                let ns = t_bias.map_or(0, |t| t.elapsed().as_nanos() as u64);
                p.record_op(
                    ProfileOp::LinearBiasAdd,
                    ns,
                    0,
                    alloc_ns,
                    1,
                    (n * 4) as u64,
                    out.data.len() as u64,
                    bias.inner.data.len() as u64,
                );
            }
        }
        Ok(out)
    }

    fn reshape(&self, input: &Self::Tensor, shape: Vec<usize>) -> Result<Self::Tensor> {
        let profiler = self.profiler.as_deref();
        let t_total = profiler.map(|_| Instant::now());
        let expected = checked_numel(&shape, "reshape")?;
        if expected != input.data.len() {
            return Err(BackendError::ShapeMismatch {
                op: "reshape",
                message: format!(
                    "cannot reshape {:?} ({} elements) to {shape:?} ({expected} elements)",
                    input.shape,
                    input.data.len()
                ),
            });
        }
        let data = Arc::clone(&input.data);
        if let Some(p) = profiler {
            let ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            p.record_op(ProfileOp::ReshapeCopy, ns, 0, 0, 0, 0, data.len() as u64, 0);
        }
        Ok(CpuTensor { shape, data })
    }

    fn rope_split_half(
        &self,
        input: &Self::Tensor,
        theta: f32,
        start_pos: usize,
    ) -> Result<Self::Tensor> {
        let profiler = self.profiler.as_deref();
        let t_total = profiler.map(|_| Instant::now());
        if !theta.is_finite() || theta <= 0.0 {
            return Err(BackendError::InvalidArgument {
                op: "rope_split_half",
                message: format!("theta must be positive and finite, got {theta}"),
            });
        }
        let [seq_len, num_heads, head_dim] = input.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "rope_split_half",
                message: format!(
                    "expected rank-3 input [seq_len, num_heads, head_dim], got {:?}",
                    input.shape
                ),
            });
        };
        let (seq_len, num_heads, head_dim) = (*seq_len, *num_heads, *head_dim);
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(BackendError::ShapeMismatch {
                op: "rope_split_half",
                message: format!("head_dim must be positive and even, got {head_dim}"),
            });
        }
        start_pos
            .checked_add(seq_len)
            .ok_or_else(|| BackendError::InvalidArgument {
                op: "rope_split_half",
                message: format!("start_pos ({start_pos}) + seq_len ({seq_len}) overflows usize"),
            })?;
        let half = head_dim / 2;
        let inv_freq = self.get_or_compute_rope_inv_freq(theta, head_dim);
        let t_alloc = profiler.map(|_| Instant::now());
        let mut cos = vec![0.0f32; half];
        let mut sin = vec![0.0f32; half];
        let mut out = vec![0.0f32; input.data.len()];
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let token_stride = num_heads * head_dim;
        for t in 0..seq_len {
            let pos = (start_pos + t) as f32;
            for i in 0..half {
                let angle = pos * inv_freq[i];
                cos[i] = angle.cos();
                sin[i] = angle.sin();
            }
            for h in 0..num_heads {
                let base = t * token_stride + h * head_dim;
                let src = &input.data[base..base + head_dim];
                let dst = &mut out[base..base + head_dim];
                for i in 0..half {
                    let x0 = src[i];
                    let x1 = src[i + half];
                    let c = cos[i];
                    let s = sin[i];
                    dst[i] = x0 * c - x1 * s;
                    dst[i + half] = x1 * c + x0 * s;
                }
            }
        }
        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let alloc_bytes = ((2 * half + out.len()) * 4) as u64;
            p.record_op(
                ProfileOp::RopeSplitHalf,
                inclusive_ns,
                0,
                alloc_ns,
                3,
                alloc_bytes,
                out.len() as u64,
                (out.len() * 4) as u64,
            );
        }
        Ok(CpuTensor {
            shape: input.shape.clone(),
            data: Arc::from(out),
        })
    }

    fn causal_gqa(
        &self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        scale: f32,
    ) -> Result<Self::Tensor> {
        let profiler = self.profiler.as_deref();
        let t_total = profiler.map(|_| Instant::now());
        if !scale.is_finite() || scale <= 0.0 {
            return Err(BackendError::InvalidArgument {
                op: "causal_gqa",
                message: format!("scale must be positive and finite, got {scale}"),
            });
        }
        let [seq_len, q_heads, head_dim] = q.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "causal_gqa",
                message: format!(
                    "expected rank-3 q [seq, q_heads, head_dim], got {:?}",
                    q.shape
                ),
            });
        };
        let [k_seq, kv_heads, k_dim] = k.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "causal_gqa",
                message: format!(
                    "expected rank-3 k [seq, kv_heads, head_dim], got {:?}",
                    k.shape
                ),
            });
        };
        let [v_seq, v_heads, v_dim] = v.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "causal_gqa",
                message: format!(
                    "expected rank-3 v [seq, kv_heads, head_dim], got {:?}",
                    v.shape
                ),
            });
        };
        let (seq_len, q_heads, kv_heads, head_dim) = (*seq_len, *q_heads, *kv_heads, *head_dim);
        if seq_len == 0 || q_heads == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(BackendError::ShapeMismatch {
                op: "causal_gqa",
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
                op: "causal_gqa",
                message: format!(
                    "incompatible q={:?}, k={:?}, v={:?} shapes",
                    q.shape, k.shape, v.shape
                ),
            });
        }
        if q_heads % kv_heads != 0 {
            return Err(BackendError::ShapeMismatch {
                op: "causal_gqa",
                message: format!("q_heads ({q_heads}) must be divisible by kv_heads ({kv_heads})"),
            });
        }
        let group_size = q_heads / kv_heads;
        let q_stride = q_heads * head_dim;
        let kv_stride = kv_heads * head_dim;
        let t_alloc = profiler.map(|_| Instant::now());
        let mut out = vec![0.0f32; q.data.len()];
        let mut scores = vec![0.0f32; seq_len];
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);

        for qh in 0..q_heads {
            let kvh = qh / group_size;
            for t in 0..seq_len {
                let q_vec =
                    &q.data[t * q_stride + qh * head_dim..t * q_stride + (qh + 1) * head_dim];
                let mut max_score = f32::NEG_INFINITY;
                for (s, score) in scores.iter_mut().enumerate().take(t + 1) {
                    let k_base = s * kv_stride + kvh * head_dim;
                    let k_vec = &k.data[k_base..k_base + head_dim];
                    let mut dot = 0.0f32;
                    for (&qv, &kv) in q_vec.iter().zip(k_vec.iter()) {
                        dot += qv * kv;
                    }
                    let scaled = dot * scale;
                    *score = scaled;
                    if scaled > max_score {
                        max_score = scaled;
                    }
                }
                let mut sum_exp = 0.0f32;
                for score in scores.iter_mut().take(t + 1) {
                    let w = (*score - max_score).exp();
                    *score = w;
                    sum_exp += w;
                }
                let inv_sum = 1.0f32 / sum_exp;
                let out_vec =
                    &mut out[t * q_stride + qh * head_dim..t * q_stride + (qh + 1) * head_dim];
                for (s, &weight) in scores.iter().enumerate().take(t + 1) {
                    let prob = weight * inv_sum;
                    let v_base = s * kv_stride + kvh * head_dim;
                    let v_vec = &v.data[v_base..v_base + head_dim];
                    for (dst, &vv) in out_vec.iter_mut().zip(v_vec.iter()) {
                        *dst += prob * vv;
                    }
                }
            }
        }
        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let alloc_bytes = ((q.data.len() + seq_len) * 4) as u64;
            p.record_op(
                ProfileOp::CausalGqa,
                inclusive_ns,
                0,
                alloc_ns,
                2,
                alloc_bytes,
                q.data.len() as u64,
                alloc_bytes,
            );
        }
        Ok(CpuTensor {
            shape: q.shape.clone(),
            data: Arc::from(out),
        })
    }

    fn add(&self, a: &Self::Tensor, b: &Self::Tensor) -> Result<Self::Tensor> {
        let profiler = self.profiler.as_deref();
        let t_total = profiler.map(|_| Instant::now());
        if a.shape != b.shape {
            return Err(BackendError::ShapeMismatch {
                op: "add",
                message: format!("shape mismatch: {:?} vs {:?}", a.shape, b.shape),
            });
        }
        let t_alloc = profiler.map(|_| Instant::now());
        let mut data = Vec::with_capacity(a.data.len());
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);
        data.extend(a.data.iter().zip(b.data.iter()).map(|(&x, &y)| x + y));
        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let alloc_bytes = (data.len() * 4) as u64;
            p.record_op(
                ProfileOp::ResidualAdd,
                inclusive_ns,
                0,
                alloc_ns,
                1,
                alloc_bytes,
                data.len() as u64,
                alloc_bytes * 3,
            );
        }
        Ok(CpuTensor {
            shape: a.shape.clone(),
            data: Arc::from(data),
        })
    }

    fn swiglu(&self, gate: &Self::Tensor, up: &Self::Tensor) -> Result<Self::Tensor> {
        let profiler = self.profiler.as_deref();
        let t_total = profiler.map(|_| Instant::now());
        if gate.shape != up.shape {
            return Err(BackendError::ShapeMismatch {
                op: "swiglu",
                message: format!("shape mismatch: {:?} vs {:?}", gate.shape, up.shape),
            });
        }
        let t_alloc = profiler.map(|_| Instant::now());
        let mut data = Vec::with_capacity(gate.data.len());
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);
        data.extend(gate.data.iter().zip(up.data.iter()).map(|(&g, &u)| {
            let silu = g / (1.0f32 + (-g).exp());
            silu * u
        }));
        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let alloc_bytes = (data.len() * 4) as u64;
            p.record_op(
                ProfileOp::Swiglu,
                inclusive_ns,
                0,
                alloc_ns,
                1,
                alloc_bytes,
                data.len() as u64,
                alloc_bytes * 3,
            );
        }
        Ok(CpuTensor {
            shape: gate.shape.clone(),
            data: Arc::from(data),
        })
    }

    fn slice_last_row(&self, input: &Self::Tensor) -> Result<Self::Tensor> {
        let profiler = self.profiler.as_deref();
        let t_total = profiler.map(|_| Instant::now());
        let [rows, cols] = input.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "slice_last_row",
                message: format!("expected rank-2 tensor [rows, cols], got {:?}", input.shape),
            });
        };
        if *rows == 0 {
            return Err(BackendError::ShapeMismatch {
                op: "slice_last_row",
                message: "cannot slice last row of an empty [0, cols] tensor".into(),
            });
        }
        let start = (*rows - 1) * (*cols);
        let data = input.data[start..start + *cols].to_vec();
        if let Some(p) = profiler {
            let ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let bytes = (data.len() * 4) as u64;
            p.record_op(
                ProfileOp::SliceLastRow,
                ns,
                0,
                ns,
                1,
                bytes,
                data.len() as u64,
                bytes,
            );
        }
        Ok(CpuTensor {
            shape: vec![1, *cols],
            data: Arc::from(data),
        })
    }
}

impl Backend for CpuReferenceBackend {
    type Weight = CpuWeight;
    type Tensor = CpuTensor;
    type KvCache = CpuKvCache;

    fn capabilities(&self) -> ExecutionCapabilities {
        self.inner.capabilities()
    }

    fn create_kv_cache(&self, spec: KvCacheSpec, config: KvCacheConfig) -> Result<Self::KvCache> {
        self.inner.create_kv_cache(spec, config)
    }

    fn reserve_kv_cache(&self, cache: &mut Self::KvCache, target_tokens: usize) -> Result<()> {
        self.inner.reserve_kv_cache(cache, target_tokens)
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
    ) -> Result<Self::Tensor> {
        self.inner
            .cached_causal_gqa(cache, layer, q, k, v, start_pos, scale)
    }

    fn commit_kv_cache(&self, cache: &mut Self::KvCache, new_seq_len: usize) -> Result<()> {
        self.inner.commit_kv_cache(cache, new_seq_len)
    }

    fn rollback_kv_cache(&self, cache: &mut Self::KvCache) {
        self.inner.rollback_kv_cache(cache)
    }

    fn upload_dense_weight(
        &self,
        dtype: DType,
        shape: Vec<usize>,
        raw_le_bytes: Vec<u8>,
    ) -> Result<Self::Weight> {
        self.inner.upload_dense_weight(dtype, shape, raw_le_bytes)
    }

    fn upload_quantized_weight(
        &self,
        encoding: BlockEncoding,
        shape: Vec<usize>,
        packed_bytes: Vec<u8>,
    ) -> Result<Self::Weight> {
        self.inner
            .upload_quantized_weight(encoding, shape, packed_bytes)
    }

    fn weight_encoding(&self, weight: &Self::Weight) -> WeightEncoding {
        self.inner.weight_encoding(weight)
    }

    fn weight_shape<'a>(&self, weight: &'a Self::Weight) -> &'a [usize] {
        self.inner.weight_shape(weight)
    }

    fn weight_byte_len(&self, weight: &Self::Weight) -> usize {
        self.inner.weight_byte_len(weight)
    }

    fn tensor_shape<'a>(&self, tensor: &'a Self::Tensor) -> &'a [usize] {
        self.inner.tensor_shape(tensor)
    }

    fn tensor_to_f32_vec(&self, tensor: &Self::Tensor) -> Result<Vec<f32>> {
        self.inner.tensor_to_f32_vec(tensor)
    }

    fn embedding_lookup(&self, table: &Self::Weight, token_ids: &[u32]) -> Result<Self::Tensor> {
        self.inner.embedding_lookup(table, token_ids)
    }

    fn rms_norm(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        eps: f32,
    ) -> Result<Self::Tensor> {
        self.inner.rms_norm(input, weight, eps)
    }

    fn matvec(&self, input: &Self::Tensor, weight: &Self::Weight) -> Result<Self::Tensor> {
        self.inner.matvec(input, weight)
    }

    fn matmul(&self, input: &Self::Tensor, weight: &Self::Weight) -> Result<Self::Tensor> {
        self.inner.matmul(input, weight)
    }

    fn linear(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        bias: Option<&Self::Weight>,
    ) -> Result<Self::Tensor> {
        self.inner.linear(input, weight, bias)
    }

    fn reshape(&self, input: &Self::Tensor, shape: Vec<usize>) -> Result<Self::Tensor> {
        self.inner.reshape(input, shape)
    }

    fn rope_split_half(
        &self,
        input: &Self::Tensor,
        theta: f32,
        start_pos: usize,
    ) -> Result<Self::Tensor> {
        self.inner.rope_split_half(input, theta, start_pos)
    }

    fn causal_gqa(
        &self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        scale: f32,
    ) -> Result<Self::Tensor> {
        self.inner.causal_gqa(q, k, v, scale)
    }

    fn add(&self, a: &Self::Tensor, b: &Self::Tensor) -> Result<Self::Tensor> {
        self.inner.add(a, b)
    }

    fn swiglu(&self, gate: &Self::Tensor, up: &Self::Tensor) -> Result<Self::Tensor> {
        self.inner.swiglu(gate, up)
    }

    fn slice_last_row(&self, input: &Self::Tensor) -> Result<Self::Tensor> {
        self.inner.slice_last_row(input)
    }
}

fn checked_numel(shape: &[usize], op: &'static str) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| BackendError::ShapeMismatch {
            op,
            message: format!("element count overflow for shape {shape:?}"),
        })
}

fn elem_byte_width(dtype: DType, op: &'static str) -> Result<usize> {
    match dtype {
        DType::F32 => Ok(4),
        DType::F16 | DType::BF16 => Ok(2),
        other => Err(BackendError::UnsupportedDType { op, dtype: other }),
    }
}

fn decode_slice(dtype: DType, src: &[u8], dst: &mut [f32]) {
    match dtype {
        DType::F32 => {
            for (chunk, out) in src.chunks_exact(4).zip(dst.iter_mut()) {
                *out = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        DType::F16 => {
            for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                *out = f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        DType::BF16 => {
            for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                *out = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        _ => unreachable!("upload_dense_weight restricts weights to F32/F16/BF16"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 4);
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 2);
        for &v in values {
            let bits = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    fn f16_bytes(bits: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(bits.len() * 2);
        for &b in bits {
            out.extend_from_slice(&b.to_le_bytes());
        }
        out
    }

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "index {i}: actual {a} vs expected {e} (diff {})",
                (a - e).abs()
            );
        }
    }

    #[test]
    fn embedding_lookup_handles_f32_f16_bf16_and_bounds() {
        let backend = CpuReferenceBackend::new();
        let w_f32 = backend
            .upload_dense_weight(
                DType::F32,
                vec![3, 2],
                f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            )
            .unwrap();
        let out = backend.embedding_lookup(&w_f32, &[2, 0]).unwrap();
        assert_eq!(out.shape(), &[2, 2]);
        assert_eq!(out.as_slice(), &[5.0, 6.0, 1.0, 2.0]);

        let w_f16 = backend
            .upload_dense_weight(
                DType::F16,
                vec![2, 2],
                f16_bytes(&[0x3c00, 0x4000, 0xc000, 0x3800]),
            )
            .unwrap();
        let out = backend.embedding_lookup(&w_f16, &[1, 0]).unwrap();
        assert_eq!(out.as_slice(), &[-2.0, 0.5, 1.0, 2.0]);

        let w_bf16 = backend
            .upload_dense_weight(DType::BF16, vec![2, 2], bf16_bytes(&[0.5, -1.5, 2.0, 4.0]))
            .unwrap();
        let out = backend.embedding_lookup(&w_bf16, &[0, 1]).unwrap();
        assert_eq!(out.as_slice(), &[0.5, -1.5, 2.0, 4.0]);

        assert!(matches!(
            backend.embedding_lookup(&w_f32, &[3]),
            Err(BackendError::TokenOutOfBounds {
                token_id: 3,
                vocab_size: 3
            })
        ));
    }

    #[test]
    fn matvec_and_matmul_agree_across_dense_dtypes() {
        let backend = CpuReferenceBackend::new();
        let w_vals = [1.0f32, -2.0, 0.5, 3.0, 0.0, 4.0]; // [2, 3]
        let w_f32 = backend
            .upload_dense_weight(DType::F32, vec![2, 3], f32_bytes(&w_vals))
            .unwrap();
        let w_bf16 = backend
            .upload_dense_weight(DType::BF16, vec![2, 3], bf16_bytes(&w_vals))
            .unwrap();
        // Exact F16 bits for [1.0, -2.0, 0.5, 3.0, 0.0, 4.0]
        let w_f16 = backend
            .upload_dense_weight(
                DType::F16,
                vec![2, 3],
                f16_bytes(&[0x3c00, 0xc000, 0x3800, 0x4200, 0x0000, 0x4400]),
            )
            .unwrap();

        let x1 = CpuTensor::from_vec(vec![1, 3], vec![2.0, 1.0, -4.0]).unwrap();
        for w in [&w_f32, &w_f16, &w_bf16] {
            let y_mv = backend.matvec(&x1, w).unwrap();
            let y_lin = backend.linear(&x1, w, None).unwrap();
            assert_eq!(y_mv.shape(), &[1, 2]);
            assert_close(y_mv.as_slice(), &[-2.0, -10.0], 1e-6);
            assert_eq!(y_mv, y_lin);
        }

        let x2 = CpuTensor::from_vec(vec![2, 3], vec![2.0, 1.0, -4.0, 0.5, -1.0, 2.0]).unwrap();
        for w in [&w_f32, &w_f16, &w_bf16] {
            let y_mm = backend.matmul(&x2, w).unwrap();
            let y_lin = backend.linear(&x2, w, None).unwrap();
            assert_eq!(y_mm.shape(), &[2, 2]);
            assert_close(y_mm.as_slice(), &[-2.0, -10.0, 3.5, 9.5], 1e-6);
            assert_eq!(y_mm, y_lin);
        }
    }

    #[test]
    fn rms_norm_works_for_2d_and_per_head_3d() {
        let backend = CpuReferenceBackend::new();
        let w = backend
            .upload_dense_weight(DType::F32, vec![2], f32_bytes(&[2.0, 0.5]))
            .unwrap();
        let x = CpuTensor::from_vec(vec![1, 2, 2], vec![3.0, 4.0, 0.0, 2.0]).unwrap();
        let y = backend.rms_norm(&x, &w, 1e-6).unwrap();
        let inv0 = 1.0f32 / (12.5f32 + 1e-6).sqrt();
        let inv1 = 1.0f32 / (2.0f32 + 1e-6).sqrt();
        assert_close(
            y.as_slice(),
            &[3.0 * inv0 * 2.0, 4.0 * inv0 * 0.5, 0.0, 2.0 * inv1 * 0.5],
            1e-6,
        );
    }

    #[test]
    fn rope_split_half_rotates_halves_and_preserves_norm() {
        let backend = CpuReferenceBackend::new();
        let x = CpuTensor::from_vec(vec![2, 1, 4], vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0])
            .unwrap();
        let y = backend.rope_split_half(&x, 10_000.0, 0).unwrap();
        assert_close(&y.as_slice()[0..4], &[1.0, 2.0, 3.0, 4.0], 1e-6);
        let (c0, s0) = (1.0f32.cos(), 1.0f32.sin());
        let (c1, s1) = (0.01f32.cos(), 0.01f32.sin());
        let expected_p1 = [
            1.0 * c0 - 3.0 * s0,
            2.0 * c1 - 4.0 * s1,
            3.0 * c0 + 1.0 * s0,
            4.0 * c1 + 2.0 * s1,
        ];
        assert_close(&y.as_slice()[4..8], &expected_p1, 1e-6);
    }

    #[test]
    fn causal_gqa_respects_masking_and_head_grouping() {
        let backend = CpuReferenceBackend::new();
        let q = CpuTensor::from_vec(vec![2, 2, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0])
            .unwrap();
        let k = CpuTensor::from_vec(vec![2, 1, 2], vec![1.0, 0.0, 0.0, 2.0]).unwrap();
        let v = CpuTensor::from_vec(vec![2, 1, 2], vec![10.0, 20.0, 30.0, 40.0]).unwrap();
        let scale = (2.0f32).powf(-0.5);
        let out = backend.causal_gqa(&q, &k, &v, scale).unwrap();
        assert_close(&out.as_slice()[0..4], &[10.0, 20.0, 10.0, 20.0], 1e-6);
        let w0_0 = (1.0 * scale).exp();
        let w0_1 = 1.0f32;
        let p0_0 = w0_0 / (w0_0 + w0_1);
        let p0_1 = w0_1 / (w0_0 + w0_1);
        let w1_0 = 1.0f32;
        let w1_1 = (2.0 * scale).exp();
        let p1_0 = w1_0 / (w1_0 + w1_1);
        let p1_1 = w1_1 / (w1_0 + w1_1);
        assert_close(
            &out.as_slice()[4..8],
            &[
                p0_0 * 10.0 + p0_1 * 30.0,
                p0_0 * 20.0 + p0_1 * 40.0,
                p1_0 * 10.0 + p1_1 * 30.0,
                p1_0 * 20.0 + p1_1 * 40.0,
            ],
            1e-5,
        );
    }

    #[test]
    fn swiglu_and_add_and_weight_sharing() {
        let backend = CpuReferenceBackend::new();
        let g = CpuTensor::from_vec(vec![1, 2], vec![0.0, 1.0]).unwrap();
        let u = CpuTensor::from_vec(vec![1, 2], vec![5.0, 2.0]).unwrap();
        let out = backend.swiglu(&g, &u).unwrap();
        let expected_1 = (1.0f32 / (1.0f32 + (-1.0f32).exp())) * 2.0;
        assert_close(out.as_slice(), &[0.0, expected_1], 1e-6);

        let sum = backend.add(&g, &u).unwrap();
        assert_eq!(sum.as_slice(), &[5.0, 3.0]);

        let w = backend
            .upload_dense_weight(DType::F16, vec![2, 2], f16_bytes(&[0; 4]))
            .unwrap();
        let alias = w.clone();
        assert!(w.ptr_eq(&alias));
        assert!(matches!(
            backend.upload_dense_weight(DType::U8, vec![2], vec![0, 1]),
            Err(BackendError::UnsupportedDType {
                dtype: DType::U8,
                ..
            })
        ));
    }

    #[test]
    fn cached_causal_gqa_matches_uncached_and_enforces_invariants() {
        use engine_backend::{KvCache, KvCacheError, SequenceId};

        let backend = CpuReferenceBackend::new();
        let spec = KvCacheSpec::f32(2, 2, 2, 8);
        let cfg = KvCacheConfig::for_sequence(SequenceId(7), 1024)
            .with_initial_capacity(2)
            .with_growth_chunk(2);
        let mut cache = backend.create_kv_cache(spec, cfg).unwrap();
        assert_eq!(cache.sequence_id(), SequenceId(7));
        assert_eq!(cache.capacity_tokens(), 2);
        assert_eq!(cache.seq_len(), 0);

        let q_full = CpuTensor::from_vec(
            vec![3, 4, 2],
            (0..24).map(|i| (i as f32 - 10.0) * 0.1).collect(),
        )
        .unwrap();
        let k_full = CpuTensor::from_vec(
            vec![3, 2, 2],
            (0..12).map(|i| (i as f32 - 5.0) * 0.2).collect(),
        )
        .unwrap();
        let v_full = CpuTensor::from_vec(
            vec![3, 2, 2],
            (0..12).map(|i| (i as f32 + 1.0) * 0.3).collect(),
        )
        .unwrap();
        let scale = (2.0f32).powf(-0.5);
        let expected = backend
            .causal_gqa(&q_full, &k_full, &v_full, scale)
            .unwrap();

        let q_pre = CpuTensor::from_vec(vec![2, 4, 2], q_full.as_slice()[..16].to_vec()).unwrap();
        let k_pre = CpuTensor::from_vec(vec![2, 2, 2], k_full.as_slice()[..8].to_vec()).unwrap();
        let v_pre = CpuTensor::from_vec(vec![2, 2, 2], v_full.as_slice()[..8].to_vec()).unwrap();
        let out_pre_l0 = backend
            .cached_causal_gqa(&mut cache, 0, &q_pre, &k_pre, &v_pre, 0, scale)
            .unwrap();
        assert!(matches!(
            backend.commit_kv_cache(&mut cache, 2),
            Err(BackendError::KvCache(KvCacheError::InconsistentState {
                layer: 1,
                layer_len: 0,
                expected_len: 2
            }))
        ));
        let _out_pre_l1 = backend
            .cached_causal_gqa(&mut cache, 1, &q_pre, &k_pre, &v_pre, 0, scale)
            .unwrap();
        backend.commit_kv_cache(&mut cache, 2).unwrap();
        assert_eq!(cache.seq_len(), 2);
        assert_eq!(out_pre_l0.as_slice(), &expected.as_slice()[..16]);

        let q_dec = CpuTensor::from_vec(vec![1, 4, 2], q_full.as_slice()[16..].to_vec()).unwrap();
        let k_dec = CpuTensor::from_vec(vec![1, 2, 2], k_full.as_slice()[8..].to_vec()).unwrap();
        let v_dec = CpuTensor::from_vec(vec![1, 2, 2], v_full.as_slice()[8..].to_vec()).unwrap();

        assert!(matches!(
            backend.cached_causal_gqa(&mut cache, 0, &q_dec, &k_dec, &v_dec, 1, scale),
            Err(BackendError::KvCache(KvCacheError::InvalidPosition {
                expected_pos: 2,
                actual_pos: 1
            }))
        ));
        assert!(matches!(
            backend.cached_causal_gqa(&mut cache, 2, &q_dec, &k_dec, &v_dec, 2, scale),
            Err(BackendError::KvCache(KvCacheError::InvalidLayer {
                layer: 2,
                layer_count: 2
            }))
        ));

        let out_dec_l0 = backend
            .cached_causal_gqa(&mut cache, 0, &q_dec, &k_dec, &v_dec, 2, scale)
            .unwrap();
        backend.rollback_kv_cache(&mut cache);
        assert_eq!(cache.seq_len(), 2);
        assert_eq!(cache.layer_lens(), vec![2, 2]);
        assert_eq!(out_dec_l0.as_slice(), &expected.as_slice()[16..]);

        let out_dec_l0 = backend
            .cached_causal_gqa(&mut cache, 0, &q_dec, &k_dec, &v_dec, 2, scale)
            .unwrap();
        let _out_dec_l1 = backend
            .cached_causal_gqa(&mut cache, 1, &q_dec, &k_dec, &v_dec, 2, scale)
            .unwrap();
        backend.commit_kv_cache(&mut cache, 3).unwrap();
        assert_eq!(cache.seq_len(), 3);
        assert_eq!(cache.capacity_tokens(), 4);
        assert_eq!(out_dec_l0.as_slice(), &expected.as_slice()[16..]);

        cache.reset_for_sequence(SequenceId(99));
        assert_eq!(cache.sequence_id(), SequenceId(99));
        assert_eq!(cache.seq_len(), 0);
        assert_eq!(cache.capacity_tokens(), 4);
        assert_eq!(cache.layer_lens(), vec![0, 0]);
    }

    fn deterministic_packed_blocks(
        encoding: BlockEncoding,
        num_blocks: usize,
        seed: u64,
    ) -> Vec<u8> {
        use engine_tensor::BlockFieldType;
        let spec = encoding.spec();
        let mut out = vec![0u8; num_blocks * spec.bytes];
        let mut state = seed ^ (u64::from(encoding.id()) << 32) ^ 0x9e37_79b9_7f4a_7c15;
        let mut next_u64 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state ^ (state >> 29)
        };
        const FINITE_F16_SCALES: &[u16] = &[
            0x3000, 0xb000, 0x2800, 0xa800, 0x2400, 0x0015, 0x8007, 0x0000, 0x8000, 0x3400,
        ];
        for blk in 0..num_blocks {
            let slice = &mut out[blk * spec.bytes..(blk + 1) * spec.bytes];
            for byte in slice.iter_mut() {
                *byte = (next_u64() & 0xff) as u8;
            }
            for field in spec.fields {
                if field.field_type == BlockFieldType::F16 {
                    let scale = FINITE_F16_SCALES[(next_u64() as usize) % FINITE_F16_SCALES.len()];
                    slice[field.offset..field.offset + 2].copy_from_slice(&scale.to_le_bytes());
                }
            }
        }
        out
    }

    fn decode_packed_to_f32_bytes(encoding: BlockEncoding, packed: &[u8]) -> Vec<u8> {
        let spec = encoding.spec();
        let mut decoded_block = vec![0.0f32; spec.elements];
        let mut out = Vec::with_capacity((packed.len() / spec.bytes) * spec.elements * 4);
        for block in packed.chunks_exact(spec.bytes) {
            engine_tensor::decode_block(encoding, block, &mut decoded_block).unwrap();
            for &v in &decoded_block {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn all_ten_block_encodings_match_decoded_f32_for_embedding_matvec_matmul_and_linear() {
        let backend = CpuReferenceBackend::new();
        for (idx, encoding) in BlockEncoding::ALL.into_iter().enumerate() {
            let rows = 5usize;
            let cols = encoding.block_elements() * 2;
            let packed = deterministic_packed_blocks(encoding, rows * 2, 100 + idx as u64);
            let expected_f32_bytes = decode_packed_to_f32_bytes(encoding, &packed);

            let q_weight = backend
                .upload_quantized_weight(encoding, vec![rows, cols], packed.clone())
                .unwrap();
            assert_eq!(q_weight.encoding(), WeightEncoding::Block(encoding));
            assert_eq!(q_weight.block_encoding(), Some(encoding));
            assert!(q_weight.is_quantized());
            assert_eq!(q_weight.dtype(), DType::F32);
            assert_eq!(q_weight.shape(), &[rows, cols]);
            assert_eq!(q_weight.byte_len(), packed.len());
            assert_eq!(q_weight.packed_bytes(), packed.as_slice());
            assert_eq!(
                backend.weight_encoding(&q_weight),
                WeightEncoding::Block(encoding)
            );
            assert_eq!(backend.weight_shape(&q_weight), &[rows, cols]);
            assert_eq!(backend.weight_byte_len(&q_weight), packed.len());

            let tied_alias = q_weight.clone();
            assert!(q_weight.ptr_eq(&tied_alias));

            let ref_weight = backend
                .upload_dense_weight(DType::F32, vec![rows, cols], expected_f32_bytes)
                .unwrap();

            let tokens = [4u32, 0, 2, 4];
            let q_emb = backend.embedding_lookup(&q_weight, &tokens).unwrap();
            let r_emb = backend.embedding_lookup(&ref_weight, &tokens).unwrap();
            assert_eq!(q_emb.shape(), r_emb.shape());
            for (i, (&a, &b)) in q_emb
                .as_slice()
                .iter()
                .zip(r_emb.as_slice().iter())
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{encoding} embedding mismatch at {i}: {a} vs {b}"
                );
            }

            let x1_vals: Vec<f32> = (0..cols)
                .map(|c| ((c as i32 % 19) - 9) as f32 * 0.125)
                .collect();
            let x1 = CpuTensor::from_vec(vec![1, cols], x1_vals).unwrap();
            let q_mv = backend.matvec(&x1, &q_weight).unwrap();
            let q_lin1 = backend.linear(&x1, &tied_alias, None).unwrap();
            let r_mv = backend.matvec(&x1, &ref_weight).unwrap();
            assert_eq!(q_mv.shape(), &[1, rows]);
            assert_eq!(q_mv, q_lin1);
            for (i, (&a, &b)) in q_mv
                .as_slice()
                .iter()
                .zip(r_mv.as_slice().iter())
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{encoding} matvec mismatch at {i}: {a} vs {b}"
                );
            }

            let m = 3usize;
            let xm_vals: Vec<f32> = (0..m * cols)
                .map(|j| (((j * 7) % 23) as i32 - 11) as f32 * 0.0625)
                .collect();
            let xm = CpuTensor::from_vec(vec![m, cols], xm_vals).unwrap();
            let q_mm = backend.matmul(&xm, &q_weight).unwrap();
            let q_linm = backend.linear(&xm, &tied_alias, None).unwrap();
            let r_mm = backend.matmul(&xm, &ref_weight).unwrap();
            assert_eq!(q_mm.shape(), &[m, rows]);
            assert_eq!(q_mm, q_linm);
            for (i, (&a, &b)) in q_mm
                .as_slice()
                .iter()
                .zip(r_mm.as_slice().iter())
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{encoding} matmul mismatch at {i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn quantized_weight_validation_and_unsupported_op_rejections() {
        let backend = CpuReferenceBackend::new();

        assert!(matches!(
            backend.upload_quantized_weight(BlockEncoding::Q4_0, vec![2, 33], vec![0; 36]),
            Err(BackendError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            backend.upload_quantized_weight(BlockEncoding::Q4_0, vec![2, 32], vec![0; 35]),
            Err(BackendError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            backend.upload_quantized_weight(BlockEncoding::Q4_0, vec![], vec![]),
            Err(BackendError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            backend.upload_quantized_weight(BlockEncoding::Q4_0, vec![0, 32], vec![]),
            Err(BackendError::ShapeMismatch { .. })
        ));
        let mut bad_scale = vec![0u8; 18];
        bad_scale[0..2].copy_from_slice(&0x7e00u16.to_le_bytes());
        assert!(matches!(
            backend.upload_quantized_weight(BlockEncoding::Q4_0, vec![1, 32], bad_scale),
            Err(BackendError::InvalidArgument { .. })
        ));

        let q1d = backend
            .upload_quantized_weight(
                BlockEncoding::Q8_0,
                vec![32],
                deterministic_packed_blocks(BlockEncoding::Q8_0, 1, 7),
            )
            .unwrap();
        let x = CpuTensor::from_vec(vec![1, 32], vec![1.0; 32]).unwrap();
        assert!(matches!(
            backend.rms_norm(&x, &q1d, 1e-5),
            Err(BackendError::UnsupportedEncoding {
                op: "rms_norm",
                encoding: WeightEncoding::Block(BlockEncoding::Q8_0),
            })
        ));
        let w2d = backend
            .upload_quantized_weight(
                BlockEncoding::Q4_0,
                vec![32, 32],
                deterministic_packed_blocks(BlockEncoding::Q4_0, 32, 9),
            )
            .unwrap();
        assert!(matches!(
            backend.linear(&x, &w2d, Some(&q1d)),
            Err(BackendError::UnsupportedEncoding {
                op: "linear",
                encoding: WeightEncoding::Block(BlockEncoding::Q8_0),
            })
        ));
    }

    #[test]
    fn dispatcher_reports_modes_and_matches_scalar_reference() {
        let scalar = CpuBackend::scalar();
        let opt = CpuBackend::new();
        assert_eq!(scalar.execution_mode(), CpuExecutionMode::ScalarReference);
        assert_eq!(scalar.active_tier(), SimdTier::Scalar);
        assert_eq!(opt.execution_mode(), CpuExecutionMode::Auto);

        let s_rep = scalar.kernel_report();
        assert_eq!(s_rep.dense_matvec_kernel(DType::F16), "scalar-ref");
        assert_eq!(s_rep.quant_matvec_kernel(BlockEncoding::Q4_K), "scalar-ref");
        assert_eq!(s_rep.transformed_weight_bytes, 0);

        let o_rep = opt.kernel_report();
        assert_eq!(o_rep.transformed_weight_bytes, 0);
        // Verify scalar fallback override works explicitly.
        let forced_scalar_opt = CpuBackend::with_config(
            CpuBackendConfig::default()
                .with_mode(CpuExecutionMode::Optimized)
                .with_tier_override(SimdTier::Scalar),
        );
        assert_eq!(forced_scalar_opt.active_tier(), SimdTier::Scalar);
        assert_eq!(
            forced_scalar_opt
                .kernel_report()
                .dense_matmul_kernel(DType::F16),
            "scalar-apack-blocked"
        );
    }
}
