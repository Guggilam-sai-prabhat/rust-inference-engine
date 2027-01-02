//! Independent CPU backend (`#![forbid(unsafe_code)]`) supporting the
//! bit-exact scalar reference implementation (`CpuReferenceBackend` /
//! `CpuExecutionMode::ScalarReference`), single-threaded optimized SIMD
//! execution (`--threads 1`), and native multithreaded CPU execution via a
//! persistent reusable worker pool (`CpuThreadPool`) over canonical dense
//! (`F32`/`F16`/`BF16`) and RIF 1.1 block-quantized (`Q4_0`..`Q6_K`) weights.
#![forbid(unsafe_code)]

pub mod buffer_pool;
pub mod dispatch;
pub mod features;
mod kvcache;
pub mod profiler;
mod quant;
pub mod thread_pool;

pub use buffer_pool::BufferPoolStats;
pub use dispatch::{
    choose_grouped_strategy, estimate_row_compute_cost, CpuExecutionMode, CpuKernelReport,
    GroupedScheduleStrategy, ParallelWorkload,
};
pub use features::{Aarch64Features, CpuArch, CpuCapabilities, SimdTier, X86Features};
pub use kvcache::{
    CpuAttentionAlgorithm, CpuKvCache, CpuKvCacheLayout, CpuKvCacheMemoryDetails,
    DEFAULT_ATTENTION_TILE_SIZE, MAX_ATTENTION_TILE_SIZE,
};
pub use profiler::{
    CpuProfileSnapshot, CpuProfiler, EncodingOpStats, OpTimingStats, ProfileOp, ProfilingMode,
};
pub use thread_pool::{CpuThreadPool, ThreadCount, ThreadPoolStats, MAX_CPU_THREADS};

pub use engine_cpu_kernels::{
    ActivationQuantError, ActivationQuantFormat, IntDotBlockResult, PackedQ8KActivations,
    PackedQ8_0Activations, Q8_0ActBlock, Q8_KActBlock, MAX_TEMP_ACT_QUANT_BYTES,
};

/// Safe qualification and diagnostic helpers for temporary activation packing,
/// independent `i64` scalar integer-dot reference evaluation, and AVX2
/// block-level integer accumulator verification (`#![forbid(unsafe_code)]`).
pub mod int_dot_ops {
    use super::*;
    use engine_cpu_kernels::act_quant;

    /// Pack `[rows, k]` FP32 activations into [`PackedQ8_0Activations`] using
    /// AVX2 if supported on this host, else the bit-exact scalar reference.
    pub fn pack_q8_0_auto(
        x: &[f32],
        rows: usize,
        k: usize,
        max_bytes: usize,
    ) -> std::result::Result<PackedQ8_0Activations, ActivationQuantError> {
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = engine_cpu_kernels::Avx2FmaToken::detect() {
            return engine_cpu_kernels::avx2::pack_q8_0_activations(tok, x, rows, k, max_bytes);
        }
        PackedQ8_0Activations::pack_scalar(x, rows, k, max_bytes)
    }

    /// Pack `[rows, k]` FP32 activations into [`PackedQ8KActivations`] using
    /// AVX2 if supported on this host, else the bit-exact scalar reference.
    pub fn pack_q8_k_auto(
        x: &[f32],
        rows: usize,
        k: usize,
        max_bytes: usize,
    ) -> std::result::Result<PackedQ8KActivations, ActivationQuantError> {
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = engine_cpu_kernels::Avx2FmaToken::detect() {
            return engine_cpu_kernels::avx2::pack_q8_k_activations(tok, x, rows, k, max_bytes);
        }
        PackedQ8KActivations::pack_scalar(x, rows, k, max_bytes)
    }

    /// Independent pure-safe `i64` scalar integer dot for one legacy 32-element block.
    pub fn dot_int_ref_legacy_block(
        enc: BlockEncoding,
        w_blk: &[u8],
        act: &Q8_0ActBlock,
    ) -> IntDotBlockResult {
        match enc {
            BlockEncoding::Q8_0 => act_quant::dot_int_ref_q8_0_block(w_blk, act),
            BlockEncoding::Q4_0 => act_quant::dot_int_ref_q4_0_block(w_blk, act),
            BlockEncoding::Q4_1 => act_quant::dot_int_ref_q4_1_block(w_blk, act),
            BlockEncoding::Q5_0 => act_quant::dot_int_ref_q5_0_block(w_blk, act),
            BlockEncoding::Q5_1 => act_quant::dot_int_ref_q5_1_block(w_blk, act),
            other => panic!(
                "{} is a K-quant encoding; use dot_int_ref_kquant_block",
                other.name()
            ),
        }
    }

    /// Independent pure-safe `i64` scalar integer dot for one K-quant 256-element block.
    pub fn dot_int_ref_kquant_block(
        enc: BlockEncoding,
        w_blk: &[u8],
        act: &Q8_KActBlock,
    ) -> IntDotBlockResult {
        match enc {
            BlockEncoding::Q4_K => act_quant::dot_int_ref_q4_k_block(w_blk, act),
            BlockEncoding::Q5_K => act_quant::dot_int_ref_q5_k_block(w_blk, act),
            BlockEncoding::Q6_K => act_quant::dot_int_ref_q6_k_block(w_blk, act),
            BlockEncoding::Q2_K => act_quant::dot_int_ref_q2_k_block(w_blk, act),
            BlockEncoding::Q3_K => act_quant::dot_int_ref_q3_k_block(w_blk, act),
            other => panic!(
                "{} is a legacy encoding; use dot_int_ref_legacy_block",
                other.name()
            ),
        }
    }

    /// Inspect raw AVX2 `VPMADDUBSW`+`VPMADDWD` integer accumulator `(primary, min)`
    /// for one legacy block before FP32 scaling (returns `None` on non-AVX2 hosts).
    pub fn inspect_avx2_legacy_block_int_acc(
        enc: BlockEncoding,
        w_blk: &[u8],
        act: &PackedQ8_0Activations,
    ) -> Option<i32> {
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = engine_cpu_kernels::Avx2FmaToken::detect() {
            let tag = match enc {
                BlockEncoding::Q8_0 => 0,
                BlockEncoding::Q4_0 => 1,
                BlockEncoding::Q4_1 => 2,
                BlockEncoding::Q5_0 => 3,
                BlockEncoding::Q5_1 => 4,
                other => panic!("{} is not a legacy block encoding", other.name()),
            };
            return Some(engine_cpu_kernels::avx2::inspect_legacy_block_int_acc(
                tok, tag, w_blk, act,
            ));
        }
        let _ = (enc, w_blk, act);
        None
    }

    /// Inspect raw AVX2 `VPMADDUBSW`+`VPMADDWD` integer accumulators `(primary, min)`
    /// for one K-quant block before FP32 scaling (returns `None` on non-AVX2 hosts).
    pub fn inspect_avx2_kquant_block_int_acc(
        enc: BlockEncoding,
        w_blk: &[u8],
        act: &PackedQ8KActivations,
    ) -> Option<(i32, i32)> {
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = engine_cpu_kernels::Avx2FmaToken::detect() {
            let tag = match enc {
                BlockEncoding::Q4_K => 5,
                BlockEncoding::Q5_K => 6,
                BlockEncoding::Q6_K => 7,
                BlockEncoding::Q2_K => 8,
                BlockEncoding::Q3_K => 9,
                other => panic!("{} is not a K-quant block encoding", other.name()),
            };
            return Some(engine_cpu_kernels::avx2::inspect_kquant_block_int_acc(
                tok, tag, w_blk, act,
            ));
        }
        let _ = (enc, w_blk, act);
        None
    }

    /// Independent pure-safe `i64` scalar integer-dot `matvec` for any RIF 1.1 encoding.
    pub fn matvec_int_ref(
        enc: BlockEncoding,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> std::result::Result<(), ActivationQuantError> {
        let k = x.len();
        match enc {
            BlockEncoding::Q8_0 => {
                let act = PackedQ8_0Activations::pack_scalar(x, 1, k, MAX_TEMP_ACT_QUANT_BYTES)?;
                act_quant::matvec_int_ref_q8_0_act(
                    34,
                    act_quant::dot_int_ref_q8_0_block,
                    w_bytes,
                    &act,
                    out,
                );
            }
            BlockEncoding::Q4_0 => {
                let act = PackedQ8_0Activations::pack_scalar(x, 1, k, MAX_TEMP_ACT_QUANT_BYTES)?;
                act_quant::matvec_int_ref_q8_0_act(
                    18,
                    act_quant::dot_int_ref_q4_0_block,
                    w_bytes,
                    &act,
                    out,
                );
            }
            BlockEncoding::Q4_1 => {
                let act = PackedQ8_0Activations::pack_scalar(x, 1, k, MAX_TEMP_ACT_QUANT_BYTES)?;
                act_quant::matvec_int_ref_q8_0_act(
                    20,
                    act_quant::dot_int_ref_q4_1_block,
                    w_bytes,
                    &act,
                    out,
                );
            }
            BlockEncoding::Q5_0 => {
                let act = PackedQ8_0Activations::pack_scalar(x, 1, k, MAX_TEMP_ACT_QUANT_BYTES)?;
                act_quant::matvec_int_ref_q8_0_act(
                    22,
                    act_quant::dot_int_ref_q5_0_block,
                    w_bytes,
                    &act,
                    out,
                );
            }
            BlockEncoding::Q5_1 => {
                let act = PackedQ8_0Activations::pack_scalar(x, 1, k, MAX_TEMP_ACT_QUANT_BYTES)?;
                act_quant::matvec_int_ref_q8_0_act(
                    24,
                    act_quant::dot_int_ref_q5_1_block,
                    w_bytes,
                    &act,
                    out,
                );
            }
            BlockEncoding::Q4_K => {
                let act = PackedQ8KActivations::pack_scalar(x, 1, k, MAX_TEMP_ACT_QUANT_BYTES)?;
                act_quant::matvec_int_ref_q8_k_act(
                    144,
                    act_quant::dot_int_ref_q4_k_block,
                    w_bytes,
                    &act,
                    out,
                );
            }
            BlockEncoding::Q5_K => {
                let act = PackedQ8KActivations::pack_scalar(x, 1, k, MAX_TEMP_ACT_QUANT_BYTES)?;
                act_quant::matvec_int_ref_q8_k_act(
                    176,
                    act_quant::dot_int_ref_q5_k_block,
                    w_bytes,
                    &act,
                    out,
                );
            }
            BlockEncoding::Q6_K => {
                let act = PackedQ8KActivations::pack_scalar(x, 1, k, MAX_TEMP_ACT_QUANT_BYTES)?;
                act_quant::matvec_int_ref_q8_k_act(
                    210,
                    act_quant::dot_int_ref_q6_k_block,
                    w_bytes,
                    &act,
                    out,
                );
            }
            BlockEncoding::Q2_K => {
                let act = PackedQ8KActivations::pack_scalar(x, 1, k, MAX_TEMP_ACT_QUANT_BYTES)?;
                act_quant::matvec_int_ref_q8_k_act(
                    84,
                    act_quant::dot_int_ref_q2_k_block,
                    w_bytes,
                    &act,
                    out,
                );
            }
            BlockEncoding::Q3_K => {
                let act = PackedQ8KActivations::pack_scalar(x, 1, k, MAX_TEMP_ACT_QUANT_BYTES)?;
                act_quant::matvec_int_ref_q8_k_act(
                    110,
                    act_quant::dot_int_ref_q3_k_block,
                    w_bytes,
                    &act,
                    out,
                );
            }
        }
        Ok(())
    }
}

use buffer_pool::{CpuBufferPool, PooledBuffer};
use dispatch::{CpuKernelDispatcher, RopeTrigSnapshot};
use engine_backend::{
    Backend, BackendError, BatchLinearOp, BlockEncoding, ExecutionCapabilities, KvCache,
    KvCacheConfig, KvCacheSpec, LinearProjection, Result, SharedWeightBytes, WeightEncoding,
    DEFAULT_MAX_KV_CACHE_BYTES,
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
    /// Thread-count policy (`Auto` = physical-core-aware default; `Fixed(n)` = explicit count).
    pub threads: ThreadCount,
    /// Optional explicit thread cap for incremental single-token decode and vocab head.
    pub decode_threads: Option<usize>,
    /// Optional explicit thread cap for multi-token prompt prefill.
    pub prefill_threads: Option<usize>,
    /// Private CPU KV cache storage layout (`HeadMajor` default for Auto/Optimized,
    /// `TokenMajor` always used for `ScalarReference`).
    pub kv_cache_layout: CpuKvCacheLayout,
    /// CPU attention algorithm selection policy (`Auto` selects `SimdTiled` on
    /// longer contexts and `SimdStandard` on short contexts, independent of thread count).
    pub attention_algorithm: CpuAttentionAlgorithm,
    /// KV block tile length `BC` (`1..=128`, default `32`) for online tiled softmax.
    pub attention_tile_size: usize,
    /// Enable coordinated grouped same-input linear projections (`Q/K/V`, `Gate/Up`).
    pub grouped_projections: bool,
    /// When `true` in `FastIntDotSimd` mode, reject unsupported integer-dot
    /// combinations (missing ISA, non-finite activations, scratch budget exceeded)
    /// with an explicit error instead of falling back to `ExactFp32Simd`.
    pub strict_int_dot_policy: bool,
    /// Hard byte cap for one temporary packed activation buffer (`Q8_0`/`Q8_K`).
    pub max_temp_act_quant_bytes: usize,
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
            threads: ThreadCount::Auto,
            decode_threads: None,
            prefill_threads: None,
            kv_cache_layout: CpuKvCacheLayout::HeadMajor,
            attention_algorithm: CpuAttentionAlgorithm::Auto,
            attention_tile_size: DEFAULT_ATTENTION_TILE_SIZE,
            grouped_projections: true,
            strict_int_dot_policy: false,
            max_temp_act_quant_bytes: MAX_TEMP_ACT_QUANT_BYTES,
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
            threads: ThreadCount::Fixed(1),
            decode_threads: Some(1),
            prefill_threads: Some(1),
            kv_cache_layout: CpuKvCacheLayout::TokenMajor,
            attention_algorithm: CpuAttentionAlgorithm::ScalarBaseline,
            attention_tile_size: DEFAULT_ATTENTION_TILE_SIZE,
            grouped_projections: false,
            strict_int_dot_policy: false,
            max_temp_act_quant_bytes: MAX_TEMP_ACT_QUANT_BYTES,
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

    pub const fn with_thread_count(mut self, threads: ThreadCount) -> Self {
        self.threads = threads;
        self
    }

    pub const fn with_threads(mut self, count: usize) -> Self {
        self.threads = ThreadCount::Fixed(count);
        self
    }

    pub const fn single_threaded(mut self) -> Self {
        self.threads = ThreadCount::Fixed(1);
        self.decode_threads = Some(1);
        self.prefill_threads = Some(1);
        self
    }

    pub const fn with_decode_threads(mut self, count: usize) -> Self {
        self.decode_threads = Some(count);
        self
    }

    pub const fn with_prefill_threads(mut self, count: usize) -> Self {
        self.prefill_threads = Some(count);
        self
    }

    pub const fn with_kv_cache_layout(mut self, layout: CpuKvCacheLayout) -> Self {
        self.kv_cache_layout = layout;
        self
    }

    pub const fn with_attention_algorithm(mut self, algo: CpuAttentionAlgorithm) -> Self {
        self.attention_algorithm = algo;
        self
    }

    pub const fn with_attention_tile_size(mut self, tile_size: usize) -> Self {
        self.attention_tile_size = tile_size;
        self
    }

    pub const fn with_grouped_projections(mut self, enabled: bool) -> Self {
        self.grouped_projections = enabled;
        self
    }

    pub const fn with_strict_int_dot_policy(mut self, strict: bool) -> Self {
        self.strict_int_dot_policy = strict;
        self
    }

    pub const fn with_max_temp_act_quant_bytes(mut self, max_bytes: usize) -> Self {
        self.max_temp_act_quant_bytes = max_bytes;
        self
    }
}

/// Hard memory cap for cached RoPE `(cos, sin)` tables per `CpuBackend` (`8 MiB`).
pub const MAX_ROPE_CACHE_BYTES: usize = 8 * 1024 * 1024;
/// Lazy position chunk increment when extending cached RoPE `(cos, sin)` tables.
const ROPE_GROWTH_CHUNK_POSITIONS: usize = 64;

#[derive(Debug)]
struct RopeTrigEntry {
    inv_freq: Arc<[f32]>,
    cached_positions: usize,
    cos: Arc<Vec<f32>>,
    sin: Arc<Vec<f32>>,
}

#[derive(Debug, Default)]
struct RopeTrigCacheState {
    entries: HashMap<(u32, usize), RopeTrigEntry>,
    total_bytes: usize,
}

type RopeTrigCache = Arc<Mutex<RopeTrigCacheState>>;

/// Runtime-dispatching CPU backend supporting both multithreaded/single-threaded
/// `ExactFp32Simd` optimized kernels (`AVX2 + FMA + F16C` / `AVX2 + FMA` /
/// `NEON`) and the bit-exact single-threaded `ScalarReference` implementation.
#[derive(Debug, Clone)]
pub struct CpuBackend {
    config: CpuBackendConfig,
    dispatcher: CpuKernelDispatcher,
    thread_pool: Arc<CpuThreadPool>,
    decode_threads: usize,
    prefill_threads: usize,
    buffer_pool: Arc<CpuBufferPool>,
    profiler: Option<Arc<CpuProfiler>>,
    peak_temp_buffer_bytes: Arc<AtomicU64>,
    rope_table_bytes: Arc<AtomicU64>,
    rope_trig_cache: RopeTrigCache,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::with_config(CpuBackendConfig::default())
    }
}

impl CpuBackend {
    /// Create a CPU backend with `CpuExecutionMode::Auto` (runtime-dispatched
    /// SIMD and physical-core-aware multithreading with automatic scalar fallback).
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a CPU backend explicitly locked to single-threaded
    /// `CpuExecutionMode::ScalarReference`.
    pub fn scalar() -> Self {
        Self::with_config(
            CpuBackendConfig::default()
                .with_mode(CpuExecutionMode::ScalarReference)
                .single_threaded(),
        )
    }

    /// Create a CPU backend explicitly requesting `CpuExecutionMode::Optimized`
    /// with physical-core-aware automatic threading.
    pub fn optimized() -> Self {
        Self::with_config(CpuBackendConfig::default().with_mode(CpuExecutionMode::Optimized))
    }

    /// Create a CPU backend explicitly opting in to `CpuExecutionMode::FastIntDotSimd`
    /// with physical-core-aware automatic threading.
    pub fn int_dot() -> Self {
        Self::with_config(CpuBackendConfig::default().with_mode(CpuExecutionMode::FastIntDotSimd))
    }

    /// Create a CPU backend explicitly locked to `CpuExecutionMode::Optimized`
    /// with a fixed total worker count (`1` = single-threaded optimized reference).
    pub fn with_threads(threads: usize) -> Result<Self> {
        Self::try_with_config(
            CpuBackendConfig::default()
                .with_mode(CpuExecutionMode::Optimized)
                .with_threads(threads),
        )
    }

    /// Fallibly construct a [`CpuBackend`], validating thread counts and
    /// propagating any OS thread-pool initialization error cleanly.
    pub fn try_with_config(config: CpuBackendConfig) -> Result<Self> {
        Self::build_inner(config, None, true)
    }

    /// Fallibly construct a [`CpuBackend`] with operator profiling attached.
    pub fn try_with_profiler(config: CpuBackendConfig, profiler: Arc<CpuProfiler>) -> Result<Self> {
        Self::build_inner(config, Some(profiler), true)
    }

    pub fn with_config(config: CpuBackendConfig) -> Self {
        Self::build_inner(config, None, false)
            .expect("infallible CpuBackend construction clamps invalid thread counts")
    }

    /// Create a CPU backend with optional operator profiling instrumentation.
    pub fn with_profiler(config: CpuBackendConfig, profiler: Arc<CpuProfiler>) -> Self {
        Self::build_inner(config, Some(profiler), false)
            .expect("infallible CpuBackend construction clamps invalid thread counts")
    }

    fn build_inner(
        config: CpuBackendConfig,
        profiler: Option<Arc<CpuProfiler>>,
        strict: bool,
    ) -> Result<Self> {
        let dispatcher = CpuKernelDispatcher::new(
            config.execution_mode,
            config.tier_override,
            config.strict_int_dot_policy,
            config.max_temp_act_quant_bytes,
        );
        let auto_default = dispatcher.capabilities().recommended_default_threads();

        let (decode_threads, prefill_threads, pool_workers) = if config.execution_mode
            == CpuExecutionMode::ScalarReference
        {
            // ScalarReference always stays strictly single-threaded bit-exact reference.
            (1, 1, 1)
        } else {
            let base = match config.threads {
                ThreadCount::Auto => auto_default,
                ThreadCount::Fixed(n) => {
                    if strict && (n == 0 || n > MAX_CPU_THREADS) {
                        return Err(BackendError::InvalidArgument {
                            op: "CpuBackend::try_with_config",
                            message: format!("threads must be in 1..={MAX_CPU_THREADS}, got {n}"),
                        });
                    }
                    n.clamp(1, MAX_CPU_THREADS)
                }
            };
            let dec = match config.decode_threads {
                Some(n) => {
                    if strict && (n == 0 || n > MAX_CPU_THREADS) {
                        return Err(BackendError::InvalidArgument {
                            op: "CpuBackend::try_with_config",
                            message: format!(
                                "decode_threads must be in 1..={MAX_CPU_THREADS}, got {n}"
                            ),
                        });
                    }
                    n.clamp(1, MAX_CPU_THREADS)
                }
                None => base,
            };
            let pre = match config.prefill_threads {
                Some(n) => {
                    if strict && (n == 0 || n > MAX_CPU_THREADS) {
                        return Err(BackendError::InvalidArgument {
                            op: "CpuBackend::try_with_config",
                            message: format!(
                                "prefill_threads must be in 1..={MAX_CPU_THREADS}, got {n}"
                            ),
                        });
                    }
                    n.clamp(1, MAX_CPU_THREADS)
                }
                None => base,
            };
            (dec, pre, base.max(dec).max(pre))
        };

        let thread_pool = match CpuThreadPool::try_new(pool_workers) {
            Ok(pool) => Arc::new(pool),
            Err(err) if strict => return Err(err),
            Err(_) => Arc::new(
                CpuThreadPool::try_new(1).expect("single-threaded pool spawns zero OS threads"),
            ),
        };
        let actual_workers = thread_pool.worker_count();

        Ok(Self {
            config,
            dispatcher,
            thread_pool,
            decode_threads: decode_threads.min(actual_workers),
            prefill_threads: prefill_threads.min(actual_workers),
            buffer_pool: CpuBufferPool::new(),
            profiler,
            peak_temp_buffer_bytes: Arc::new(AtomicU64::new(0)),
            rope_table_bytes: Arc::new(AtomicU64::new(0)),
            rope_trig_cache: Arc::new(Mutex::new(RopeTrigCacheState::default())),
        })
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

    /// Total worker count in this backend's reusable thread pool (including caller).
    pub fn worker_count(&self) -> usize {
        self.thread_pool.worker_count()
    }

    pub fn decode_threads(&self) -> usize {
        self.decode_threads
    }

    pub fn prefill_threads(&self) -> usize {
        self.prefill_threads
    }

    pub fn thread_pool(&self) -> &CpuThreadPool {
        &self.thread_pool
    }

    pub fn thread_pool_stats(&self) -> ThreadPoolStats {
        self.thread_pool.stats()
    }

    pub fn buffer_pool_stats(&self) -> BufferPoolStats {
        self.buffer_pool.stats()
    }

    pub fn profiler(&self) -> Option<&Arc<CpuProfiler>> {
        self.profiler.as_ref()
    }

    /// Return host CPU capabilities with `active_tier` reflecting this backend's
    /// resolved execution tier.
    pub fn cpu_capabilities(&self) -> &CpuCapabilities {
        self.dispatcher.capabilities()
    }

    /// Report active CPU features, worker pool configuration, selected
    /// per-encoding/per-operation kernel implementations, transformed-weight
    /// memory (0 bytes), per-worker scratch memory, and activation buffer pool stats.
    pub fn kernel_report(&self) -> CpuKernelReport {
        let effective_layout = self.effective_kv_cache_layout();
        let effective_algo = if self.dispatcher.mode() == CpuExecutionMode::ScalarReference {
            CpuAttentionAlgorithm::ScalarBaseline
        } else {
            self.config.attention_algorithm
        };
        let effective_grouped = self.config.grouped_projections
            && self.dispatcher.mode() != CpuExecutionMode::ScalarReference;
        self.dispatcher.report(
            self.config.threads,
            self.decode_threads,
            self.prefill_threads,
            effective_layout,
            effective_algo,
            self.config
                .attention_tile_size
                .clamp(1, MAX_ATTENTION_TILE_SIZE),
            effective_grouped,
            self.peak_temp_buffer_bytes(),
            self.rope_table_bytes(),
            self.thread_pool.stats(),
            self.buffer_pool.stats(),
        )
    }

    pub fn effective_kv_cache_layout(&self) -> CpuKvCacheLayout {
        if self.dispatcher.mode() == CpuExecutionMode::ScalarReference {
            CpuKvCacheLayout::TokenMajor
        } else {
            self.config.kv_cache_layout
        }
    }

    /// Peak aggregate attention score scratch memory across all workers.
    pub fn peak_attention_scratch_bytes(&self) -> u64 {
        self.thread_pool.peak_attention_scratch_bytes()
    }

    /// Peak per-worker activation packing buffer memory (`A_pack`, bounded `<= 66 KiB`).
    pub fn peak_temp_buffer_bytes(&self) -> u64 {
        self.peak_temp_buffer_bytes
            .load(Ordering::Relaxed)
            .max(self.thread_pool.peak_a_pack_bytes_per_worker())
    }

    /// Aggregate peak scratch memory across all pool workers (`a_pack` + private
    /// output and attention scratch).
    pub fn peak_worker_scratch_bytes(&self) -> u64 {
        self.thread_pool.peak_worker_scratch_bytes()
    }

    /// Peak temporary quantized activation packing buffer memory (`Q8_0`/`Q8_K`).
    pub fn peak_temp_act_quant_bytes(&self) -> u64 {
        self.dispatcher.peak_temp_act_quant_bytes()
    }

    /// Reset the tracked temporary-buffer and worker-scratch high-water marks.
    pub fn reset_temp_buffer_peak(&self) {
        self.thread_pool.reset_scratch_peak();
        self.dispatcher.reset_temp_act_quant_peak();
        let cur = self.thread_pool.peak_a_pack_bytes_per_worker();
        self.peak_temp_buffer_bytes.store(cur, Ordering::Relaxed);
    }

    fn with_exact_dispatcher(&self) -> Self {
        let mut exact = self.clone();
        exact.dispatcher = self.dispatcher.exact_clone();
        exact
    }

    fn record_temp_buffer_bytes(&self, bytes: u64) {
        self.peak_temp_buffer_bytes
            .fetch_max(bytes, Ordering::Relaxed);
    }

    /// Current aggregate bytes retained in this backend's bounded RoPE `(cos, sin)` tables.
    pub fn rope_table_bytes(&self) -> u64 {
        self.rope_table_bytes.load(Ordering::Relaxed)
    }

    fn alloc_overwrite(&self, len: usize) -> (Vec<f32>, bool) {
        self.buffer_pool.checkout_overwrite(len)
    }

    fn wrap_tensor(&self, shape: Vec<usize>, data: Vec<f32>) -> CpuTensor {
        CpuTensor {
            shape,
            data: self.buffer_pool.wrap(data),
        }
    }

    fn get_or_extend_rope_table(
        &self,
        theta: f32,
        head_dim: usize,
        needed_end_pos: usize,
    ) -> (Arc<[f32]>, Option<RopeTrigSnapshot>) {
        let key = (theta.to_bits(), head_dim);
        let half = head_dim / 2;
        let use_trig_table = self.dispatcher.mode() != CpuExecutionMode::ScalarReference;

        let Ok(mut guard) = self.rope_trig_cache.lock() else {
            let inv_freq = compute_rope_inv_freq(theta, head_dim);
            return (inv_freq, None);
        };

        // Ensure entry exists with precomputed `inv_freq`.
        if !guard.entries.contains_key(&key) {
            let inv_freq = compute_rope_inv_freq(theta, head_dim);
            let inv_bytes = half.saturating_mul(std::mem::size_of::<f32>());
            guard.total_bytes = guard.total_bytes.saturating_add(inv_bytes);
            guard.entries.insert(
                key,
                RopeTrigEntry {
                    inv_freq,
                    cached_positions: 0,
                    cos: Arc::new(Vec::new()),
                    sin: Arc::new(Vec::new()),
                },
            );
            self.rope_table_bytes
                .store(guard.total_bytes as u64, Ordering::Relaxed);
        }

        if !use_trig_table {
            let inv = Arc::clone(&guard.entries.get(&key).expect("inserted above").inv_freq);
            return (inv, None);
        }

        // Compute bounded lazy growth target respecting both `max_context_len` and `MAX_ROPE_CACHE_BYTES`.
        let bytes_per_pos = half
            .checked_mul(2)
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()));
        let current_total = guard.total_bytes;
        let current_cached = guard
            .entries
            .get(&key)
            .expect("inserted above")
            .cached_positions;
        if let Some(bpp) = bytes_per_pos.filter(|&b| b > 0) {
            if needed_end_pos > current_cached && current_cached < self.config.max_context_len {
                let remaining_budget = MAX_ROPE_CACHE_BYTES.saturating_sub(current_total);
                let max_add_pos = remaining_budget / bpp;
                let max_allowed_pos = current_cached
                    .saturating_add(max_add_pos)
                    .min(self.config.max_context_len);
                if max_allowed_pos > current_cached {
                    let chunked = needed_end_pos
                        .div_ceil(ROPE_GROWTH_CHUNK_POSITIONS)
                        .saturating_mul(ROPE_GROWTH_CHUNK_POSITIONS);
                    let target_pos = chunked.min(max_allowed_pos);
                    if let Some(target_elems) = target_pos.checked_mul(half) {
                        if let Some(entry) = guard.entries.get_mut(&key) {
                            let mut new_cos = Vec::new();
                            let mut new_sin = Vec::new();
                            if new_cos.try_reserve_exact(target_elems).is_ok()
                                && new_sin.try_reserve_exact(target_elems).is_ok()
                            {
                                new_cos.extend_from_slice(&entry.cos);
                                new_sin.extend_from_slice(&entry.sin);
                                let inv = &entry.inv_freq;
                                for pos in current_cached..target_pos {
                                    let pos_f = pos as f32;
                                    for i in 0..half {
                                        let angle = pos_f * inv[i];
                                        new_cos.push(angle.cos());
                                        new_sin.push(angle.sin());
                                    }
                                }
                                let added_bytes = (target_pos - current_cached).saturating_mul(bpp);
                                entry.cos = Arc::new(new_cos);
                                entry.sin = Arc::new(new_sin);
                                entry.cached_positions = target_pos;
                                guard.total_bytes = guard.total_bytes.saturating_add(added_bytes);
                                self.rope_table_bytes
                                    .store(guard.total_bytes as u64, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
        }

        let entry = guard.entries.get(&key).expect("inserted above");
        let inv = Arc::clone(&entry.inv_freq);
        let trig = if entry.cached_positions > 0 {
            Some((
                Arc::clone(&entry.cos),
                Arc::clone(&entry.sin),
                entry.cached_positions,
            ))
        } else {
            None
        };
        (inv, trig)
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
    data: SharedWeightBytes,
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
        self.inner.data.as_slice()
    }

    /// Returns `true` when this weight borrows a validated shared/mapped backing
    /// rather than owning a dedicated heap `Vec<u8>` buffer.
    pub fn is_shared_backing(&self) -> bool {
        self.inner.data.is_shared_backing()
    }

    /// Returns `true` when two weight handles point to the same underlying
    /// immutable weight allocation (e.g. tied embedding and output head).
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

/// Contiguous row-major FP32 activation tensor on the CPU.
///
/// Backed by `Arc<PooledBuffer>` so `Backend::reshape` executes in `O(1)` with
/// zero data copy and zero heap allocation, and steady-state activation buffers
/// return cleanly to [`CpuBufferPool`] on drop.
#[derive(Debug, Clone)]
pub struct CpuTensor {
    shape: Vec<usize>,
    data: Arc<PooledBuffer>,
}

impl PartialEq for CpuTensor {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape && self.as_slice() == other.as_slice()
    }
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
            data: PooledBuffer::unpooled(data),
        })
    }

    pub(crate) fn from_pooled(shape: Vec<usize>, data: Arc<PooledBuffer>) -> Self {
        Self { shape, data }
    }

    pub(crate) fn data_arc(&self) -> Arc<PooledBuffer> {
        Arc::clone(&self.data)
    }

    /// True iff both tensors borrow the exact same immutable backing allocation
    /// and have identical shape (used strictly within one `linear_batch` call).
    pub(crate) fn same_backing_and_shape(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.data, &other.data) && self.shape == other.shape
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn as_slice(&self) -> &[f32] {
        self.data.as_slice()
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
            supports_moe: true,
            supports_streaming_residency: true,
            max_head_dim: usize::MAX,
            max_storage_buffer_bytes: u64::MAX,
        }
    }

    fn create_kv_cache(&self, spec: KvCacheSpec, config: KvCacheConfig) -> Result<Self::KvCache> {
        CpuKvCache::new(
            spec,
            config,
            self.config.max_kv_cache_bytes,
            self.effective_kv_cache_layout(),
        )
    }

    fn reserve_kv_cache(&self, cache: &mut Self::KvCache, target_tokens: usize) -> Result<()> {
        let t0 = self.profiler.as_ref().map(|_| Instant::now());
        let before_cap = cache.capacity_tokens();
        let res = cache.reserve_tracked(target_tokens);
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
                let allocs = match cache.layout() {
                    CpuKvCacheLayout::HeadMajor => {
                        (cache.spec().layer_count * cache.spec().kv_heads * 2) as u64
                    }
                    CpuKvCacheLayout::TokenMajor => (cache.spec().layer_count * 2) as u64,
                };
                (ns, allocs)
            } else {
                (0, 0)
            };
            if let Ok((true, copied_bytes, growth_ns)) = res {
                p.record_substage(
                    ProfileOp::KvCacheGrowth,
                    1,
                    growth_ns,
                    after_cap as u64,
                    copied_bytes,
                );
            }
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
        res.map(|_| ())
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
        let q_seq = q.shape().first().copied().unwrap_or(1);
        let max_workers = if self.dispatcher.mode() == CpuExecutionMode::ScalarReference {
            1
        } else if q_seq <= 1 {
            self.decode_threads
        } else {
            self.prefill_threads
        };
        cache.append_and_attend(
            layer,
            q,
            k,
            v,
            start_pos,
            scale,
            &self.dispatcher,
            self.config.attention_algorithm,
            self.config.attention_tile_size,
            &self.thread_pool,
            max_workers,
            &self.buffer_pool,
            self.profiler.as_deref(),
        )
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
                data: SharedWeightBytes::from_vec(raw_le_bytes),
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
                data: SharedWeightBytes::from_vec(packed_bytes),
            }),
        })
    }

    fn upload_shared_weight(
        &self,
        encoding: WeightEncoding,
        shape: Vec<usize>,
        payload_bytes: SharedWeightBytes,
    ) -> Result<Self::Weight> {
        match encoding {
            WeightEncoding::Dense(dtype) => {
                if !dtype.is_dense_float() {
                    return Err(BackendError::UnsupportedDType {
                        op: "upload_shared_weight",
                        dtype,
                    });
                }
                let expected_bytes = dtype.checked_storage_bytes(&shape).ok_or_else(|| {
                    BackendError::ShapeMismatch {
                        op: "upload_shared_weight",
                        message: format!("shape {shape:?} overflows byte size for {dtype}"),
                    }
                })?;
                if payload_bytes.len() != expected_bytes {
                    return Err(BackendError::ShapeMismatch {
                        op: "upload_shared_weight",
                        message: format!(
                            "shape {shape:?} ({dtype}) expects {expected_bytes} bytes, got {}",
                            payload_bytes.len()
                        ),
                    });
                }
            }
            WeightEncoding::Block(block_enc) => {
                let spec = block_enc.spec();
                let expected_bytes = block_enc.checked_payload_bytes(&shape).ok_or_else(|| {
                    BackendError::ShapeMismatch {
                        op: "upload_shared_weight",
                        message: format!(
                            "shape {shape:?} is invalid or not aligned to {} block size {}",
                            spec.name, spec.elements
                        ),
                    }
                })?;
                if payload_bytes.len() != expected_bytes {
                    return Err(BackendError::ShapeMismatch {
                        op: "upload_shared_weight",
                        message: format!(
                            "shape {shape:?} ({}) expects {expected_bytes} packed bytes, got {}",
                            spec.name,
                            payload_bytes.len()
                        ),
                    });
                }
                for (block_idx, block) in payload_bytes
                    .as_slice()
                    .chunks_exact(spec.bytes)
                    .enumerate()
                {
                    spec.validate_block(block)
                        .map_err(|err| BackendError::InvalidArgument {
                            op: "upload_shared_weight",
                            message: format!("invalid {} block {block_idx}: {err}", spec.name),
                        })?;
                }
            }
        }
        Ok(CpuWeight {
            inner: Arc::new(CpuWeightInner {
                encoding,
                shape,
                data: payload_bytes,
            }),
        })
    }

    fn supports_zero_copy_shared_weights(&self) -> bool {
        true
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
        let (mut out, alloc_fresh) = self.alloc_overwrite(total);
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
                    let src = &table.packed_bytes()[idx * row_bytes..(idx + 1) * row_bytes];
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
                    let src = &table.packed_bytes()[idx * row_bytes..(idx + 1) * row_bytes];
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
            let alloc_bytes = if alloc_fresh { (total * 4) as u64 } else { 0 };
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
                u64::from(alloc_fresh),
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
        Ok(self.wrap_tensor(vec![token_ids.len(), hidden_size], out))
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
        let (mut out, alloc_fresh) = self.alloc_overwrite(input.data.len());
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let w_bytes = weight.packed_bytes();
        let max_workers = if input.data.len() / last_dim <= 1 {
            self.decode_threads
        } else {
            self.prefill_threads
        };
        let sync_ns = self.dispatcher.rms_norm_parallel(
            &self.thread_pool,
            max_workers,
            input,
            weight,
            dtype,
            eps,
            last_dim,
            &mut out,
            profiler.is_some(),
        )?;
        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let elem_bytes = (out.len() * 4) as u64;
            let alloc_bytes = if alloc_fresh { elem_bytes } else { 0 };
            if sync_ns > 0 {
                p.record_substage(ProfileOp::ThreadPoolSync, 1, sync_ns, out.len() as u64, 0);
            }
            p.record_op(
                ProfileOp::RmsNorm,
                inclusive_ns,
                0,
                alloc_ns,
                u64::from(alloc_fresh),
                alloc_bytes,
                out.len() as u64,
                elem_bytes + w_bytes.len() as u64,
            );
        }
        Ok(self.wrap_tensor(input.shape.clone(), out))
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
        let (mut out, alloc_fresh) = self.alloc_overwrite(n);
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let w_data = weight.packed_bytes();
        let is_quant = weight.is_quantized();
        let time_blocks =
            profiler.is_some_and(|p| p.mode() == ProfilingMode::OperatorWithBlockDecode);
        let (q_metrics, _used_workers, sync_ns) = self.dispatcher.matvec_parallel(
            &self.thread_pool,
            self.decode_threads,
            weight,
            input,
            &mut out,
            k,
            profiler.is_some(),
            time_blocks,
        )?;
        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let is_vocab = p.is_output_weight(weight);
            let op = if is_vocab {
                ProfileOp::VocabOutputProjection
            } else if q_metrics.used_int_dot {
                ProfileOp::QuantizedIntDotMatvec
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
            if q_metrics.act_pack_bytes > 0 {
                p.record_substage(
                    ProfileOp::ActivationQuantPack,
                    1,
                    q_metrics.act_pack_ns,
                    k as u64,
                    q_metrics.act_pack_bytes,
                );
            }
            if q_metrics.blocks_decoded > 0 {
                p.record_substage(
                    ProfileOp::QuantizedBlockDecode,
                    q_metrics.blocks_decoded,
                    q_metrics.decode_ns,
                    macs,
                    w_bytes,
                );
            }
            if sync_ns > 0 {
                p.record_substage(ProfileOp::ThreadPoolSync, 1, sync_ns, n as u64, 0);
            }
            p.record_op(
                op,
                inclusive_ns,
                q_metrics.decode_ns,
                alloc_ns,
                u64::from(alloc_fresh),
                if alloc_fresh { (n * 4) as u64 } else { 0 },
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
        Ok(self.wrap_tensor(vec![1, n], out))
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
        let (mut out, alloc_fresh) = self.alloc_overwrite(total);
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let w_data = weight.packed_bytes();
        let is_quant = weight.is_quantized();
        let blocked_dense = self.dispatcher.uses_blocked_dense_matmul();
        let time_blocks =
            profiler.is_some_and(|p| p.mode() == ProfilingMode::OperatorWithBlockDecode);

        let (q_metrics, _used_workers, sync_ns) = self.dispatcher.matmul_parallel(
            &self.thread_pool,
            self.prefill_threads,
            weight,
            input,
            &mut out,
            m,
            n,
            k,
            profiler.is_some(),
            profiler.is_some(),
            time_blocks,
        )?;
        let temp_bytes = self.thread_pool.peak_a_pack_bytes_per_worker();
        self.record_temp_buffer_bytes(temp_bytes);

        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let is_vocab = p.is_output_weight(weight);
            let op = if is_vocab {
                ProfileOp::VocabOutputProjection
            } else if q_metrics.used_int_dot {
                ProfileOp::QuantizedIntDotMatmul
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
            if q_metrics.act_pack_bytes > 0 {
                p.record_substage(
                    ProfileOp::ActivationQuantPack,
                    1,
                    q_metrics.act_pack_ns,
                    (m * k) as u64,
                    q_metrics.act_pack_bytes,
                );
            }
            if q_metrics.blocks_decoded > 0 {
                p.record_substage(
                    ProfileOp::QuantizedBlockDecode,
                    q_metrics.blocks_decoded,
                    q_metrics.decode_ns,
                    (n as u64) * (k as u64),
                    w_bytes,
                );
            }
            if sync_ns > 0 {
                p.record_substage(ProfileOp::ThreadPoolSync, 1, sync_ns, total as u64, 0);
            }
            let total_alloc_ns = alloc_ns + q_metrics.scratch_alloc_ns;
            let total_alloc_count = u64::from(alloc_fresh) + q_metrics.scratch_alloc_count;
            let total_alloc_bytes =
                if alloc_fresh { (total * 4) as u64 } else { 0 } + q_metrics.scratch_alloc_bytes;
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
        Ok(self.wrap_tensor(vec![m, n], out))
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
        if let Some(bias) = bias {
            let WeightEncoding::Dense(_) = bias.encoding() else {
                return Err(BackendError::UnsupportedEncoding {
                    op: "linear",
                    encoding: bias.encoding(),
                });
            };
            let [n, _] = weight.shape() else {
                return Err(BackendError::ShapeMismatch {
                    op: "linear",
                    message: format!("expected rank-2 weight [n, k], got {:?}", weight.shape()),
                });
            };
            if bias.shape() != [*n] {
                return Err(BackendError::ShapeMismatch {
                    op: "linear",
                    message: format!(
                        "bias shape {:?} does not match output width [{n}]",
                        bias.shape()
                    ),
                });
            }
        }
        let mut out = if *m == 1 {
            self.matvec(input, weight)?
        } else {
            self.matmul(input, weight)?
        };
        if let Some(bias) = bias {
            let profiler = self.profiler.as_deref();
            let t_bias = profiler.map(|_| Instant::now());
            let WeightEncoding::Dense(bias_dtype) = bias.encoding() else {
                unreachable!();
            };
            let n = out.shape[1];
            let t_alloc = profiler.map(|_| Instant::now());
            let (mut decoded_bias, bias_fresh) = self.alloc_overwrite(n);
            let (mut out_vec, out_fresh) = self.alloc_overwrite(out.data.len());
            let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);
            out_vec.copy_from_slice(out.as_slice());
            decode_slice(bias_dtype, bias.packed_bytes(), &mut decoded_bias);
            for row in out_vec.chunks_exact_mut(n) {
                for (y, &b) in row.iter_mut().zip(decoded_bias.iter()) {
                    *y += b;
                }
            }
            drop(self.buffer_pool.wrap(decoded_bias));
            out.data = self.buffer_pool.wrap(out_vec);
            if let Some(p) = profiler {
                let ns = t_bias.map_or(0, |t| t.elapsed().as_nanos() as u64);
                let alloc_cnt = u64::from(bias_fresh) + u64::from(out_fresh);
                let alloc_b = (if bias_fresh { n * 4 } else { 0 }
                    + if out_fresh { out.data.len() * 4 } else { 0 })
                    as u64;
                p.record_op(
                    ProfileOp::LinearBiasAdd,
                    ns,
                    0,
                    alloc_ns,
                    alloc_cnt,
                    alloc_b,
                    out.data.len() as u64,
                    bias.inner.data.len() as u64,
                );
            }
        }
        Ok(out)
    }

    fn linear_exact(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        bias: Option<&Self::Weight>,
    ) -> Result<Self::Tensor> {
        if self.dispatcher.mode() == CpuExecutionMode::FastIntDotSimd {
            self.with_exact_dispatcher().linear(input, weight, bias)
        } else {
            self.linear(input, weight, bias)
        }
    }

    fn linear_grouped(
        &self,
        input: &Self::Tensor,
        projections: &[LinearProjection<'_, Self::Weight>],
    ) -> Result<Vec<Self::Tensor>> {
        if projections.is_empty() {
            return Ok(Vec::new());
        }
        if projections.len() == 1 {
            return Ok(vec![self.linear(
                input,
                projections[0].weight,
                projections[0].bias,
            )?]);
        }

        let profiler = self.profiler.as_deref();
        let t_total = profiler.map(|_| Instant::now());

        let [m, k] = input.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "linear_grouped",
                message: format!("expected rank-2 input [m, k], got {:?}", input.shape),
            });
        };
        let (m, k) = (*m, *k);

        // Upfront validation across ALL projections so any shape/encoding error
        // fails atomically without returning partial results.
        let mut out_widths = Vec::with_capacity(projections.len());
        for proj in projections {
            let [n_p, wk_p] = proj.weight.shape() else {
                return Err(BackendError::ShapeMismatch {
                    op: "linear_grouped",
                    message: format!(
                        "expected rank-2 weight [n, k], got {:?}",
                        proj.weight.shape()
                    ),
                });
            };
            if *wk_p != k {
                return Err(BackendError::ShapeMismatch {
                    op: "linear_grouped",
                    message: format!("inner dimension mismatch: input k={k}, weight k={wk_p}"),
                });
            }
            let _ = m
                .checked_mul(*n_p)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op: "linear_grouped",
                    message: "output size overflow".into(),
                })?;
            if let Some(bias) = proj.bias {
                let WeightEncoding::Dense(_) = bias.encoding() else {
                    return Err(BackendError::UnsupportedEncoding {
                        op: "linear_grouped",
                        encoding: bias.encoding(),
                    });
                };
                if bias.shape() != [*n_p] {
                    return Err(BackendError::ShapeMismatch {
                        op: "linear_grouped",
                        message: format!(
                            "bias shape {:?} does not match output width [{n_p}]",
                            bias.shape()
                        ),
                    });
                }
            }
            out_widths.push(*n_p);
        }

        let time_blocks =
            profiler.is_some_and(|p| p.mode() == ProfilingMode::OperatorWithBlockDecode);
        let max_workers = if m == 1 {
            self.decode_threads
        } else {
            self.prefill_threads
        };
        let enc_rows: Vec<(WeightEncoding, usize)> = projections
            .iter()
            .zip(out_widths.iter())
            .map(|(p, &n_p)| (p.weight.encoding(), n_p))
            .collect();
        let int_dot_active = self.dispatcher.int_dot_active();
        let strategy = if self.dispatcher.mode() == CpuExecutionMode::ScalarReference || time_blocks
        {
            GroupedScheduleStrategy::DirectSerial
        } else {
            choose_grouped_strategy(
                &enc_rows,
                m,
                k,
                max_workers.min(self.thread_pool.worker_count()),
                self.dispatcher.active_tier(),
                int_dot_active,
                self.config.grouped_projections,
            )
        };
        let reuse_int_dot_pack = int_dot_active
            && self.config.grouped_projections
            && projections
                .iter()
                .filter(|p| p.weight.is_quantized())
                .count()
                > 1;
        if !reuse_int_dot_pack
            && matches!(
                strategy,
                GroupedScheduleStrategy::DirectSerial
                    | GroupedScheduleStrategy::IndependentParallel
            )
        {
            let mut results = Vec::with_capacity(projections.len());
            for proj in projections {
                results.push(self.linear(input, proj.weight, proj.bias)?);
            }
            return Ok(results);
        }

        let weights: Vec<CpuWeight> = projections.iter().map(|p| p.weight.clone()).collect();
        let t_alloc = profiler.map(|_| Instant::now());
        let mut outs: Vec<Vec<f32>> = Vec::with_capacity(projections.len());
        let mut alloc_count = 0u64;
        let mut alloc_bytes = 0u64;
        for &n_p in &out_widths {
            let len = m * n_p;
            let (buf, fresh) = self.alloc_overwrite(len);
            if fresh {
                alloc_count += 1;
                alloc_bytes += (len * 4) as u64;
            }
            outs.push(buf);
        }
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);

        let (q_metrics_list, _used_workers, sync_ns) = if m == 1 {
            self.dispatcher.matvec_grouped_parallel(
                &self.thread_pool,
                self.decode_threads,
                &weights,
                input,
                &mut outs,
                k,
                profiler.is_some(),
            )?
        } else {
            let res = self.dispatcher.matmul_grouped_parallel(
                &self.thread_pool,
                self.prefill_threads,
                &weights,
                input,
                &mut outs,
                m,
                k,
                profiler.is_some(),
            )?;
            let temp_bytes = self.thread_pool.peak_a_pack_bytes_per_worker();
            self.record_temp_buffer_bytes(temp_bytes);
            res
        };

        // Apply optional biases directly in-place BEFORE wrapping into pooled tensors (zero clone!).
        for (proj, (out_vec, &n_p)) in projections
            .iter()
            .zip(outs.iter_mut().zip(out_widths.iter()))
        {
            if let Some(bias) = proj.bias {
                let WeightEncoding::Dense(bias_dtype) = bias.encoding() else {
                    unreachable!();
                };
                let (mut decoded_bias, _) = self.alloc_overwrite(n_p);
                decode_slice(bias_dtype, bias.packed_bytes(), &mut decoded_bias);
                for row in out_vec.chunks_exact_mut(n_p) {
                    for (y, &b) in row.iter_mut().zip(decoded_bias.iter()) {
                        *y += b;
                    }
                }
                drop(self.buffer_pool.wrap(decoded_bias));
            }
        }

        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let mut total_macs = 0u64;
            let mut total_w_bytes = 0u64;
            let mut total_blocks = 0u64;
            let mut total_pack_ns = 0u64;
            let mut peak_pack_bytes = 0u64;
            let role_kind = if m == 1 {
                "grouped_matvec"
            } else {
                "grouped_matmul"
            };
            let m_passes = if m == 1 {
                1u64
            } else {
                m.div_ceil(engine_cpu_kernels::GEMM_MC) as u64
            };
            for ((w, &n_p), qm) in weights
                .iter()
                .zip(out_widths.iter())
                .zip(q_metrics_list.iter())
            {
                let macs = (m as u64) * (n_p as u64) * (k as u64);
                let wb = (w.byte_len() as u64).saturating_mul(m_passes);
                total_macs = total_macs.saturating_add(macs);
                total_w_bytes = total_w_bytes.saturating_add(wb);
                total_blocks = total_blocks.saturating_add(qm.blocks_decoded);
                total_pack_ns = total_pack_ns.saturating_add(qm.act_pack_ns);
                peak_pack_bytes = peak_pack_bytes.max(qm.act_pack_bytes);
            }
            if peak_pack_bytes > 0 {
                p.record_substage(
                    ProfileOp::ActivationQuantPack,
                    1,
                    total_pack_ns,
                    (m * k) as u64,
                    peak_pack_bytes,
                );
            }
            // Attribute encoding shares proportionally by MACs for per-encoding visibility.
            for ((w, &n_p), qm) in weights
                .iter()
                .zip(out_widths.iter())
                .zip(q_metrics_list.iter())
            {
                let macs = (m as u64) * (n_p as u64) * (k as u64);
                let wb = (w.byte_len() as u64).saturating_mul(m_passes);
                let share_ns = if total_macs > 0 {
                    ((inclusive_ns as u128) * (macs as u128) / (total_macs as u128)) as u64
                } else {
                    0
                };
                p.record_encoding(
                    role_kind,
                    w.encoding(),
                    share_ns,
                    qm.decode_ns,
                    0,
                    qm.blocks_decoded,
                    wb,
                    macs,
                );
            }
            if total_blocks > 0 {
                p.record_substage(
                    ProfileOp::QuantizedBlockDecode,
                    total_blocks,
                    0,
                    total_macs,
                    total_w_bytes,
                );
            }
            if sync_ns > 0 {
                let total_out_elems: u64 = out_widths.iter().map(|&n_p| (m * n_p) as u64).sum();
                p.record_substage(ProfileOp::ThreadPoolSync, 1, sync_ns, total_out_elems, 0);
            }
            p.record_op(
                ProfileOp::GroupedLinearProjection,
                inclusive_ns,
                0,
                alloc_ns,
                alloc_count,
                alloc_bytes,
                total_macs,
                total_w_bytes,
            );
        }

        let tensors = outs
            .into_iter()
            .zip(out_widths)
            .map(|(data, n_p)| self.wrap_tensor(vec![m, n_p], data))
            .collect();
        Ok(tensors)
    }

    fn linear_batch(
        &self,
        ops: &[BatchLinearOp<'_, Self::Tensor, Self::Weight>],
    ) -> Result<Vec<Self::Tensor>> {
        if ops.is_empty() {
            return Ok(Vec::new());
        }
        if ops.len() == 1 {
            return Ok(vec![self.linear(
                ops[0].input,
                ops[0].weight,
                ops[0].bias,
            )?]);
        }

        let profiler = self.profiler.as_deref();
        let t_total = profiler.map(|_| Instant::now());

        // Upfront atomic validation across all operations in the batch.
        let mut shapes: Vec<(usize, usize, usize)> = Vec::with_capacity(ops.len());
        let mut any_prefill = false;
        for op in ops {
            let [m_i, k_i] = op.input.shape.as_slice() else {
                return Err(BackendError::ShapeMismatch {
                    op: "linear_batch",
                    message: format!("expected rank-2 input [m, k], got {:?}", op.input.shape),
                });
            };
            let [n_i, wk_i] = op.weight.shape() else {
                return Err(BackendError::ShapeMismatch {
                    op: "linear_batch",
                    message: format!("expected rank-2 weight [n, k], got {:?}", op.weight.shape()),
                });
            };
            if *wk_i != *k_i {
                return Err(BackendError::ShapeMismatch {
                    op: "linear_batch",
                    message: format!("inner dimension mismatch: input k={k_i}, weight k={wk_i}"),
                });
            }
            let _ = m_i
                .checked_mul(*n_i)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op: "linear_batch",
                    message: "output size overflow".into(),
                })?;
            if let Some(bias) = op.bias {
                let WeightEncoding::Dense(_) = bias.encoding() else {
                    return Err(BackendError::UnsupportedEncoding {
                        op: "linear_batch",
                        encoding: bias.encoding(),
                    });
                };
                if bias.shape() != [*n_i] {
                    return Err(BackendError::ShapeMismatch {
                        op: "linear_batch",
                        message: format!(
                            "bias shape {:?} does not match output width [{n_i}]",
                            bias.shape()
                        ),
                    });
                }
            }
            if *m_i > 1 {
                any_prefill = true;
            }
            shapes.push((*m_i, *n_i, *k_i));
        }

        let time_blocks =
            profiler.is_some_and(|p| p.mode() == ProfilingMode::OperatorWithBlockDecode);
        if self.dispatcher.mode() == CpuExecutionMode::ScalarReference
            || !self.config.grouped_projections
            || time_blocks
        {
            let mut results = Vec::with_capacity(ops.len());
            for op in ops {
                results.push(self.linear(op.input, op.weight, op.bias)?);
            }
            return Ok(results);
        }

        let inputs: Vec<CpuTensor> = ops.iter().map(|op| op.input.clone()).collect();
        let weights: Vec<CpuWeight> = ops.iter().map(|op| op.weight.clone()).collect();
        let t_alloc = profiler.map(|_| Instant::now());
        let mut outs: Vec<Vec<f32>> = Vec::with_capacity(ops.len());
        let mut alloc_count = 0u64;
        let mut alloc_bytes = 0u64;
        for &(m_i, n_i, _) in &shapes {
            let len = m_i * n_i;
            let (buf, fresh) = self.alloc_overwrite(len);
            if fresh {
                alloc_count += 1;
                alloc_bytes += (len * 4) as u64;
            }
            outs.push(buf);
        }
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);

        let max_workers = if any_prefill {
            self.prefill_threads
        } else {
            self.decode_threads
        };
        let (q_metrics_list, _used_workers, sync_ns) = self.dispatcher.linear_batch_parallel(
            &self.thread_pool,
            max_workers,
            &inputs,
            &weights,
            &mut outs,
            profiler.is_some(),
        )?;
        if any_prefill {
            let temp_bytes = self.thread_pool.peak_a_pack_bytes_per_worker();
            self.record_temp_buffer_bytes(temp_bytes);
        }

        for (op, (out_vec, &(_, n_i, _))) in ops.iter().zip(outs.iter_mut().zip(shapes.iter())) {
            if let Some(bias) = op.bias {
                let WeightEncoding::Dense(bias_dtype) = bias.encoding() else {
                    unreachable!();
                };
                let (mut decoded_bias, _) = self.alloc_overwrite(n_i);
                decode_slice(bias_dtype, bias.packed_bytes(), &mut decoded_bias);
                for row in out_vec.chunks_exact_mut(n_i) {
                    for (y, &b) in row.iter_mut().zip(decoded_bias.iter()) {
                        *y += b;
                    }
                }
                drop(self.buffer_pool.wrap(decoded_bias));
            }
        }

        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let mut total_macs = 0u64;
            let mut total_w_bytes = 0u64;
            let mut total_blocks = 0u64;
            let mut total_out_elems = 0u64;
            let mut total_pack_ns = 0u64;
            let mut peak_pack_bytes = 0u64;
            let role_kind = if any_prefill {
                "batch_matmul"
            } else {
                "batch_matvec"
            };
            for ((w, &(m_i, n_i, k_i)), qm) in
                weights.iter().zip(shapes.iter()).zip(q_metrics_list.iter())
            {
                let m_passes = if m_i <= 1 {
                    1u64
                } else {
                    m_i.div_ceil(engine_cpu_kernels::GEMM_MC) as u64
                };
                total_macs = total_macs.saturating_add((m_i as u64) * (n_i as u64) * (k_i as u64));
                total_w_bytes =
                    total_w_bytes.saturating_add((w.byte_len() as u64).saturating_mul(m_passes));
                total_blocks = total_blocks.saturating_add(qm.blocks_decoded);
                total_out_elems = total_out_elems.saturating_add((m_i * n_i) as u64);
                total_pack_ns = total_pack_ns.saturating_add(qm.act_pack_ns);
                peak_pack_bytes = peak_pack_bytes.max(qm.act_pack_bytes);
            }
            if peak_pack_bytes > 0 {
                p.record_substage(
                    ProfileOp::ActivationQuantPack,
                    1,
                    total_pack_ns,
                    total_out_elems,
                    peak_pack_bytes,
                );
            }
            for ((w, &(m_i, n_i, k_i)), qm) in
                weights.iter().zip(shapes.iter()).zip(q_metrics_list.iter())
            {
                let m_passes = if m_i <= 1 {
                    1u64
                } else {
                    m_i.div_ceil(engine_cpu_kernels::GEMM_MC) as u64
                };
                let macs = (m_i as u64) * (n_i as u64) * (k_i as u64);
                let wb = (w.byte_len() as u64).saturating_mul(m_passes);
                let share_ns = if total_macs > 0 {
                    ((inclusive_ns as u128) * (macs as u128) / (total_macs as u128)) as u64
                } else {
                    0
                };
                p.record_encoding(
                    role_kind,
                    w.encoding(),
                    share_ns,
                    qm.decode_ns,
                    0,
                    qm.blocks_decoded,
                    wb,
                    macs,
                );
            }
            if total_blocks > 0 {
                p.record_substage(
                    ProfileOp::QuantizedBlockDecode,
                    total_blocks,
                    0,
                    total_macs,
                    total_w_bytes,
                );
            }
            if sync_ns > 0 {
                p.record_substage(ProfileOp::ThreadPoolSync, 1, sync_ns, total_out_elems, 0);
            }
            p.record_op(
                ProfileOp::GroupedLinearProjection,
                inclusive_ns,
                0,
                alloc_ns,
                alloc_count,
                alloc_bytes,
                total_macs,
                total_w_bytes,
            );
        }

        let tensors = outs
            .into_iter()
            .zip(shapes)
            .map(|(data, (m_i, n_i, _))| self.wrap_tensor(vec![m_i, n_i], data))
            .collect();
        Ok(tensors)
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
        let end_pos =
            start_pos
                .checked_add(seq_len)
                .ok_or_else(|| BackendError::InvalidArgument {
                    op: "rope_split_half",
                    message: format!(
                        "start_pos ({start_pos}) + seq_len ({seq_len}) overflows usize"
                    ),
                })?;
        let (inv_freq, cached_trig) = self.get_or_extend_rope_table(theta, head_dim, end_pos);
        let t_alloc = profiler.map(|_| Instant::now());
        let (mut out, alloc_fresh) = self.alloc_overwrite(input.data.len());
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let max_workers = if seq_len <= 1 {
            self.decode_threads
        } else {
            self.prefill_threads
        };
        let sync_ns = self.dispatcher.rope_parallel(
            &self.thread_pool,
            max_workers,
            input,
            &inv_freq,
            cached_trig,
            seq_len,
            num_heads,
            head_dim,
            start_pos,
            &mut out,
            profiler.is_some(),
        )?;
        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let alloc_count = u64::from(alloc_fresh);
            let alloc_bytes = if alloc_fresh {
                (out.len() * 4) as u64
            } else {
                0
            };
            if sync_ns > 0 {
                p.record_substage(ProfileOp::ThreadPoolSync, 1, sync_ns, out.len() as u64, 0);
            }
            p.record_op(
                ProfileOp::RopeSplitHalf,
                inclusive_ns,
                0,
                alloc_ns,
                alloc_count,
                alloc_bytes,
                out.len() as u64,
                (out.len() * 4) as u64,
            );
        }
        Ok(self.wrap_tensor(input.shape.clone(), out))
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
        let t_alloc = profiler.map(|_| Instant::now());
        let (mut out, alloc_fresh) = self.alloc_overwrite(q.data.len());
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);

        let max_workers = if self.dispatcher.mode() == CpuExecutionMode::ScalarReference {
            1
        } else if seq_len <= 1 {
            self.decode_threads
        } else {
            self.prefill_threads
        }
        .min(self.thread_pool.worker_count());

        let (stage_ns, sync_ns) = kvcache::execute_uncached_causal_gqa(
            q,
            k,
            v,
            seq_len,
            q_heads,
            kv_heads,
            head_dim,
            scale,
            self.effective_kv_cache_layout(),
            self.config.attention_algorithm,
            self.config.attention_tile_size,
            &self.dispatcher,
            &self.thread_pool,
            max_workers,
            profiler.is_some(),
            &mut out,
        )?;
        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let [qk_ns, sm_ns, pv_ns] = stage_ns;
            if qk_ns > 0 || sm_ns > 0 || pv_ns > 0 {
                let stage_calls = (q_heads * seq_len) as u64;
                let total_score_elems = (q_heads * seq_len * (seq_len + 1) / 2) as u64;
                let total_kv_bytes = total_score_elems * (head_dim as u64) * 4 * 2;
                p.record_substage(
                    ProfileOp::AttentionQkScores,
                    stage_calls,
                    qk_ns,
                    total_score_elems * (head_dim as u64),
                    total_kv_bytes / 2,
                );
                p.record_substage(
                    ProfileOp::AttentionSoftmax,
                    stage_calls,
                    sm_ns,
                    total_score_elems,
                    0,
                );
                p.record_substage(
                    ProfileOp::AttentionPvAccum,
                    stage_calls,
                    pv_ns,
                    total_score_elems * (head_dim as u64),
                    total_kv_bytes / 2,
                );
            }
            if sync_ns > 0 {
                p.record_substage(
                    ProfileOp::ThreadPoolSync,
                    1,
                    sync_ns,
                    q.data.len() as u64,
                    0,
                );
            }
            let child_ns = qk_ns + sm_ns + pv_ns;
            p.record_op(
                ProfileOp::CausalGqa,
                inclusive_ns,
                child_ns,
                alloc_ns,
                u64::from(alloc_fresh),
                if alloc_fresh {
                    (q.data.len() * 4) as u64
                } else {
                    0
                },
                q.data.len() as u64,
                ((q.data.len() + seq_len) * 4) as u64,
            );
        }
        Ok(self.wrap_tensor(q.shape.clone(), out))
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
        let (mut data, alloc_fresh) = self.alloc_overwrite(a.data.len());
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let max_workers = if a.shape.first().copied().unwrap_or(1) <= 1 {
            self.decode_threads
        } else {
            self.prefill_threads
        };
        let sync_ns = self.dispatcher.add_parallel(
            &self.thread_pool,
            max_workers,
            a,
            b,
            &mut data,
            profiler.is_some(),
        )?;
        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let elem_bytes = (data.len() * 4) as u64;
            if sync_ns > 0 {
                p.record_substage(ProfileOp::ThreadPoolSync, 1, sync_ns, data.len() as u64, 0);
            }
            p.record_op(
                ProfileOp::ResidualAdd,
                inclusive_ns,
                0,
                alloc_ns,
                u64::from(alloc_fresh),
                if alloc_fresh { elem_bytes } else { 0 },
                data.len() as u64,
                elem_bytes * 3,
            );
        }
        Ok(self.wrap_tensor(a.shape.clone(), data))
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
        let (mut data, alloc_fresh) = self.alloc_overwrite(gate.data.len());
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let rows = gate.shape.first().copied().unwrap_or(1);
        let max_workers = if rows <= 1 {
            self.decode_threads
        } else {
            self.prefill_threads
        };
        let sync_ns = self.dispatcher.swiglu_parallel(
            &self.thread_pool,
            max_workers,
            gate,
            up,
            rows,
            &mut data,
            profiler.is_some(),
        )?;
        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let elem_bytes = (data.len() * 4) as u64;
            if sync_ns > 0 {
                p.record_substage(ProfileOp::ThreadPoolSync, 1, sync_ns, data.len() as u64, 0);
            }
            p.record_op(
                ProfileOp::Swiglu,
                inclusive_ns,
                0,
                alloc_ns,
                u64::from(alloc_fresh),
                if alloc_fresh { elem_bytes } else { 0 },
                data.len() as u64,
                elem_bytes * 3,
            );
        }
        Ok(self.wrap_tensor(gate.shape.clone(), data))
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
        let (mut data, alloc_fresh) = self.alloc_overwrite(*cols);
        data.copy_from_slice(&input.data[start..start + *cols]);
        if let Some(p) = profiler {
            let ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let bytes = (data.len() * 4) as u64;
            p.record_op(
                ProfileOp::SliceLastRow,
                ns,
                0,
                ns,
                u64::from(alloc_fresh),
                if alloc_fresh { bytes } else { 0 },
                data.len() as u64,
                bytes,
            );
        }
        Ok(self.wrap_tensor(vec![1, *cols], data))
    }

    fn zeros(&self, shape: Vec<usize>) -> Result<Self::Tensor> {
        let total = checked_numel(&shape, "zeros")?;
        let (buf, _fresh) = self.buffer_pool.checkout_zeroed(total);
        Ok(self.wrap_tensor(shape, buf))
    }

    fn gather_rows(&self, input: &Self::Tensor, row_indices: &[usize]) -> Result<Self::Tensor> {
        let [rows, width] = input.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "gather_rows",
                message: format!(
                    "expected rank-2 tensor [rows, width], got {:?}",
                    input.shape
                ),
            });
        };
        let (rows, width) = (*rows, *width);
        if row_indices.is_empty() {
            return Err(BackendError::InvalidArgument {
                op: "gather_rows",
                message: "row_indices must be non-empty".into(),
            });
        }
        for &idx in row_indices {
            if idx >= rows {
                return Err(BackendError::InvalidArgument {
                    op: "gather_rows",
                    message: format!("row index {idx} out of bounds for {rows} rows"),
                });
            }
        }
        // Zero-copy fast path when gathering all rows in identity order (including
        // every single-token decode step: rows == 1, row_indices == &[0]).
        if row_indices.len() == rows && row_indices.iter().enumerate().all(|(i, &r)| i == r) {
            return Ok(input.clone());
        }
        let total =
            row_indices
                .len()
                .checked_mul(width)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op: "gather_rows",
                    message: "gathered tensor element count overflow".into(),
                })?;
        let (mut out, _fresh) = self.alloc_overwrite(total);
        let src = input.as_slice();
        for (dst_idx, &src_row) in row_indices.iter().enumerate() {
            let s0 = src_row * width;
            let d0 = dst_idx * width;
            out[d0..d0 + width].copy_from_slice(&src[s0..s0 + width]);
        }
        Ok(self.wrap_tensor(vec![row_indices.len(), width], out))
    }

    fn scatter_add_weighted_rows(
        &self,
        dst: &mut Self::Tensor,
        src: &Self::Tensor,
        row_indices: &[usize],
        weights: &[f32],
    ) -> Result<()> {
        let [dst_rows, width] = dst.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "scatter_add_weighted_rows",
                message: format!(
                    "expected rank-2 destination [rows, width], got {:?}",
                    dst.shape
                ),
            });
        };
        let [src_rows, src_width] = src.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "scatter_add_weighted_rows",
                message: format!("expected rank-2 source [m, width], got {:?}", src.shape),
            });
        };
        let (dst_rows, width, src_rows) = (*dst_rows, *width, *src_rows);
        if *src_width != width {
            return Err(BackendError::ShapeMismatch {
                op: "scatter_add_weighted_rows",
                message: format!("width mismatch: dst width {width}, src width {src_width}"),
            });
        }
        if row_indices.len() != src_rows || weights.len() != src_rows {
            return Err(BackendError::InvalidArgument {
                op: "scatter_add_weighted_rows",
                message: format!(
                    "row_indices ({}) and weights ({}) must match src rows ({src_rows})",
                    row_indices.len(),
                    weights.len()
                ),
            });
        }
        for (&idx, &w) in row_indices.iter().zip(weights.iter()) {
            if idx >= dst_rows {
                return Err(BackendError::InvalidArgument {
                    op: "scatter_add_weighted_rows",
                    message: format!("row index {idx} out of bounds for {dst_rows} rows"),
                });
            }
            if !w.is_finite() {
                return Err(BackendError::InvalidArgument {
                    op: "scatter_add_weighted_rows",
                    message: format!("non-finite routing weight {w}"),
                });
            }
        }
        let dst_slice = if let Some(pooled) = Arc::get_mut(&mut dst.data) {
            pooled.as_mut_slice()
        } else {
            let (mut copy, _fresh) = self.alloc_overwrite(dst.data.len());
            copy.copy_from_slice(dst.as_slice());
            dst.data = self.buffer_pool.wrap(copy);
            Arc::get_mut(&mut dst.data)
                .expect("freshly wrapped buffer is uniquely owned")
                .as_mut_slice()
        };
        let src_slice = src.as_slice();
        for (src_idx, (&dst_row, &weight)) in row_indices.iter().zip(weights.iter()).enumerate() {
            let s = &src_slice[src_idx * width..(src_idx + 1) * width];
            let d = &mut dst_slice[dst_row * width..(dst_row + 1) * width];
            for (dv, &sv) in d.iter_mut().zip(s.iter()) {
                *dv += weight * sv;
            }
        }
        Ok(())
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

    fn upload_shared_weight(
        &self,
        encoding: WeightEncoding,
        shape: Vec<usize>,
        payload_bytes: SharedWeightBytes,
    ) -> Result<Self::Weight> {
        self.inner
            .upload_shared_weight(encoding, shape, payload_bytes)
    }

    fn supports_zero_copy_shared_weights(&self) -> bool {
        self.inner.supports_zero_copy_shared_weights()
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

    fn linear_exact(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        bias: Option<&Self::Weight>,
    ) -> Result<Self::Tensor> {
        self.inner.linear_exact(input, weight, bias)
    }

    fn linear_grouped(
        &self,
        input: &Self::Tensor,
        projections: &[LinearProjection<'_, Self::Weight>],
    ) -> Result<Vec<Self::Tensor>> {
        self.inner.linear_grouped(input, projections)
    }

    fn linear_batch(
        &self,
        ops: &[BatchLinearOp<'_, Self::Tensor, Self::Weight>],
    ) -> Result<Vec<Self::Tensor>> {
        self.inner.linear_batch(ops)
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

    fn zeros(&self, shape: Vec<usize>) -> Result<Self::Tensor> {
        self.inner.zeros(shape)
    }

    fn gather_rows(&self, input: &Self::Tensor, row_indices: &[usize]) -> Result<Self::Tensor> {
        self.inner.gather_rows(input, row_indices)
    }

    fn scatter_add_weighted_rows(
        &self,
        dst: &mut Self::Tensor,
        src: &Self::Tensor,
        row_indices: &[usize],
        weights: &[f32],
    ) -> Result<()> {
        self.inner
            .scatter_add_weighted_rows(dst, src, row_indices, weights)
    }
}

fn compute_rope_inv_freq(theta: f32, head_dim: usize) -> Arc<[f32]> {
    let half = head_dim / 2;
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        inv_freq.push(1.0f32 / theta.powf((2 * i) as f32 / (head_dim as f32)));
    }
    Arc::from(inv_freq)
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
