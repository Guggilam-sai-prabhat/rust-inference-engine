//! Encoding-aware, operation-aware, and workload-aware CPU kernel dispatch
//! (`#![forbid(unsafe_code)]`).
//!
//! Uses runtime CPU feature detection (`CpuCapabilities::detect()`) together with
//! zero-sized capability proof tokens from `engine-cpu-kernels` and the reusable
//! [`CpuThreadPool`] to dispatch dense and quantized `ExactFp32Simd` kernels across
//! independent output regions while preserving explicit `ScalarReference` and
//! single-threaded optimized reference execution.

use crate::buffer_pool::BufferPoolStats;
use crate::features::{CpuCapabilities, SimdTier};
use crate::kvcache::{CpuAttentionAlgorithm, CpuKvCacheLayout};
use crate::quant::{self, QuantKernelMetrics};
use crate::thread_pool::{
    partition_range, CpuThreadPool, ThreadCount, ThreadPoolStats, MAX_RETAINED_WORKER_OUT_FLOATS,
};
use crate::{CpuTensor, CpuWeight};
use engine_backend::{BackendError, BlockEncoding, Result, WeightEncoding};
use engine_cpu_kernels::{
    pack_activation_panel, Avx2FmaF16cToken, Avx2FmaToken, NeonToken, PackedActivationStrip,
    PackedQ8KActivations, PackedQ8_0Activations, GEMM_KC, GEMM_MC, GEMM_NC,
    MAX_TEMP_ACT_QUANT_BYTES,
};
use engine_tensor::quant::{
    decode_q2_k_block, decode_q3_k_block, decode_q4_0_block, decode_q4_1_block, decode_q4_k_block,
    decode_q5_0_block, decode_q5_1_block, decode_q5_k_block, decode_q6_k_block, decode_q8_0_block,
};
use engine_tensor::{bf16_bits_to_f32, f16_bits_to_f32, DType};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Precomputed `(cos_table, sin_table, cached_positions)` snapshot for RoPE.
pub(crate) type RopeTrigSnapshot = (Arc<Vec<f32>>, Arc<Vec<f32>>, usize);

/// Minimum output-row width above which a `matvec` is classified as a large
/// vocabulary output projection (`output.weight`) with DRAM-streaming alignment.
pub(crate) const VOCAB_PROJ_MIN_ROWS: usize = 16_384;

/// Minimum MACs (`N * K`) required before parallelizing a single-token `matvec`
/// so thread-pool synchronization never dominates small matrices.
const MATVEC_MIN_PARALLEL_MACS: usize = 65_536;

/// Minimum MACs (`M * N * K`) required before parallelizing a prefill `matmul`.
const MATMUL_MIN_PARALLEL_MACS: usize = 131_072;

/// Minimum row count before considering parallel prefill elementwise dispatch.
const ELEM_MIN_PARALLEL_ROWS: usize = 16;

/// Minimum total elements for parallel RMSNorm / RoPE prefill dispatch
/// (empirically tuned: AVX2 RMSNorm/RoPE process 2.5–3.7 Gelem/s on 1 core,
/// so tensors < 131,072 elements take < 45 us and lose to a 4T barrier).
const ELEM_NORM_ROPE_MIN_PARALLEL_ELEMS: usize = 131_072;

/// Minimum total elements for parallel SwiGLU prefill dispatch (exp/div compute-heavy;
/// empirically 2.28x faster at 4T on 34x1536 = 52,224 elements).
const ELEM_SWIGLU_MIN_PARALLEL_ELEMS: usize = 24_576;

/// Minimum total elements for parallel residual add dispatch (memory-bandwidth bound;
/// empirically 1T beats 4T on 34x2048 = 69,632 elements).
const ELEM_ADD_MIN_PARALLEL_ELEMS: usize = 262_144;

/// Maximum input strip byte footprint for eager shared `PackedActivationStrip`
/// prepacking across grouped projections (`128 KiB`, half of per-core 256 KiB L2).
/// Larger strips keep per-worker L1/L2 `kc=256` packing hot in private caches.
const GROUPED_SHARED_PREPACK_MAX_BYTES: usize = 128 * 1024;

/// Workload class used by the parallel dispatcher to select task granularity
/// and thread counts separately for decode, large vocab heads, and prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParallelWorkload {
    /// Single-token incremental layer projection (`M = 1`, `N < 16_384`).
    SingleTokenDecode,
    /// Large vocabulary output projection (`output.weight`, `N >= 16_384`).
    VocabProjection,
    /// Multi-token prompt prefill projection (`M > 1`).
    PromptPrefill,
}

/// Scheduling strategy selected by the cost-aware grouped projection planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupedScheduleStrategy {
    /// Execute projections sequentially on the calling thread without waking the pool.
    DirectSerial,
    /// Dispatch each projection through its own independent parallel kernel path.
    IndependentParallel,
    /// Merge all projections into one cost-weighted dynamic tile queue on the pool.
    GroupedDynamic,
}

/// Estimate relative computational cost per output row for workload-aware tile
/// sizing across mixed dense and quantized weight encodings.
#[inline]
pub fn estimate_row_compute_cost(
    encoding: WeightEncoding,
    k: usize,
    m: usize,
    simd_tier: SimdTier,
    int_dot_active: bool,
) -> u64 {
    let per_elem_weight: u64 = match (simd_tier, int_dot_active, encoding) {
        (SimdTier::Scalar, _, WeightEncoding::Dense(_)) => 16,
        (SimdTier::Scalar, _, WeightEncoding::Block(BlockEncoding::Q8_0)) => 24,
        (SimdTier::Scalar, _, WeightEncoding::Block(BlockEncoding::Q4_0 | BlockEncoding::Q4_1)) => {
            28
        }
        (SimdTier::Scalar, _, WeightEncoding::Block(BlockEncoding::Q5_0 | BlockEncoding::Q5_1)) => {
            32
        }
        (SimdTier::Scalar, _, WeightEncoding::Block(BlockEncoding::Q4_K)) => 36,
        (SimdTier::Scalar, _, WeightEncoding::Block(BlockEncoding::Q5_K | BlockEncoding::Q6_K)) => {
            42
        }
        (SimdTier::Scalar, _, WeightEncoding::Block(BlockEncoding::Q2_K | BlockEncoding::Q3_K)) => {
            48
        }
        (_, true, WeightEncoding::Block(BlockEncoding::Q4_0 | BlockEncoding::Q4_1)) => 6,
        (_, true, WeightEncoding::Block(BlockEncoding::Q8_0)) => 6,
        (_, true, WeightEncoding::Block(BlockEncoding::Q4_K)) => 7,
        (_, true, WeightEncoding::Block(BlockEncoding::Q5_0 | BlockEncoding::Q5_1)) => 8,
        (_, true, WeightEncoding::Block(BlockEncoding::Q5_K | BlockEncoding::Q6_K)) => 9,
        (_, true, WeightEncoding::Block(BlockEncoding::Q2_K | BlockEncoding::Q3_K)) => 10,
        (_, _, WeightEncoding::Dense(DType::BF16)) => 7,
        (_, _, WeightEncoding::Dense(DType::F32)) => 8,
        (_, _, WeightEncoding::Dense(DType::F16)) => 9,
        (_, _, WeightEncoding::Dense(_)) => 10,
        (_, _, WeightEncoding::Block(BlockEncoding::Q8_0)) => 10,
        (_, _, WeightEncoding::Block(BlockEncoding::Q4_0 | BlockEncoding::Q4_1)) => 16,
        (_, _, WeightEncoding::Block(BlockEncoding::Q6_K)) => 18,
        (_, _, WeightEncoding::Block(BlockEncoding::Q4_K)) => 20,
        (_, _, WeightEncoding::Block(BlockEncoding::Q5_0 | BlockEncoding::Q5_1)) => 22,
        (_, _, WeightEncoding::Block(BlockEncoding::Q5_K)) => 24,
        (_, _, WeightEncoding::Block(BlockEncoding::Q3_K)) => 26,
        (_, _, WeightEncoding::Block(BlockEncoding::Q2_K)) => 28,
    };
    (k.max(1) as u64)
        .saturating_mul(m.max(1) as u64)
        .saturating_mul(per_elem_weight)
}

/// Cost-aware choice between direct serial execution, independent parallel
/// projection dispatch, and unified dynamic grouped scheduling.
pub fn choose_grouped_strategy(
    encodings_and_rows: &[(WeightEncoding, usize)],
    m: usize,
    k: usize,
    max_workers: usize,
    simd_tier: SimdTier,
    int_dot_active: bool,
    grouped_enabled: bool,
) -> GroupedScheduleStrategy {
    if encodings_and_rows.is_empty() || m == 0 || k == 0 {
        return GroupedScheduleStrategy::DirectSerial;
    }
    let total_rows: usize = encodings_and_rows
        .iter()
        .fold(0usize, |acc, &(_, n)| acc.saturating_add(n));
    if max_workers <= 1 || total_rows == 0 {
        return GroupedScheduleStrategy::DirectSerial;
    }
    let total_cost: u64 = encodings_and_rows.iter().fold(0u64, |acc, &(enc, n_p)| {
        acc.saturating_add((n_p as u64).saturating_mul(estimate_row_compute_cost(
            enc,
            k,
            m,
            simd_tier,
            int_dot_active,
        )))
    });
    let min_parallel_cost: u64 = if m == 1 {
        (MATVEC_MIN_PARALLEL_MACS as u64) * 8
    } else {
        (MATMUL_MIN_PARALLEL_MACS as u64) * 8
    };
    if total_cost < min_parallel_cost || (m == 1 && total_rows < 16) {
        return GroupedScheduleStrategy::DirectSerial;
    }
    if !grouped_enabled || encodings_and_rows.len() <= 1 {
        return GroupedScheduleStrategy::IndependentParallel;
    }
    // Very wide output heads (e.g. multiple vocabulary projections) exceed
    // grouped scratch efficiency; execute independently so each projection
    // streams with dedicated DRAM alignment.
    let all_vocab_scale = encodings_and_rows
        .iter()
        .all(|&(_, n_p)| n_p >= VOCAB_PROJ_MIN_ROWS);
    if all_vocab_scale && m == 1 {
        return GroupedScheduleStrategy::IndependentParallel;
    }
    GroupedScheduleStrategy::GroupedDynamic
}

/// Build cost-weighted, projection-boundary-preserving, `NR`-aligned tiles
/// `(proj_idx, row_start, row_end)` across heterogeneous projections.
pub(crate) fn build_cost_weighted_tiles(
    proj_rows_and_cost: &[(usize, u64)],
    workers: usize,
    is_smt: bool,
    is_matmul: bool,
) -> Vec<(usize, usize, usize)> {
    let total_cost: u64 = proj_rows_and_cost.iter().fold(0u64, |acc, &(n_p, rc)| {
        acc.saturating_add((n_p as u64).saturating_mul(rc.max(1)))
    });
    if total_cost == 0 {
        return Vec::new();
    }
    let target_tiles: usize = if is_matmul || is_smt {
        (workers.saturating_mul(6)).clamp(16, 96)
    } else {
        (workers.saturating_mul(4)).clamp(8, 64)
    };
    let target_tile_cost = (total_cost / (target_tiles as u64)).max(1);
    let mut tiles = Vec::with_capacity(target_tiles + proj_rows_and_cost.len());
    for (p_idx, &(n_p, row_cost)) in proj_rows_and_cost.iter().enumerate() {
        if n_p == 0 {
            continue;
        }
        let align = if is_matmul {
            if n_p >= 16 {
                16
            } else if n_p >= 2 {
                2
            } else {
                1
            }
        } else if n_p >= 16 {
            16
        } else if n_p >= 4 {
            4
        } else {
            1
        };
        let raw_rows = (target_tile_cost / row_cost.max(1)) as usize;
        let step = raw_rows
            .max(align)
            .div_ceil(align)
            .saturating_mul(align)
            .min(n_p)
            .max(1);
        let mut r0 = 0usize;
        while r0 < n_p {
            let r1 = (r0 + step).min(n_p);
            tiles.push((p_idx, r0, r1));
            r0 = r1;
        }
    }
    tiles
}

/// Partition axis chosen for a parallel `matmul`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MatmulPartitionAxis {
    Serial,
    PartitionN,
    PartitionM,
}

/// Select `(workload_class, active_workers, row_align)` for a `matvec` (`[1, k] * [n, k]^T`).
pub(crate) fn plan_matvec_workers(
    encoding: WeightEncoding,
    n: usize,
    k: usize,
    max_workers: usize,
) -> (ParallelWorkload, usize, usize) {
    let workload = if n >= VOCAB_PROJ_MIN_ROWS {
        ParallelWorkload::VocabProjection
    } else {
        ParallelWorkload::SingleTokenDecode
    };
    if max_workers <= 1 || n == 0 || k == 0 {
        return (workload, 1, 1);
    }

    let macs = n.saturating_mul(k);
    match workload {
        ParallelWorkload::VocabProjection => {
            let align = if n >= max_workers * 64 { 64 } else { 16 };
            let active = max_workers.min((n / align).max(1));
            (workload, active, align)
        }
        ParallelWorkload::SingleTokenDecode => {
            if macs < MATVEC_MIN_PARALLEL_MACS || n < 16 {
                return (workload, 1, 1);
            }
            // Bit-unpacked 4/5/6-bit encodings have ~2x higher compute-per-MAC
            // than dense or Q8_0, justifying parallel dispatch at smaller shapes.
            let min_macs_per_worker = match encoding {
                WeightEncoding::Dense(_) | WeightEncoding::Block(BlockEncoding::Q8_0) => 49_152,
                WeightEncoding::Block(_) => 32_768,
            };
            let by_macs = (macs / min_macs_per_worker).max(1);
            let by_rows = (n / 16).max(1);
            let active = max_workers.min(by_macs).min(by_rows);
            let align = if n >= active * 16 { 16 } else { 4 };
            (workload, active, align)
        }
        ParallelWorkload::PromptPrefill => unreachable!(),
    }
}

/// Select `(axis, active_workers, align)` for a `matmul` (`[m, k] * [n, k]^T`).
pub(crate) fn plan_matmul_workers(
    m: usize,
    n: usize,
    k: usize,
    max_workers: usize,
) -> (MatmulPartitionAxis, usize, usize) {
    if max_workers <= 1 || m == 0 || n == 0 || k == 0 {
        return (MatmulPartitionAxis::Serial, 1, 1);
    }
    let macs = m.saturating_mul(n).saturating_mul(k);
    if macs < MATMUL_MIN_PARALLEL_MACS {
        return (MatmulPartitionAxis::Serial, 1, 1);
    }
    let by_macs = (macs / MATMUL_MIN_PARALLEL_MACS).max(1);
    let desired = max_workers.min(by_macs);
    if desired <= 1 {
        return (MatmulPartitionAxis::Serial, 1, 1);
    }

    // Primary path: partition independent output columns `N` (aligned to 16 or 2
    // to match NR=2 micro-kernel pairs and cache lines).
    if n >= desired * 2 {
        let align = if n >= desired * 16 { 16 } else { 2 };
        let active = desired.min((n / align).max(1));
        if active >= 2 {
            return (MatmulPartitionAxis::PartitionN, active, align);
        }
    }

    // Fallback for narrow-N, tall-M matrices: partition independent token rows `M`.
    if m >= 2 {
        let align = if m >= desired * GEMM_MC {
            GEMM_MC
        } else if m >= desired * 6 {
            6
        } else {
            1
        };
        let active = desired.min((m / align).max(1));
        if active >= 2 {
            return (MatmulPartitionAxis::PartitionM, active, align);
        }
    }

    (MatmulPartitionAxis::Serial, 1, 1)
}

/// Explicit execution mode controlling CPU kernel dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CpuExecutionMode {
    /// Automatically select the highest supported exact FP32 SIMD kernel tier via
    /// runtime CPU feature detection, falling back cleanly to scalar kernels
    /// on unsupported hardware or unspecialized encodings.
    ///
    /// Never automatically enables approximate integer dot products (`FastIntDotSimd`).
    #[default]
    Auto,
    /// Force the exact `#![forbid(unsafe_code)]` scalar reference implementation
    /// (`SimdTier::Scalar`) for all dense and quantized operators.
    ScalarReference,
    /// Explicitly request optimized `ExactFp32Simd` execution (with safe
    /// per-operator fallback to scalar where hardware lacks SIMD).
    Optimized,
    /// Explicitly opt-in native integer SIMD dot product execution using
    /// temporary quantized `Q8_0`/`Q8_K` activations on quantized weights
    /// (`--cpu-mode int-dot`), preserving exact FP32 computation for dense
    /// weights, RMSNorm, RoPE, attention, SwiGLU, KV cache, and MoE routers.
    FastIntDotSimd,
}

impl CpuExecutionMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ScalarReference => "scalar",
            Self::Optimized => "optimized",
            Self::FastIntDotSimd => "int-dot",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(Self::Auto),
            "scalar" | "scalar-ref" | "reference" => Some(Self::ScalarReference),
            "optimized" | "opt" | "simd" | "fp32-simd" | "exact-simd" => Some(Self::Optimized),
            "int-dot" | "fast-int-dot" | "fast_int_dot" | "intdot" => Some(Self::FastIntDotSimd),
            _ => None,
        }
    }
}

impl fmt::Display for CpuExecutionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Human- and machine-readable summary of active CPU features, selected
/// execution tier, worker pool configuration, per-encoding kernel implementations,
/// and auxiliary memory residency.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuKernelReport {
    pub execution_mode: CpuExecutionMode,
    pub capabilities: CpuCapabilities,
    pub active_tier: SimdTier,
    /// Requested thread configuration (`auto` or explicit fixed count).
    pub configured_threads: ThreadCount,
    /// Actual total worker count in the reusable CPU pool (including calling thread).
    pub worker_count: usize,
    /// Persistent OS background threads spawned (`worker_count - 1`).
    pub background_threads: usize,
    /// Active thread cap for incremental single-token decode and vocab projection.
    pub decode_threads: usize,
    /// Active thread cap for multi-token prompt prefill.
    pub prefill_threads: usize,
    pub dense_matvec: [(DType, &'static str); 3],
    pub dense_matmul: [(DType, &'static str); 3],
    pub quant_matvec: [(BlockEncoding, &'static str); 10],
    pub quant_matmul: [(BlockEncoding, &'static str); 10],
    /// Selected integer SIMD dot-product kernel names (when `int-dot` mode is supported).
    pub quant_int_dot_matvec: [(BlockEncoding, &'static str); 10],
    pub quant_int_dot_matmul: [(BlockEncoding, &'static str); 10],
    /// True when `FastIntDotSimd` is requested AND active on this CPU tier.
    pub int_dot_active: bool,
    /// True when unsupported `FastIntDotSimd` requests fail instead of falling back to exact SIMD.
    pub strict_int_dot_policy: bool,
    /// Quantized block encodings with native integer SIMD kernels on this backend's active tier.
    pub supported_int_dot_encodings: &'static [BlockEncoding],
    /// Selected elementwise kernel names (`rms_norm` for F32/F16/BF16, `swiglu`, `rope`, `add`).
    pub rms_norm_kernels: [(DType, &'static str); 3],
    pub swiglu_kernel: &'static str,
    pub rope_kernel: &'static str,
    pub add_kernel: &'static str,
    /// Selected private CPU KV cache layout (`head-major` vs `token-major`).
    pub kv_cache_layout: CpuKvCacheLayout,
    /// Configured CPU attention algorithm policy (`auto`, `scalar-baseline`, `simd-standard`, `simd-tiled`).
    pub attention_algorithm: CpuAttentionAlgorithm,
    /// Configured KV tile size `BC` for online tiled softmax attention.
    pub attention_tile_size: usize,
    /// Whether grouped independent linear projections (`Q/K/V`, `Gate/Up`) are enabled.
    pub grouped_projections_enabled: bool,
    /// Additional memory used for transformed/repacked weights (always 0;
    /// canonical packed RIF 1.1 weights are consumed directly in-place).
    pub transformed_weight_bytes: u64,
    /// Peak per-worker activation packing buffer memory (`A_pack`, bounded `<= 66 KiB`).
    pub peak_temp_buffer_bytes: u64,
    /// Peak temporary quantized activation packing buffer memory (`Q8_0`/`Q8_K` blocks).
    pub peak_temp_act_quant_bytes: u64,
    /// Aggregate peak per-worker scratch memory across all workers (`a_pack` +
    /// private output/attention scratch).
    pub peak_worker_scratch_bytes: u64,
    /// Aggregate peak attention score scratch memory across all workers.
    pub peak_attention_scratch_bytes: u64,
    /// Bytes currently retained in bounded per-backend RoPE `(cos, sin)` tables.
    pub rope_table_bytes: u64,
    /// Currently retained activation buffer pool memory.
    pub buffer_pool_retained_bytes: u64,
    /// Peak activation buffer pool memory.
    pub buffer_pool_peak_bytes: u64,
    /// Cumulative activation buffer pool reuse hits.
    pub buffer_pool_reuse_hits: u64,
    /// Cumulative activation buffer pool fresh heap allocation misses.
    pub buffer_pool_alloc_misses: u64,
    /// Cumulative number of parallel multi-worker dispatches executed.
    pub parallel_dispatches: u64,
    /// Cumulative number of inline single-threaded executions.
    pub serial_executions: u64,
    /// Observable operator-level kernel dispatch counters.
    pub dense_exact_calls: u64,
    pub quant_scalar_calls: u64,
    pub quant_exact_simd_calls: u64,
    pub quant_int_dot_calls: u64,
    pub int_dot_fallback_to_exact_calls: u64,
    pub activation_pack_calls: u64,
    pub activation_pack_reuses: u64,
}

impl CpuKernelReport {
    pub fn dense_matvec_kernel(&self, dtype: DType) -> &'static str {
        self.dense_matvec
            .iter()
            .find(|(d, _)| *d == dtype)
            .map_or("scalar-ref", |(_, name)| *name)
    }

    pub fn dense_matmul_kernel(&self, dtype: DType) -> &'static str {
        self.dense_matmul
            .iter()
            .find(|(d, _)| *d == dtype)
            .map_or("scalar-ref", |(_, name)| *name)
    }

    pub fn quant_matvec_kernel(&self, encoding: BlockEncoding) -> &'static str {
        self.quant_matvec
            .iter()
            .find(|(e, _)| *e == encoding)
            .map_or("scalar-ref", |(_, name)| *name)
    }

    pub fn quant_matmul_kernel(&self, encoding: BlockEncoding) -> &'static str {
        self.quant_matmul
            .iter()
            .find(|(e, _)| *e == encoding)
            .map_or("scalar-ref", |(_, name)| *name)
    }

    pub fn quant_int_dot_matvec_kernel(&self, encoding: BlockEncoding) -> &'static str {
        self.quant_int_dot_matvec
            .iter()
            .find(|(e, _)| *e == encoding)
            .map_or("unsupported", |(_, name)| *name)
    }

    pub fn quant_int_dot_matmul_kernel(&self, encoding: BlockEncoding) -> &'static str {
        self.quant_int_dot_matmul
            .iter()
            .find(|(e, _)| *e == encoding)
            .map_or("unsupported", |(_, name)| *name)
    }
}

/// Low-overhead per-backend kernel dispatch and activation packing reuse counters.
#[derive(Debug, Default)]
pub(crate) struct DispatchCounters {
    pub dense_exact_calls: AtomicU64,
    pub quant_scalar_calls: AtomicU64,
    pub quant_exact_simd_calls: AtomicU64,
    pub quant_int_dot_calls: AtomicU64,
    pub int_dot_fallback_to_exact_calls: AtomicU64,
    pub activation_pack_calls: AtomicU64,
    pub activation_pack_reuses: AtomicU64,
    pub peak_temp_act_quant_bytes: AtomicU64,
}

/// Execution-scoped temporary packed activations shared read-only across workers
/// and compatible same-input grouped projections (`Q/K/V`, `Gate/Up`, MoE experts)
/// strictly for the lifetime of a single operator call.
#[derive(Debug, Clone)]
pub(crate) struct SharedPackedActivations {
    pub q8_0: Option<Arc<PackedQ8_0Activations>>,
    pub q8_k: Option<Arc<PackedQ8KActivations>>,
    pub pack_ns: u64,
    pub packed_bytes: u64,
}

#[inline]
pub(crate) fn block_encoding_uses_q8_k(enc: BlockEncoding) -> bool {
    matches!(
        enc,
        BlockEncoding::Q2_K
            | BlockEncoding::Q3_K
            | BlockEncoding::Q4_K
            | BlockEncoding::Q5_K
            | BlockEncoding::Q6_K
    )
}

/// Immutable per-backend kernel dispatcher resolved once at backend creation.
#[derive(Debug, Clone)]
pub(crate) struct CpuKernelDispatcher {
    mode: CpuExecutionMode,
    strict_int_dot_policy: bool,
    max_temp_act_quant_bytes: usize,
    capabilities: CpuCapabilities,
    active_tier: SimdTier,
    avx2_fma_f16c: Option<Avx2FmaF16cToken>,
    avx2_fma: Option<Avx2FmaToken>,
    neon: Option<NeonToken>,
    counters: Arc<DispatchCounters>,
}

impl CpuKernelDispatcher {
    pub(crate) fn new(
        mode: CpuExecutionMode,
        tier_override: Option<SimdTier>,
        strict_int_dot_policy: bool,
        max_temp_act_quant_bytes: usize,
    ) -> Self {
        let mut capabilities = CpuCapabilities::detect().clone();

        let (active_tier, avx2_fma_f16c, avx2_fma, neon) = match mode {
            CpuExecutionMode::ScalarReference => (SimdTier::Scalar, None, None, None),
            CpuExecutionMode::Auto
            | CpuExecutionMode::Optimized
            | CpuExecutionMode::FastIntDotSimd => {
                let target_tier = match tier_override {
                    Some(req) => capabilities
                        .resolve_tier(req, true)
                        .unwrap_or(SimdTier::Scalar),
                    None => capabilities.best_hardware_tier,
                };
                match target_tier {
                    SimdTier::X86Avx512Vnni | SimdTier::X86Avx512 | SimdTier::X86Avx2FmaF16c => {
                        if let Some(tok) = Avx2FmaF16cToken::detect() {
                            (
                                SimdTier::X86Avx2FmaF16c,
                                Some(tok),
                                Some(tok.as_avx2_fma()),
                                None,
                            )
                        } else if let Some(tok) = Avx2FmaToken::detect() {
                            (SimdTier::X86Avx2Fma, None, Some(tok), None)
                        } else {
                            (SimdTier::Scalar, None, None, None)
                        }
                    }
                    SimdTier::X86Avx2Fma => {
                        if let Some(tok) = Avx2FmaToken::detect() {
                            (SimdTier::X86Avx2Fma, None, Some(tok), None)
                        } else {
                            (SimdTier::Scalar, None, None, None)
                        }
                    }
                    SimdTier::Aarch64NeonDotProd | SimdTier::Aarch64Neon => {
                        if let Some(tok) = NeonToken::detect() {
                            (SimdTier::Aarch64Neon, None, None, Some(tok))
                        } else {
                            (SimdTier::Scalar, None, None, None)
                        }
                    }
                    SimdTier::X86Sse42 | SimdTier::Scalar => (SimdTier::Scalar, None, None, None),
                }
            }
        };

        capabilities.active_tier = active_tier;

        Self {
            mode,
            strict_int_dot_policy,
            max_temp_act_quant_bytes: max_temp_act_quant_bytes.min(MAX_TEMP_ACT_QUANT_BYTES),
            capabilities,
            active_tier,
            avx2_fma_f16c,
            avx2_fma,
            neon,
            counters: Arc::new(DispatchCounters::default()),
        }
    }

    /// Return a shallow dispatcher clone forced onto the exact path
    /// (`FastIntDotSimd -> Optimized`, preserving `ScalarReference`) while
    /// sharing the same observable counters. Used by MoE router projections
    /// (`Backend::linear_exact`).
    pub(crate) fn exact_clone(&self) -> Self {
        let mut cloned = self.clone();
        if cloned.mode == CpuExecutionMode::FastIntDotSimd {
            cloned.mode = CpuExecutionMode::Optimized;
        }
        cloned
    }

    pub(crate) fn int_dot_active(&self) -> bool {
        self.mode == CpuExecutionMode::FastIntDotSimd && self.avx2_fma.is_some()
    }

    pub(crate) fn peak_temp_act_quant_bytes(&self) -> u64 {
        self.counters
            .peak_temp_act_quant_bytes
            .load(Ordering::Relaxed)
    }

    pub(crate) fn reset_temp_act_quant_peak(&self) {
        self.counters
            .peak_temp_act_quant_bytes
            .store(0, Ordering::Relaxed);
    }

    /// Pack temporary `Q8_0` and/or `Q8_K` activations once for a set of
    /// compatible projections sharing the exact same immutable input `x`
    /// (`[rows, k]`), tracking packing reuse and handling fallback/strict policy.
    pub(crate) fn try_pack_for_encodings(
        &self,
        op: &'static str,
        x: &[f32],
        rows: usize,
        k: usize,
        encodings: &[WeightEncoding],
        measure_time: bool,
    ) -> Result<Option<SharedPackedActivations>> {
        if self.mode != CpuExecutionMode::FastIntDotSimd || rows == 0 || k == 0 {
            return Ok(None);
        }
        let mut count_q8_0 = 0usize;
        let mut count_q8_k = 0usize;
        for &enc in encodings {
            if let WeightEncoding::Block(b) = enc {
                if block_encoding_uses_q8_k(b) {
                    count_q8_k += 1;
                } else {
                    count_q8_0 += 1;
                }
            }
        }
        if count_q8_0 == 0 && count_q8_k == 0 {
            return Ok(None);
        }

        #[cfg(target_arch = "x86_64")]
        let Some(tok) = self.avx2_fma
        else {
            if self.strict_int_dot_policy {
                return Err(BackendError::InvalidArgument {
                    op,
                    message: format!(
                        "strict int-dot policy enabled, but active CPU tier {} lacks AVX2+FMA integer dot kernels",
                        self.active_tier
                    ),
                });
            }
            self.counters
                .int_dot_fallback_to_exact_calls
                .fetch_add((count_q8_0 + count_q8_k) as u64, Ordering::Relaxed);
            return Ok(None);
        };

        #[cfg(not(target_arch = "x86_64"))]
        {
            if self.strict_int_dot_policy {
                return Err(BackendError::InvalidArgument {
                    op,
                    message: format!(
                        "strict int-dot policy enabled, but active CPU tier {} lacks native integer dot kernels",
                        self.active_tier
                    ),
                });
            }
            self.counters
                .int_dot_fallback_to_exact_calls
                .fetch_add((count_q8_0 + count_q8_k) as u64, Ordering::Relaxed);
            return Ok(None);
        }

        #[cfg(target_arch = "x86_64")]
        {
            let t0 = measure_time.then(Instant::now);
            let max_b = self.max_temp_act_quant_bytes;
            let q8_0 = if count_q8_0 > 0 {
                match engine_cpu_kernels::avx2::pack_q8_0_activations(tok, x, rows, k, max_b) {
                    Ok(p) => Some(Arc::new(p)),
                    Err(err) => {
                        if self.strict_int_dot_policy {
                            return Err(BackendError::InvalidArgument {
                                op,
                                message: format!("strict int-dot activation packing failed: {err}"),
                            });
                        }
                        self.counters
                            .int_dot_fallback_to_exact_calls
                            .fetch_add((count_q8_0 + count_q8_k) as u64, Ordering::Relaxed);
                        return Ok(None);
                    }
                }
            } else {
                None
            };
            let used_b = q8_0.as_ref().map_or(0, |p| p.byte_len());
            let q8_k = if count_q8_k > 0 {
                let rem_b = max_b.saturating_sub(used_b);
                match engine_cpu_kernels::avx2::pack_q8_k_activations(tok, x, rows, k, rem_b) {
                    Ok(p) => Some(Arc::new(p)),
                    Err(err) => {
                        if self.strict_int_dot_policy {
                            return Err(BackendError::InvalidArgument {
                                op,
                                message: format!("strict int-dot activation packing failed: {err}"),
                            });
                        }
                        self.counters
                            .int_dot_fallback_to_exact_calls
                            .fetch_add((count_q8_0 + count_q8_k) as u64, Ordering::Relaxed);
                        return Ok(None);
                    }
                }
            } else {
                None
            };

            let packed_bytes = (used_b + q8_k.as_ref().map_or(0, |p| p.byte_len())) as u64;
            let pack_ns = t0.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let packs = u64::from(q8_0.is_some()) + u64::from(q8_k.is_some());
            let reuses = (count_q8_0.saturating_sub(1) + count_q8_k.saturating_sub(1)) as u64;
            self.counters
                .activation_pack_calls
                .fetch_add(packs, Ordering::Relaxed);
            if reuses > 0 {
                self.counters
                    .activation_pack_reuses
                    .fetch_add(reuses, Ordering::Relaxed);
            }
            self.counters
                .peak_temp_act_quant_bytes
                .fetch_max(packed_bytes, Ordering::Relaxed);

            Ok(Some(SharedPackedActivations {
                q8_0,
                q8_k,
                pack_ns,
                packed_bytes,
            }))
        }
    }

    pub(crate) fn mode(&self) -> CpuExecutionMode {
        self.mode
    }

    pub(crate) fn capabilities(&self) -> &CpuCapabilities {
        &self.capabilities
    }

    pub(crate) fn active_tier(&self) -> SimdTier {
        self.active_tier
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) fn avx2_fma_token(&self) -> Option<Avx2FmaToken> {
        self.avx2_fma
    }

    #[cfg(target_arch = "aarch64")]
    pub(crate) fn neon_token(&self) -> Option<NeonToken> {
        self.neon
    }

    pub(crate) fn rms_norm_kernel_name(&self, dtype: DType) -> &'static str {
        if self.mode == CpuExecutionMode::ScalarReference {
            return "scalar-ref";
        }
        match (self.avx2_fma_f16c, self.avx2_fma, dtype) {
            (Some(_), _, DType::F16) => "avx2-fma-f16c",
            (_, Some(_), DType::F32) => "avx2-fma",
            (_, Some(_), DType::BF16) => "avx2-fma-bf16",
            (None, Some(_), DType::F16) => "avx2-fma-f16soft",
            _ => "scalar-ref",
        }
    }

    pub(crate) fn swiglu_kernel_name(&self) -> &'static str {
        if self.mode == CpuExecutionMode::ScalarReference {
            return "scalar-ref";
        }
        if self.avx2_fma.is_some() {
            "avx2-fma-poly7"
        } else {
            "scalar-ref"
        }
    }

    pub(crate) fn rope_kernel_name(&self) -> &'static str {
        if self.mode == CpuExecutionMode::ScalarReference {
            return "scalar-ref";
        }
        if self.avx2_fma.is_some() {
            "avx2-fma-trig-cache"
        } else {
            "scalar-trig-cache"
        }
    }

    pub(crate) fn add_kernel_name(&self) -> &'static str {
        if self.mode == CpuExecutionMode::ScalarReference {
            return "scalar-ref";
        }
        if self.avx2_fma.is_some() {
            "avx2"
        } else if self.neon.is_some() {
            "neon"
        } else {
            "scalar-ref"
        }
    }

    /// True when dense `matmul` uses cache-blocked weight reuse instead of the
    /// unblocked token-major scalar reference loop.
    pub(crate) fn uses_blocked_dense_matmul(&self) -> bool {
        self.mode != CpuExecutionMode::ScalarReference
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn report(
        &self,
        configured_threads: ThreadCount,
        decode_threads: usize,
        prefill_threads: usize,
        kv_cache_layout: CpuKvCacheLayout,
        attention_algorithm: CpuAttentionAlgorithm,
        attention_tile_size: usize,
        grouped_projections_enabled: bool,
        peak_temp_buffer_bytes: u64,
        rope_table_bytes: u64,
        pool_stats: ThreadPoolStats,
        buf_stats: BufferPoolStats,
    ) -> CpuKernelReport {
        let dense_mv = |dtype: DType| -> &'static str {
            if self.mode == CpuExecutionMode::ScalarReference {
                return "scalar-ref";
            }
            match (self.avx2_fma_f16c, self.avx2_fma, self.neon, dtype) {
                (Some(_), _, _, DType::F16) => "avx2-fma-f16c-nr4",
                (_, Some(_), _, DType::F32) => "avx2-fma-nr4",
                (_, Some(_), _, DType::BF16) => "avx2-fma-bf16-nr4",
                (None, Some(_), _, DType::F16) => "avx2-fma-f16soft",
                (_, _, Some(_), DType::F32) => "neon-f32",
                (_, _, Some(_), DType::F16) => "neon-f16",
                (_, _, Some(_), DType::BF16) => "neon-bf16",
                _ => "scalar-nr4",
            }
        };

        let dense_mm = |dtype: DType| -> &'static str {
            if self.mode == CpuExecutionMode::ScalarReference {
                return "scalar-ref";
            }
            match (self.avx2_fma_f16c, self.avx2_fma, self.neon, dtype) {
                (Some(_), _, _, DType::F16) => "avx2-fma-f16c-apack-mr6nr2",
                (_, Some(_), _, DType::F32) => "avx2-fma-apack-mr6nr2",
                (_, Some(_), _, DType::BF16) => "avx2-fma-bf16-apack-mr6nr2",
                (None, Some(_), _, DType::F16) => "avx2-fma-f16soft-apack-mr6nr2",
                (_, _, Some(_), _) => "neon-apack-blocked",
                _ => "scalar-apack-blocked",
            }
        };

        let quant_mv = |enc: BlockEncoding| -> &'static str {
            if self.mode == CpuExecutionMode::ScalarReference {
                return "scalar-ref";
            }
            match (self.avx2_fma_f16c, self.avx2_fma, self.neon, enc) {
                (Some(_), _, _, BlockEncoding::Q8_0) => "avx2-fma-f16c-fused-q8_0-nr4",
                (Some(_), _, _, BlockEncoding::Q5_0) => "avx2-fma-f16c-fused-q5_0-nr4",
                (Some(_), _, _, BlockEncoding::Q4_0) => "avx2-fma-f16c-fused-q4_0-nr4",
                (Some(_), _, _, BlockEncoding::Q4_1) => "avx2-fma-f16c-fused-q4_1-nr4",
                (Some(_), _, _, BlockEncoding::Q5_1) => "avx2-fma-f16c-fused-q5_1-nr4",
                (None, Some(_), _, BlockEncoding::Q8_0) => "avx2-fma-fused-q8_0-nr4",
                (None, Some(_), _, BlockEncoding::Q5_0) => "avx2-fma-fused-q5_0-nr4",
                (None, Some(_), _, BlockEncoding::Q4_0) => "avx2-fma-fused-q4_0-nr4",
                (None, Some(_), _, BlockEncoding::Q4_1) => "avx2-fma-fused-q4_1-nr4",
                (None, Some(_), _, BlockEncoding::Q5_1) => "avx2-fma-fused-q5_1-nr4",
                (_, Some(_), _, BlockEncoding::Q4_K) => "avx2-fma-fused-q4_k-nr4",
                (_, Some(_), _, BlockEncoding::Q6_K) => "avx2-fma-fused-q6_k-nr4",
                (_, Some(_), _, BlockEncoding::Q5_K) => "avx2-fma-fused-q5_k-nr4",
                (_, Some(_), _, BlockEncoding::Q2_K) => "avx2-fma-fused-q2_k-nr4",
                (_, Some(_), _, BlockEncoding::Q3_K) => "avx2-fma-fused-q3_k-nr4",
                (_, _, Some(_), BlockEncoding::Q8_0) => "neon-fused-q8_0",
                _ => "scalar-ref",
            }
        };

        let quant_mm = |enc: BlockEncoding| -> &'static str {
            if self.mode == CpuExecutionMode::ScalarReference {
                return "scalar-ref";
            }
            match (self.avx2_fma, self.neon, enc) {
                (Some(_), _, BlockEncoding::Q8_0) => "avx2-fma-apack-q8_0-mr6nr2",
                (Some(_), _, BlockEncoding::Q5_0) => "avx2-fma-apack-q5_0-mr6nr2",
                (Some(_), _, BlockEncoding::Q4_0) => "avx2-fma-apack-q4_0-mr6nr2",
                (Some(_), _, BlockEncoding::Q4_1) => "avx2-fma-apack-q4_1-mr6nr2",
                (Some(_), _, BlockEncoding::Q5_1) => "avx2-fma-apack-q5_1-mr6nr2",
                (Some(_), _, BlockEncoding::Q4_K) => "avx2-fma-apack-q4_k-mr6nr2",
                (Some(_), _, BlockEncoding::Q5_K) => "avx2-fma-apack-q5_k-mr6nr2",
                (Some(_), _, BlockEncoding::Q6_K) => "avx2-fma-apack-q6_k-mr6nr2",
                (Some(_), _, BlockEncoding::Q2_K) => "avx2-fma-apack-q2_k-mr6nr2",
                (Some(_), _, BlockEncoding::Q3_K) => "avx2-fma-apack-q3_k-mr6nr2",
                (_, Some(_), _) => "neon-apack-scalar-decode",
                (None, None, _) => "scalar-apack-blocked",
            }
        };

        let quant_int_mv = |enc: BlockEncoding| -> &'static str {
            if self.mode == CpuExecutionMode::ScalarReference {
                return "disabled-scalar-mode";
            }
            match (self.avx2_fma_f16c, self.avx2_fma, enc) {
                (Some(_), _, BlockEncoding::Q8_0) => "avx2-fma-f16c-intdot-q8_0-nr4",
                (Some(_), _, BlockEncoding::Q4_0) => "avx2-fma-f16c-intdot-q4_0-nr4",
                (Some(_), _, BlockEncoding::Q4_1) => "avx2-fma-f16c-intdot-q4_1-nr4",
                (Some(_), _, BlockEncoding::Q5_0) => "avx2-fma-f16c-intdot-q5_0-nr4",
                (Some(_), _, BlockEncoding::Q5_1) => "avx2-fma-f16c-intdot-q5_1-nr4",
                (None, Some(_), BlockEncoding::Q8_0) => "avx2-fma-intdot-q8_0-nr4",
                (None, Some(_), BlockEncoding::Q4_0) => "avx2-fma-intdot-q4_0-nr4",
                (None, Some(_), BlockEncoding::Q4_1) => "avx2-fma-intdot-q4_1-nr4",
                (None, Some(_), BlockEncoding::Q5_0) => "avx2-fma-intdot-q5_0-nr4",
                (None, Some(_), BlockEncoding::Q5_1) => "avx2-fma-intdot-q5_1-nr4",
                (_, Some(_), BlockEncoding::Q4_K) => "avx2-fma-intdot-q4_k-nr4",
                (_, Some(_), BlockEncoding::Q5_K) => "avx2-fma-intdot-q5_k-nr4",
                (_, Some(_), BlockEncoding::Q6_K) => "avx2-fma-intdot-q6_k-nr4",
                (_, Some(_), BlockEncoding::Q2_K) => "avx2-fma-intdot-q2_k-nr4",
                (_, Some(_), BlockEncoding::Q3_K) => "avx2-fma-intdot-q3_k-nr4",
                _ => "exact-fallback",
            }
        };

        let quant_int_mm = |enc: BlockEncoding| -> &'static str {
            if self.mode == CpuExecutionMode::ScalarReference {
                return "disabled-scalar-mode";
            }
            match (self.avx2_fma, enc) {
                (Some(_), BlockEncoding::Q8_0) => "avx2-fma-intdot-q8_0-mr4",
                (Some(_), BlockEncoding::Q4_0) => "avx2-fma-intdot-q4_0-mr4",
                (Some(_), BlockEncoding::Q4_1) => "avx2-fma-intdot-q4_1-mr4",
                (Some(_), BlockEncoding::Q5_0) => "avx2-fma-intdot-q5_0-mr4",
                (Some(_), BlockEncoding::Q5_1) => "avx2-fma-intdot-q5_1-mr4",
                (Some(_), BlockEncoding::Q4_K) => "avx2-fma-intdot-q4_k-mr4",
                (Some(_), BlockEncoding::Q5_K) => "avx2-fma-intdot-q5_k-mr4",
                (Some(_), BlockEncoding::Q6_K) => "avx2-fma-intdot-q6_k-mr4",
                (Some(_), BlockEncoding::Q2_K) => "avx2-fma-intdot-q2_k-mr4",
                (Some(_), BlockEncoding::Q3_K) => "avx2-fma-intdot-q3_k-mr4",
                _ => "exact-fallback",
            }
        };

        let supported_int_dot: &'static [BlockEncoding] =
            if self.mode != CpuExecutionMode::ScalarReference && self.avx2_fma.is_some() {
                &BlockEncoding::ALL
            } else {
                &[]
            };

        CpuKernelReport {
            execution_mode: self.mode,
            capabilities: self.capabilities.clone(),
            active_tier: self.active_tier,
            configured_threads,
            worker_count: pool_stats.worker_count,
            background_threads: pool_stats.background_threads,
            decode_threads,
            prefill_threads,
            dense_matvec: [
                (DType::F32, dense_mv(DType::F32)),
                (DType::F16, dense_mv(DType::F16)),
                (DType::BF16, dense_mv(DType::BF16)),
            ],
            dense_matmul: [
                (DType::F32, dense_mm(DType::F32)),
                (DType::F16, dense_mm(DType::F16)),
                (DType::BF16, dense_mm(DType::BF16)),
            ],
            quant_matvec: BlockEncoding::ALL.map(|enc| (enc, quant_mv(enc))),
            quant_matmul: BlockEncoding::ALL.map(|enc| (enc, quant_mm(enc))),
            quant_int_dot_matvec: BlockEncoding::ALL.map(|enc| (enc, quant_int_mv(enc))),
            quant_int_dot_matmul: BlockEncoding::ALL.map(|enc| (enc, quant_int_mm(enc))),
            int_dot_active: self.int_dot_active(),
            strict_int_dot_policy: self.strict_int_dot_policy,
            supported_int_dot_encodings: supported_int_dot,
            rms_norm_kernels: [
                (DType::F32, self.rms_norm_kernel_name(DType::F32)),
                (DType::F16, self.rms_norm_kernel_name(DType::F16)),
                (DType::BF16, self.rms_norm_kernel_name(DType::BF16)),
            ],
            swiglu_kernel: self.swiglu_kernel_name(),
            rope_kernel: self.rope_kernel_name(),
            add_kernel: self.add_kernel_name(),
            kv_cache_layout,
            attention_algorithm,
            attention_tile_size,
            grouped_projections_enabled,
            transformed_weight_bytes: 0,
            peak_temp_buffer_bytes,
            peak_temp_act_quant_bytes: self.peak_temp_act_quant_bytes(),
            peak_worker_scratch_bytes: pool_stats.peak_worker_scratch_bytes,
            peak_attention_scratch_bytes: pool_stats.peak_attention_scratch_bytes,
            rope_table_bytes,
            buffer_pool_retained_bytes: buf_stats.retained_bytes,
            buffer_pool_peak_bytes: buf_stats.peak_retained_bytes,
            buffer_pool_reuse_hits: buf_stats.reuse_hits,
            buffer_pool_alloc_misses: buf_stats.alloc_misses,
            parallel_dispatches: pool_stats.parallel_dispatches,
            serial_executions: pool_stats.serial_executions,
            dense_exact_calls: self.counters.dense_exact_calls.load(Ordering::Relaxed),
            quant_scalar_calls: self.counters.quant_scalar_calls.load(Ordering::Relaxed),
            quant_exact_simd_calls: self.counters.quant_exact_simd_calls.load(Ordering::Relaxed),
            quant_int_dot_calls: self.counters.quant_int_dot_calls.load(Ordering::Relaxed),
            int_dot_fallback_to_exact_calls: self
                .counters
                .int_dot_fallback_to_exact_calls
                .load(Ordering::Relaxed),
            activation_pack_calls: self.counters.activation_pack_calls.load(Ordering::Relaxed),
            activation_pack_reuses: self.counters.activation_pack_reuses.load(Ordering::Relaxed),
        }
    }

    // ------------------------------------------------------------------------
    // Dense dispatch
    // ------------------------------------------------------------------------

    pub(crate) fn dense_matvec(
        &self,
        dtype: DType,
        w_data: &[u8],
        x: &[f32],
        out: &mut [f32],
        k: usize,
    ) -> Result<()> {
        self.counters
            .dense_exact_calls
            .fetch_add(1, Ordering::Relaxed);
        if self.mode == CpuExecutionMode::ScalarReference {
            return dense_matvec_scalar_ref(dtype, w_data, x, out, k);
        }

        #[cfg(target_arch = "x86_64")]
        {
            match dtype {
                DType::F32 => {
                    if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matvec_f32(tok, w_data, x, out, k);
                        return Ok(());
                    }
                }
                DType::F16 => {
                    if let Some(tok) = self.avx2_fma_f16c {
                        engine_cpu_kernels::avx2::matvec_f16_f16c(tok, w_data, x, out, k);
                        return Ok(());
                    } else if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matvec_f16_no_f16c(tok, w_data, x, out, k);
                        return Ok(());
                    }
                }
                DType::BF16 => {
                    if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matvec_bf16(tok, w_data, x, out, k);
                        return Ok(());
                    }
                }
                other => {
                    return Err(BackendError::UnsupportedDType {
                        op: "matvec",
                        dtype: other,
                    });
                }
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if let Some(tok) = self.neon {
                match dtype {
                    DType::F32 => {
                        engine_cpu_kernels::neon::matvec_f32(tok, w_data, x, out, k);
                        return Ok(());
                    }
                    DType::F16 => {
                        engine_cpu_kernels::neon::matvec_f16(tok, w_data, x, out, k);
                        return Ok(());
                    }
                    DType::BF16 => {
                        engine_cpu_kernels::neon::matvec_bf16(tok, w_data, x, out, k);
                        return Ok(());
                    }
                    other => {
                        return Err(BackendError::UnsupportedDType {
                            op: "matvec",
                            dtype: other,
                        });
                    }
                }
            }
        }

        dense_matvec_scalar_nr4(dtype, w_data, x, out, k)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dense_matmul_prepacked(
        &self,
        dtype: DType,
        w_data: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
    ) -> Result<()> {
        self.counters
            .dense_exact_calls
            .fetch_add(1, Ordering::Relaxed);
        if self.mode == CpuExecutionMode::ScalarReference {
            return dense_matmul_scalar_ref(dtype, w_data, x, out, m, n, k);
        }

        #[cfg(target_arch = "x86_64")]
        {
            match dtype {
                DType::F32 => {
                    if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matmul_f32_prepacked(
                            tok, w_data, x, out, m, n, k, a_pack, prepacked,
                        );
                        return Ok(());
                    }
                }
                DType::F16 => {
                    if let Some(tok) = self.avx2_fma_f16c {
                        engine_cpu_kernels::avx2::matmul_f16_f16c_prepacked(
                            tok, w_data, x, out, m, n, k, a_pack, prepacked,
                        );
                        return Ok(());
                    } else if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matmul_f16_no_f16c_prepacked(
                            tok, w_data, x, out, m, n, k, a_pack, prepacked,
                        );
                        return Ok(());
                    }
                }
                DType::BF16 => {
                    if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matmul_bf16_prepacked(
                            tok, w_data, x, out, m, n, k, a_pack, prepacked,
                        );
                        return Ok(());
                    }
                }
                other => {
                    return Err(BackendError::UnsupportedDType {
                        op: "matmul",
                        dtype: other,
                    });
                }
            }
        }

        dense_matmul_blocked_portable(dtype, w_data, x, out, m, n, k, a_pack, prepacked, self.neon)
    }

    // ------------------------------------------------------------------------
    // Quantized dispatch
    // ------------------------------------------------------------------------

    pub(crate) fn quant_matvec(
        &self,
        encoding: BlockEncoding,
        w_data: &[u8],
        x: &[f32],
        out: &mut [f32],
        k: usize,
        time_blocks: bool,
    ) -> Result<QuantKernelMetrics> {
        let row_bytes =
            encoding
                .checked_row_bytes(k)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op: "matvec",
                    message: format!(
                        "weight inner dimension {k} is not a valid multiple of {} block size {}",
                        encoding.name(),
                        encoding.block_elements()
                    ),
                })?;
        let expected_w_bytes =
            out.len()
                .checked_mul(row_bytes)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op: "matvec",
                    message: "quantized weight byte length overflow".to_string(),
                })?;
        if w_data.len() != expected_w_bytes {
            return Err(BackendError::ShapeMismatch {
                op: "matvec",
                message: format!(
                    "quantized {} weight expects {expected_w_bytes} bytes, got {}",
                    encoding.name(),
                    w_data.len()
                ),
            });
        }
        if x.len() != k {
            return Err(BackendError::ShapeMismatch {
                op: "matvec",
                message: format!("matvec input expects {k} floats, got {}", x.len()),
            });
        }
        let blocks_decoded = (out.len() as u64) * ((k / encoding.block_elements()) as u64);

        if self.mode == CpuExecutionMode::ScalarReference || time_blocks {
            self.counters
                .quant_scalar_calls
                .fetch_add(1, Ordering::Relaxed);
            return quant::matvec_profiled(encoding, w_data, x, out, k, time_blocks);
        }

        #[cfg(target_arch = "x86_64")]
        if self.avx2_fma.is_some() {
            self.counters
                .quant_exact_simd_calls
                .fetch_add(1, Ordering::Relaxed);
            match encoding {
                BlockEncoding::Q8_0 => {
                    if let Some(tok) = self.avx2_fma_f16c {
                        engine_cpu_kernels::avx2::matvec_q8_0_f16c(tok, w_data, x, out, k);
                        return Ok(QuantKernelMetrics {
                            blocks_decoded,
                            ..QuantKernelMetrics::default()
                        });
                    } else if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matvec_q8_0(tok, w_data, x, out, k);
                        return Ok(QuantKernelMetrics {
                            blocks_decoded,
                            ..QuantKernelMetrics::default()
                        });
                    }
                }
                BlockEncoding::Q5_0 => {
                    if let Some(tok) = self.avx2_fma_f16c {
                        engine_cpu_kernels::avx2::matvec_q5_0_f16c(tok, w_data, x, out, k);
                        return Ok(QuantKernelMetrics {
                            blocks_decoded,
                            ..QuantKernelMetrics::default()
                        });
                    } else if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matvec_q5_0(tok, w_data, x, out, k);
                        return Ok(QuantKernelMetrics {
                            blocks_decoded,
                            ..QuantKernelMetrics::default()
                        });
                    }
                }
                BlockEncoding::Q4_0 => {
                    if let Some(tok) = self.avx2_fma_f16c {
                        engine_cpu_kernels::avx2::matvec_q4_0_f16c(tok, w_data, x, out, k);
                        return Ok(QuantKernelMetrics {
                            blocks_decoded,
                            ..QuantKernelMetrics::default()
                        });
                    } else if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matvec_q4_0(tok, w_data, x, out, k);
                        return Ok(QuantKernelMetrics {
                            blocks_decoded,
                            ..QuantKernelMetrics::default()
                        });
                    }
                }
                BlockEncoding::Q4_1 => {
                    if let Some(tok) = self.avx2_fma_f16c {
                        engine_cpu_kernels::avx2::matvec_q4_1_f16c(tok, w_data, x, out, k);
                        return Ok(QuantKernelMetrics {
                            blocks_decoded,
                            ..QuantKernelMetrics::default()
                        });
                    } else if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matvec_q4_1(tok, w_data, x, out, k);
                        return Ok(QuantKernelMetrics {
                            blocks_decoded,
                            ..QuantKernelMetrics::default()
                        });
                    }
                }
                BlockEncoding::Q5_1 => {
                    if let Some(tok) = self.avx2_fma_f16c {
                        engine_cpu_kernels::avx2::matvec_q5_1_f16c(tok, w_data, x, out, k);
                        return Ok(QuantKernelMetrics {
                            blocks_decoded,
                            ..QuantKernelMetrics::default()
                        });
                    } else if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matvec_q5_1(tok, w_data, x, out, k);
                        return Ok(QuantKernelMetrics {
                            blocks_decoded,
                            ..QuantKernelMetrics::default()
                        });
                    }
                }
                BlockEncoding::Q4_K => {
                    if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matvec_q4_k(tok, w_data, x, out, k);
                        return Ok(QuantKernelMetrics {
                            blocks_decoded,
                            ..QuantKernelMetrics::default()
                        });
                    }
                }
                BlockEncoding::Q5_K => {
                    if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matvec_q5_k(tok, w_data, x, out, k);
                        return Ok(QuantKernelMetrics {
                            blocks_decoded,
                            ..QuantKernelMetrics::default()
                        });
                    }
                }
                BlockEncoding::Q6_K => {
                    if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matvec_q6_k(tok, w_data, x, out, k);
                        return Ok(QuantKernelMetrics {
                            blocks_decoded,
                            ..QuantKernelMetrics::default()
                        });
                    }
                }
                BlockEncoding::Q2_K => {
                    if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matvec_q2_k(tok, w_data, x, out, k);
                        return Ok(QuantKernelMetrics {
                            blocks_decoded,
                            ..QuantKernelMetrics::default()
                        });
                    }
                }
                BlockEncoding::Q3_K => {
                    if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matvec_q3_k(tok, w_data, x, out, k);
                        return Ok(QuantKernelMetrics {
                            blocks_decoded,
                            ..QuantKernelMetrics::default()
                        });
                    }
                }
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if let (Some(tok), BlockEncoding::Q8_0) = (self.neon, encoding) {
                self.counters
                    .quant_exact_simd_calls
                    .fetch_add(1, Ordering::Relaxed);
                engine_cpu_kernels::neon::matvec_q8_0(tok, w_data, x, out, k);
                return Ok(QuantKernelMetrics {
                    blocks_decoded,
                    ..QuantKernelMetrics::default()
                });
            }
        }

        self.counters
            .quant_scalar_calls
            .fetch_add(1, Ordering::Relaxed);
        quant::matvec_profiled(encoding, w_data, x, out, k, false)
    }

    /// Execute native integer SIMD `matvec` using already-packed temporary
    /// `Q8_0`/`Q8_K` activations (`SharedPackedActivations`), or fall back to
    /// exact SIMD if no compatible packed activation is available.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn quant_matvec_with_packed(
        &self,
        encoding: BlockEncoding,
        w_data: &[u8],
        x: &[f32],
        packed: Option<&SharedPackedActivations>,
        out: &mut [f32],
        k: usize,
        time_blocks: bool,
    ) -> Result<QuantKernelMetrics> {
        #[cfg(target_arch = "x86_64")]
        if !time_blocks {
            if let (Some(tok), Some(shared)) = (self.avx2_fma, packed) {
                let row_bytes =
                    encoding
                        .checked_row_bytes(k)
                        .ok_or_else(|| BackendError::ShapeMismatch {
                            op: "matvec",
                            message: format!(
                                "weight inner dimension {k} is not a valid multiple of {} block size {}",
                                encoding.name(),
                                encoding.block_elements()
                            ),
                        })?;
                if w_data.len() != out.len().saturating_mul(row_bytes) {
                    return Err(BackendError::ShapeMismatch {
                        op: "matvec",
                        message: format!(
                            "quantized {} weight length mismatch: got {}",
                            encoding.name(),
                            w_data.len()
                        ),
                    });
                }
                let blocks_decoded = (out.len() as u64) * ((k / encoding.block_elements()) as u64);
                let dispatched = match encoding {
                    BlockEncoding::Q8_0 => shared.q8_0.as_deref().map(|a| {
                        if let Some(ftok) = self.avx2_fma_f16c {
                            engine_cpu_kernels::avx2::matvec_q8_0_intdot_f16c(ftok, w_data, a, out);
                        } else {
                            engine_cpu_kernels::avx2::matvec_q8_0_intdot(tok, w_data, a, out);
                        }
                    }),
                    BlockEncoding::Q4_0 => shared.q8_0.as_deref().map(|a| {
                        if let Some(ftok) = self.avx2_fma_f16c {
                            engine_cpu_kernels::avx2::matvec_q4_0_intdot_f16c(ftok, w_data, a, out);
                        } else {
                            engine_cpu_kernels::avx2::matvec_q4_0_intdot(tok, w_data, a, out);
                        }
                    }),
                    BlockEncoding::Q4_1 => shared.q8_0.as_deref().map(|a| {
                        if let Some(ftok) = self.avx2_fma_f16c {
                            engine_cpu_kernels::avx2::matvec_q4_1_intdot_f16c(ftok, w_data, a, out);
                        } else {
                            engine_cpu_kernels::avx2::matvec_q4_1_intdot(tok, w_data, a, out);
                        }
                    }),
                    BlockEncoding::Q5_0 => shared.q8_0.as_deref().map(|a| {
                        if let Some(ftok) = self.avx2_fma_f16c {
                            engine_cpu_kernels::avx2::matvec_q5_0_intdot_f16c(ftok, w_data, a, out);
                        } else {
                            engine_cpu_kernels::avx2::matvec_q5_0_intdot(tok, w_data, a, out);
                        }
                    }),
                    BlockEncoding::Q5_1 => shared.q8_0.as_deref().map(|a| {
                        if let Some(ftok) = self.avx2_fma_f16c {
                            engine_cpu_kernels::avx2::matvec_q5_1_intdot_f16c(ftok, w_data, a, out);
                        } else {
                            engine_cpu_kernels::avx2::matvec_q5_1_intdot(tok, w_data, a, out);
                        }
                    }),
                    BlockEncoding::Q4_K => shared.q8_k.as_deref().map(|a| {
                        engine_cpu_kernels::avx2::matvec_q4_k_intdot(tok, w_data, a, out);
                    }),
                    BlockEncoding::Q5_K => shared.q8_k.as_deref().map(|a| {
                        engine_cpu_kernels::avx2::matvec_q5_k_intdot(tok, w_data, a, out);
                    }),
                    BlockEncoding::Q6_K => shared.q8_k.as_deref().map(|a| {
                        engine_cpu_kernels::avx2::matvec_q6_k_intdot(tok, w_data, a, out);
                    }),
                    BlockEncoding::Q2_K => shared.q8_k.as_deref().map(|a| {
                        engine_cpu_kernels::avx2::matvec_q2_k_intdot(tok, w_data, a, out);
                    }),
                    BlockEncoding::Q3_K => shared.q8_k.as_deref().map(|a| {
                        engine_cpu_kernels::avx2::matvec_q3_k_intdot(tok, w_data, a, out);
                    }),
                };
                if dispatched.is_some() {
                    self.counters
                        .quant_int_dot_calls
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(QuantKernelMetrics {
                        blocks_decoded,
                        used_int_dot: true,
                        ..QuantKernelMetrics::default()
                    });
                }
            }
        }
        let _ = packed;
        self.quant_matvec(encoding, w_data, x, out, k, time_blocks)
    }

    /// Execute native integer SIMD `matmul` (`MR = 4`) using already-packed
    /// temporary `Q8_0`/`Q8_K` activations, or fall back to exact SIMD.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn quant_matmul_with_packed(
        &self,
        encoding: BlockEncoding,
        w_data: &[u8],
        x: &[f32],
        packed: Option<&SharedPackedActivations>,
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
        time_scratch_alloc: bool,
        time_blocks: bool,
    ) -> Result<QuantKernelMetrics> {
        #[cfg(target_arch = "x86_64")]
        if !time_blocks && m > 0 && n > 0 {
            if let (Some(tok), Some(shared)) = (self.avx2_fma, packed) {
                let row_bytes =
                    encoding
                        .checked_row_bytes(k)
                        .ok_or_else(|| BackendError::ShapeMismatch {
                            op: "matmul",
                            message: format!(
                                "weight inner dimension {k} is not a valid multiple of {} block size {}",
                                encoding.name(),
                                encoding.block_elements()
                            ),
                        })?;
                if w_data.len() != n.saturating_mul(row_bytes) || out.len() != m.saturating_mul(n) {
                    return Err(BackendError::ShapeMismatch {
                        op: "matmul",
                        message: format!(
                            "quantized {} matmul slice mismatch for [{m}, {k}] x [{n}, {k}]^T",
                            encoding.name()
                        ),
                    });
                }
                let blocks_decoded =
                    (m.div_ceil(4) as u64) * (n as u64) * ((k / encoding.block_elements()) as u64);
                let dispatched = match encoding {
                    BlockEncoding::Q8_0 => {
                        shared.q8_0.as_deref().filter(|a| a.rows() == m).map(|a| {
                            engine_cpu_kernels::avx2::matmul_q8_0_intdot(tok, w_data, a, out, n);
                        })
                    }
                    BlockEncoding::Q4_0 => {
                        shared.q8_0.as_deref().filter(|a| a.rows() == m).map(|a| {
                            engine_cpu_kernels::avx2::matmul_q4_0_intdot(tok, w_data, a, out, n);
                        })
                    }
                    BlockEncoding::Q4_1 => {
                        shared.q8_0.as_deref().filter(|a| a.rows() == m).map(|a| {
                            engine_cpu_kernels::avx2::matmul_q4_1_intdot(tok, w_data, a, out, n);
                        })
                    }
                    BlockEncoding::Q5_0 => {
                        shared.q8_0.as_deref().filter(|a| a.rows() == m).map(|a| {
                            engine_cpu_kernels::avx2::matmul_q5_0_intdot(tok, w_data, a, out, n);
                        })
                    }
                    BlockEncoding::Q5_1 => {
                        shared.q8_0.as_deref().filter(|a| a.rows() == m).map(|a| {
                            engine_cpu_kernels::avx2::matmul_q5_1_intdot(tok, w_data, a, out, n);
                        })
                    }
                    BlockEncoding::Q4_K => {
                        shared.q8_k.as_deref().filter(|a| a.rows() == m).map(|a| {
                            engine_cpu_kernels::avx2::matmul_q4_k_intdot(tok, w_data, a, out, n);
                        })
                    }
                    BlockEncoding::Q5_K => {
                        shared.q8_k.as_deref().filter(|a| a.rows() == m).map(|a| {
                            engine_cpu_kernels::avx2::matmul_q5_k_intdot(tok, w_data, a, out, n);
                        })
                    }
                    BlockEncoding::Q6_K => {
                        shared.q8_k.as_deref().filter(|a| a.rows() == m).map(|a| {
                            engine_cpu_kernels::avx2::matmul_q6_k_intdot(tok, w_data, a, out, n);
                        })
                    }
                    BlockEncoding::Q2_K => {
                        shared.q8_k.as_deref().filter(|a| a.rows() == m).map(|a| {
                            engine_cpu_kernels::avx2::matmul_q2_k_intdot(tok, w_data, a, out, n);
                        })
                    }
                    BlockEncoding::Q3_K => {
                        shared.q8_k.as_deref().filter(|a| a.rows() == m).map(|a| {
                            engine_cpu_kernels::avx2::matmul_q3_k_intdot(tok, w_data, a, out, n);
                        })
                    }
                };
                if dispatched.is_some() {
                    self.counters
                        .quant_int_dot_calls
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(QuantKernelMetrics {
                        blocks_decoded,
                        used_int_dot: true,
                        ..QuantKernelMetrics::default()
                    });
                }
            }
        }
        let _ = packed;
        self.quant_matmul_prepacked(
            encoding,
            w_data,
            x,
            out,
            m,
            n,
            k,
            a_pack,
            prepacked,
            time_scratch_alloc,
            time_blocks,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn quant_matmul_prepacked(
        &self,
        encoding: BlockEncoding,
        w_data: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
        time_scratch_alloc: bool,
        time_blocks: bool,
    ) -> Result<QuantKernelMetrics> {
        if m == 0 || n == 0 {
            return Ok(QuantKernelMetrics::default());
        }
        // Note: true single-token `m == 1` calls already dispatch directly to
        // `matvec_parallel` / `matvec_grouped_parallel` before `m_strip` slicing.
        // Keep `ms == 1` remainder strips of a multi-token `matmul` on the exact
        // same blocked GEMM kernel so `1T` and `NT` remain bit-exact when
        // `m % m_strip == 1` (e.g., wide vocab heads with `V = 151,936`).
        let row_bytes =
            encoding
                .checked_row_bytes(k)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op: "matmul",
                    message: format!(
                        "weight inner dimension {k} is not a valid multiple of {} block size {}",
                        encoding.name(),
                        encoding.block_elements()
                    ),
                })?;
        let expected_w_bytes =
            n.checked_mul(row_bytes)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op: "matmul",
                    message: "quantized weight byte length overflow".to_string(),
                })?;
        if w_data.len() != expected_w_bytes {
            return Err(BackendError::ShapeMismatch {
                op: "matmul",
                message: format!(
                    "quantized {} weight expects {expected_w_bytes} bytes, got {}",
                    encoding.name(),
                    w_data.len()
                ),
            });
        }
        if x.len() != m.saturating_mul(k) || out.len() != m.saturating_mul(n) {
            return Err(BackendError::ShapeMismatch {
                op: "matmul",
                message: format!("quantized matmul slice mismatch for [{m}, {k}] x [{n}, {k}]^T"),
            });
        }

        if self.mode == CpuExecutionMode::ScalarReference || time_blocks {
            self.counters
                .quant_scalar_calls
                .fetch_add(1, Ordering::Relaxed);
            return quant::matmul_profiled(
                encoding,
                w_data,
                x,
                out,
                m,
                n,
                k,
                time_scratch_alloc,
                time_blocks,
            );
        }

        let m_tiles = m.div_ceil(GEMM_MC) as u64;
        let blocks_decoded = m_tiles * (n as u64) * ((k / encoding.block_elements()) as u64);

        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = self.avx2_fma {
            self.counters
                .quant_exact_simd_calls
                .fetch_add(1, Ordering::Relaxed);
            match encoding {
                BlockEncoding::Q8_0 => {
                    engine_cpu_kernels::avx2::matmul_q8_0_prepacked(
                        tok, w_data, x, out, m, n, k, a_pack, prepacked,
                    );
                    return Ok(QuantKernelMetrics {
                        blocks_decoded,
                        ..QuantKernelMetrics::default()
                    });
                }
                BlockEncoding::Q5_0 => {
                    engine_cpu_kernels::avx2::matmul_q5_0_prepacked(
                        tok, w_data, x, out, m, n, k, a_pack, prepacked,
                    );
                    return Ok(QuantKernelMetrics {
                        blocks_decoded,
                        ..QuantKernelMetrics::default()
                    });
                }
                BlockEncoding::Q4_0 => {
                    engine_cpu_kernels::avx2::matmul_q4_0_prepacked(
                        tok, w_data, x, out, m, n, k, a_pack, prepacked,
                    );
                    return Ok(QuantKernelMetrics {
                        blocks_decoded,
                        ..QuantKernelMetrics::default()
                    });
                }
                BlockEncoding::Q4_1 => {
                    engine_cpu_kernels::avx2::matmul_q4_1_prepacked(
                        tok, w_data, x, out, m, n, k, a_pack, prepacked,
                    );
                    return Ok(QuantKernelMetrics {
                        blocks_decoded,
                        ..QuantKernelMetrics::default()
                    });
                }
                BlockEncoding::Q5_1 => {
                    engine_cpu_kernels::avx2::matmul_q5_1_prepacked(
                        tok, w_data, x, out, m, n, k, a_pack, prepacked,
                    );
                    return Ok(QuantKernelMetrics {
                        blocks_decoded,
                        ..QuantKernelMetrics::default()
                    });
                }
                BlockEncoding::Q4_K => {
                    engine_cpu_kernels::avx2::matmul_q4_k_prepacked(
                        tok, w_data, x, out, m, n, k, a_pack, prepacked,
                    );
                    return Ok(QuantKernelMetrics {
                        blocks_decoded,
                        ..QuantKernelMetrics::default()
                    });
                }
                BlockEncoding::Q5_K => {
                    engine_cpu_kernels::avx2::matmul_q5_k_prepacked(
                        tok, w_data, x, out, m, n, k, a_pack, prepacked,
                    );
                    return Ok(QuantKernelMetrics {
                        blocks_decoded,
                        ..QuantKernelMetrics::default()
                    });
                }
                BlockEncoding::Q6_K => {
                    engine_cpu_kernels::avx2::matmul_q6_k_prepacked(
                        tok, w_data, x, out, m, n, k, a_pack, prepacked,
                    );
                    return Ok(QuantKernelMetrics {
                        blocks_decoded,
                        ..QuantKernelMetrics::default()
                    });
                }
                BlockEncoding::Q2_K => {
                    engine_cpu_kernels::avx2::matmul_q2_k_prepacked(
                        tok, w_data, x, out, m, n, k, a_pack, prepacked,
                    );
                    return Ok(QuantKernelMetrics {
                        blocks_decoded,
                        ..QuantKernelMetrics::default()
                    });
                }
                BlockEncoding::Q3_K => {
                    engine_cpu_kernels::avx2::matmul_q3_k_prepacked(
                        tok, w_data, x, out, m, n, k, a_pack, prepacked,
                    );
                    return Ok(QuantKernelMetrics {
                        blocks_decoded,
                        ..QuantKernelMetrics::default()
                    });
                }
            }
        }

        // Conflict-free A_pack blocked matmul for fallback encodings (and non-AVX2 hosts):
        // decodes each block with scalar RIF 1.1 decoder into L1d `[f32; GEMM_KC]` and
        // multiplies via AVX2/NEON/scalar panel micro-kernel.
        let t_alloc = time_scratch_alloc.then(Instant::now);
        let before_cap = a_pack.capacity();
        quant_matmul_blocked_generic(
            encoding,
            w_data,
            x,
            out,
            m,
            n,
            k,
            row_bytes,
            a_pack,
            prepacked,
            self.avx2_fma,
            self.neon,
        );
        let grew = a_pack.capacity() > before_cap;
        let scratch_alloc_ns = if grew {
            t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64)
        } else {
            0
        };
        if self.neon.is_some() {
            self.counters
                .quant_exact_simd_calls
                .fetch_add(1, Ordering::Relaxed);
        } else {
            self.counters
                .quant_scalar_calls
                .fetch_add(1, Ordering::Relaxed);
        }
        Ok(QuantKernelMetrics {
            blocks_decoded,
            decode_ns: 0,
            scratch_alloc_ns,
            scratch_alloc_count: u64::from(grew),
            scratch_alloc_bytes: if grew {
                (a_pack.capacity() * 4) as u64
            } else {
                0
            },
            ..QuantKernelMetrics::default()
        })
    }

    // ------------------------------------------------------------------------
    // Runtime 5D: Elementwise SIMD + Parallel Dispatch (RMSNorm, SwiGLU, RoPE, Add)
    // ------------------------------------------------------------------------

    pub(crate) fn rms_norm_slice(
        &self,
        dtype: DType,
        src: &[f32],
        w_bytes: &[u8],
        eps: f32,
        last_dim: usize,
        dst: &mut [f32],
    ) -> Result<()> {
        if self.mode == CpuExecutionMode::ScalarReference {
            return rms_norm_scalar_ref(dtype, src, w_bytes, eps, last_dim, dst);
        }

        #[cfg(target_arch = "x86_64")]
        {
            match dtype {
                DType::F32 => {
                    if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::rms_norm_f32(
                            tok, src, w_bytes, eps, last_dim, dst,
                        );
                        return Ok(());
                    }
                }
                DType::F16 => {
                    if let Some(tok) = self.avx2_fma_f16c {
                        engine_cpu_kernels::avx2::rms_norm_f16_f16c(
                            tok, src, w_bytes, eps, last_dim, dst,
                        );
                        return Ok(());
                    } else if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::rms_norm_f16_no_f16c(
                            tok, src, w_bytes, eps, last_dim, dst,
                        );
                        return Ok(());
                    }
                }
                DType::BF16 => {
                    if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::rms_norm_bf16(
                            tok, src, w_bytes, eps, last_dim, dst,
                        );
                        return Ok(());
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

        rms_norm_scalar_ref(dtype, src, w_bytes, eps, last_dim, dst)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rms_norm_parallel(
        &self,
        pool: &CpuThreadPool,
        max_workers: usize,
        input: &CpuTensor,
        weight: &CpuWeight,
        dtype: DType,
        eps: f32,
        last_dim: usize,
        out: &mut [f32],
        measure_sync: bool,
    ) -> Result<u64> {
        let total = out.len();
        let rows = total / last_dim;
        let eff_workers = if self.mode == CpuExecutionMode::ScalarReference {
            1
        } else {
            max_workers.min(pool.worker_count()).min(rows)
        };
        if eff_workers <= 1
            || rows < ELEM_MIN_PARALLEL_ROWS
            || total < ELEM_NORM_ROPE_MIN_PARALLEL_ELEMS
        {
            self.rms_norm_slice(
                dtype,
                input.as_slice(),
                weight.packed_bytes(),
                eps,
                last_dim,
                out,
            )?;
            return Ok(0);
        }

        let src_sl = input.as_slice();
        let w_sl = weight.packed_bytes();
        let src_arc = input.data_arc();
        let w_handle = weight.clone();
        let disp = self.clone();

        let (_, sync_ns) = pool.execute_split(
            eff_workers,
            measure_sync,
            out,
            |out, actual_w, _scratch| {
                let (r0, r1) = partition_range(rows, 0, actual_w, 1);
                let s0 = r0 * last_dim;
                let s1 = r1 * last_dim;
                self.rms_norm_slice(
                    dtype,
                    &src_sl[s0..s1],
                    w_sl,
                    eps,
                    last_dim,
                    &mut out[s0..s1],
                )
            },
            move |wid, actual_w, scratch| {
                let (r0, r1) = partition_range(rows, wid, actual_w, 1);
                let elems = (r1 - r0) * last_dim;
                if elems == 0 {
                    return Ok(());
                }
                scratch.ensure_out_len(elems);
                let s0 = r0 * last_dim;
                let s1 = r1 * last_dim;
                disp.rms_norm_slice(
                    dtype,
                    &src_arc.as_slice()[s0..s1],
                    w_handle.packed_bytes(),
                    eps,
                    last_dim,
                    &mut scratch.out_buf[..elems],
                )
            },
            |out, wid, actual_w, scratch| {
                let (r0, r1) = partition_range(rows, wid, actual_w, 1);
                let elems = (r1 - r0) * last_dim;
                if elems > 0 {
                    let s0 = r0 * last_dim;
                    out[s0..s0 + elems].copy_from_slice(&scratch.out_buf[..elems]);
                }
                Ok(())
            },
        )?;
        Ok(sync_ns)
    }

    pub(crate) fn swiglu_slice(&self, gate: &[f32], up: &[f32], out: &mut [f32]) {
        if self.mode != CpuExecutionMode::ScalarReference {
            #[cfg(target_arch = "x86_64")]
            if let Some(tok) = self.avx2_fma {
                engine_cpu_kernels::avx2::swiglu_f32(tok, gate, up, out);
                return;
            }
        }
        swiglu_scalar_ref(gate, up, out);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn swiglu_parallel(
        &self,
        pool: &CpuThreadPool,
        max_workers: usize,
        gate: &CpuTensor,
        up: &CpuTensor,
        rows: usize,
        out: &mut [f32],
        measure_sync: bool,
    ) -> Result<u64> {
        let total = out.len();
        let eff_workers = if self.mode == CpuExecutionMode::ScalarReference {
            1
        } else {
            max_workers.min(pool.worker_count())
        };
        if eff_workers <= 1
            || rows < ELEM_MIN_PARALLEL_ROWS
            || total < ELEM_SWIGLU_MIN_PARALLEL_ELEMS
        {
            self.swiglu_slice(gate.as_slice(), up.as_slice(), out);
            return Ok(0);
        }

        // Partition on 16-element boundaries (multiple of AVX2 8-lane width and 64 B cache line)
        // so every element runs in the exact same SIMD lane/tail path regardless of thread count.
        let align = 16usize;
        let plan_workers = eff_workers.min((total / align).max(1));
        if plan_workers <= 1 {
            self.swiglu_slice(gate.as_slice(), up.as_slice(), out);
            return Ok(0);
        }

        let g_sl = gate.as_slice();
        let u_sl = up.as_slice();
        let g_arc = gate.data_arc();
        let u_arc = up.data_arc();
        let disp = self.clone();

        let (_, sync_ns) = pool.execute_split(
            plan_workers,
            measure_sync,
            out,
            |out, actual_w, _scratch| {
                let (c0, c1) = partition_range(total, 0, actual_w, align);
                self.swiglu_slice(&g_sl[c0..c1], &u_sl[c0..c1], &mut out[c0..c1]);
                Ok(())
            },
            move |wid, actual_w, scratch| {
                let (c0, c1) = partition_range(total, wid, actual_w, align);
                let len = c1 - c0;
                if len == 0 {
                    return Ok(());
                }
                scratch.ensure_out_len(len);
                disp.swiglu_slice(
                    &g_arc.as_slice()[c0..c1],
                    &u_arc.as_slice()[c0..c1],
                    &mut scratch.out_buf[..len],
                );
                Ok(())
            },
            |out, wid, actual_w, scratch| {
                let (c0, c1) = partition_range(total, wid, actual_w, align);
                let len = c1 - c0;
                if len > 0 {
                    out[c0..c1].copy_from_slice(&scratch.out_buf[..len]);
                }
                Ok(())
            },
        )?;
        Ok(sync_ns)
    }

    pub(crate) fn rope_apply_heads(
        &self,
        src: &[f32],
        cos: &[f32],
        sin: &[f32],
        num_heads: usize,
        head_dim: usize,
        dst: &mut [f32],
    ) {
        if self.mode != CpuExecutionMode::ScalarReference {
            #[cfg(target_arch = "x86_64")]
            if let Some(tok) = self.avx2_fma {
                engine_cpu_kernels::avx2::rope_apply_heads_f32(
                    tok, src, cos, sin, num_heads, head_dim, dst,
                );
                return;
            }
        }
        rope_apply_heads_scalar(src, cos, sin, num_heads, head_dim, dst);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rope_parallel(
        &self,
        pool: &CpuThreadPool,
        max_workers: usize,
        input: &CpuTensor,
        inv_freq: &Arc<[f32]>,
        cached_trig: Option<RopeTrigSnapshot>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        start_pos: usize,
        out: &mut [f32],
        measure_sync: bool,
    ) -> Result<u64> {
        let total = out.len();
        let token_stride = num_heads * head_dim;
        let half = head_dim / 2;
        let eff_workers = if self.mode == CpuExecutionMode::ScalarReference {
            1
        } else {
            max_workers.min(pool.worker_count()).min(seq_len)
        };

        let run_tokens = move |disp: &Self,
                               src_all: &[f32],
                               dst_all: &mut [f32],
                               t0: usize,
                               t1: usize,
                               dst_offset_tokens: usize,
                               inv_f: &[f32],
                               trig: Option<(&[f32], &[f32], usize)>| {
            let mut cos_stack = [0.0f32; 128];
            let mut sin_stack = [0.0f32; 128];
            let mut cos_heap = Vec::new();
            let mut sin_heap = Vec::new();
            for t in t0..t1 {
                let abs_pos = start_pos + t;
                let src_tok = &src_all[t * token_stride..(t + 1) * token_stride];
                let dst_t = t - dst_offset_tokens;
                let dst_tok = &mut dst_all[dst_t * token_stride..(dst_t + 1) * token_stride];
                if let Some((cos_tab, sin_tab, cached_pos)) = trig {
                    if abs_pos < cached_pos {
                        let off = abs_pos * half;
                        disp.rope_apply_heads(
                            src_tok,
                            &cos_tab[off..off + half],
                            &sin_tab[off..off + half],
                            num_heads,
                            head_dim,
                            dst_tok,
                        );
                        continue;
                    }
                }
                let (cos_buf, sin_buf): (&mut [f32], &mut [f32]) = if half <= cos_stack.len() {
                    (&mut cos_stack[..half], &mut sin_stack[..half])
                } else {
                    if cos_heap.len() < half {
                        cos_heap.resize(half, 0.0f32);
                        sin_heap.resize(half, 0.0f32);
                    }
                    (&mut cos_heap[..half], &mut sin_heap[..half])
                };
                let pos_f = abs_pos as f32;
                for i in 0..half {
                    let angle = pos_f * inv_f[i];
                    cos_buf[i] = angle.cos();
                    sin_buf[i] = angle.sin();
                }
                disp.rope_apply_heads(src_tok, cos_buf, sin_buf, num_heads, head_dim, dst_tok);
            }
        };

        if eff_workers <= 1
            || seq_len < ELEM_MIN_PARALLEL_ROWS
            || total < ELEM_NORM_ROPE_MIN_PARALLEL_ELEMS
        {
            let trig_ref = cached_trig
                .as_ref()
                .map(|(c, s, n)| (c.as_slice(), s.as_slice(), *n));
            run_tokens(
                self,
                input.as_slice(),
                out,
                0,
                seq_len,
                0,
                inv_freq,
                trig_ref,
            );
            return Ok(0);
        }

        let src_sl = input.as_slice();
        let src_arc = input.data_arc();
        let inv_bg = Arc::clone(inv_freq);
        let trig_bg = cached_trig.clone();
        let disp = self.clone();

        let (_, sync_ns) = pool.execute_split(
            eff_workers,
            measure_sync,
            out,
            |out, actual_w, _scratch| {
                let (t0, t1) = partition_range(seq_len, 0, actual_w, 1);
                let trig_ref = cached_trig
                    .as_ref()
                    .map(|(c, s, n)| (c.as_slice(), s.as_slice(), *n));
                run_tokens(self, src_sl, out, t0, t1, 0, inv_freq, trig_ref);
                Ok(())
            },
            move |wid, actual_w, scratch| {
                let (t0, t1) = partition_range(seq_len, wid, actual_w, 1);
                let elems = (t1 - t0) * token_stride;
                if elems == 0 {
                    return Ok(());
                }
                scratch.ensure_out_len(elems);
                let trig_ref = trig_bg
                    .as_ref()
                    .map(|(c, s, n)| (c.as_slice(), s.as_slice(), *n));
                run_tokens(
                    &disp,
                    src_arc.as_slice(),
                    &mut scratch.out_buf[..elems],
                    t0,
                    t1,
                    t0,
                    &inv_bg,
                    trig_ref,
                );
                Ok(())
            },
            |out, wid, actual_w, scratch| {
                let (t0, t1) = partition_range(seq_len, wid, actual_w, 1);
                let elems = (t1 - t0) * token_stride;
                if elems > 0 {
                    let s0 = t0 * token_stride;
                    out[s0..s0 + elems].copy_from_slice(&scratch.out_buf[..elems]);
                }
                Ok(())
            },
        )?;
        Ok(sync_ns)
    }

    pub(crate) fn add_slice(&self, a: &[f32], b: &[f32], out: &mut [f32]) {
        if self.mode != CpuExecutionMode::ScalarReference {
            #[cfg(target_arch = "x86_64")]
            if let Some(tok) = self.avx2_fma {
                engine_cpu_kernels::avx2::add_f32(tok, a, b, out);
                return;
            }
            #[cfg(target_arch = "aarch64")]
            if let Some(tok) = self.neon {
                engine_cpu_kernels::neon::add_f32(tok, a, b, out);
                return;
            }
        }
        for ((&x, &y), dst) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
            *dst = x + y;
        }
    }

    pub(crate) fn add_parallel(
        &self,
        pool: &CpuThreadPool,
        max_workers: usize,
        a: &CpuTensor,
        b: &CpuTensor,
        out: &mut [f32],
        measure_sync: bool,
    ) -> Result<u64> {
        let total = out.len();
        let eff_workers = if self.mode == CpuExecutionMode::ScalarReference {
            1
        } else {
            max_workers.min(pool.worker_count())
        };
        if eff_workers <= 1 || total < ELEM_ADD_MIN_PARALLEL_ELEMS {
            self.add_slice(a.as_slice(), b.as_slice(), out);
            return Ok(0);
        }
        let align = 16usize;
        let plan_workers = eff_workers.min((total / align).max(1));
        if plan_workers <= 1 {
            self.add_slice(a.as_slice(), b.as_slice(), out);
            return Ok(0);
        }

        let a_sl = a.as_slice();
        let b_sl = b.as_slice();
        let a_arc = a.data_arc();
        let b_arc = b.data_arc();
        let disp = self.clone();

        let (_, sync_ns) = pool.execute_split(
            plan_workers,
            measure_sync,
            out,
            |out, actual_w, _scratch| {
                let (c0, c1) = partition_range(total, 0, actual_w, align);
                self.add_slice(&a_sl[c0..c1], &b_sl[c0..c1], &mut out[c0..c1]);
                Ok(())
            },
            move |wid, actual_w, scratch| {
                let (c0, c1) = partition_range(total, wid, actual_w, align);
                let len = c1 - c0;
                if len == 0 {
                    return Ok(());
                }
                scratch.ensure_out_len(len);
                disp.add_slice(
                    &a_arc.as_slice()[c0..c1],
                    &b_arc.as_slice()[c0..c1],
                    &mut scratch.out_buf[..len],
                );
                Ok(())
            },
            |out, wid, actual_w, scratch| {
                let (c0, c1) = partition_range(total, wid, actual_w, align);
                let len = c1 - c0;
                if len > 0 {
                    out[c0..c1].copy_from_slice(&scratch.out_buf[..len]);
                }
                Ok(())
            },
        )?;
        Ok(sync_ns)
    }

    // ------------------------------------------------------------------------
    // Workload-Aware Parallel Matvec & Matmul Dispatch (Bit-Exact vs 1T)
    // ------------------------------------------------------------------------

    /// Execute dense or quantized `matvec` (`[1, k] * [n, k]^T -> [n]`) across
    /// the reusable thread pool, partitioning independent output rows `0..n`
    /// while preserving exact per-row SIMD accumulation order.
    ///
    /// Returns `(quant_metrics, workers_used, sync_ns)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matvec_parallel(
        &self,
        pool: &CpuThreadPool,
        max_workers: usize,
        weight: &CpuWeight,
        x: &CpuTensor,
        out: &mut [f32],
        k: usize,
        measure_sync: bool,
        time_blocks: bool,
    ) -> Result<(QuantKernelMetrics, usize, u64)> {
        let n = out.len();
        let encoding = weight.encoding();
        let w_data = weight.packed_bytes();
        let x_slice = x.as_slice();

        let shared_packed = if !time_blocks && encoding.is_block() {
            self.try_pack_for_encodings("matvec", x_slice, 1, k, &[encoding], measure_sync)?
        } else {
            None
        };
        let pack_ns = shared_packed.as_ref().map_or(0, |p| p.pack_ns);
        let pack_bytes = shared_packed.as_ref().map_or(0, |p| p.packed_bytes);
        let used_int_dot = shared_packed.is_some();

        // ScalarReference mode and per-block timing mode stay strictly single-threaded.
        let (_, planned_workers, row_align) =
            if self.mode == CpuExecutionMode::ScalarReference || time_blocks {
                (ParallelWorkload::SingleTokenDecode, 1, 1)
            } else {
                plan_matvec_workers(encoding, n, k, max_workers.min(pool.worker_count()))
            };

        if planned_workers <= 1 {
            let mut qm = match encoding {
                WeightEncoding::Dense(dtype) => {
                    self.dense_matvec(dtype, w_data, x_slice, out, k)?;
                    QuantKernelMetrics::default()
                }
                WeightEncoding::Block(block_enc) => self.quant_matvec_with_packed(
                    block_enc,
                    w_data,
                    x_slice,
                    shared_packed.as_ref(),
                    out,
                    k,
                    time_blocks,
                )?,
            };
            qm.act_pack_ns = pack_ns;
            qm.act_pack_bytes = pack_bytes;
            return Ok((qm, 1, 0));
        }

        let row_bytes = weight_row_bytes(encoding, k, "matvec")?;

        let w_handle = weight.clone();
        let x_arc = x.data_arc();
        let disp = self.clone();
        let packed_bg = shared_packed.clone();

        // Use dynamic cache-line-aligned tile work-stealing on large projections
        // (eliminating OS preemption tail stalls across workers), while keeping
        // static zero-atomic partitioning for small projections.
        let use_dynamic = n >= planned_workers * 128 && n.saturating_mul(k) >= 262_144;
        if use_dynamic {
            let target_tiles = (planned_workers * 4).max(8);
            let raw_tile = n.div_ceil(target_tiles);
            let tile_rows = raw_tile.div_ceil(row_align) * row_align;
            let num_tiles = n.div_ceil(tile_rows);
            let next_tile = Arc::new(AtomicUsize::new(0));
            let next_tile_bg = Arc::clone(&next_tile);

            let (used_workers, sync_ns) = pool.execute_split(
                planned_workers,
                measure_sync,
                out,
                |out, actual_w, _scratch| {
                    if actual_w == 1 {
                        return match encoding {
                            WeightEncoding::Dense(dtype) => {
                                self.dense_matvec(dtype, w_data, x_slice, out, k)
                            }
                            WeightEncoding::Block(block_enc) => {
                                let _ = self.quant_matvec_with_packed(
                                    block_enc,
                                    w_data,
                                    x_slice,
                                    shared_packed.as_ref(),
                                    out,
                                    k,
                                    false,
                                )?;
                                Ok(())
                            }
                        };
                    }
                    loop {
                        let t_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                        if t_idx >= num_tiles {
                            break;
                        }
                        let r0 = t_idx * tile_rows;
                        let r1 = (r0 + tile_rows).min(n);
                        let w_sub = &w_data[r0 * row_bytes..r1 * row_bytes];
                        match encoding {
                            WeightEncoding::Dense(dtype) => {
                                self.dense_matvec(dtype, w_sub, x_slice, &mut out[r0..r1], k)?;
                            }
                            WeightEncoding::Block(block_enc) => {
                                let _ = self.quant_matvec_with_packed(
                                    block_enc,
                                    w_sub,
                                    x_slice,
                                    shared_packed.as_ref(),
                                    &mut out[r0..r1],
                                    k,
                                    false,
                                )?;
                            }
                        }
                    }
                    Ok(())
                },
                move |_wid, _actual_w, scratch| {
                    scratch.tile_spans.clear();
                    let mut buf_cursor = 0usize;
                    let w_all = w_handle.packed_bytes();
                    let x_sl = x_arc.as_slice();
                    loop {
                        let t_idx = next_tile_bg.fetch_add(1, Ordering::Relaxed);
                        if t_idx >= num_tiles {
                            break;
                        }
                        let r0 = t_idx * tile_rows;
                        let r1 = (r0 + tile_rows).min(n);
                        let cn = r1 - r0;
                        let end_cursor = buf_cursor + cn;
                        scratch.ensure_out_len(end_cursor);
                        let w_sub = &w_all[r0 * row_bytes..r1 * row_bytes];
                        match encoding {
                            WeightEncoding::Dense(dtype) => disp.dense_matvec(
                                dtype,
                                w_sub,
                                x_sl,
                                &mut scratch.out_buf[buf_cursor..end_cursor],
                                k,
                            )?,
                            WeightEncoding::Block(block_enc) => {
                                let _ = disp.quant_matvec_with_packed(
                                    block_enc,
                                    w_sub,
                                    x_sl,
                                    packed_bg.as_ref(),
                                    &mut scratch.out_buf[buf_cursor..end_cursor],
                                    k,
                                    false,
                                )?;
                            }
                        }
                        scratch.tile_spans.push((r0, r1, buf_cursor));
                        buf_cursor = end_cursor;
                    }
                    Ok(())
                },
                |out, _wid, _actual_w, scratch| {
                    for &(r0, r1, off) in &scratch.tile_spans {
                        let cn = r1 - r0;
                        out[r0..r1].copy_from_slice(&scratch.out_buf[off..off + cn]);
                    }
                    Ok(())
                },
            )?;

            let qm = match encoding {
                WeightEncoding::Dense(_) => QuantKernelMetrics::default(),
                WeightEncoding::Block(block_enc) => QuantKernelMetrics {
                    blocks_decoded: (n as u64) * ((k / block_enc.block_elements()) as u64),
                    act_pack_ns: pack_ns,
                    act_pack_bytes: pack_bytes,
                    used_int_dot,
                    ..QuantKernelMetrics::default()
                },
            };
            return Ok((qm, used_workers, sync_ns));
        }

        let (used_workers, sync_ns) = pool.execute_split(
            planned_workers,
            measure_sync,
            out,
            |out, actual_w, _scratch| {
                // Worker 0 writes directly into `out[r0..r1]` with zero copy!
                let (r0, r1) = partition_range(n, 0, actual_w, row_align);
                let w_sub = &w_data[r0 * row_bytes..r1 * row_bytes];
                match encoding {
                    WeightEncoding::Dense(dtype) => {
                        self.dense_matvec(dtype, w_sub, x_slice, &mut out[r0..r1], k)
                    }
                    WeightEncoding::Block(block_enc) => {
                        let _ = self.quant_matvec_with_packed(
                            block_enc,
                            w_sub,
                            x_slice,
                            shared_packed.as_ref(),
                            &mut out[r0..r1],
                            k,
                            false,
                        )?;
                        Ok(())
                    }
                }
            },
            move |wid, actual_w, scratch| {
                let (r0, r1) = partition_range(n, wid, actual_w, row_align);
                let chunk_n = r1 - r0;
                if chunk_n == 0 {
                    return Ok(());
                }
                scratch.ensure_out_len(chunk_n);
                let w_sub = &w_handle.packed_bytes()[r0 * row_bytes..r1 * row_bytes];
                match encoding {
                    WeightEncoding::Dense(dtype) => disp.dense_matvec(
                        dtype,
                        w_sub,
                        x_arc.as_slice(),
                        &mut scratch.out_buf[..chunk_n],
                        k,
                    ),
                    WeightEncoding::Block(block_enc) => {
                        let _ = disp.quant_matvec_with_packed(
                            block_enc,
                            w_sub,
                            x_arc.as_slice(),
                            packed_bg.as_ref(),
                            &mut scratch.out_buf[..chunk_n],
                            k,
                            false,
                        )?;
                        Ok(())
                    }
                }
            },
            |out, wid, actual_w, scratch| {
                let (r0, r1) = partition_range(n, wid, actual_w, row_align);
                let chunk_n = r1 - r0;
                if chunk_n > 0 {
                    out[r0..r1].copy_from_slice(&scratch.out_buf[..chunk_n]);
                }
                Ok(())
            },
        )?;

        let qm = match encoding {
            WeightEncoding::Dense(_) => QuantKernelMetrics::default(),
            WeightEncoding::Block(block_enc) => QuantKernelMetrics {
                blocks_decoded: (n as u64) * ((k / block_enc.block_elements()) as u64),
                act_pack_ns: pack_ns,
                act_pack_bytes: pack_bytes,
                used_int_dot,
                ..QuantKernelMetrics::default()
            },
        };
        Ok((qm, used_workers, sync_ns))
    }

    /// Execute dense or quantized `matmul` (`[m, k] * [n, k]^T -> [m, n]`) across
    /// the reusable thread pool, reusing bounded per-worker `a_pack` and output
    /// buffers while guaranteeing bit-identical results vs 1-thread execution.
    ///
    /// Returns `(quant_metrics, workers_used, sync_ns)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_parallel(
        &self,
        pool: &CpuThreadPool,
        max_workers: usize,
        weight: &CpuWeight,
        x: &CpuTensor,
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        measure_sync: bool,
        time_scratch_alloc: bool,
        time_blocks: bool,
    ) -> Result<(QuantKernelMetrics, usize, u64)> {
        if m == 0 || n == 0 {
            return Ok((QuantKernelMetrics::default(), 1, 0));
        }
        if m == 1 {
            return self.matvec_parallel(
                pool,
                max_workers,
                weight,
                x,
                out,
                k,
                measure_sync,
                time_blocks,
            );
        }

        let encoding = weight.encoding();
        let w_data = weight.packed_bytes();
        let x_slice = x.as_slice();

        let (axis, planned_workers, align) =
            if self.mode == CpuExecutionMode::ScalarReference || time_blocks {
                (MatmulPartitionAxis::Serial, 1, 1)
            } else {
                plan_matmul_workers(m, n, k, max_workers.min(pool.worker_count()))
            };

        // Single-threaded fast path (reuses worker 0's persistent `a_pack` buffer).
        if axis == MatmulPartitionAxis::Serial || planned_workers <= 1 {
            let mut qm = QuantKernelMetrics::default();
            let mut m_start = 0usize;
            let m_step = if self.int_dot_active() && encoding.is_block() {
                GEMM_MC
            } else {
                m
            };
            while m_start < m {
                let ms = (m - m_start).min(m_step);
                let x_strip = &x_slice[m_start * k..(m_start + ms) * k];
                let shared_packed = if !time_blocks && encoding.is_block() {
                    self.try_pack_for_encodings(
                        "matmul",
                        x_strip,
                        ms,
                        k,
                        &[encoding],
                        measure_sync,
                    )?
                } else {
                    None
                };
                let (p_ns, p_bytes, p_used) = shared_packed
                    .as_ref()
                    .map_or((0, 0, false), |p| (p.pack_ns, p.packed_bytes, true));
                let mut strip_qm = QuantKernelMetrics::default();
                let (_, _) = pool.execute_split(
                    1,
                    false,
                    &mut out[m_start * n..(m_start + ms) * n],
                    |out_strip, _actual_w, scratch| {
                        strip_qm = self.run_matmul_chunk_with_packed(
                            encoding,
                            w_data,
                            x_strip,
                            shared_packed.as_ref(),
                            out_strip,
                            ms,
                            n,
                            k,
                            &mut scratch.a_pack,
                            None,
                            time_scratch_alloc,
                            time_blocks,
                        )?;
                        Ok(())
                    },
                    |_, _, _| unreachable!(),
                    |_, _, _, _| unreachable!(),
                )?;
                qm.blocks_decoded = qm.blocks_decoded.saturating_add(strip_qm.blocks_decoded);
                qm.decode_ns = qm.decode_ns.saturating_add(strip_qm.decode_ns);
                qm.scratch_alloc_ns = qm
                    .scratch_alloc_ns
                    .saturating_add(strip_qm.scratch_alloc_ns);
                qm.scratch_alloc_count = qm
                    .scratch_alloc_count
                    .saturating_add(strip_qm.scratch_alloc_count);
                qm.scratch_alloc_bytes = qm
                    .scratch_alloc_bytes
                    .saturating_add(strip_qm.scratch_alloc_bytes);
                qm.act_pack_ns = qm.act_pack_ns.saturating_add(p_ns);
                qm.act_pack_bytes = qm.act_pack_bytes.max(p_bytes);
                qm.used_int_dot |= p_used || strip_qm.used_int_dot;
                m_start += ms;
            }
            return Ok((qm, 1, 0));
        }

        let row_bytes = weight_row_bytes(encoding, k, "matmul")?;

        let mut total_sync_ns = 0u64;
        let mut total_pack_ns = 0u64;
        let mut peak_pack_bytes = 0u64;
        let mut any_int_dot = false;
        let mut last_workers = 1usize;

        match axis {
            MatmulPartitionAxis::PartitionN => {
                // Dynamic tile work-stealing along `N` (aligned to 16 / 2) eliminates
                // tail-latency stalls when Windows schedules OS work on one core,
                // while strip-mining `m` keeps every worker's `out_buf` bounded <= 1 MiB.
                let target_tiles = if n >= planned_workers * 64 {
                    (planned_workers * 3).max(6)
                } else {
                    planned_workers
                };
                let tile_rows = n
                    .div_ceil(target_tiles)
                    .div_ceil(align)
                    .saturating_mul(align)
                    .max(align);
                let num_tiles = n.div_ceil(tile_rows);
                // Worst-case per-worker output columns if one worker steals ~half of all tiles.
                let est_max_worker_n = (n / planned_workers).max(tile_rows) * 2;
                let max_nc = est_max_worker_n.min(n);
                let m_strip_base = if m.saturating_mul(max_nc) <= MAX_RETAINED_WORKER_OUT_FLOATS {
                    m
                } else {
                    let raw = (MAX_RETAINED_WORKER_OUT_FLOATS / max_nc).max(1);
                    if raw >= GEMM_MC {
                        (raw / GEMM_MC) * GEMM_MC
                    } else {
                        raw
                    }
                };
                let m_strip = if self.int_dot_active() && encoding.is_block() {
                    m_strip_base.min(GEMM_MC)
                } else {
                    m_strip_base
                };

                let mut m_start = 0usize;
                while m_start < m {
                    let ms = (m - m_start).min(m_strip);
                    let x_strip_start = m_start * k;
                    let x_strip_end = (m_start + ms) * k;
                    let shared_packed = if !time_blocks && encoding.is_block() {
                        self.try_pack_for_encodings(
                            "matmul",
                            &x_slice[x_strip_start..x_strip_end],
                            ms,
                            k,
                            &[encoding],
                            measure_sync,
                        )?
                    } else {
                        None
                    };
                    if let Some(ref sp) = shared_packed {
                        total_pack_ns = total_pack_ns.saturating_add(sp.pack_ns);
                        peak_pack_bytes = peak_pack_bytes.max(sp.packed_bytes);
                        any_int_dot = true;
                    }
                    let packed_bg = shared_packed.clone();
                    let w_handle = weight.clone();
                    let x_arc = x.data_arc();
                    let disp = self.clone();
                    let next_tile = Arc::new(AtomicUsize::new(0));
                    let next_tile_bg = Arc::clone(&next_tile);

                    let (used, sync_ns) = pool.execute_split(
                        planned_workers,
                        measure_sync,
                        out,
                        |out, actual_w, scratch| {
                            if actual_w == 1 {
                                let _ = self.run_matmul_chunk_with_packed(
                                    encoding,
                                    w_data,
                                    &x_slice[x_strip_start..x_strip_end],
                                    shared_packed.as_ref(),
                                    &mut out[m_start * n..(m_start + ms) * n],
                                    ms,
                                    n,
                                    k,
                                    &mut scratch.a_pack,
                                    None,
                                    false,
                                    false,
                                )?;
                                return Ok(());
                            }
                            loop {
                                let t_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                                if t_idx >= num_tiles {
                                    break;
                                }
                                let r0 = t_idx * tile_rows;
                                let r1 = (r0 + tile_rows).min(n);
                                let cn = r1 - r0;
                                let chunk_elems = ms * cn;
                                scratch.ensure_out_len(chunk_elems);
                                let w_sub = &w_data[r0 * row_bytes..r1 * row_bytes];
                                let _ = self.run_matmul_chunk_with_packed(
                                    encoding,
                                    w_sub,
                                    &x_slice[x_strip_start..x_strip_end],
                                    shared_packed.as_ref(),
                                    &mut scratch.out_buf[..chunk_elems],
                                    ms,
                                    cn,
                                    k,
                                    &mut scratch.a_pack,
                                    None,
                                    false,
                                    false,
                                )?;
                                for t in 0..ms {
                                    let dst = (m_start + t) * n + r0;
                                    out[dst..dst + cn]
                                        .copy_from_slice(&scratch.out_buf[t * cn..(t + 1) * cn]);
                                }
                            }
                            Ok(())
                        },
                        move |_wid, _actual_w, scratch| {
                            scratch.tile_spans.clear();
                            let mut buf_cursor = 0usize;
                            let w_all = w_handle.packed_bytes();
                            let x_sub = &x_arc.as_slice()[x_strip_start..x_strip_end];
                            loop {
                                let t_idx = next_tile_bg.fetch_add(1, Ordering::Relaxed);
                                if t_idx >= num_tiles {
                                    break;
                                }
                                let r0 = t_idx * tile_rows;
                                let r1 = (r0 + tile_rows).min(n);
                                let cn = r1 - r0;
                                let chunk_elems = ms * cn;
                                let end_cursor = buf_cursor + chunk_elems;
                                scratch.ensure_out_len(end_cursor);
                                let w_sub = &w_all[r0 * row_bytes..r1 * row_bytes];
                                let _ = disp.run_matmul_chunk_with_packed(
                                    encoding,
                                    w_sub,
                                    x_sub,
                                    packed_bg.as_ref(),
                                    &mut scratch.out_buf[buf_cursor..end_cursor],
                                    ms,
                                    cn,
                                    k,
                                    &mut scratch.a_pack,
                                    None,
                                    false,
                                    false,
                                )?;
                                scratch.tile_spans.push((r0, r1, buf_cursor));
                                buf_cursor = end_cursor;
                            }
                            Ok(())
                        },
                        |out, _wid, _actual_w, scratch| {
                            for &(r0, r1, off) in &scratch.tile_spans {
                                let cn = r1 - r0;
                                for t in 0..ms {
                                    let dst = (m_start + t) * n + r0;
                                    let src = off + t * cn;
                                    out[dst..dst + cn]
                                        .copy_from_slice(&scratch.out_buf[src..src + cn]);
                                }
                            }
                            Ok(())
                        },
                    )?;
                    last_workers = used;
                    total_sync_ns = total_sync_ns.saturating_add(sync_ns);
                    m_start += ms;
                }
            }
            MatmulPartitionAxis::PartitionM => {
                let w_handle = weight.clone();
                let x_arc = x.data_arc();
                let disp = self.clone();
                let used_int_flag = Arc::new(AtomicBool::new(false));
                let used_int_bg = Arc::clone(&used_int_flag);
                let (used, sync_ns) = pool.execute_split(
                    planned_workers,
                    measure_sync,
                    out,
                    |out, actual_w, scratch| {
                        let (m0, m1) = partition_range(m, 0, actual_w, align);
                        let cm = m1 - m0;
                        if cm == 0 {
                            return Ok(());
                        }
                        let x_sub = &x_slice[m0 * k..m1 * k];
                        let sp = if encoding.is_block() {
                            self.try_pack_for_encodings("matmul", x_sub, cm, k, &[encoding], false)?
                        } else {
                            None
                        };
                        if sp.is_some() {
                            used_int_flag.store(true, Ordering::Relaxed);
                        }
                        let _ = self.run_matmul_chunk_with_packed(
                            encoding,
                            w_data,
                            x_sub,
                            sp.as_ref(),
                            &mut out[m0 * n..m1 * n],
                            cm,
                            n,
                            k,
                            &mut scratch.a_pack,
                            None,
                            false,
                            false,
                        )?;
                        Ok(())
                    },
                    move |wid, actual_w, scratch| {
                        let (m0, m1) = partition_range(m, wid, actual_w, align);
                        let cm = m1 - m0;
                        if cm == 0 {
                            return Ok(());
                        }
                        let chunk_elems = cm * n;
                        scratch.out_buf.resize(chunk_elems, 0.0f32);
                        let x_sub = &x_arc.as_slice()[m0 * k..m1 * k];
                        let sp = if encoding.is_block() {
                            disp.try_pack_for_encodings("matmul", x_sub, cm, k, &[encoding], false)?
                        } else {
                            None
                        };
                        if sp.is_some() {
                            used_int_bg.store(true, Ordering::Relaxed);
                        }
                        let _ = disp.run_matmul_chunk_with_packed(
                            encoding,
                            w_handle.packed_bytes(),
                            x_sub,
                            sp.as_ref(),
                            &mut scratch.out_buf[..chunk_elems],
                            cm,
                            n,
                            k,
                            &mut scratch.a_pack,
                            None,
                            false,
                            false,
                        )?;
                        Ok(())
                    },
                    |out, wid, actual_w, scratch| {
                        let (m0, m1) = partition_range(m, wid, actual_w, align);
                        let cm = m1 - m0;
                        if cm > 0 {
                            out[m0 * n..m1 * n].copy_from_slice(&scratch.out_buf[..cm * n]);
                        }
                        Ok(())
                    },
                )?;
                last_workers = used;
                total_sync_ns = sync_ns;
                any_int_dot = used_int_flag.load(Ordering::Relaxed);
            }
            MatmulPartitionAxis::Serial => unreachable!(),
        }

        let qm = match encoding {
            WeightEncoding::Dense(_) => QuantKernelMetrics::default(),
            WeightEncoding::Block(block_enc) => {
                let m_tiles = if any_int_dot {
                    m.div_ceil(4) as u64
                } else {
                    m.div_ceil(GEMM_MC) as u64
                };
                QuantKernelMetrics {
                    blocks_decoded: m_tiles
                        * (n as u64)
                        * ((k / block_enc.block_elements()) as u64),
                    act_pack_ns: total_pack_ns,
                    act_pack_bytes: peak_pack_bytes,
                    used_int_dot: any_int_dot,
                    ..QuantKernelMetrics::default()
                }
            }
        };
        Ok((qm, last_workers, total_sync_ns))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_matmul_chunk_with_packed(
        &self,
        encoding: WeightEncoding,
        w_data: &[u8],
        x: &[f32],
        packed: Option<&SharedPackedActivations>,
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
        time_scratch_alloc: bool,
        time_blocks: bool,
    ) -> Result<QuantKernelMetrics> {
        match encoding {
            WeightEncoding::Dense(dtype) => {
                self.dense_matmul_prepacked(dtype, w_data, x, out, m, n, k, a_pack, prepacked)?;
                Ok(QuantKernelMetrics::default())
            }
            WeightEncoding::Block(block_enc) => self.quant_matmul_with_packed(
                block_enc,
                w_data,
                x,
                packed,
                out,
                m,
                n,
                k,
                a_pack,
                prepacked,
                time_scratch_alloc,
                time_blocks,
            ),
        }
    }

    // ------------------------------------------------------------------------
    // Runtime 5D: Grouped Same-Input Linear Projection Dispatcher
    // ------------------------------------------------------------------------

    /// Execute multiple independent single-token (`M = 1`) linear projections
    /// sharing the same input `x` (`[1, k]`) inside ONE coordinated worker-pool
    /// dispatch using dynamic aligned tile work-stealing across all projections.
    ///
    /// Guarantees bit-for-bit equality with independent `matvec` execution and
    /// across `1T`, `2T`, `4T`, and `8T`, with zero weight concatenation or copying.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matvec_grouped_parallel(
        &self,
        pool: &CpuThreadPool,
        max_workers: usize,
        weights: &[CpuWeight],
        x: &CpuTensor,
        outs: &mut [Vec<f32>],
        k: usize,
        measure_sync: bool,
    ) -> Result<(Vec<QuantKernelMetrics>, usize, u64)> {
        let num_proj = weights.len();
        let mut row_bytes_list = Vec::with_capacity(num_proj);
        let mut encodings_list = Vec::with_capacity(num_proj);
        let mut total_rows = 0usize;
        let mut total_cost = 0u64;
        let mut row_costs = Vec::with_capacity(num_proj);
        let int_dot_active = self.int_dot_active();
        for (w, out) in weights.iter().zip(outs.iter()) {
            let enc = w.encoding();
            encodings_list.push(enc);
            row_bytes_list.push(weight_row_bytes(enc, k, "linear_grouped")?);
            let n_p = out.len();
            let rc = estimate_row_compute_cost(enc, k, 1, self.active_tier, int_dot_active);
            row_costs.push((n_p, rc));
            total_rows = total_rows.saturating_add(n_p);
            total_cost = total_cost.saturating_add((n_p as u64).saturating_mul(rc));
        }

        let x_slice = x.as_slice();
        // Pack temporary Q8_0 and/or Q8_K activations ONCE for the entire grouped
        // call (e.g., Q/K/V, Gate/Up, or MoE experts' Gate/Up) and reuse across
        // every compatible projection and worker!
        let shared_packed = self.try_pack_for_encodings(
            "linear_grouped",
            x_slice,
            1,
            k,
            &encodings_list,
            measure_sync,
        )?;
        let pack_ns = shared_packed.as_ref().map_or(0, |p| p.pack_ns);
        let pack_bytes = shared_packed.as_ref().map_or(0, |p| p.packed_bytes);
        let used_int_dot = shared_packed.is_some();

        let eff_workers = if self.mode == CpuExecutionMode::ScalarReference {
            1
        } else {
            max_workers.min(pool.worker_count())
        };
        let min_parallel_cost = (MATVEC_MIN_PARALLEL_MACS as u64) * 8;
        let min_cost_per_worker = 393_216u64; // ~49k dense MACs or ~20k Q4_K MACs per worker
        let planned_workers =
            if eff_workers <= 1 || total_cost < min_parallel_cost || total_rows < 16 {
                1
            } else {
                eff_workers
                    .min(((total_cost / min_cost_per_worker) as usize).max(1))
                    .min((total_rows / 16).max(1))
            };

        let n_list: Vec<usize> = outs.iter().map(Vec::len).collect();
        let make_metrics = || -> Vec<QuantKernelMetrics> {
            weights
                .iter()
                .zip(n_list.iter())
                .enumerate()
                .map(|(idx, (w, &n_p))| match w.encoding() {
                    WeightEncoding::Dense(_) => QuantKernelMetrics::default(),
                    WeightEncoding::Block(enc) => QuantKernelMetrics {
                        blocks_decoded: (n_p as u64) * ((k / enc.block_elements()) as u64),
                        act_pack_ns: if idx == 0 { pack_ns } else { 0 },
                        act_pack_bytes: if idx == 0 { pack_bytes } else { 0 },
                        used_int_dot,
                        ..QuantKernelMetrics::default()
                    },
                })
                .collect()
        };

        if planned_workers <= 1 {
            for (w, out) in weights.iter().zip(outs.iter_mut()) {
                match w.encoding() {
                    WeightEncoding::Dense(dtype) => {
                        self.dense_matvec(dtype, w.packed_bytes(), x_slice, out, k)?;
                    }
                    WeightEncoding::Block(enc) => {
                        let _ = self.quant_matvec_with_packed(
                            enc,
                            w.packed_bytes(),
                            x_slice,
                            shared_packed.as_ref(),
                            out,
                            k,
                            false,
                        )?;
                    }
                }
            }
            return Ok((make_metrics(), 1, 0));
        }

        // Cost-weighted, projection-boundary-preserving dynamic tile work-stealing:
        // - Balances mixed dense/quantized encodings by estimated row cost.
        // - Never splits a single tile across two projection weight buffers (preserving
        //   NR=4 alignment and hardware prefetch streams).
        // - Dynamically masks OS preemption and SMT sibling variance.
        // - Guarantees bit-exact determinism across 1T/2T/4T/8T and vs ungrouped matvec.
        let is_smt =
            pool.is_smt_oversubscribed() || planned_workers > self.capabilities.physical_cores;
        let tiles = build_cost_weighted_tiles(&row_costs, planned_workers, is_smt, false);
        let num_tiles = tiles.len();
        let run_workers = planned_workers.min(num_tiles.max(1));
        if run_workers <= 1 {
            for (w, out) in weights.iter().zip(outs.iter_mut()) {
                match w.encoding() {
                    WeightEncoding::Dense(dtype) => {
                        self.dense_matvec(dtype, w.packed_bytes(), x_slice, out, k)?;
                    }
                    WeightEncoding::Block(enc) => {
                        let _ = self.quant_matvec_with_packed(
                            enc,
                            w.packed_bytes(),
                            x_slice,
                            shared_packed.as_ref(),
                            out,
                            k,
                            false,
                        )?;
                    }
                }
            }
            return Ok((make_metrics(), 1, 0));
        }

        let tiles_arc = Arc::new(tiles);
        let tiles_bg = Arc::clone(&tiles_arc);
        let row_bytes_arc = Arc::new(row_bytes_list);
        let row_bytes_bg = Arc::clone(&row_bytes_arc);
        let weights_arc: Arc<Vec<CpuWeight>> = Arc::new(weights.to_vec());
        let x_arc = x.data_arc();
        let packed_bg = shared_packed.clone();
        let disp = self.clone();
        let next_tile = Arc::new(AtomicUsize::new(0));
        let next_tile_bg = Arc::clone(&next_tile);
        let abort = Arc::new(AtomicBool::new(false));
        let abort_bg = Arc::clone(&abort);

        let (used_workers, sync_ns) = pool.execute_split(
            run_workers,
            measure_sync,
            outs,
            |outs, actual_w, _scratch| {
                if actual_w == 1 {
                    for (w, out) in weights.iter().zip(outs.iter_mut()) {
                        match w.encoding() {
                            WeightEncoding::Dense(dtype) => {
                                self.dense_matvec(dtype, w.packed_bytes(), x_slice, out, k)?;
                            }
                            WeightEncoding::Block(enc) => {
                                let _ = self.quant_matvec_with_packed(
                                    enc,
                                    w.packed_bytes(),
                                    x_slice,
                                    shared_packed.as_ref(),
                                    out,
                                    k,
                                    false,
                                )?;
                            }
                        }
                    }
                    return Ok(());
                }
                loop {
                    if abort.load(Ordering::Relaxed) {
                        break;
                    }
                    let t_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                    if t_idx >= num_tiles {
                        break;
                    }
                    let (p_idx, r0, r1) = tiles_arc[t_idx];
                    let rb = row_bytes_arc[p_idx];
                    let w = &weights[p_idx];
                    let w_sub = &w.packed_bytes()[r0 * rb..r1 * rb];
                    let res = match w.encoding() {
                        WeightEncoding::Dense(dtype) => {
                            self.dense_matvec(dtype, w_sub, x_slice, &mut outs[p_idx][r0..r1], k)
                        }
                        WeightEncoding::Block(enc) => self
                            .quant_matvec_with_packed(
                                enc,
                                w_sub,
                                x_slice,
                                shared_packed.as_ref(),
                                &mut outs[p_idx][r0..r1],
                                k,
                                false,
                            )
                            .map(|_| ()),
                    };
                    if let Err(err) = res {
                        abort.store(true, Ordering::Relaxed);
                        return Err(err);
                    }
                }
                Ok(())
            },
            move |_wid, _actual_w, scratch| {
                scratch.grouped_tile_spans.clear();
                let mut cursor = 0usize;
                let x_sl = x_arc.as_slice();
                loop {
                    if abort_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    let t_idx = next_tile_bg.fetch_add(1, Ordering::Relaxed);
                    if t_idx >= num_tiles {
                        break;
                    }
                    let (p_idx, r0, r1) = tiles_bg[t_idx];
                    let cn = r1 - r0;
                    let rb = row_bytes_bg[p_idx];
                    let end_cursor = cursor + cn;
                    scratch.ensure_out_len(end_cursor);
                    let w = &weights_arc[p_idx];
                    let w_sub = &w.packed_bytes()[r0 * rb..r1 * rb];
                    let res = match w.encoding() {
                        WeightEncoding::Dense(dtype) => disp.dense_matvec(
                            dtype,
                            w_sub,
                            x_sl,
                            &mut scratch.out_buf[cursor..end_cursor],
                            k,
                        ),
                        WeightEncoding::Block(enc) => disp
                            .quant_matvec_with_packed(
                                enc,
                                w_sub,
                                x_sl,
                                packed_bg.as_ref(),
                                &mut scratch.out_buf[cursor..end_cursor],
                                k,
                                false,
                            )
                            .map(|_| ()),
                    };
                    if let Err(err) = res {
                        abort_bg.store(true, Ordering::Relaxed);
                        return Err(err);
                    }
                    scratch.grouped_tile_spans.push((p_idx, r0, r1, cursor));
                    cursor = end_cursor;
                }
                Ok(())
            },
            |outs, _wid, _actual_w, scratch| {
                for &(p_idx, r0, r1, off) in &scratch.grouped_tile_spans {
                    let cn = r1 - r0;
                    outs[p_idx][r0..r1].copy_from_slice(&scratch.out_buf[off..off + cn]);
                }
                Ok(())
            },
        )?;

        Ok((make_metrics(), used_workers, sync_ns))
    }

    /// Execute multiple independent multi-token (`M > 1`) linear projections
    /// sharing the same input `x` (`[m, k]`) inside ONE coordinated worker-pool
    /// dispatch per `m`-strip (`<= GEMM_MC`), reusing a shared pre-packed
    /// [`PackedActivationStrip`] across all workers and projections!
    ///
    /// Guarantees bit-for-bit equality with independent `matmul` execution and
    /// across `1T`, `2T`, `4T`, and `8T`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_grouped_parallel(
        &self,
        pool: &CpuThreadPool,
        max_workers: usize,
        weights: &[CpuWeight],
        x: &CpuTensor,
        outs: &mut [Vec<f32>],
        m: usize,
        k: usize,
        measure_sync: bool,
    ) -> Result<(Vec<QuantKernelMetrics>, usize, u64)> {
        if m == 0 {
            return Ok((vec![QuantKernelMetrics::default(); weights.len()], 1, 0));
        }
        if m == 1 {
            return self.matvec_grouped_parallel(
                pool,
                max_workers,
                weights,
                x,
                outs,
                k,
                measure_sync,
            );
        }

        let num_proj = weights.len();
        let mut n_list = Vec::with_capacity(num_proj);
        let mut row_bytes_list = Vec::with_capacity(num_proj);
        let mut encodings_list = Vec::with_capacity(num_proj);
        let mut total_rows = 0usize;
        for w in weights {
            let n_p = w.shape()[0];
            n_list.push(n_p);
            encodings_list.push(w.encoding());
            row_bytes_list.push(weight_row_bytes(w.encoding(), k, "linear_grouped")?);
            total_rows = total_rows.saturating_add(n_p);
        }

        let int_dot_active = self.int_dot_active();
        let make_metrics =
            |pack_ns: u64, pack_bytes: u64, used_int: bool| -> Vec<QuantKernelMetrics> {
                let m_tiles = if used_int {
                    m.div_ceil(4) as u64
                } else {
                    m.div_ceil(GEMM_MC) as u64
                };
                weights
                    .iter()
                    .zip(n_list.iter())
                    .enumerate()
                    .map(|(idx, (w, &n_p))| match w.encoding() {
                        WeightEncoding::Dense(_) => QuantKernelMetrics::default(),
                        WeightEncoding::Block(enc) => QuantKernelMetrics {
                            blocks_decoded: m_tiles
                                * (n_p as u64)
                                * ((k / enc.block_elements()) as u64),
                            act_pack_ns: if idx == 0 { pack_ns } else { 0 },
                            act_pack_bytes: if idx == 0 { pack_bytes } else { 0 },
                            used_int_dot: used_int,
                            ..QuantKernelMetrics::default()
                        },
                    })
                    .collect()
            };

        let x_slice = x.as_slice();
        let total_macs = m.saturating_mul(total_rows).saturating_mul(k);
        let eff_workers = if self.mode == CpuExecutionMode::ScalarReference {
            1
        } else {
            max_workers.min(pool.worker_count())
        };
        let planned_workers = if eff_workers <= 1 || total_macs < MATMUL_MIN_PARALLEL_MACS {
            1
        } else {
            eff_workers.min((total_macs / MATMUL_MIN_PARALLEL_MACS).max(1))
        };

        // Even on 1T, reuse shared packed activations (both FP32 `PackedActivationStrip`
        // and temporary `Q8_0`/`Q8_K` blocks) per `GEMM_MC` strip across all grouped
        // projections sharing the same input `x`!
        if planned_workers <= 1 {
            let mut total_pack_ns = 0u64;
            let mut peak_pack_bytes = 0u64;
            let mut any_int = false;
            let mut m_start = 0usize;
            while m_start < m {
                let ms = (m - m_start).min(GEMM_MC);
                let x_strip = &x_slice[m_start * k..(m_start + ms) * k];
                let shared_packed = self.try_pack_for_encodings(
                    "linear_grouped",
                    x_strip,
                    ms,
                    k,
                    &encodings_list,
                    measure_sync,
                )?;
                if let Some(ref sp) = shared_packed {
                    total_pack_ns = total_pack_ns.saturating_add(sp.pack_ns);
                    peak_pack_bytes = peak_pack_bytes.max(sp.packed_bytes);
                    any_int = true;
                }
                let need_fp32_strip =
                    shared_packed.is_none() || encodings_list.iter().any(|e| !e.is_block());
                let prepacked = need_fp32_strip
                    .then(|| PackedActivationStrip::try_pack(x_strip, ms, k))
                    .flatten();
                let (_, _) = pool.execute_split(
                    1,
                    false,
                    outs,
                    |outs, _w, scratch| {
                        for (p_idx, (w, out)) in weights.iter().zip(outs.iter_mut()).enumerate() {
                            let n_p = n_list[p_idx];
                            if n_p == 0 {
                                continue;
                            }
                            let _ = self.run_matmul_chunk_with_packed(
                                w.encoding(),
                                w.packed_bytes(),
                                x_strip,
                                shared_packed.as_ref(),
                                &mut out[m_start * n_p..(m_start + ms) * n_p],
                                ms,
                                n_p,
                                k,
                                &mut scratch.a_pack,
                                prepacked.as_ref(),
                                false,
                                false,
                            )?;
                        }
                        Ok(())
                    },
                    |_, _, _| unreachable!(),
                    |_, _, _, _| unreachable!(),
                )?;
                m_start += ms;
            }
            return Ok((make_metrics(total_pack_ns, peak_pack_bytes, any_int), 1, 0));
        }

        // Build unified cost-weighted, NR=2-aligned dynamic tile queue across
        // all projections so mixed encodings and unequal widths balance smoothly.
        let proj_rows_and_cost: Vec<(usize, u64)> = weights
            .iter()
            .zip(n_list.iter())
            .map(|(w, &n_p)| {
                (
                    n_p,
                    estimate_row_compute_cost(w.encoding(), k, m, self.active_tier, int_dot_active),
                )
            })
            .collect();
        let is_smt =
            pool.is_smt_oversubscribed() || planned_workers > self.capabilities.physical_cores;
        let tiles = build_cost_weighted_tiles(&proj_rows_and_cost, planned_workers, is_smt, true);
        let max_tile_cols = tiles.iter().map(|&(_, r0, r1)| r1 - r0).max().unwrap_or(0);
        let num_tiles = tiles.len();
        let run_workers = planned_workers.min(num_tiles.max(1));

        // Bound per-worker output scratch <= MAX_RETAINED_WORKER_OUT_FLOATS (1 MiB)
        // without artificially splitting moderate prompts (e.g. M=34 on 1.7B Gate/Up)
        // into multiple m-strips that would double weight reads from DRAM.
        let est_max_worker_n = total_rows
            .div_ceil(run_workers)
            .saturating_add(max_tile_cols)
            .min(total_rows);
        let max_ms_by_buf = MAX_RETAINED_WORKER_OUT_FLOATS
            .checked_div(est_max_worker_n)
            .map_or(GEMM_MC, |v| v.max(1));
        let m_strip = max_ms_by_buf.min(GEMM_MC);

        let tiles_arc = Arc::new(tiles);
        let n_arc = Arc::new(n_list.clone());
        let row_bytes_arc = Arc::new(row_bytes_list);
        let weights_arc: Arc<Vec<CpuWeight>> = Arc::new(weights.to_vec());

        let mut total_sync_ns = 0u64;
        let mut total_pack_ns = 0u64;
        let mut peak_pack_bytes = 0u64;
        let mut any_int = false;
        let mut last_workers = 1usize;
        let mut m_start = 0usize;
        while m_start < m {
            let ms = (m - m_start).min(m_strip);
            let x_strip_start = m_start * k;
            let x_strip_end = (m_start + ms) * k;
            let x_strip_slice = &x_slice[x_strip_start..x_strip_end];
            let shared_packed = self.try_pack_for_encodings(
                "linear_grouped",
                x_strip_slice,
                ms,
                k,
                &encodings_list,
                measure_sync,
            )?;
            if let Some(ref sp) = shared_packed {
                total_pack_ns = total_pack_ns.saturating_add(sp.pack_ns);
                peak_pack_bytes = peak_pack_bytes.max(sp.packed_bytes);
                any_int = true;
            }
            let packed_bg = shared_packed.clone();
            // Pre-pack shared FP32 strip only when needed and fitting comfortably in L2 cache.
            let need_fp32_strip =
                shared_packed.is_none() || encodings_list.iter().any(|e| !e.is_block());
            let prepacked: Option<Arc<PackedActivationStrip>> = if need_fp32_strip
                && x_strip_slice.len().saturating_mul(4) <= GROUPED_SHARED_PREPACK_MAX_BYTES
            {
                PackedActivationStrip::try_pack(x_strip_slice, ms, k).map(Arc::new)
            } else {
                None
            };
            let prepacked_bg = prepacked.clone();
            let tiles_bg = Arc::clone(&tiles_arc);
            let row_bytes_bg = Arc::clone(&row_bytes_arc);
            let weights_bg = Arc::clone(&weights_arc);
            let x_arc = x.data_arc();
            let disp = self.clone();
            let next_tile = Arc::new(AtomicUsize::new(0));
            let next_tile_bg = Arc::clone(&next_tile);

            let (used, sync_ns) = pool.execute_split(
                run_workers,
                measure_sync,
                outs,
                |outs, actual_w, scratch| {
                    if actual_w == 1 {
                        for (p_idx, (w, out)) in weights.iter().zip(outs.iter_mut()).enumerate() {
                            let n_p = n_arc[p_idx];
                            if n_p == 0 {
                                continue;
                            }
                            let _ = self.run_matmul_chunk_with_packed(
                                w.encoding(),
                                w.packed_bytes(),
                                x_strip_slice,
                                shared_packed.as_ref(),
                                &mut out[m_start * n_p..(m_start + ms) * n_p],
                                ms,
                                n_p,
                                k,
                                &mut scratch.a_pack,
                                prepacked.as_deref(),
                                false,
                                false,
                            )?;
                        }
                        return Ok(());
                    }
                    loop {
                        let t_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                        if t_idx >= num_tiles {
                            break;
                        }
                        let (p_idx, r0, r1) = tiles_arc[t_idx];
                        let cn = r1 - r0;
                        let n_p = n_arc[p_idx];
                        let rb = row_bytes_arc[p_idx];
                        let chunk_elems = ms * cn;
                        scratch.ensure_out_len(chunk_elems);
                        let w = &weights[p_idx];
                        let w_sub = &w.packed_bytes()[r0 * rb..r1 * rb];
                        let _ = self.run_matmul_chunk_with_packed(
                            w.encoding(),
                            w_sub,
                            x_strip_slice,
                            shared_packed.as_ref(),
                            &mut scratch.out_buf[..chunk_elems],
                            ms,
                            cn,
                            k,
                            &mut scratch.a_pack,
                            prepacked.as_deref(),
                            false,
                            false,
                        )?;
                        let dst_out = &mut outs[p_idx];
                        for t in 0..ms {
                            let dst = (m_start + t) * n_p + r0;
                            dst_out[dst..dst + cn]
                                .copy_from_slice(&scratch.out_buf[t * cn..(t + 1) * cn]);
                        }
                    }
                    Ok(())
                },
                move |_wid, _actual_w, scratch| {
                    scratch.grouped_tile_spans.clear();
                    let mut buf_cursor = 0usize;
                    let x_sub = &x_arc.as_slice()[x_strip_start..x_strip_end];
                    loop {
                        let t_idx = next_tile_bg.fetch_add(1, Ordering::Relaxed);
                        if t_idx >= num_tiles {
                            break;
                        }
                        let (p_idx, r0, r1) = tiles_bg[t_idx];
                        let cn = r1 - r0;
                        let rb = row_bytes_bg[p_idx];
                        let chunk_elems = ms * cn;
                        let end_cursor = buf_cursor + chunk_elems;
                        scratch.ensure_out_len(end_cursor);
                        let w = &weights_bg[p_idx];
                        let w_sub = &w.packed_bytes()[r0 * rb..r1 * rb];
                        let _ = disp.run_matmul_chunk_with_packed(
                            w.encoding(),
                            w_sub,
                            x_sub,
                            packed_bg.as_ref(),
                            &mut scratch.out_buf[buf_cursor..end_cursor],
                            ms,
                            cn,
                            k,
                            &mut scratch.a_pack,
                            prepacked_bg.as_deref(),
                            false,
                            false,
                        )?;
                        scratch.grouped_tile_spans.push((p_idx, r0, r1, buf_cursor));
                        buf_cursor = end_cursor;
                    }
                    Ok(())
                },
                |outs, _wid, _actual_w, scratch| {
                    for &(p_idx, r0, r1, off) in &scratch.grouped_tile_spans {
                        let cn = r1 - r0;
                        let n_p = n_arc[p_idx];
                        let dst_out = &mut outs[p_idx];
                        for t in 0..ms {
                            let dst = (m_start + t) * n_p + r0;
                            let src = off + t * cn;
                            dst_out[dst..dst + cn].copy_from_slice(&scratch.out_buf[src..src + cn]);
                        }
                    }
                    Ok(())
                },
            )?;
            last_workers = used;
            total_sync_ns = total_sync_ns.saturating_add(sync_ns);
            m_start += ms;
        }

        Ok((
            make_metrics(total_pack_ns, peak_pack_bytes, any_int),
            last_workers,
            total_sync_ns,
        ))
    }

    /// Execute a batch of independent `(input_i, weight_i)` linear projections
    /// (with potentially different `m_i`, `n_i`, `k_i`, and encodings) in ONE
    /// coordinated cost-weighted dynamic tile dispatch.
    ///
    /// Used for sparse MoE selected expert `down` projections in decode and
    /// concurrent budget-bounded expert waves in prefill. Preserves bit-exact
    /// outputs against sequential independent `linear` execution and across
    /// `1T`, `2T`, `4T`, and `8T`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_batch_parallel(
        &self,
        pool: &CpuThreadPool,
        max_workers: usize,
        inputs: &[CpuTensor],
        weights: &[CpuWeight],
        outs: &mut [Vec<f32>],
        measure_sync: bool,
    ) -> Result<(Vec<QuantKernelMetrics>, usize, u64)> {
        let num_ops = weights.len();
        if num_ops == 0 {
            return Ok((Vec::new(), 1, 0));
        }
        let int_dot_active = self.int_dot_active();
        let mut op_meta: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(num_ops);
        let mut total_cost = 0u64;
        let mut op_rows_and_cost = Vec::with_capacity(num_ops);
        for (inp, w) in inputs.iter().zip(weights.iter()) {
            let m_i = inp.shape()[0];
            let k_i = inp.shape()[1];
            let n_i = w.shape()[0];
            let rb_i = weight_row_bytes(w.encoding(), k_i, "linear_batch")?;
            let rc =
                estimate_row_compute_cost(w.encoding(), k_i, m_i, self.active_tier, int_dot_active);
            op_meta.push((m_i, n_i, k_i, rb_i));
            op_rows_and_cost.push((n_i, rc));
            total_cost = total_cost.saturating_add((n_i as u64).saturating_mul(rc));
        }

        // In FastIntDotSimd mode, pack temporary activations per unique immutable
        // `CpuTensor` (`Arc::ptr_eq` + exact shape) within this single call so MoE
        // expert `[gate, up]` pairs reuse one packed activation buffer cleanly!
        let mut op_packed: Vec<Option<SharedPackedActivations>> = vec![None; num_ops];
        let mut total_pack_ns = 0u64;
        let mut peak_pack_bytes = 0u64;
        let mut any_int_dot = false;
        if self.mode == CpuExecutionMode::FastIntDotSimd {
            // Group op indices sharing the exact same live immutable `Arc<PooledBuffer>` + shape.
            let mut visited = vec![false; num_ops];
            for i in 0..num_ops {
                if visited[i] {
                    continue;
                }
                let mut group_ops = vec![i];
                let mut group_encs = vec![weights[i].encoding()];
                visited[i] = true;
                for j in (i + 1)..num_ops {
                    if !visited[j] && inputs[i].same_backing_and_shape(&inputs[j]) {
                        visited[j] = true;
                        group_ops.push(j);
                        group_encs.push(weights[j].encoding());
                    }
                }
                let (m_i, _, k_i, _) = op_meta[i];
                // Pack full tensor directly when `m_i <= GEMM_MC` (covers all decode + most expert batches);
                // very tall `m_i > GEMM_MC` strips pack per-tile to stay bounded under `max_temp_act_quant_bytes`.
                if m_i <= GEMM_MC {
                    let sp = self.try_pack_for_encodings(
                        "linear_batch",
                        inputs[i].as_slice(),
                        m_i,
                        k_i,
                        &group_encs,
                        measure_sync,
                    )?;
                    if let Some(sp) = sp {
                        total_pack_ns = total_pack_ns.saturating_add(sp.pack_ns);
                        peak_pack_bytes = peak_pack_bytes.max(sp.packed_bytes);
                        any_int_dot = true;
                        for &idx in &group_ops {
                            op_packed[idx] = Some(sp.clone());
                        }
                    }
                }
            }
        }

        let make_metrics = |meta: &[(usize, usize, usize, usize)]| -> Vec<QuantKernelMetrics> {
            weights
                .iter()
                .zip(meta.iter())
                .enumerate()
                .map(|(idx, (w, &(m_i, n_i, k_i, _)))| match w.encoding() {
                    WeightEncoding::Dense(_) => QuantKernelMetrics::default(),
                    WeightEncoding::Block(enc) => {
                        let m_tiles = if m_i <= 1 {
                            m_i as u64
                        } else if any_int_dot {
                            m_i.div_ceil(4) as u64
                        } else {
                            m_i.div_ceil(GEMM_MC) as u64
                        };
                        QuantKernelMetrics {
                            blocks_decoded: m_tiles
                                * (n_i as u64)
                                * ((k_i / enc.block_elements()) as u64),
                            act_pack_ns: if idx == 0 { total_pack_ns } else { 0 },
                            act_pack_bytes: if idx == 0 { peak_pack_bytes } else { 0 },
                            used_int_dot: any_int_dot,
                            ..QuantKernelMetrics::default()
                        }
                    }
                })
                .collect()
        };

        let eff_workers = if self.mode == CpuExecutionMode::ScalarReference {
            1
        } else {
            max_workers.min(pool.worker_count())
        };
        let min_parallel_cost = (MATVEC_MIN_PARALLEL_MACS as u64) * 8;
        let planned_workers = if eff_workers <= 1 || total_cost < min_parallel_cost {
            1
        } else {
            eff_workers.min(((total_cost / 393_216u64) as usize).max(1))
        };

        if planned_workers <= 1 {
            let mut a_pack = Vec::new();
            for (op_idx, ((inp, w), out)) in inputs
                .iter()
                .zip(weights.iter())
                .zip(outs.iter_mut())
                .enumerate()
            {
                let (m_i, n_i, k_i, _) = op_meta[op_idx];
                if m_i == 0 || n_i == 0 {
                    continue;
                }
                if m_i == 1 {
                    match w.encoding() {
                        WeightEncoding::Dense(dtype) => {
                            self.dense_matvec(dtype, w.packed_bytes(), inp.as_slice(), out, k_i)?;
                        }
                        WeightEncoding::Block(enc) => {
                            let _ = self.quant_matvec_with_packed(
                                enc,
                                w.packed_bytes(),
                                inp.as_slice(),
                                op_packed[op_idx].as_ref(),
                                out,
                                k_i,
                                false,
                            )?;
                        }
                    }
                } else if let Some(ref sp) = op_packed[op_idx] {
                    let _ = self.run_matmul_chunk_with_packed(
                        w.encoding(),
                        w.packed_bytes(),
                        inp.as_slice(),
                        Some(sp),
                        out,
                        m_i,
                        n_i,
                        k_i,
                        &mut a_pack,
                        None,
                        false,
                        false,
                    )?;
                } else {
                    let mut ms0 = 0usize;
                    while ms0 < m_i {
                        let ms = (m_i - ms0).min(GEMM_MC);
                        let x_sub = &inp.as_slice()[ms0 * k_i..(ms0 + ms) * k_i];
                        let sp = if w.encoding().is_block() {
                            self.try_pack_for_encodings(
                                "linear_batch",
                                x_sub,
                                ms,
                                k_i,
                                &[w.encoding()],
                                false,
                            )?
                        } else {
                            None
                        };
                        let _ = self.run_matmul_chunk_with_packed(
                            w.encoding(),
                            w.packed_bytes(),
                            x_sub,
                            sp.as_ref(),
                            &mut out[ms0 * n_i..(ms0 + ms) * n_i],
                            ms,
                            n_i,
                            k_i,
                            &mut a_pack,
                            None,
                            false,
                            false,
                        )?;
                        ms0 += ms;
                    }
                }
            }
            return Ok((make_metrics(&op_meta), 1, 0));
        }

        // Build cost-weighted tiles split along both `m_strip <= GEMM_MC` and
        // `NR`-aligned output rows so per-worker scratch stays bounded <= 1 MiB
        // even under severely imbalanced MoE expert token assignments.
        let any_matmul = op_meta.iter().any(|&(m_i, _, _, _)| m_i > 1);
        let is_smt =
            pool.is_smt_oversubscribed() || planned_workers > self.capabilities.physical_cores;
        let base_tiles =
            build_cost_weighted_tiles(&op_rows_and_cost, planned_workers, is_smt, any_matmul);
        // Each batch tile is `(op_idx, m_start, m_end, r0, r1)`.
        let mut batch_tiles: Vec<(usize, usize, usize, usize, usize)> =
            Vec::with_capacity(base_tiles.len());
        let max_tile_elems = (MAX_RETAINED_WORKER_OUT_FLOATS / 4).max(1024);
        for (op_idx, r0, r1) in base_tiles {
            let (m_i, _, _, _) = op_meta[op_idx];
            if m_i == 0 {
                continue;
            }
            let cn = r1 - r0;
            if m_i == 1 {
                batch_tiles.push((op_idx, 0, 1, r0, r1));
            } else {
                let m_step = (max_tile_elems / cn.max(1)).clamp(1, GEMM_MC);
                let mut ms0 = 0usize;
                while ms0 < m_i {
                    let ms1 = (ms0 + m_step).min(m_i);
                    batch_tiles.push((op_idx, ms0, ms1, r0, r1));
                    ms0 = ms1;
                }
            }
        }
        let num_tiles = batch_tiles.len();
        let run_workers = planned_workers.min(num_tiles.max(1));

        let batch_tiles_arc = Arc::new(batch_tiles);
        let batch_tiles_bg = Arc::clone(&batch_tiles_arc);
        let op_meta_arc = Arc::new(op_meta);
        let op_meta_bg = Arc::clone(&op_meta_arc);
        let op_packed_arc = Arc::new(op_packed);
        let op_packed_bg = Arc::clone(&op_packed_arc);
        let inputs_arc: Arc<Vec<CpuTensor>> = Arc::new(inputs.to_vec());
        let weights_arc: Arc<Vec<CpuWeight>> = Arc::new(weights.to_vec());
        let disp = self.clone();
        let next_tile = Arc::new(AtomicUsize::new(0));
        let next_tile_bg = Arc::clone(&next_tile);
        let abort = Arc::new(AtomicBool::new(false));
        let abort_bg = Arc::clone(&abort);

        let (used_workers, sync_ns) = pool.execute_split(
            run_workers,
            measure_sync,
            outs,
            |outs, _actual_w, scratch| {
                loop {
                    if abort.load(Ordering::Relaxed) {
                        break;
                    }
                    let t_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                    if t_idx >= num_tiles {
                        break;
                    }
                    let (op_idx, ms0, ms1, r0, r1) = batch_tiles_arc[t_idx];
                    let (m_i, n_i, k_i, rb_i) = op_meta_arc[op_idx];
                    let ms = ms1 - ms0;
                    let cn = r1 - r0;
                    let w = &weights[op_idx];
                    let w_sub = &w.packed_bytes()[r0 * rb_i..r1 * rb_i];
                    let x_sl = inputs[op_idx].as_slice();
                    let full_packed = op_packed_arc[op_idx].as_ref();
                    let res = if m_i == 1 {
                        match w.encoding() {
                            WeightEncoding::Dense(dtype) => self.dense_matvec(
                                dtype,
                                w_sub,
                                x_sl,
                                &mut outs[op_idx][r0..r1],
                                k_i,
                            ),
                            WeightEncoding::Block(enc) => self
                                .quant_matvec_with_packed(
                                    enc,
                                    w_sub,
                                    x_sl,
                                    full_packed,
                                    &mut outs[op_idx][r0..r1],
                                    k_i,
                                    false,
                                )
                                .map(|_| ()),
                        }
                    } else {
                        let chunk_elems = ms * cn;
                        scratch.ensure_out_len(chunk_elems);
                        let x_sub = &x_sl[ms0 * k_i..ms1 * k_i];
                        let sub_packed;
                        let sp_ref = if ms0 == 0 && ms1 == m_i && full_packed.is_some() {
                            full_packed
                        } else if w.encoding().is_block() {
                            sub_packed = self.try_pack_for_encodings(
                                "linear_batch",
                                x_sub,
                                ms,
                                k_i,
                                &[w.encoding()],
                                false,
                            )?;
                            sub_packed.as_ref()
                        } else {
                            None
                        };
                        let r = self
                            .run_matmul_chunk_with_packed(
                                w.encoding(),
                                w_sub,
                                x_sub,
                                sp_ref,
                                &mut scratch.out_buf[..chunk_elems],
                                ms,
                                cn,
                                k_i,
                                &mut scratch.a_pack,
                                None,
                                false,
                                false,
                            )
                            .map(|_| ());
                        if r.is_ok() {
                            let dst_out = &mut outs[op_idx];
                            for t in 0..ms {
                                let dst = (ms0 + t) * n_i + r0;
                                dst_out[dst..dst + cn]
                                    .copy_from_slice(&scratch.out_buf[t * cn..(t + 1) * cn]);
                            }
                        }
                        r
                    };
                    if let Err(err) = res {
                        abort.store(true, Ordering::Relaxed);
                        return Err(err);
                    }
                }
                Ok(())
            },
            move |_wid, _actual_w, scratch| {
                // Record `(tile_idx, 0, 0, cursor)` in `grouped_tile_spans` for zero extra Vecs.
                scratch.grouped_tile_spans.clear();
                let mut cursor = 0usize;
                loop {
                    if abort_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    let t_idx = next_tile_bg.fetch_add(1, Ordering::Relaxed);
                    if t_idx >= num_tiles {
                        break;
                    }
                    let (op_idx, ms0, ms1, r0, r1) = batch_tiles_bg[t_idx];
                    let (m_i, _n_i, k_i, rb_i) = op_meta_bg[op_idx];
                    let ms = ms1 - ms0;
                    let cn = r1 - r0;
                    let chunk_elems = ms * cn;
                    let end_cursor = cursor + chunk_elems;
                    scratch.ensure_out_len(end_cursor);
                    let w = &weights_arc[op_idx];
                    let w_sub = &w.packed_bytes()[r0 * rb_i..r1 * rb_i];
                    let x_sl = inputs_arc[op_idx].as_slice();
                    let full_packed = op_packed_bg[op_idx].as_ref();
                    let res = if m_i == 1 {
                        match w.encoding() {
                            WeightEncoding::Dense(dtype) => disp.dense_matvec(
                                dtype,
                                w_sub,
                                x_sl,
                                &mut scratch.out_buf[cursor..end_cursor],
                                k_i,
                            ),
                            WeightEncoding::Block(enc) => disp
                                .quant_matvec_with_packed(
                                    enc,
                                    w_sub,
                                    x_sl,
                                    full_packed,
                                    &mut scratch.out_buf[cursor..end_cursor],
                                    k_i,
                                    false,
                                )
                                .map(|_| ()),
                        }
                    } else {
                        let x_sub = &x_sl[ms0 * k_i..ms1 * k_i];
                        let sub_packed;
                        let sp_ref = if ms0 == 0 && ms1 == m_i && full_packed.is_some() {
                            full_packed
                        } else if w.encoding().is_block() {
                            sub_packed = disp.try_pack_for_encodings(
                                "linear_batch",
                                x_sub,
                                ms,
                                k_i,
                                &[w.encoding()],
                                false,
                            )?;
                            sub_packed.as_ref()
                        } else {
                            None
                        };
                        disp.run_matmul_chunk_with_packed(
                            w.encoding(),
                            w_sub,
                            x_sub,
                            sp_ref,
                            &mut scratch.out_buf[cursor..end_cursor],
                            ms,
                            cn,
                            k_i,
                            &mut scratch.a_pack,
                            None,
                            false,
                            false,
                        )
                        .map(|_| ())
                    };
                    if let Err(err) = res {
                        abort_bg.store(true, Ordering::Relaxed);
                        return Err(err);
                    }
                    scratch.grouped_tile_spans.push((t_idx, 0, 0, cursor));
                    cursor = end_cursor;
                }
                Ok(())
            },
            |outs, _wid, _actual_w, scratch| {
                for &(t_idx, _, _, off) in &scratch.grouped_tile_spans {
                    let (op_idx, ms0, ms1, r0, r1) = batch_tiles_arc[t_idx];
                    let (_m_i, n_i, _, _) = op_meta_arc[op_idx];
                    let ms = ms1 - ms0;
                    let cn = r1 - r0;
                    let dst_out = &mut outs[op_idx];
                    if ms == 1 && ms0 == 0 && dst_out.len() == n_i {
                        dst_out[r0..r1].copy_from_slice(&scratch.out_buf[off..off + cn]);
                    } else {
                        for t in 0..ms {
                            let dst = (ms0 + t) * n_i + r0;
                            let src = off + t * cn;
                            dst_out[dst..dst + cn].copy_from_slice(&scratch.out_buf[src..src + cn]);
                        }
                    }
                }
                Ok(())
            },
        )?;

        Ok((make_metrics(&op_meta_arc), used_workers, sync_ns))
    }
}

// ============================================================================
// Pure Safe Scalar Reference & Blocked Fallback Implementations
// ============================================================================

fn elem_byte_width(dtype: DType, op: &'static str) -> Result<usize> {
    match dtype {
        DType::F32 => Ok(4),
        DType::F16 | DType::BF16 => Ok(2),
        other => Err(BackendError::UnsupportedDType { op, dtype: other }),
    }
}

#[inline]
fn dot_f32_row(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (chunk, &xv) in row_bytes.chunks_exact(4).zip(x.iter()) {
        let w = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        acc += w * xv;
    }
    acc
}

#[inline]
fn dot_f16_row(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (chunk, &xv) in row_bytes.chunks_exact(2).zip(x.iter()) {
        let w = f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        acc += w * xv;
    }
    acc
}

#[inline]
fn dot_bf16_row(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (chunk, &xv) in row_bytes.chunks_exact(2).zip(x.iter()) {
        let w = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        acc += w * xv;
    }
    acc
}

fn dense_matvec_scalar_ref(
    dtype: DType,
    w_data: &[u8],
    x: &[f32],
    out: &mut [f32],
    k: usize,
) -> Result<()> {
    let elem_bytes = elem_byte_width(dtype, "matvec")?;
    let row_bytes = k
        .checked_mul(elem_bytes)
        .ok_or_else(|| BackendError::ShapeMismatch {
            op: "matvec",
            message: "weight row stride overflow".into(),
        })?;
    match dtype {
        DType::F32 => {
            for (row_idx, slot) in out.iter_mut().enumerate() {
                let row = &w_data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                *slot = dot_f32_row(row, x);
            }
        }
        DType::F16 => {
            for (row_idx, slot) in out.iter_mut().enumerate() {
                let row = &w_data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                *slot = dot_f16_row(row, x);
            }
        }
        DType::BF16 => {
            for (row_idx, slot) in out.iter_mut().enumerate() {
                let row = &w_data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                *slot = dot_bf16_row(row, x);
            }
        }
        other => {
            return Err(BackendError::UnsupportedDType {
                op: "matvec",
                dtype: other,
            });
        }
    }
    Ok(())
}

/// 4-row unrolled portable scalar `matvec` (breaks single-accumulator FADD
/// latency chain on hosts without AVX2 or NEON).
fn dense_matvec_scalar_nr4(
    dtype: DType,
    w_data: &[u8],
    x: &[f32],
    out: &mut [f32],
    k: usize,
) -> Result<()> {
    let elem_bytes = elem_byte_width(dtype, "matvec")?;
    let row_bytes = k
        .checked_mul(elem_bytes)
        .ok_or_else(|| BackendError::ShapeMismatch {
            op: "matvec",
            message: "weight row stride overflow".into(),
        })?;
    let n = out.len();
    let mut r = 0usize;
    while r + 4 <= n {
        let r0 = &w_data[r * row_bytes..(r + 1) * row_bytes];
        let r1 = &w_data[(r + 1) * row_bytes..(r + 2) * row_bytes];
        let r2 = &w_data[(r + 2) * row_bytes..(r + 3) * row_bytes];
        let r3 = &w_data[(r + 3) * row_bytes..(r + 4) * row_bytes];
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        match dtype {
            DType::F32 => {
                for (c, &xv) in x.iter().enumerate() {
                    let o = c * 4;
                    a0 += f32::from_le_bytes([r0[o], r0[o + 1], r0[o + 2], r0[o + 3]]) * xv;
                    a1 += f32::from_le_bytes([r1[o], r1[o + 1], r1[o + 2], r1[o + 3]]) * xv;
                    a2 += f32::from_le_bytes([r2[o], r2[o + 1], r2[o + 2], r2[o + 3]]) * xv;
                    a3 += f32::from_le_bytes([r3[o], r3[o + 1], r3[o + 2], r3[o + 3]]) * xv;
                }
            }
            DType::F16 => {
                for (c, &xv) in x.iter().enumerate() {
                    let o = c * 2;
                    a0 += f16_bits_to_f32(u16::from_le_bytes([r0[o], r0[o + 1]])) * xv;
                    a1 += f16_bits_to_f32(u16::from_le_bytes([r1[o], r1[o + 1]])) * xv;
                    a2 += f16_bits_to_f32(u16::from_le_bytes([r2[o], r2[o + 1]])) * xv;
                    a3 += f16_bits_to_f32(u16::from_le_bytes([r3[o], r3[o + 1]])) * xv;
                }
            }
            DType::BF16 => {
                for (c, &xv) in x.iter().enumerate() {
                    let o = c * 2;
                    a0 += bf16_bits_to_f32(u16::from_le_bytes([r0[o], r0[o + 1]])) * xv;
                    a1 += bf16_bits_to_f32(u16::from_le_bytes([r1[o], r1[o + 1]])) * xv;
                    a2 += bf16_bits_to_f32(u16::from_le_bytes([r2[o], r2[o + 1]])) * xv;
                    a3 += bf16_bits_to_f32(u16::from_le_bytes([r3[o], r3[o + 1]])) * xv;
                }
            }
            other => {
                return Err(BackendError::UnsupportedDType {
                    op: "matvec",
                    dtype: other,
                });
            }
        }
        out[r] = a0;
        out[r + 1] = a1;
        out[r + 2] = a2;
        out[r + 3] = a3;
        r += 4;
    }
    if r < n {
        dense_matvec_scalar_ref(dtype, &w_data[r * row_bytes..], x, &mut out[r..], k)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dense_matmul_scalar_ref(
    dtype: DType,
    w_data: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let elem_bytes = elem_byte_width(dtype, "matmul")?;
    let row_bytes = k
        .checked_mul(elem_bytes)
        .ok_or_else(|| BackendError::ShapeMismatch {
            op: "matmul",
            message: "weight row stride overflow".into(),
        })?;
    match dtype {
        DType::F32 => {
            for t in 0..m {
                let xt = &x[t * k..(t + 1) * k];
                let yt = &mut out[t * n..(t + 1) * n];
                for (row_idx, slot) in yt.iter_mut().enumerate() {
                    let row = &w_data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                    *slot = dot_f32_row(row, xt);
                }
            }
        }
        DType::F16 => {
            for t in 0..m {
                let xt = &x[t * k..(t + 1) * k];
                let yt = &mut out[t * n..(t + 1) * n];
                for (row_idx, slot) in yt.iter_mut().enumerate() {
                    let row = &w_data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                    *slot = dot_f16_row(row, xt);
                }
            }
        }
        DType::BF16 => {
            for t in 0..m {
                let xt = &x[t * k..(t + 1) * k];
                let yt = &mut out[t * n..(t + 1) * n];
                for (row_idx, slot) in yt.iter_mut().enumerate() {
                    let row = &w_data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                    *slot = dot_bf16_row(row, xt);
                }
            }
        }
        other => {
            return Err(BackendError::UnsupportedDType {
                op: "matmul",
                dtype: other,
            });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gemm_panel_pair_scalar(
    a_pack: &[f32],
    kc_stride: usize,
    w0: &[f32],
    w1: &[f32],
    out: &mut [f32],
    m0: usize,
    mc: usize,
    n: usize,
    r0: usize,
) {
    let kc = w0.len();
    for t in 0..mc {
        let a_row = &a_pack[t * kc_stride..t * kc_stride + kc];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        for ((&xv, &v0), &v1) in a_row.iter().zip(w0.iter()).zip(w1.iter()) {
            s0 += v0 * xv;
            s1 += v1 * xv;
        }
        let base = (m0 + t) * n + r0;
        out[base] += s0;
        out[base + 1] += s1;
    }
}

#[allow(clippy::too_many_arguments)]
fn gemm_panel_single_scalar(
    a_pack: &[f32],
    kc_stride: usize,
    w0: &[f32],
    out: &mut [f32],
    m0: usize,
    mc: usize,
    n: usize,
    r0: usize,
) {
    let kc = w0.len();
    for t in 0..mc {
        let a_row = &a_pack[t * kc_stride..t * kc_stride + kc];
        let mut s0 = 0.0f32;
        for (&xv, &v0) in a_row.iter().zip(w0.iter()) {
            s0 += v0 * xv;
        }
        out[(m0 + t) * n + r0] += s0;
    }
}

fn decode_dense_tile(dtype: DType, src: &[u8], dst: &mut [f32]) {
    match dtype {
        DType::F32 => {
            for (slot, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *slot = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        DType::F16 => {
            for (slot, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *slot = f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        DType::BF16 => {
            for (slot, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *slot = bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn dense_matmul_blocked_portable(
    dtype: DType,
    w_data: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
    #[allow(unused_variables)] neon: Option<NeonToken>,
) -> Result<()> {
    let elem_bytes = elem_byte_width(dtype, "matmul")?;
    let row_bytes = k
        .checked_mul(elem_bytes)
        .ok_or_else(|| BackendError::ShapeMismatch {
            op: "matmul",
            message: "weight row stride overflow".into(),
        })?;
    out.fill(0.0);
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let mut w0_buf = [0.0f32; GEMM_KC];
    let mut w1_buf = [0.0f32; GEMM_KC];
    let mut m0 = 0usize;
    while m0 < m {
        let mc = (m - m0).min(GEMM_MC);
        let mut k0 = 0usize;
        while k0 < k {
            let kc = (k - k0).min(GEMM_KC);
            let (panel, kc_stride) = match prepacked {
                Some(strip) if m0 == 0 => strip.panel_for_k0(k0),
                _ => {
                    let s = pack_activation_panel(x, k, m0, mc, k0, kc, a_pack);
                    (a_pack.as_slice(), s)
                }
            };
            let mut n0 = 0usize;
            while n0 < n {
                let nc = (n - n0).min(GEMM_NC);
                let n_end = n0 + nc;
                let mut r = n0;
                while r + 2 <= n_end {
                    let s0 = r * row_bytes + k0 * elem_bytes;
                    let s1 = (r + 1) * row_bytes + k0 * elem_bytes;
                    decode_dense_tile(dtype, &w_data[s0..s0 + kc * elem_bytes], &mut w0_buf[..kc]);
                    decode_dense_tile(dtype, &w_data[s1..s1 + kc * elem_bytes], &mut w1_buf[..kc]);
                    #[cfg(target_arch = "aarch64")]
                    if let Some(tok) = neon {
                        engine_cpu_kernels::neon::gemm_panel_pair_f32(
                            tok,
                            panel,
                            kc_stride,
                            &w0_buf[..kc],
                            &w1_buf[..kc],
                            out,
                            m0,
                            mc,
                            n,
                            r,
                        );
                        r += 2;
                        continue;
                    }
                    gemm_panel_pair_scalar(
                        panel,
                        kc_stride,
                        &w0_buf[..kc],
                        &w1_buf[..kc],
                        out,
                        m0,
                        mc,
                        n,
                        r,
                    );
                    r += 2;
                }
                if r < n_end {
                    let s0 = r * row_bytes + k0 * elem_bytes;
                    decode_dense_tile(dtype, &w_data[s0..s0 + kc * elem_bytes], &mut w0_buf[..kc]);
                    #[cfg(target_arch = "aarch64")]
                    if let Some(tok) = neon {
                        engine_cpu_kernels::neon::gemm_panel_single_f32(
                            tok,
                            panel,
                            kc_stride,
                            &w0_buf[..kc],
                            out,
                            m0,
                            mc,
                            n,
                            r,
                        );
                    } else {
                        gemm_panel_single_scalar(
                            panel,
                            kc_stride,
                            &w0_buf[..kc],
                            out,
                            m0,
                            mc,
                            n,
                            r,
                        );
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    gemm_panel_single_scalar(panel, kc_stride, &w0_buf[..kc], out, m0, mc, n, r);
                }
                n0 += nc;
            }
            k0 += kc;
        }
        m0 += mc;
    }
    Ok(())
}

fn decode_quant_tile(encoding: BlockEncoding, packed: &[u8], dst: &mut [f32]) {
    use BlockEncoding::*;
    match encoding {
        Q4_0 => decode_blocks::<32, 18>(packed, dst, decode_q4_0_block),
        Q4_1 => decode_blocks::<32, 20>(packed, dst, decode_q4_1_block),
        Q5_0 => decode_blocks::<32, 22>(packed, dst, decode_q5_0_block),
        Q5_1 => decode_blocks::<32, 24>(packed, dst, decode_q5_1_block),
        Q8_0 => decode_blocks::<32, 34>(packed, dst, decode_q8_0_block),
        Q2_K => decode_blocks::<256, 84>(packed, dst, decode_q2_k_block),
        Q3_K => decode_blocks::<256, 110>(packed, dst, decode_q3_k_block),
        Q4_K => decode_blocks::<256, 144>(packed, dst, decode_q4_k_block),
        Q5_K => decode_blocks::<256, 176>(packed, dst, decode_q5_k_block),
        Q6_K => decode_blocks::<256, 210>(packed, dst, decode_q6_k_block),
    }
}

fn decode_blocks<const B: usize, const S: usize>(
    packed: &[u8],
    dst: &mut [f32],
    decode: impl Fn(&[u8], &mut [f32; B]),
) {
    for (block, chunk) in packed.chunks_exact(S).zip(dst.chunks_exact_mut(B)) {
        let arr: &mut [f32; B] = chunk.try_into().expect("chunk equals block elements");
        decode(block, arr);
    }
}

#[allow(clippy::too_many_arguments)]
fn quant_matmul_blocked_generic(
    encoding: BlockEncoding,
    w_data: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    row_bytes: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
    #[allow(unused_variables)] avx2_fma: Option<Avx2FmaToken>,
    #[allow(unused_variables)] neon: Option<NeonToken>,
) {
    let b_elems = encoding.block_elements();
    let b_bytes = encoding.block_bytes();
    out.fill(0.0);
    let mut w0_buf = [0.0f32; GEMM_KC];
    let mut w1_buf = [0.0f32; GEMM_KC];

    let mut m0 = 0usize;
    while m0 < m {
        let mc = (m - m0).min(GEMM_MC);
        let mut k0 = 0usize;
        while k0 < k {
            let kc = (k - k0).min(GEMM_KC);
            let blk0 = k0 / b_elems;
            let blks = kc / b_elems;
            let tile_bytes = blks * b_bytes;
            let (panel, kc_stride) = match prepacked {
                Some(strip) if m0 == 0 => strip.panel_for_k0(k0),
                _ => {
                    let s = pack_activation_panel(x, k, m0, mc, k0, kc, a_pack);
                    (a_pack.as_slice(), s)
                }
            };

            let mut n0 = 0usize;
            while n0 < n {
                let nc = (n - n0).min(GEMM_NC);
                let n_end = n0 + nc;
                let mut r = n0;
                while r + 2 <= n_end {
                    let s0 = r * row_bytes + blk0 * b_bytes;
                    let s1 = (r + 1) * row_bytes + blk0 * b_bytes;
                    decode_quant_tile(encoding, &w_data[s0..s0 + tile_bytes], &mut w0_buf[..kc]);
                    decode_quant_tile(encoding, &w_data[s1..s1 + tile_bytes], &mut w1_buf[..kc]);
                    #[cfg(target_arch = "x86_64")]
                    if let Some(tok) = avx2_fma {
                        engine_cpu_kernels::avx2::gemm_panel_pair_f32(
                            tok,
                            panel,
                            kc_stride,
                            &w0_buf[..kc],
                            &w1_buf[..kc],
                            out,
                            m0,
                            mc,
                            n,
                            r,
                        );
                        r += 2;
                        continue;
                    }
                    #[cfg(target_arch = "aarch64")]
                    if let Some(tok) = neon {
                        engine_cpu_kernels::neon::gemm_panel_pair_f32(
                            tok,
                            panel,
                            kc_stride,
                            &w0_buf[..kc],
                            &w1_buf[..kc],
                            out,
                            m0,
                            mc,
                            n,
                            r,
                        );
                        r += 2;
                        continue;
                    }
                    gemm_panel_pair_scalar(
                        panel,
                        kc_stride,
                        &w0_buf[..kc],
                        &w1_buf[..kc],
                        out,
                        m0,
                        mc,
                        n,
                        r,
                    );
                    r += 2;
                }
                if r < n_end {
                    let s0 = r * row_bytes + blk0 * b_bytes;
                    decode_quant_tile(encoding, &w_data[s0..s0 + tile_bytes], &mut w0_buf[..kc]);
                    #[cfg(target_arch = "x86_64")]
                    if let Some(tok) = avx2_fma {
                        engine_cpu_kernels::avx2::gemm_panel_single_f32(
                            tok,
                            panel,
                            kc_stride,
                            &w0_buf[..kc],
                            out,
                            m0,
                            mc,
                            n,
                            r,
                        );
                    } else {
                        gemm_panel_single_scalar(
                            panel,
                            kc_stride,
                            &w0_buf[..kc],
                            out,
                            m0,
                            mc,
                            n,
                            r,
                        );
                    }
                    #[cfg(target_arch = "aarch64")]
                    if let Some(tok) = neon {
                        engine_cpu_kernels::neon::gemm_panel_single_f32(
                            tok,
                            panel,
                            kc_stride,
                            &w0_buf[..kc],
                            out,
                            m0,
                            mc,
                            n,
                            r,
                        );
                    } else {
                        gemm_panel_single_scalar(
                            panel,
                            kc_stride,
                            &w0_buf[..kc],
                            out,
                            m0,
                            mc,
                            n,
                            r,
                        );
                    }
                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                    gemm_panel_single_scalar(panel, kc_stride, &w0_buf[..kc], out, m0, mc, n, r);
                }
                n0 += nc;
            }
            k0 += kc;
        }
        m0 += mc;
    }
}

fn weight_row_bytes(encoding: WeightEncoding, k: usize, op: &'static str) -> Result<usize> {
    match encoding {
        WeightEncoding::Dense(dtype) => {
            let elem_bytes = elem_byte_width(dtype, op)?;
            k.checked_mul(elem_bytes)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op,
                    message: "weight row stride overflow".into(),
                })
        }
        WeightEncoding::Block(block_enc) => {
            let msg = format!(
                "weight inner dimension {k} is not a valid multiple of {} block size {}",
                block_enc.name(),
                block_enc.block_elements()
            );
            block_enc
                .checked_row_bytes(k)
                .ok_or(BackendError::ShapeMismatch { op, message: msg })
        }
    }
}

fn rms_norm_scalar_ref(
    dtype: DType,
    src: &[f32],
    w_bytes: &[u8],
    eps: f32,
    last_dim: usize,
    dst: &mut [f32],
) -> Result<()> {
    for (src_row, dst_row) in src
        .chunks_exact(last_dim)
        .zip(dst.chunks_exact_mut(last_dim))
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
    Ok(())
}

fn swiglu_scalar_ref(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for ((&g, &u), dst) in gate.iter().zip(up.iter()).zip(out.iter_mut()) {
        let silu = g / (1.0f32 + (-g).exp());
        *dst = silu * u;
    }
}

fn rope_apply_heads_scalar(
    src: &[f32],
    cos: &[f32],
    sin: &[f32],
    num_heads: usize,
    head_dim: usize,
    dst: &mut [f32],
) {
    let half = head_dim / 2;
    for h in 0..num_heads {
        let base = h * head_dim;
        let s_row = &src[base..base + head_dim];
        let d_row = &mut dst[base..base + head_dim];
        for i in 0..half {
            let x0 = s_row[i];
            let x1 = s_row[i + half];
            let c = cos[i];
            let s = sin[i];
            d_row[i] = x0 * c - x1 * s;
            d_row[i + half] = x1 * c + x0 * s;
        }
    }
}
