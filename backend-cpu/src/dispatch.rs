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
use crate::quant::{self, QuantKernelMetrics};
use crate::thread_pool::{
    partition_range, CpuThreadPool, ThreadCount, ThreadPoolStats, MAX_RETAINED_WORKER_OUT_FLOATS,
};
use crate::{CpuTensor, CpuWeight};
use engine_backend::{BackendError, BlockEncoding, Result, WeightEncoding};
use engine_cpu_kernels::{
    pack_activation_panel, Avx2FmaF16cToken, Avx2FmaToken, NeonToken, GEMM_KC, GEMM_MC, GEMM_NC,
};
use engine_tensor::quant::{
    decode_q2_k_block, decode_q3_k_block, decode_q4_0_block, decode_q4_1_block, decode_q4_k_block,
    decode_q5_0_block, decode_q5_1_block, decode_q5_k_block, decode_q6_k_block, decode_q8_0_block,
};
use engine_tensor::{bf16_bits_to_f32, f16_bits_to_f32, DType};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Minimum output-row width above which a `matvec` is classified as a large
/// vocabulary output projection (`output.weight`) with DRAM-streaming alignment.
pub(crate) const VOCAB_PROJ_MIN_ROWS: usize = 16_384;

/// Minimum MACs (`N * K`) required before parallelizing a single-token `matvec`
/// so thread-pool synchronization never dominates small matrices.
const MATVEC_MIN_PARALLEL_MACS: usize = 65_536;

/// Minimum MACs (`M * N * K`) required before parallelizing a prefill `matmul`.
const MATMUL_MIN_PARALLEL_MACS: usize = 131_072;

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
    /// Automatically select the highest supported optimized kernel tier via
    /// runtime CPU feature detection, falling back cleanly to scalar kernels
    /// on unsupported hardware or unspecialized encodings.
    #[default]
    Auto,
    /// Force the exact `#![forbid(unsafe_code)]` scalar reference implementation
    /// (`SimdTier::Scalar`) for all dense and quantized operators.
    ScalarReference,
    /// Explicitly request optimized `ExactFp32Simd` execution (with safe
    /// per-operator fallback to scalar where hardware lacks SIMD or an encoding
    /// uses the scalar fallback).
    Optimized,
}

impl CpuExecutionMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ScalarReference => "scalar",
            Self::Optimized => "optimized",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(Self::Auto),
            "scalar" | "scalar-ref" | "reference" => Some(Self::ScalarReference),
            "optimized" | "opt" | "simd" | "fp32-simd" => Some(Self::Optimized),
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
    /// Additional memory used for transformed/repacked weights (always 0;
    /// canonical packed RIF 1.1 weights are consumed directly in-place).
    pub transformed_weight_bytes: u64,
    /// Peak per-worker activation packing buffer memory (`A_pack`, bounded `<= 66 KiB`).
    pub peak_temp_buffer_bytes: u64,
    /// Aggregate peak per-worker scratch memory across all workers (`a_pack` +
    /// private output/attention scratch).
    pub peak_worker_scratch_bytes: u64,
    /// Currently retained activation buffer pool memory.
    pub buffer_pool_retained_bytes: u64,
    /// Peak activation buffer pool memory.
    pub buffer_pool_peak_bytes: u64,
    /// Cumulative number of parallel multi-worker dispatches executed.
    pub parallel_dispatches: u64,
    /// Cumulative number of inline single-threaded executions.
    pub serial_executions: u64,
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
}

/// Immutable per-backend kernel dispatcher resolved once at backend creation.
#[derive(Debug, Clone)]
pub(crate) struct CpuKernelDispatcher {
    mode: CpuExecutionMode,
    capabilities: CpuCapabilities,
    active_tier: SimdTier,
    avx2_fma_f16c: Option<Avx2FmaF16cToken>,
    avx2_fma: Option<Avx2FmaToken>,
    neon: Option<NeonToken>,
}

impl CpuKernelDispatcher {
    pub(crate) fn new(mode: CpuExecutionMode, tier_override: Option<SimdTier>) -> Self {
        let mut capabilities = CpuCapabilities::detect().clone();

        let (active_tier, avx2_fma_f16c, avx2_fma, neon) = match mode {
            CpuExecutionMode::ScalarReference => (SimdTier::Scalar, None, None, None),
            CpuExecutionMode::Auto | CpuExecutionMode::Optimized => {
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
            capabilities,
            active_tier,
            avx2_fma_f16c,
            avx2_fma,
            neon,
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
        peak_temp_buffer_bytes: u64,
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
                (None, Some(_), _, BlockEncoding::Q8_0) => "avx2-fma-fused-q8_0-nr4",
                (None, Some(_), _, BlockEncoding::Q5_0) => "avx2-fma-fused-q5_0-nr4",
                (_, Some(_), _, BlockEncoding::Q4_K) => "avx2-fma-fused-q4_k-nr4",
                (_, Some(_), _, BlockEncoding::Q6_K) => "avx2-fma-fused-q6_k-nr4",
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
                (Some(_), _, BlockEncoding::Q4_K) => "avx2-fma-apack-q4_k-mr6nr2",
                (Some(_), _, BlockEncoding::Q6_K) => "avx2-fma-apack-q6_k-mr6nr2",
                (Some(_), _, _) => "avx2-fma-apack-scalar-decode-mr6nr2",
                (_, Some(_), _) => "neon-apack-scalar-decode",
                (None, None, _) => "scalar-apack-blocked",
            }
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
            transformed_weight_bytes: 0,
            peak_temp_buffer_bytes,
            peak_worker_scratch_bytes: pool_stats.peak_worker_scratch_bytes,
            buffer_pool_retained_bytes: buf_stats.retained_bytes,
            buffer_pool_peak_bytes: buf_stats.peak_retained_bytes,
            parallel_dispatches: pool_stats.parallel_dispatches,
            serial_executions: pool_stats.serial_executions,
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
    pub(crate) fn dense_matmul(
        &self,
        dtype: DType,
        w_data: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) -> Result<()> {
        if self.mode == CpuExecutionMode::ScalarReference {
            return dense_matmul_scalar_ref(dtype, w_data, x, out, m, n, k);
        }

        #[cfg(target_arch = "x86_64")]
        {
            match dtype {
                DType::F32 => {
                    if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matmul_f32(tok, w_data, x, out, m, n, k, a_pack);
                        return Ok(());
                    }
                }
                DType::F16 => {
                    if let Some(tok) = self.avx2_fma_f16c {
                        engine_cpu_kernels::avx2::matmul_f16_f16c(
                            tok, w_data, x, out, m, n, k, a_pack,
                        );
                        return Ok(());
                    } else if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matmul_f16_no_f16c(
                            tok, w_data, x, out, m, n, k, a_pack,
                        );
                        return Ok(());
                    }
                }
                DType::BF16 => {
                    if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matmul_bf16(tok, w_data, x, out, m, n, k, a_pack);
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

        dense_matmul_blocked_portable(dtype, w_data, x, out, m, n, k, a_pack, self.neon)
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
        let _row_bytes =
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
        let blocks_decoded = (out.len() as u64) * ((k / encoding.block_elements()) as u64);

        if self.mode == CpuExecutionMode::ScalarReference || time_blocks {
            return quant::matvec_profiled(encoding, w_data, x, out, k, time_blocks);
        }

        #[cfg(target_arch = "x86_64")]
        {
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
                BlockEncoding::Q4_K => {
                    if let Some(tok) = self.avx2_fma {
                        engine_cpu_kernels::avx2::matvec_q4_k(tok, w_data, x, out, k);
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
                _ => {}
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if let (Some(tok), BlockEncoding::Q8_0) = (self.neon, encoding) {
                engine_cpu_kernels::neon::matvec_q8_0(tok, w_data, x, out, k);
                return Ok(QuantKernelMetrics {
                    blocks_decoded,
                    ..QuantKernelMetrics::default()
                });
            }
        }

        quant::matvec_profiled(encoding, w_data, x, out, k, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn quant_matmul(
        &self,
        encoding: BlockEncoding,
        w_data: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        time_scratch_alloc: bool,
        time_blocks: bool,
    ) -> Result<QuantKernelMetrics> {
        if m == 0 || n == 0 {
            return Ok(QuantKernelMetrics::default());
        }
        if m == 1 {
            return self.quant_matvec(encoding, w_data, x, out, k, time_blocks);
        }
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

        if self.mode == CpuExecutionMode::ScalarReference || time_blocks {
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
            match encoding {
                BlockEncoding::Q8_0 => {
                    engine_cpu_kernels::avx2::matmul_q8_0(tok, w_data, x, out, m, n, k, a_pack);
                    return Ok(QuantKernelMetrics {
                        blocks_decoded,
                        ..QuantKernelMetrics::default()
                    });
                }
                BlockEncoding::Q5_0 => {
                    engine_cpu_kernels::avx2::matmul_q5_0(tok, w_data, x, out, m, n, k, a_pack);
                    return Ok(QuantKernelMetrics {
                        blocks_decoded,
                        ..QuantKernelMetrics::default()
                    });
                }
                BlockEncoding::Q4_K => {
                    engine_cpu_kernels::avx2::matmul_q4_k(tok, w_data, x, out, m, n, k, a_pack);
                    return Ok(QuantKernelMetrics {
                        blocks_decoded,
                        ..QuantKernelMetrics::default()
                    });
                }
                BlockEncoding::Q6_K => {
                    engine_cpu_kernels::avx2::matmul_q6_k(tok, w_data, x, out, m, n, k, a_pack);
                    return Ok(QuantKernelMetrics {
                        blocks_decoded,
                        ..QuantKernelMetrics::default()
                    });
                }
                _ => {}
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
            self.avx2_fma,
            self.neon,
        );
        let grew = a_pack.capacity() > before_cap;
        let scratch_alloc_ns = if grew {
            t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64)
        } else {
            0
        };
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
        })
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

        // ScalarReference mode and per-block timing mode stay strictly single-threaded.
        let (_, planned_workers, row_align) =
            if self.mode == CpuExecutionMode::ScalarReference || time_blocks {
                (ParallelWorkload::SingleTokenDecode, 1, 1)
            } else {
                plan_matvec_workers(encoding, n, k, max_workers.min(pool.worker_count()))
            };

        if planned_workers <= 1 {
            let qm = match encoding {
                WeightEncoding::Dense(dtype) => {
                    self.dense_matvec(dtype, w_data, x_slice, out, k)?;
                    QuantKernelMetrics::default()
                }
                WeightEncoding::Block(block_enc) => {
                    self.quant_matvec(block_enc, w_data, x_slice, out, k, time_blocks)?
                }
            };
            return Ok((qm, 1, 0));
        }

        let row_bytes = weight_row_bytes(encoding, k, "matvec")?;

        let w_handle = weight.clone();
        let x_arc = x.data_arc();
        let disp = self.clone();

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
                                let _ =
                                    self.quant_matvec(block_enc, w_data, x_slice, out, k, false)?;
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
                                let _ = self.quant_matvec(
                                    block_enc,
                                    w_sub,
                                    x_slice,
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
                                let _ = disp.quant_matvec(
                                    block_enc,
                                    w_sub,
                                    x_sl,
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
                        let _ = self.quant_matvec(
                            block_enc,
                            w_sub,
                            x_slice,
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
                        let _ = disp.quant_matvec(
                            block_enc,
                            w_sub,
                            x_arc.as_slice(),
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
            let (used, sync_ns) = pool.execute_split(
                1,
                false,
                out,
                |out, _actual_w, scratch| {
                    qm = self.run_matmul_chunk(
                        encoding,
                        w_data,
                        x_slice,
                        out,
                        m,
                        n,
                        k,
                        &mut scratch.a_pack,
                        time_scratch_alloc,
                        time_blocks,
                    )?;
                    Ok(())
                },
                |_, _, _| unreachable!(),
                |_, _, _, _| unreachable!(),
            )?;
            return Ok((qm, used, sync_ns));
        }

        let row_bytes = weight_row_bytes(encoding, k, "matmul")?;

        let mut total_sync_ns = 0u64;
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
                let m_strip = if m.saturating_mul(max_nc) <= MAX_RETAINED_WORKER_OUT_FLOATS {
                    m
                } else {
                    let raw = (MAX_RETAINED_WORKER_OUT_FLOATS / max_nc).max(1);
                    if raw >= GEMM_MC {
                        (raw / GEMM_MC) * GEMM_MC
                    } else {
                        raw
                    }
                };

                let mut m_start = 0usize;
                while m_start < m {
                    let ms = (m - m_start).min(m_strip);
                    let x_strip_start = m_start * k;
                    let x_strip_end = (m_start + ms) * k;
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
                                let _ = self.run_matmul_chunk(
                                    encoding,
                                    w_data,
                                    &x_slice[x_strip_start..x_strip_end],
                                    &mut out[m_start * n..(m_start + ms) * n],
                                    ms,
                                    n,
                                    k,
                                    &mut scratch.a_pack,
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
                                let _ = self.run_matmul_chunk(
                                    encoding,
                                    w_sub,
                                    &x_slice[x_strip_start..x_strip_end],
                                    &mut scratch.out_buf[..chunk_elems],
                                    ms,
                                    cn,
                                    k,
                                    &mut scratch.a_pack,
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
                                let _ = disp.run_matmul_chunk(
                                    encoding,
                                    w_sub,
                                    x_sub,
                                    &mut scratch.out_buf[buf_cursor..end_cursor],
                                    ms,
                                    cn,
                                    k,
                                    &mut scratch.a_pack,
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
                        let _ = self.run_matmul_chunk(
                            encoding,
                            w_data,
                            &x_slice[m0 * k..m1 * k],
                            &mut out[m0 * n..m1 * n],
                            cm,
                            n,
                            k,
                            &mut scratch.a_pack,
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
                        let _ = disp.run_matmul_chunk(
                            encoding,
                            w_handle.packed_bytes(),
                            &x_arc.as_slice()[m0 * k..m1 * k],
                            &mut scratch.out_buf[..chunk_elems],
                            cm,
                            n,
                            k,
                            &mut scratch.a_pack,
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
            }
            MatmulPartitionAxis::Serial => unreachable!(),
        }

        let qm = match encoding {
            WeightEncoding::Dense(_) => QuantKernelMetrics::default(),
            WeightEncoding::Block(block_enc) => {
                let m_tiles = m.div_ceil(GEMM_MC) as u64;
                QuantKernelMetrics {
                    blocks_decoded: m_tiles
                        * (n as u64)
                        * ((k / block_enc.block_elements()) as u64),
                    ..QuantKernelMetrics::default()
                }
            }
        };
        Ok((qm, last_workers, total_sync_ns))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_matmul_chunk(
        &self,
        encoding: WeightEncoding,
        w_data: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        time_scratch_alloc: bool,
        time_blocks: bool,
    ) -> Result<QuantKernelMetrics> {
        match encoding {
            WeightEncoding::Dense(dtype) => {
                self.dense_matmul(dtype, w_data, x, out, m, n, k, a_pack)?;
                Ok(QuantKernelMetrics::default())
            }
            WeightEncoding::Block(block_enc) => self.quant_matmul(
                block_enc,
                w_data,
                x,
                out,
                m,
                n,
                k,
                a_pack,
                time_scratch_alloc,
                time_blocks,
            ),
        }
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
            let kc_stride = pack_activation_panel(x, k, m0, mc, k0, kc, a_pack);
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
                            a_pack,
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
                        a_pack,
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
                            a_pack,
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
                            a_pack,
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
                    gemm_panel_single_scalar(a_pack, kc_stride, &w0_buf[..kc], out, m0, mc, n, r);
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
            let kc_stride = pack_activation_panel(x, k, m0, mc, k0, kc, a_pack);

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
                            a_pack,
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
                            a_pack,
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
                        a_pack,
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
                            a_pack,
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
                            a_pack,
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
                            a_pack,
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
                            a_pack,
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
                    gemm_panel_single_scalar(a_pack, kc_stride, &w0_buf[..kc], out, m0, mc, n, r);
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
