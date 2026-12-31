//! Low-overhead operator and sub-operator CPU profiling instrumentation.
//!
//! Captures call counts, inclusive and exclusive wall timings, heap allocation
//! counts/bytes/time, quantized block decode counts/bytes, KV cache access
//! breakdowns, attention sub-phases (QK^T, Softmax, PV), and per-encoding
//! matrix projection distributions.
//!
//! When profiling is disabled (`CpuReferenceBackend::new()` / `with_config()`),
//! zero timing or synchronization calls occur inside kernels.

use crate::CpuWeight;
use engine_backend::WeightEncoding;
use std::collections::BTreeMap;
use std::sync::Mutex;

/// Granularity of CPU profiling instrumentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfilingMode {
    /// Operator-boundary timings plus GQA sub-phases (KV append, QK^T, Softmax,
    /// PV), allocation timings/counts, and quantized block/byte counters —
    /// without per-block `Instant::now()` calls inside inner loops.
    Operator,
    /// Everything in [`Self::Operator`] PLUS direct `Instant::now()` timing
    /// around every quantized block decode call inside `quant::matvec` and
    /// `quant::matmul`. Intentionally used to measure both direct decode timing
    /// and fine-grained timer instrumentation overhead.
    OperatorWithBlockDecode,
}

/// Canonical operator and sub-operator profiling buckets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProfileOp {
    /// Token embedding row lookup (`embedding_lookup`).
    EmbeddingLookup,
    /// Layer dense matrix-vector product (`matvec`, `m == 1`, excluding vocab head).
    DenseMatvec,
    /// Layer dense matrix-matrix product (`matmul`, `m > 1`, excluding vocab head).
    DenseMatmul,
    /// Layer quantized matrix-vector product (`matvec`, `m == 1`, excluding vocab head).
    QuantizedMatvec,
    /// Layer quantized matrix-matrix product (`matmul`, `m > 1`, excluding vocab head).
    QuantizedMatmul,
    /// Layer quantized native integer SIMD `matvec` (`FastIntDotSimd`).
    QuantizedIntDotMatvec,
    /// Layer quantized native integer SIMD `matmul` (`FastIntDotSimd`).
    QuantizedIntDotMatmul,
    /// Temporary activation quantization/packing sub-stage (`Q8_0` / `Q8_K` blocks).
    ActivationQuantPack,
    /// Quantized block decoding sub-stage (inside quantized matvec/matmul/embedding/vocab).
    QuantizedBlockDecode,
    /// RMSNorm (layer attention_norm, ffn_norm, output_norm, Dhir Q/K norm).
    RmsNorm,
    /// Split-half RoPE (`rope_split_half`).
    RopeSplitHalf,
    /// Cached causal grouped-query attention (`cached_causal_gqa`, inclusive).
    CachedCausalGqa,
    /// Uncached causal grouped-query attention (`causal_gqa`, inclusive).
    CausalGqa,
    /// QK^T dot-product score stage inside attention (exclusive sub-stage).
    AttentionQkScores,
    /// Numerically stable Softmax stage inside attention (exclusive sub-stage).
    AttentionSoftmax,
    /// Probability-weighted V accumulation stage inside attention (exclusive sub-stage).
    AttentionPvAccum,
    /// Elementwise SiLU-gated product (`swiglu`).
    Swiglu,
    /// Elementwise residual addition (`add`).
    ResidualAdd,
    /// Vocabulary output projection (`output.weight` linear/matvec/matmul).
    VocabOutputProjection,
    /// KV cache reserve (`reserve_kv_cache`).
    KvCacheReserve,
    /// KV cache capacity growth & copy sub-stage inside `reserve_kv_cache` / `cached_causal_gqa`.
    KvCacheGrowth,
    /// KV cache K/V append copies inside `cached_causal_gqa`.
    KvCacheAppend,
    /// KV cache commit (`commit_kv_cache`).
    KvCacheCommit,
    /// KV cache rollback (`rollback_kv_cache`).
    KvCacheRollback,
    /// Grouped independent same-input linear projections (`linear_grouped`).
    GroupedLinearProjection,
    /// Explicit tensor reshape copy (`reshape`, currently clones activation Vec).
    ReshapeCopy,
    /// Final-row slice copy (`slice_last_row`).
    SliceLastRow,
    /// Host logit copy (`tensor_to_f32_vec`).
    TensorToF32Vec,
    /// Linear bias decode & add (`linear` with bias).
    LinearBiasAdd,
    /// Aggregate heap allocation & zero-initialization inside all operators.
    TensorAllocScratch,
    /// Thread-pool dispatch, barrier synchronization, and output collection sub-stage.
    ThreadPoolSync,
}

impl ProfileOp {
    pub const ALL: [Self; 31] = [
        Self::EmbeddingLookup,
        Self::DenseMatvec,
        Self::DenseMatmul,
        Self::QuantizedMatvec,
        Self::QuantizedMatmul,
        Self::QuantizedIntDotMatvec,
        Self::QuantizedIntDotMatmul,
        Self::ActivationQuantPack,
        Self::GroupedLinearProjection,
        Self::QuantizedBlockDecode,
        Self::RmsNorm,
        Self::RopeSplitHalf,
        Self::CachedCausalGqa,
        Self::CausalGqa,
        Self::AttentionQkScores,
        Self::AttentionSoftmax,
        Self::AttentionPvAccum,
        Self::Swiglu,
        Self::ResidualAdd,
        Self::VocabOutputProjection,
        Self::KvCacheReserve,
        Self::KvCacheGrowth,
        Self::KvCacheAppend,
        Self::KvCacheCommit,
        Self::KvCacheRollback,
        Self::ReshapeCopy,
        Self::SliceLastRow,
        Self::TensorToF32Vec,
        Self::LinearBiasAdd,
        Self::TensorAllocScratch,
        Self::ThreadPoolSync,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EmbeddingLookup => "embedding_lookup",
            Self::DenseMatvec => "dense_matvec",
            Self::DenseMatmul => "dense_matmul",
            Self::QuantizedMatvec => "quantized_matvec",
            Self::QuantizedMatmul => "quantized_matmul",
            Self::QuantizedIntDotMatvec => "quantized_int_dot_matvec",
            Self::QuantizedIntDotMatmul => "quantized_int_dot_matmul",
            Self::ActivationQuantPack => "activation_quant_pack",
            Self::GroupedLinearProjection => "grouped_linear_projection",
            Self::QuantizedBlockDecode => "quantized_block_decode",
            Self::RmsNorm => "rms_norm",
            Self::RopeSplitHalf => "rope_split_half",
            Self::CachedCausalGqa => "cached_causal_gqa",
            Self::CausalGqa => "causal_gqa",
            Self::AttentionQkScores => "attention_qk_scores",
            Self::AttentionSoftmax => "attention_softmax",
            Self::AttentionPvAccum => "attention_pv_accum",
            Self::Swiglu => "swiglu",
            Self::ResidualAdd => "residual_add",
            Self::VocabOutputProjection => "vocab_output_projection",
            Self::KvCacheReserve => "kv_cache_reserve",
            Self::KvCacheGrowth => "kv_cache_growth",
            Self::KvCacheAppend => "kv_cache_append",
            Self::KvCacheCommit => "kv_cache_commit",
            Self::KvCacheRollback => "kv_cache_rollback",
            Self::ReshapeCopy => "reshape_copy",
            Self::SliceLastRow => "slice_last_row",
            Self::TensorToF32Vec => "tensor_to_f32_vec",
            Self::LinearBiasAdd => "linear_bias_add",
            Self::TensorAllocScratch => "tensor_alloc_scratch",
            Self::ThreadPoolSync => "thread_pool_sync",
        }
    }
}

/// Accumulated timing, call, and volume statistics for one operator bucket.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OpTimingStats {
    pub calls: u64,
    /// Full wall time of calls to this bucket in nanoseconds.
    pub inclusive_ns: u64,
    /// Exclusive compute time (excluding attributed child stages and heap allocs).
    pub exclusive_ns: u64,
    /// Time spent allocating/zero-initializing output or scratch buffers inside this op.
    pub alloc_ns: u64,
    /// Number of heap allocations performed inside this op.
    pub alloc_count: u64,
    /// Aggregate heap bytes allocated inside this op.
    pub alloc_bytes: u64,
    /// Logical scalar elements processed (or output elements / MACs where noted).
    pub elements: u64,
    /// Weight or cache payload bytes touched.
    pub bytes_touched: u64,
}

/// Per-weight-encoding statistics for matrix projections and embeddings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EncodingOpStats {
    pub calls: u64,
    pub inclusive_ns: u64,
    pub decode_ns: u64,
    pub alloc_ns: u64,
    pub blocks_decoded: u64,
    pub weight_bytes_read: u64,
    pub macs: u64,
}

/// Immutable snapshot of all collected profiling metrics.
#[derive(Debug, Clone, Default)]
pub struct CpuProfileSnapshot {
    pub ops: BTreeMap<ProfileOp, OpTimingStats>,
    /// Keyed by `(role_kind, encoding_name)` where `role_kind` is e.g.
    /// `"layer_matvec"`, `"layer_matmul"`, `"vocab_proj"`, `"embedding"`.
    pub by_encoding: BTreeMap<(&'static str, &'static str), EncodingOpStats>,
}

impl CpuProfileSnapshot {
    pub fn op(&self, op: ProfileOp) -> OpTimingStats {
        self.ops.get(&op).copied().unwrap_or_default()
    }

    /// Sum of disjoint top-level backend operator wall times (excluding sub-stages
    /// that are already accounted inside their parent, i.e., `QuantizedBlockDecode`,
    /// `AttentionQkScores`, `AttentionSoftmax`, `AttentionPvAccum`, `KvCacheAppend`,
    /// `TensorAllocScratch`).
    pub fn total_top_level_backend_ns(&self) -> u64 {
        const TOP_LEVEL: &[ProfileOp] = &[
            ProfileOp::EmbeddingLookup,
            ProfileOp::DenseMatvec,
            ProfileOp::DenseMatmul,
            ProfileOp::QuantizedMatvec,
            ProfileOp::QuantizedMatmul,
            ProfileOp::QuantizedIntDotMatvec,
            ProfileOp::QuantizedIntDotMatmul,
            ProfileOp::GroupedLinearProjection,
            ProfileOp::VocabOutputProjection,
            ProfileOp::RmsNorm,
            ProfileOp::RopeSplitHalf,
            ProfileOp::CachedCausalGqa,
            ProfileOp::CausalGqa,
            ProfileOp::Swiglu,
            ProfileOp::ResidualAdd,
            ProfileOp::KvCacheReserve,
            ProfileOp::KvCacheCommit,
            ProfileOp::KvCacheRollback,
            ProfileOp::ReshapeCopy,
            ProfileOp::SliceLastRow,
            ProfileOp::TensorToF32Vec,
            ProfileOp::LinearBiasAdd,
        ];
        TOP_LEVEL.iter().map(|&op| self.op(op).inclusive_ns).sum()
    }
}

#[derive(Debug, Default)]
struct ProfilerState {
    output_weight: Option<CpuWeight>,
    snapshot: CpuProfileSnapshot,
}

/// Thread-safe, low-overhead profiler attached optionally to `CpuReferenceBackend`.
#[derive(Debug)]
pub struct CpuProfiler {
    mode: ProfilingMode,
    state: Mutex<ProfilerState>,
}

impl CpuProfiler {
    pub fn new(mode: ProfilingMode) -> Self {
        Self {
            mode,
            state: Mutex::new(ProfilerState::default()),
        }
    }

    pub fn mode(&self) -> ProfilingMode {
        self.mode
    }

    /// Register the model's `output.weight` handle so linear projections on the
    /// vocabulary head (both tied and untied) are attributed cleanly to
    /// [`ProfileOp::VocabOutputProjection`] without modifying `Backend` or `DecoderModel`.
    pub fn set_output_weight(&self, weight: CpuWeight) {
        let mut guard = self.state.lock().expect("profiler lock poisoned");
        guard.output_weight = Some(weight);
    }

    pub(crate) fn is_output_weight(&self, weight: &CpuWeight) -> bool {
        let guard = self.state.lock().expect("profiler lock poisoned");
        guard
            .output_weight
            .as_ref()
            .is_some_and(|ow| ow.ptr_eq(weight))
    }

    /// Clear all accumulated counters while preserving registered metadata.
    pub fn reset(&self) {
        let mut guard = self.state.lock().expect("profiler lock poisoned");
        guard.snapshot = CpuProfileSnapshot::default();
    }

    /// Take a consistent snapshot of accumulated counters.
    pub fn snapshot(&self) -> CpuProfileSnapshot {
        let guard = self.state.lock().expect("profiler lock poisoned");
        guard.snapshot.clone()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_op(
        &self,
        op: ProfileOp,
        inclusive_ns: u64,
        child_ns: u64,
        alloc_ns: u64,
        alloc_count: u64,
        alloc_bytes: u64,
        elements: u64,
        bytes_touched: u64,
    ) {
        let exclusive_ns = inclusive_ns.saturating_sub(child_ns.saturating_add(alloc_ns));
        let mut guard = self.state.lock().expect("profiler lock poisoned");
        let entry = guard.snapshot.ops.entry(op).or_default();
        entry.calls += 1;
        entry.inclusive_ns += inclusive_ns;
        entry.exclusive_ns += exclusive_ns;
        entry.alloc_ns += alloc_ns;
        entry.alloc_count += alloc_count;
        entry.alloc_bytes += alloc_bytes;
        entry.elements += elements;
        entry.bytes_touched += bytes_touched;

        if alloc_count > 0 {
            let alloc_entry = guard
                .snapshot
                .ops
                .entry(ProfileOp::TensorAllocScratch)
                .or_default();
            alloc_entry.calls += alloc_count;
            alloc_entry.inclusive_ns += alloc_ns;
            alloc_entry.exclusive_ns += alloc_ns;
            alloc_entry.alloc_ns += alloc_ns;
            alloc_entry.alloc_count += alloc_count;
            alloc_entry.alloc_bytes += alloc_bytes;
            alloc_entry.bytes_touched += alloc_bytes;
        }
    }

    /// Record a sub-stage whose timing is already included in a parent op.
    pub(crate) fn record_substage(
        &self,
        op: ProfileOp,
        calls: u64,
        ns: u64,
        elements: u64,
        bytes_touched: u64,
    ) {
        let mut guard = self.state.lock().expect("profiler lock poisoned");
        let entry = guard.snapshot.ops.entry(op).or_default();
        entry.calls += calls;
        entry.inclusive_ns += ns;
        entry.exclusive_ns += ns;
        entry.elements += elements;
        entry.bytes_touched += bytes_touched;
    }

    /// Record per-encoding linear/embedding projection breakdown.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_encoding(
        &self,
        role_kind: &'static str,
        encoding: WeightEncoding,
        inclusive_ns: u64,
        decode_ns: u64,
        alloc_ns: u64,
        blocks_decoded: u64,
        weight_bytes_read: u64,
        macs: u64,
    ) {
        let mut guard = self.state.lock().expect("profiler lock poisoned");
        let entry = guard
            .snapshot
            .by_encoding
            .entry((role_kind, encoding.name()))
            .or_default();
        entry.calls += 1;
        entry.inclusive_ns += inclusive_ns;
        entry.decode_ns += decode_ns;
        entry.alloc_ns += alloc_ns;
        entry.blocks_decoded += blocks_decoded;
        entry.weight_bytes_read += weight_bytes_read;
        entry.macs += macs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiler_records_inclusive_exclusive_and_alloc_totals() {
        let profiler = CpuProfiler::new(ProfilingMode::Operator);
        profiler.record_op(ProfileOp::RmsNorm, 1_000, 0, 200, 1, 2_304, 576, 2_304);
        profiler.record_op(
            ProfileOp::CachedCausalGqa,
            5_000,
            3_500,
            500,
            2,
            4_096,
            576,
            8_192,
        );
        profiler.record_substage(ProfileOp::AttentionSoftmax, 9, 1_200, 288, 0);

        let snap = profiler.snapshot();
        let rms = snap.op(ProfileOp::RmsNorm);
        assert_eq!(rms.calls, 1);
        assert_eq!(rms.inclusive_ns, 1_000);
        assert_eq!(rms.exclusive_ns, 800);
        assert_eq!(rms.alloc_ns, 200);
        assert_eq!(rms.alloc_bytes, 2_304);

        let gqa = snap.op(ProfileOp::CachedCausalGqa);
        assert_eq!(gqa.inclusive_ns, 5_000);
        assert_eq!(gqa.exclusive_ns, 1_000);

        let alloc = snap.op(ProfileOp::TensorAllocScratch);
        assert_eq!(alloc.calls, 3);
        assert_eq!(alloc.alloc_bytes, 6_400);
        assert_eq!(alloc.inclusive_ns, 700);

        assert_eq!(snap.total_top_level_backend_ns(), 6_000);
    }
}
