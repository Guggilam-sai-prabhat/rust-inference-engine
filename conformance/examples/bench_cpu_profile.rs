//! Runtime Milestones 5A, 5B, 5C & 5D reproducible CPU profiling & benchmark harness.
//!
//! Subcommands:
//!   bench_cpu_profile hardware [--cpu-mode <auto|scalar|optimized>] [--json]
//!   bench_cpu_profile micro [--cpu-mode <auto|scalar|optimized>] [--threads <auto|N>] [--json]
//!   bench_cpu_profile threading [--json]
//!   bench_cpu_profile bench-elementwise [--json]
//!   bench_cpu_profile bench-attention [--json]
//!   bench_cpu_profile bench-dhir-attention [--json]
//!   bench_cpu_profile bench-kvcache [--json]
//!   bench_cpu_profile bench-grouped [--json]
//!   bench_cpu_profile e2e --model <RIF> [--prompt <TEXT> | --prompt-len <N>]
//!                         [--gen-tokens <N>] [--max-context <N>]
//!                         [--cpu-mode <auto|scalar|optimized>]
//!                         [--threads <auto|N>] [--threads-prefill <N>] [--threads-decode <N>]
//!                         [--kv-layout <head-major|token-major>]
//!                         [--attn-algo <auto|scalar|simd|tiled>]
//!                         [--attn-tile <N>]
//!                         [--grouped-proj <on|off>]
//!                         [--profile <off|operator|block-decode>]
//!                         [--sampling <greedy|stochastic>]
//!                         [--snapshot-dir <DIR>] [--json]
//!   bench_cpu_profile verify --model <RIF> [--prompt <TEXT> | --prompt-len <N>]
//!                            [--gen-tokens <N>] [--max-context <N>]
//!                            [--threads <auto|N>]
//!                            [--kv-layout <head-major|token-major>]
//!                            [--attn-algo <auto|scalar|simd|tiled>]
//!                            [--attn-tile <N>]
//!                            [--grouped-proj <on|off>]
//!                            [--snapshot-dir <DIR>] [--json]
//!   bench_cpu_profile overhead --model <RIF> [--prompt-len <N>] [--gen-tokens <N>]
//!                              [--cpu-mode <auto|scalar|optimized>]
//!                              [--threads <auto|N>] [--iters <N>]
//!                              [--snapshot-dir <DIR>] [--json]
#![forbid(unsafe_code)]

use engine_backend::{
    Backend, BlockEncoding, KvCache, KvCacheConfig, KvCacheSpec, LinearProjection, SequenceId,
};
use engine_backend_cpu::{
    CpuAttentionAlgorithm, CpuBackend, CpuBackendConfig, CpuCapabilities, CpuExecutionMode,
    CpuKernelReport, CpuKvCacheLayout, CpuProfileSnapshot, CpuProfiler, CpuReferenceBackend,
    CpuReferenceConfig, CpuTensor, CpuThreadPool, ProfileOp, ProfilingMode, ThreadCount,
    DEFAULT_ATTENTION_TILE_SIZE,
};
use engine_format::{Limits, RifReader};
use engine_models::{
    compute_routing_plan, DecoderModel, HybridCachePolicy, LayerRoutingTrace, MoeConfig,
    MoeExecutionStats, ResidencyStats, RouterScoreFunction, RoutingConfig, TopKSelectionOrder,
    VocabStreamingMode, WeightResidencyConfig, WeightResidencyPolicy,
};
use engine_sampler::{Sampler, SamplingConfig, StopSequenceFilter};
use engine_tensor::{decode_block_validated, BlockFieldType, DType};
use engine_tokenizer::Tokenizer;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const BENCH_SEED_TEXT: &str = "Gravity is a fundamental force of nature that governs the motion of planets, stars, and galaxies across the universe. ";

// ============================================================================
// Serializable JSON report structures
// ============================================================================

#[derive(Serialize)]
struct HardwareReport {
    arch: String,
    logical_threads: usize,
    physical_cores: usize,
    physical_cores_exact: bool,
    recommended_default_threads: usize,
    best_hardware_tier: String,
    compiled_baseline_tier: String,
    active_tier: String,
    runtime_features: Vec<String>,
    compiled_features: Vec<String>,
    timer_overhead_ns_per_call: f64,
    timer_empty_region_ns: f64,
    memory_bandwidth: Vec<BandwidthSample>,
}

#[derive(Serialize)]
struct BandwidthSample {
    label: String,
    buffer_bytes: usize,
    threads: usize,
    kind: String,
    gb_per_s: f64,
    best_ms: f64,
}

#[derive(Serialize)]
struct BlockDecodeMicro {
    encoding: String,
    block_elements: usize,
    block_bytes: usize,
    ns_per_block: f64,
    melem_per_s: f64,
    packed_mb_per_s: f64,
}

#[derive(Serialize)]
struct OpMicro {
    op: String,
    shape: String,
    encoding: String,
    us_per_call: f64,
    gflops_or_melem_s: f64,
    effective_gb_s: f64,
}

#[derive(Serialize)]
struct KernelSelectionJson {
    execution_mode: String,
    arch: String,
    logical_threads: usize,
    physical_cores: usize,
    physical_cores_exact: bool,
    configured_threads: String,
    worker_count: usize,
    background_threads: usize,
    decode_threads: usize,
    prefill_threads: usize,
    best_hardware_tier: String,
    compiled_baseline_tier: String,
    active_tier: String,
    runtime_features: Vec<String>,
    compiled_features: Vec<String>,
    dense_matvec: BTreeMap<String, String>,
    dense_matmul: BTreeMap<String, String>,
    quant_matvec: BTreeMap<String, String>,
    quant_matmul: BTreeMap<String, String>,
    quant_int_dot_matvec: BTreeMap<String, String>,
    quant_int_dot_matmul: BTreeMap<String, String>,
    int_dot_active: bool,
    supported_int_dot_encodings: Vec<String>,
    rms_norm_kernels: BTreeMap<String, String>,
    swiglu_kernel: String,
    rope_kernel: String,
    add_kernel: String,
    kv_cache_layout: String,
    attention_algorithm: String,
    attention_tile_size: usize,
    grouped_projections_enabled: bool,
    transformed_weight_bytes: u64,
    peak_temp_buffer_bytes: u64,
    peak_temp_act_quant_bytes: u64,
    peak_worker_scratch_bytes: u64,
    peak_attention_scratch_bytes: u64,
    rope_table_bytes: u64,
    buffer_pool_retained_bytes: u64,
    buffer_pool_peak_bytes: u64,
    buffer_pool_reuse_hits: u64,
    buffer_pool_alloc_misses: u64,
    parallel_dispatches: u64,
    serial_executions: u64,
    dense_exact_calls: u64,
    quant_scalar_calls: u64,
    quant_exact_simd_calls: u64,
    quant_int_dot_calls: u64,
    int_dot_fallback_to_exact_calls: u64,
    activation_pack_calls: u64,
    activation_pack_reuses: u64,
}

impl From<&CpuKernelReport> for KernelSelectionJson {
    fn from(r: &CpuKernelReport) -> Self {
        Self {
            execution_mode: r.execution_mode.as_str().into(),
            arch: r.capabilities.arch.as_str().into(),
            logical_threads: r.capabilities.logical_threads,
            physical_cores: r.capabilities.physical_cores,
            physical_cores_exact: r.capabilities.physical_cores_exact,
            configured_threads: r.configured_threads.to_string(),
            worker_count: r.worker_count,
            background_threads: r.background_threads,
            decode_threads: r.decode_threads,
            prefill_threads: r.prefill_threads,
            best_hardware_tier: r.capabilities.best_hardware_tier.as_str().into(),
            compiled_baseline_tier: r.capabilities.compiled_baseline_tier.as_str().into(),
            active_tier: r.active_tier.as_str().into(),
            runtime_features: r
                .capabilities
                .runtime_feature_names()
                .into_iter()
                .map(String::from)
                .collect(),
            compiled_features: r
                .capabilities
                .compiled_feature_names()
                .into_iter()
                .map(String::from)
                .collect(),
            dense_matvec: r
                .dense_matvec
                .iter()
                .map(|(d, k)| (d.as_str().into(), (*k).into()))
                .collect(),
            dense_matmul: r
                .dense_matmul
                .iter()
                .map(|(d, k)| (d.as_str().into(), (*k).into()))
                .collect(),
            quant_matvec: r
                .quant_matvec
                .iter()
                .map(|(e, k)| (e.name().into(), (*k).into()))
                .collect(),
            quant_matmul: r
                .quant_matmul
                .iter()
                .map(|(e, k)| (e.name().into(), (*k).into()))
                .collect(),
            quant_int_dot_matvec: r
                .quant_int_dot_matvec
                .iter()
                .map(|(e, k)| (e.name().into(), (*k).into()))
                .collect(),
            quant_int_dot_matmul: r
                .quant_int_dot_matmul
                .iter()
                .map(|(e, k)| (e.name().into(), (*k).into()))
                .collect(),
            int_dot_active: r.int_dot_active,
            supported_int_dot_encodings: r
                .supported_int_dot_encodings
                .iter()
                .map(|e| e.name().into())
                .collect(),
            rms_norm_kernels: r
                .rms_norm_kernels
                .iter()
                .map(|(d, k)| (d.as_str().into(), (*k).into()))
                .collect(),
            swiglu_kernel: r.swiglu_kernel.into(),
            rope_kernel: r.rope_kernel.into(),
            add_kernel: r.add_kernel.into(),
            kv_cache_layout: r.kv_cache_layout.as_str().into(),
            attention_algorithm: r.attention_algorithm.as_str().into(),
            attention_tile_size: r.attention_tile_size,
            grouped_projections_enabled: r.grouped_projections_enabled,
            transformed_weight_bytes: r.transformed_weight_bytes,
            peak_temp_buffer_bytes: r.peak_temp_buffer_bytes,
            peak_temp_act_quant_bytes: r.peak_temp_act_quant_bytes,
            peak_worker_scratch_bytes: r.peak_worker_scratch_bytes,
            peak_attention_scratch_bytes: r.peak_attention_scratch_bytes,
            rope_table_bytes: r.rope_table_bytes,
            buffer_pool_retained_bytes: r.buffer_pool_retained_bytes,
            buffer_pool_peak_bytes: r.buffer_pool_peak_bytes,
            buffer_pool_reuse_hits: r.buffer_pool_reuse_hits,
            buffer_pool_alloc_misses: r.buffer_pool_alloc_misses,
            parallel_dispatches: r.parallel_dispatches,
            serial_executions: r.serial_executions,
            dense_exact_calls: r.dense_exact_calls,
            quant_scalar_calls: r.quant_scalar_calls,
            quant_exact_simd_calls: r.quant_exact_simd_calls,
            quant_int_dot_calls: r.quant_int_dot_calls,
            int_dot_fallback_to_exact_calls: r.int_dot_fallback_to_exact_calls,
            activation_pack_calls: r.activation_pack_calls,
            activation_pack_reuses: r.activation_pack_reuses,
        }
    }
}

#[derive(Serialize)]
struct DispatchOverheadRow {
    threads: usize,
    iters: usize,
    us_per_dispatch: f64,
}

#[derive(Serialize)]
struct ParallelOpScalingRow {
    op: String,
    shape: String,
    encoding: String,
    threads: usize,
    us_per_call: f64,
    speedup_vs_1t: f64,
    efficiency_pct: f64,
    gflops_or_melem_s: f64,
    effective_gb_s: f64,
    peak_worker_scratch_bytes: u64,
}

#[derive(Serialize)]
struct ThreadingReport {
    arch: String,
    logical_threads: usize,
    physical_cores: usize,
    physical_cores_exact: bool,
    recommended_default_threads: usize,
    active_tier: String,
    dispatch_overhead: Vec<DispatchOverheadRow>,
    operator_scaling: Vec<ParallelOpScalingRow>,
}

#[derive(Serialize)]
struct MicroReport {
    kernel_selection: KernelSelectionJson,
    block_decode: Vec<BlockDecodeMicro>,
    operators: Vec<OpMicro>,
}

#[derive(Serialize)]
struct OpRowJson {
    op: String,
    calls: u64,
    inclusive_ms: f64,
    exclusive_ms: f64,
    alloc_ms: f64,
    alloc_count: u64,
    alloc_bytes: u64,
    elements: u64,
    bytes_touched: u64,
    pct_of_phase: f64,
}

#[derive(Serialize)]
struct EncodingRowJson {
    role: String,
    encoding: String,
    calls: u64,
    inclusive_ms: f64,
    decode_ms: f64,
    alloc_ms: f64,
    blocks_decoded: u64,
    weight_bytes_read: u64,
    macs: u64,
    pct_of_phase: f64,
}

#[derive(Serialize)]
struct PhaseProfileJson {
    wall_ms: f64,
    top_level_backend_ms: f64,
    unattributed_ms: f64,
    ops: Vec<OpRowJson>,
    by_encoding: Vec<EncodingRowJson>,
}

#[derive(Serialize)]
struct ResidencyReportJson {
    requested_policy: String,
    selected_policy: String,
    hybrid_cache_policy: String,
    source_kind: String,
    layer_granularity: String,
    range_embedding_enabled: bool,
    tiled_vocab_active: bool,
    vocab_tile_rows: usize,
    requested_prefetch_depth: usize,
    effective_prefetch_depth: usize,
    total_model_weight_bytes: u64,
    total_logical_weight_bytes: u64,
    shared_model_weight_bytes: u64,
    router_weight_bytes: u64,
    total_expert_weight_bytes: u64,
    currently_resident_expert_bytes: u64,
    actively_leased_expert_bytes: u64,
    prefetched_expert_bytes: u64,
    evictable_expert_cache_bytes: u64,
    peak_resident_expert_bytes: u64,
    expert_acquisitions: u64,
    expert_cache_hits: u64,
    expert_cache_hit_bytes: u64,
    expert_cache_misses: u64,
    expert_cache_miss_bytes: u64,
    expert_cache_hit_rate_pct: f64,
    expert_byte_hit_rate_pct: f64,
    expert_evictions: u64,
    expert_evicted_bytes: u64,
    expert_storage_bytes_read: u64,
    decode_expert_storage_bytes_read: u64,
    expert_storage_bytes_read_per_token: f64,
    expert_acquisition_ms: f64,
    expert_prefetch_wait_ms: f64,
    minimum_feasible_budget_bytes: u64,
    configured_budget_bytes: u64,
    permanently_resident_bytes: u64,
    pinned_owner_count: usize,
    pinned_layer_count: usize,
    active_leased_bytes: u64,
    prefetched_bytes: u64,
    evictable_cached_bytes: u64,
    in_flight_reserved_bytes: u64,
    temporary_io_buffer_bytes: u64,
    backend_owned_weight_bytes: u64,
    mapped_virtual_bytes: u64,
    peak_explicitly_resident_bytes: u64,
    peak_active_lease_bytes: u64,
    peak_in_flight_bytes: u64,
    peak_io_buffer_bytes: u64,
    acquisitions: u64,
    cache_hits: u64,
    cache_hit_bytes: u64,
    cache_misses: u64,
    cache_miss_bytes: u64,
    cache_hit_rate_pct: f64,
    evictions: u64,
    evicted_bytes: u64,
    requested_weight_bytes: u64,
    user_space_bytes_read: u64,
    prefill_user_space_bytes_read: u64,
    decode_user_space_bytes_read: u64,
    bytes_read_per_generated_token: f64,
    io_read_ops: u64,
    coalesced_read_runs: u64,
    prefetch_requests_scheduled: u64,
    prefetch_requests_completed: u64,
    prefetch_hits: u64,
    prefetch_misses: u64,
    prefetch_hit_rate_pct: f64,
    prefetch_cancelled: u64,
    prefetch_wasted_bytes: u64,
    prefetch_max_queue_depth: usize,
    foreground_load_ms: f64,
    prefetch_wait_ms: f64,
    background_io_ms: f64,
    overlapped_io_ms: f64,
    snapshot_creation_s: f64,
    validation_s: f64,
    model_prepare_s: f64,
}

impl ResidencyReportJson {
    fn from_stats(
        s: &ResidencyStats,
        prefill_bytes_read: u64,
        decode_bytes_read: u64,
        decode_expert_bytes_read: u64,
        decode_steps: usize,
    ) -> Self {
        let bytes_per_tok = if decode_steps > 0 {
            decode_bytes_read as f64 / decode_steps as f64
        } else {
            0.0
        };
        let expert_bytes_per_tok = if decode_steps > 0 {
            decode_expert_bytes_read as f64 / decode_steps as f64
        } else {
            0.0
        };
        Self {
            requested_policy: s.requested_policy.as_str().into(),
            selected_policy: s.selected_policy.as_str().into(),
            hybrid_cache_policy: s.hybrid_cache_policy.as_str().into(),
            source_kind: s.source_kind.as_str().into(),
            layer_granularity: s.layer_granularity.as_str().into(),
            range_embedding_enabled: s.range_embedding_enabled,
            tiled_vocab_active: s.tiled_vocab_active,
            vocab_tile_rows: s.vocab_tile_rows,
            requested_prefetch_depth: s.requested_prefetch_depth,
            effective_prefetch_depth: s.effective_prefetch_depth,
            total_model_weight_bytes: s.total_model_weight_bytes,
            total_logical_weight_bytes: s.total_logical_weight_bytes,
            shared_model_weight_bytes: s.shared_model_weight_bytes,
            router_weight_bytes: s.router_weight_bytes,
            total_expert_weight_bytes: s.total_expert_weight_bytes,
            currently_resident_expert_bytes: s.currently_resident_expert_bytes,
            actively_leased_expert_bytes: s.actively_leased_expert_bytes,
            prefetched_expert_bytes: s.prefetched_expert_bytes,
            evictable_expert_cache_bytes: s.evictable_expert_cache_bytes,
            peak_resident_expert_bytes: s.peak_resident_expert_bytes,
            expert_acquisitions: s.expert_acquisitions,
            expert_cache_hits: s.expert_cache_hits,
            expert_cache_hit_bytes: s.expert_cache_hit_bytes,
            expert_cache_misses: s.expert_cache_misses,
            expert_cache_miss_bytes: s.expert_cache_miss_bytes,
            expert_cache_hit_rate_pct: s.expert_cache_hit_rate_pct(),
            expert_byte_hit_rate_pct: s.expert_byte_hit_rate_pct(),
            expert_evictions: s.expert_evictions,
            expert_evicted_bytes: s.expert_evicted_bytes,
            expert_storage_bytes_read: s.expert_storage_bytes_read,
            decode_expert_storage_bytes_read: decode_expert_bytes_read,
            expert_storage_bytes_read_per_token: expert_bytes_per_tok,
            expert_acquisition_ms: s.expert_acquisition_ns as f64 / 1e6,
            expert_prefetch_wait_ms: s.expert_prefetch_wait_ns as f64 / 1e6,
            minimum_feasible_budget_bytes: s.minimum_feasible_budget_bytes,
            configured_budget_bytes: s.configured_budget_bytes,
            permanently_resident_bytes: s.permanently_resident_bytes,
            pinned_owner_count: s.pinned_owner_count,
            pinned_layer_count: s.pinned_layer_count,
            active_leased_bytes: s.active_leased_bytes,
            prefetched_bytes: s.prefetched_bytes,
            evictable_cached_bytes: s.evictable_cached_bytes,
            in_flight_reserved_bytes: s.in_flight_reserved_bytes,
            temporary_io_buffer_bytes: s.temporary_io_buffer_bytes,
            backend_owned_weight_bytes: s.backend_owned_weight_bytes,
            mapped_virtual_bytes: s.mapped_virtual_bytes,
            peak_explicitly_resident_bytes: s.peak_explicitly_resident_bytes,
            peak_active_lease_bytes: s.peak_active_lease_bytes,
            peak_in_flight_bytes: s.peak_in_flight_bytes,
            peak_io_buffer_bytes: s.peak_io_buffer_bytes,
            acquisitions: s.acquisitions,
            cache_hits: s.cache_hits,
            cache_hit_bytes: s.cache_hit_bytes,
            cache_misses: s.cache_misses,
            cache_miss_bytes: s.cache_miss_bytes,
            cache_hit_rate_pct: s.cache_hit_rate_pct(),
            evictions: s.evictions,
            evicted_bytes: s.evicted_bytes,
            requested_weight_bytes: s.requested_weight_bytes,
            user_space_bytes_read: s.user_space_bytes_read,
            prefill_user_space_bytes_read: prefill_bytes_read,
            decode_user_space_bytes_read: decode_bytes_read,
            bytes_read_per_generated_token: bytes_per_tok,
            io_read_ops: s.io_read_ops,
            coalesced_read_runs: s.coalesced_read_runs,
            prefetch_requests_scheduled: s.prefetch_requests_scheduled,
            prefetch_requests_completed: s.prefetch_requests_completed,
            prefetch_hits: s.prefetch_hits,
            prefetch_misses: s.prefetch_misses,
            prefetch_hit_rate_pct: s.prefetch_hit_rate_pct(),
            prefetch_cancelled: s.prefetch_cancelled,
            prefetch_wasted_bytes: s.prefetch_wasted_bytes,
            prefetch_max_queue_depth: s.prefetch_max_queue_depth,
            foreground_load_ms: s.foreground_load_ns as f64 / 1e6,
            prefetch_wait_ms: s.prefetch_wait_ns as f64 / 1e6,
            background_io_ms: s.background_io_ns as f64 / 1e6,
            overlapped_io_ms: s.overlapped_io_ns as f64 / 1e6,
            snapshot_creation_s: s.open_timings.snapshot_creation.as_secs_f64(),
            validation_s: s.open_timings.validation.as_secs_f64(),
            model_prepare_s: s.model_prepare_ns as f64 / 1e9,
        }
    }
}

#[derive(Serialize)]
struct MoeStatsJson {
    layer_count: usize,
    expert_count: usize,
    experts_per_token: usize,
    moe_layer_invocations: u64,
    tokens_routed: u64,
    total_expert_assignments: u64,
    expert_ffns_executed: u64,
    unused_experts_skipped: u64,
    expert_param_bytes_processed: u64,
    router_projection_ms: f64,
    topk_selection_ms: f64,
    token_dispatch_ms: f64,
    expert_compute_ms: f64,
    expert_aggregation_ms: f64,
    peak_routing_buffer_bytes: u64,
    peak_gather_scatter_buffer_bytes: u64,
    peak_expert_accum_buffer_bytes: u64,
    layer_expert_executions: Vec<Vec<u64>>,
    layer_expert_tokens: Vec<Vec<u64>>,
}

impl From<MoeExecutionStats> for MoeStatsJson {
    fn from(m: MoeExecutionStats) -> Self {
        Self {
            layer_count: m.layer_count,
            expert_count: m.expert_count,
            experts_per_token: m.experts_per_token,
            moe_layer_invocations: m.moe_layer_invocations,
            tokens_routed: m.tokens_routed,
            total_expert_assignments: m.total_expert_assignments,
            expert_ffns_executed: m.expert_ffns_executed,
            unused_experts_skipped: m.unused_experts_skipped,
            expert_param_bytes_processed: m.expert_param_bytes_processed,
            router_projection_ms: m.router_projection_ns as f64 / 1e6,
            topk_selection_ms: m.topk_selection_ns as f64 / 1e6,
            token_dispatch_ms: m.token_dispatch_ns as f64 / 1e6,
            expert_compute_ms: m.expert_compute_ns as f64 / 1e6,
            expert_aggregation_ms: m.expert_aggregation_ns as f64 / 1e6,
            peak_routing_buffer_bytes: m.peak_routing_buffer_bytes,
            peak_gather_scatter_buffer_bytes: m.peak_gather_scatter_buffer_bytes,
            peak_expert_accum_buffer_bytes: m.peak_expert_accum_buffer_bytes,
            layer_expert_executions: m.layer_expert_executions,
            layer_expert_tokens: m.layer_expert_tokens,
        }
    }
}

#[derive(Serialize)]
struct E2eReport {
    model_path: String,
    cpu_mode: String,
    kernel_selection: KernelSelectionJson,
    profile_mode: String,
    sampling_mode: String,
    architecture_profile: String,
    is_moe: bool,
    expert_count: Option<usize>,
    experts_per_token: Option<usize>,
    expert_intermediate_size: Option<usize>,
    layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    tied_embeddings: bool,
    unique_weight_bytes: u64,
    dense_weight_bytes: u64,
    quantized_weight_bytes: u64,
    weight_encodings: Vec<(String, usize, u64)>,
    prompt_len: usize,
    gen_tokens: usize,
    decode_steps: usize,
    max_context: usize,
    prompt_token_ids: Vec<u32>,
    generated_token_ids: Vec<u32>,
    generated_text: String,
    load_s: f64,
    prepare_s: f64,
    prompt_tokenize_ms: f64,
    prefill_s: f64,
    prefill_tok_per_s: f64,
    ttft_s: f64,
    decode_s: f64,
    decode_ms_per_tok: f64,
    decode_p50_ms: f64,
    decode_p95_ms: f64,
    decode_tok_per_s: f64,
    decode_active_weight_bytes_per_token: u64,
    decode_effective_weight_gb_s: f64,
    decode_shared_gb_s: f64,
    decode_expert_gb_s: f64,
    transformed_weight_bytes: u64,
    peak_temp_buffer_bytes: u64,
    peak_temp_act_quant_bytes: u64,
    peak_worker_scratch_bytes: u64,
    peak_attention_scratch_bytes: u64,
    rope_table_bytes: u64,
    buffer_pool_peak_bytes: u64,
    buffer_pool_reuse_hits: u64,
    buffer_pool_alloc_misses: u64,
    worker_count: usize,
    decode_threads: usize,
    prefill_threads: usize,
    parallel_dispatches: u64,
    serial_executions: u64,
    worker_imbalance_ratio: f64,
    activation_pack_calls: u64,
    activation_pack_reuses: u64,
    quant_int_dot_calls: u64,
    quant_exact_simd_calls: u64,
    quant_scalar_calls: u64,
    int_dot_fallback_to_exact_calls: u64,
    prefill_dispatches_per_run: u64,
    decode_dispatches_per_run: u64,
    prefill_sync_overhead_ms: f64,
    decode_sync_overhead_ms: f64,
    sample_total_ms: f64,
    sample_calls: usize,
    detokenize_total_ms: f64,
    detokenize_calls: usize,
    total_gen_s: f64,
    warmup_runs: usize,
    reps: usize,
    total_inference_wall_s: f64,
    rep_prefill_tok_per_s: Vec<f64>,
    rep_decode_tok_per_s: Vec<f64>,
    kv_layout: String,
    kv_seq_len: usize,
    kv_capacity_tokens: usize,
    kv_utilized_bytes: u64,
    kv_allocated_bytes: u64,
    kv_key_allocated_bytes: u64,
    kv_value_allocated_bytes: u64,
    kv_physical_padding_bytes: u64,
    kv_actual_vec_capacity_bytes: u64,
    kv_growth_count: u64,
    kv_growth_copied_bytes: u64,
    kv_growth_time_ms: f64,
    residency: ResidencyReportJson,
    moe_prefill: Option<MoeStatsJson>,
    moe_decode: Option<MoeStatsJson>,
    prefill_profile: Option<PhaseProfileJson>,
    decode_profile: Option<PhaseProfileJson>,
}

#[derive(Serialize)]
struct VerifyReport {
    model_path: String,
    active_tier: String,
    threads: usize,
    kv_layout: String,
    attention_algorithm: String,
    attention_tile_size: usize,
    grouped_projections_enabled: bool,
    prompt_len: usize,
    gen_tokens: usize,
    prefill_max_abs_err: f64,
    prefill_mean_abs_err: f64,
    prefill_cosine_sim: f64,
    prefill_top1_match: bool,
    prefill_top5_set_match: bool,
    decode_step1_max_abs_err: f64,
    decode_step1_cosine_sim: f64,
    bit_exact_vs_1t_prefill: bool,
    bit_exact_vs_1t_decode1: bool,
    max_abs_vs_1t_prefill: f64,
    max_abs_vs_1t_decode1: f64,
    greedy_tokens_matched: usize,
    greedy_tokens_total: usize,
    greedy_tokens_matched_vs_1t: usize,
    scalar_token_ids: Vec<u32>,
    opt_1t_token_ids: Vec<u32>,
    optimized_token_ids: Vec<u32>,
}

#[derive(Serialize)]
struct OverheadRow {
    mode: String,
    iters: usize,
    prefill_median_ms: f64,
    decode_median_ms: f64,
    total_median_ms: f64,
    prefill_overhead_pct: f64,
    decode_overhead_pct: f64,
    total_overhead_pct: f64,
    blocks_decoded_prefill: u64,
    blocks_decoded_decode: u64,
    block_decode_reported_prefill_ms: f64,
    block_decode_reported_decode_ms: f64,
}

#[derive(Serialize)]
struct OverheadReport {
    model_path: String,
    prompt_len: usize,
    gen_tokens: usize,
    iters: usize,
    rows: Vec<OverheadRow>,
}

// ============================================================================
// Synthetic buffer helpers
// ============================================================================

fn make_packed(encoding: BlockEncoding, num_blocks: usize) -> Vec<u8> {
    let spec = encoding.spec();
    let mut out = vec![0u8; num_blocks * spec.bytes];
    let mut s = 0x1234_5678_9abc_def0u64 ^ u64::from(encoding.id());
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        s ^ (s >> 29)
    };
    for blk in 0..num_blocks {
        let slice = &mut out[blk * spec.bytes..(blk + 1) * spec.bytes];
        for b in slice.iter_mut() {
            *b = (next() & 0xff) as u8;
        }
        for field in spec.fields {
            if field.field_type == BlockFieldType::F16 {
                slice[field.offset..field.offset + 2].copy_from_slice(&0x2800u16.to_le_bytes());
            }
        }
    }
    out
}

fn make_dense(dtype: DType, count: usize) -> Vec<u8> {
    match dtype {
        DType::F32 => (0..count)
            .flat_map(|i| (((i % 17) as f32 - 8.0) * 0.03125).to_le_bytes())
            .collect(),
        DType::F16 => (0..count).flat_map(|_| 0x2800u16.to_le_bytes()).collect(),
        DType::BF16 => (0..count).flat_map(|_| 0x3d00u16.to_le_bytes()).collect(),
        _ => unreachable!(),
    }
}

// ============================================================================
// Subcommand 1: Hardware capability & memory bandwidth probe
// ============================================================================

fn measure_read_bw(bytes: usize, threads: usize, iters: usize) -> (f64, f64) {
    let n_u64 = bytes / 8;
    let data = vec![0x0123_4567_89ab_cdefu64; n_u64];
    // Warmup
    let mut warm = 0u64;
    for &v in data.iter().step_by(8) {
        warm = warm.wrapping_add(v);
    }
    black_box(warm);

    let mut best_s = f64::INFINITY;
    for _ in 0..iters {
        let t0 = Instant::now();
        if threads <= 1 {
            let mut s0 = 0u64;
            let mut s1 = 0u64;
            let mut s2 = 0u64;
            let mut s3 = 0u64;
            for chunk in data.chunks_exact(4) {
                s0 = s0.wrapping_add(chunk[0]);
                s1 = s1.wrapping_add(chunk[1]);
                s2 = s2.wrapping_add(chunk[2]);
                s3 = s3.wrapping_add(chunk[3]);
            }
            black_box(s0 ^ s1 ^ s2 ^ s3);
        } else {
            let chunk_len = n_u64.div_ceil(threads);
            let total: u64 = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(threads);
                for slice in data.chunks(chunk_len) {
                    handles.push(scope.spawn(move || {
                        let mut s0 = 0u64;
                        let mut s1 = 0u64;
                        let mut s2 = 0u64;
                        let mut s3 = 0u64;
                        for c in slice.chunks_exact(4) {
                            s0 = s0.wrapping_add(c[0]);
                            s1 = s1.wrapping_add(c[1]);
                            s2 = s2.wrapping_add(c[2]);
                            s3 = s3.wrapping_add(c[3]);
                        }
                        s0 ^ s1 ^ s2 ^ s3
                    }));
                }
                handles
                    .into_iter()
                    .fold(0u64, |acc, h| acc ^ h.join().unwrap())
            });
            black_box(total);
        }
        best_s = best_s.min(t0.elapsed().as_secs_f64());
    }
    let gb_s = (bytes as f64 / 1e9) / best_s;
    (gb_s, best_s * 1000.0)
}

fn measure_triad_bw(bytes_per_vec: usize, threads: usize, iters: usize) -> (f64, f64) {
    let n = bytes_per_vec / 8;
    let a = vec![1.25f64; n];
    let b = vec![2.5f64; n];
    let mut c = vec![0.0f64; n];
    let scalar = 3.0f64;

    // Warmup touch
    for i in (0..n).step_by(64) {
        c[i] = a[i] + scalar * b[i];
    }
    black_box(c[0]);

    let mut best_s = f64::INFINITY;
    for _ in 0..iters {
        let t0 = Instant::now();
        if threads <= 1 {
            for ((dst, &av), &bv) in c.iter_mut().zip(a.iter()).zip(b.iter()) {
                *dst = av + scalar * bv;
            }
        } else {
            let chunk_len = n.div_ceil(threads);
            std::thread::scope(|scope| {
                for ((c_chunk, a_chunk), b_chunk) in c
                    .chunks_mut(chunk_len)
                    .zip(a.chunks(chunk_len))
                    .zip(b.chunks(chunk_len))
                {
                    scope.spawn(move || {
                        for ((dst, &av), &bv) in
                            c_chunk.iter_mut().zip(a_chunk.iter()).zip(b_chunk.iter())
                        {
                            *dst = av + scalar * bv;
                        }
                    });
                }
            });
        }
        black_box(c[n - 1]);
        best_s = best_s.min(t0.elapsed().as_secs_f64());
    }
    // STREAM Triad transfers 3 vectors (read a, read b, write c = 3 * bytes_per_vec;
    // write-allocate adds a 4th line on x86, but standard STREAM reports 3 * N * 8 bytes).
    let stream_bytes = (bytes_per_vec as f64) * 3.0;
    let gb_s = (stream_bytes / 1e9) / best_s;
    (gb_s, best_s * 1000.0)
}

fn measure_copy_bw(bytes_per_vec: usize, threads: usize, iters: usize) -> (f64, f64) {
    let src = vec![0x5au8; bytes_per_vec];
    let mut dst = vec![0u8; bytes_per_vec];
    dst.copy_from_slice(&src);
    black_box(dst[0]);

    let mut best_s = f64::INFINITY;
    for _ in 0..iters {
        let t0 = Instant::now();
        if threads <= 1 {
            dst.copy_from_slice(&src);
        } else {
            let chunk_len = bytes_per_vec.div_ceil(threads);
            std::thread::scope(|scope| {
                for (d_chunk, s_chunk) in dst.chunks_mut(chunk_len).zip(src.chunks(chunk_len)) {
                    scope.spawn(move || {
                        d_chunk.copy_from_slice(s_chunk);
                    });
                }
            });
        }
        black_box(dst[bytes_per_vec - 1]);
        best_s = best_s.min(t0.elapsed().as_secs_f64());
    }
    let stream_bytes = (bytes_per_vec as f64) * 2.0;
    let gb_s = (stream_bytes / 1e9) / best_s;
    (gb_s, best_s * 1000.0)
}

fn run_hardware(json: bool) -> Result<(), Box<dyn std::error::Error>> {
    let caps = CpuCapabilities::detect();

    // Calibrate Instant::now() call cost and empty-region timing cost.
    let n_calls = 500_000u64;
    let t0 = Instant::now();
    for _ in 0..n_calls {
        black_box(Instant::now());
    }
    let call_ns = t0.elapsed().as_secs_f64() * 1e9 / (n_calls as f64);

    let t1 = Instant::now();
    let mut acc_ns = 0u64;
    for _ in 0..n_calls {
        let s = Instant::now();
        acc_ns += s.elapsed().as_nanos() as u64;
    }
    black_box(acc_ns);
    let region_ns = t1.elapsed().as_secs_f64() * 1e9 / (n_calls as f64);

    let mut bw = Vec::new();
    // Cache hierarchy reads (1T)
    for (label, bytes, iters) in [
        ("L1d-resident (16 KiB)", 16 * 1024, 5000),
        ("L2-resident (128 KiB)", 128 * 1024, 1000),
        ("L3-resident (4 MiB)", 4 * 1024 * 1024, 40),
        ("DRAM Read (64 MiB)", 64 * 1024 * 1024, 5),
    ] {
        let (gb_s, ms) = measure_read_bw(bytes, 1, iters);
        bw.push(BandwidthSample {
            label: label.into(),
            buffer_bytes: bytes,
            threads: 1,
            kind: "read".into(),
            gb_per_s: gb_s,
            best_ms: ms,
        });
    }
    // Multi-threaded DRAM read (2T, 4T, logical_threads)
    let dram_bytes = 64 * 1024 * 1024;
    for t in [2usize, 4, caps.logical_threads] {
        if t <= 1 || t > caps.logical_threads {
            continue;
        }
        if bw
            .iter()
            .any(|s| s.kind == "read" && s.buffer_bytes == dram_bytes && s.threads == t)
        {
            continue;
        }
        let (gb_s, ms) = measure_read_bw(dram_bytes, t, 5);
        bw.push(BandwidthSample {
            label: format!("DRAM Read (64 MiB, {t}T)"),
            buffer_bytes: dram_bytes,
            threads: t,
            kind: "read".into(),
            gb_per_s: gb_s,
            best_ms: ms,
        });
    }
    // DRAM Copy & STREAM Triad (32 MiB per vector -> 64 MiB / 96 MiB total > 8 MiB L3)
    let vec_bytes = 32 * 1024 * 1024;
    for t in [1usize, 4, caps.logical_threads] {
        if t > caps.logical_threads {
            continue;
        }
        if bw
            .iter()
            .any(|s| s.kind == "copy" && s.buffer_bytes == vec_bytes && s.threads == t)
        {
            continue;
        }
        let (c_gb, c_ms) = measure_copy_bw(vec_bytes, t, 4);
        bw.push(BandwidthSample {
            label: format!("DRAM Copy (2x32 MiB, {t}T)"),
            buffer_bytes: vec_bytes,
            threads: t,
            kind: "copy".into(),
            gb_per_s: c_gb,
            best_ms: c_ms,
        });
        let (tr_gb, tr_ms) = measure_triad_bw(vec_bytes, t, 4);
        bw.push(BandwidthSample {
            label: format!("STREAM Triad (3x32 MiB, {t}T)"),
            buffer_bytes: vec_bytes,
            threads: t,
            kind: "triad".into(),
            gb_per_s: tr_gb,
            best_ms: tr_ms,
        });
    }

    let report = HardwareReport {
        arch: caps.arch.as_str().into(),
        logical_threads: caps.logical_threads,
        physical_cores: caps.physical_cores,
        physical_cores_exact: caps.physical_cores_exact,
        recommended_default_threads: caps.recommended_default_threads(),
        best_hardware_tier: caps.best_hardware_tier.as_str().into(),
        compiled_baseline_tier: caps.compiled_baseline_tier.as_str().into(),
        active_tier: caps.active_tier.as_str().into(),
        runtime_features: caps
            .runtime_feature_names()
            .into_iter()
            .map(String::from)
            .collect(),
        compiled_features: caps
            .compiled_feature_names()
            .into_iter()
            .map(String::from)
            .collect(),
        timer_overhead_ns_per_call: call_ns,
        timer_empty_region_ns: region_ns,
        memory_bandwidth: bw,
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("=== Portable CPU Capabilities (Runtime Detection) ===");
        println!("arch                   : {}", report.arch);
        println!("logical_threads        : {}", report.logical_threads);
        println!("best_hardware_tier     : {}", report.best_hardware_tier);
        println!("compiled_baseline_tier : {}", report.compiled_baseline_tier);
        println!("active_tier            : {}", report.active_tier);
        println!(
            "runtime_features       : {}",
            report.runtime_features.join(", ")
        );
        println!(
            "compiled_features      : {}",
            report.compiled_features.join(", ")
        );
        println!(
            "timer_overhead         : {:.2} ns/call ({:.2} ns per start+elapsed pair)",
            report.timer_overhead_ns_per_call, report.timer_empty_region_ns
        );
        println!();
        println!("=== Empirical Memory & Cache Bandwidth ===");
        println!(
            "{:<32} {:>6} {:>10} {:>10}",
            "Benchmark", "Thr", "GB/s", "Best ms"
        );
        for s in &report.memory_bandwidth {
            println!(
                "{:<32} {:>6} {:>10.2} {:>10.3}",
                s.label, s.threads, s.gb_per_s, s.best_ms
            );
        }
    }
    Ok(())
}

// ============================================================================
// Subcommand 2: Operator microbenchmarks
// ============================================================================

fn run_micro(
    cpu_mode: CpuExecutionMode,
    threads: ThreadCount,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut block_decode = Vec::new();
    let mut buf = [0.0f32; 256];
    for enc in BlockEncoding::ALL {
        let spec = enc.spec();
        let total_elems = 4 * 1024 * 1024;
        let num_blocks = total_elems / spec.elements;
        let packed = make_packed(enc, num_blocks);
        for block in packed.chunks_exact(spec.bytes).take(64) {
            decode_block_validated(enc, block, &mut buf[..spec.elements]);
            black_box(buf[0]);
        }
        let mut best_ns = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            for block in packed.chunks_exact(spec.bytes) {
                decode_block_validated(enc, block, &mut buf[..spec.elements]);
                black_box(buf[0]);
            }
            best_ns = best_ns.min(t0.elapsed().as_secs_f64() * 1e9);
        }
        block_decode.push(BlockDecodeMicro {
            encoding: enc.name().into(),
            block_elements: spec.elements,
            block_bytes: spec.bytes,
            ns_per_block: best_ns / (num_blocks as f64),
            melem_per_s: (total_elems as f64) / (best_ns * 1e-3),
            packed_mb_per_s: (packed.len() as f64) / (best_ns * 1e-3),
        });
    }

    let backend = CpuBackend::try_with_config(
        CpuBackendConfig::default()
            .with_mode(cpu_mode)
            .with_thread_count(threads),
    )?;
    let mut operators = Vec::new();

    // 1. Matvec & Matmul on representative SmolLM2-135M (FFN [1536, 576] / down [576, 1536]) & 1.7B ([2048, 2048])
    let n = 1536usize;
    let k = 1536usize; // Divisible by both 32 and 256
    let x1 = CpuTensor::from_vec(
        vec![1, k],
        (0..k).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect(),
    )?;
    let x32 = CpuTensor::from_vec(
        vec![32, k],
        (0..32 * k)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect(),
    )?;

    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let raw = make_dense(dtype, n * k);
        let w_bytes = raw.len() as f64;
        let w = backend.upload_dense_weight(dtype, vec![n, k], raw)?;
        black_box(backend.matvec(&x1, &w)?);
        let iters = 15;
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(backend.matvec(&x1, &w)?);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let gflops = (2.0 * n as f64 * k as f64) / (us * 1e3);
        let gb_s = w_bytes / (us * 1e3);
        operators.push(OpMicro {
            op: "dense_matvec".into(),
            shape: format!("1x{k} * {n}x{k}"),
            encoding: dtype.as_str().into(),
            us_per_call: us,
            gflops_or_melem_s: gflops,
            effective_gb_s: gb_s,
        });

        black_box(backend.matmul(&x32, &w)?);
        let mm_iters = 3;
        let t1 = Instant::now();
        for _ in 0..mm_iters {
            black_box(backend.matmul(&x32, &w)?);
        }
        let mm_us = t1.elapsed().as_secs_f64() * 1e6 / mm_iters as f64;
        let mm_gflops = (2.0 * 32.0 * n as f64 * k as f64) / (mm_us * 1e3);
        let mm_w_passes = if cpu_mode == CpuExecutionMode::ScalarReference {
            32.0
        } else {
            1.0
        };
        operators.push(OpMicro {
            op: "dense_matmul".into(),
            shape: format!("32x{k} * {n}x{k}"),
            encoding: dtype.as_str().into(),
            us_per_call: mm_us,
            gflops_or_melem_s: mm_gflops,
            effective_gb_s: (w_bytes * mm_w_passes) / (mm_us * 1e3),
        });
    }

    for enc in [
        BlockEncoding::Q8_0,
        BlockEncoding::Q5_0,
        BlockEncoding::Q4_K,
        BlockEncoding::Q6_K,
    ] {
        let num_blocks = (n * k) / enc.block_elements();
        let packed = make_packed(enc, num_blocks);
        let w_bytes = packed.len() as f64;
        let w = backend.upload_quantized_weight(enc, vec![n, k], packed)?;
        black_box(backend.matvec(&x1, &w)?);
        let iters = 15;
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(backend.matvec(&x1, &w)?);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let gflops = (2.0 * n as f64 * k as f64) / (us * 1e3);
        let gb_s = w_bytes / (us * 1e3);
        operators.push(OpMicro {
            op: "quantized_matvec".into(),
            shape: format!("1x{k} * {n}x{k}"),
            encoding: enc.name().into(),
            us_per_call: us,
            gflops_or_melem_s: gflops,
            effective_gb_s: gb_s,
        });

        black_box(backend.matmul(&x32, &w)?);
        let mm_iters = 3;
        let t1 = Instant::now();
        for _ in 0..mm_iters {
            black_box(backend.matmul(&x32, &w)?);
        }
        let mm_us = t1.elapsed().as_secs_f64() * 1e6 / mm_iters as f64;
        let mm_gflops = (2.0 * 32.0 * n as f64 * k as f64) / (mm_us * 1e3);
        operators.push(OpMicro {
            op: "quantized_matmul".into(),
            shape: format!("32x{k} * {n}x{k}"),
            encoding: enc.name().into(),
            us_per_call: mm_us,
            gflops_or_melem_s: mm_gflops,
            effective_gb_s: w_bytes / (mm_us * 1e3),
        });
    }

    // 2b. Vocabulary output projection microbenchmarks (SmolLM2-135M [49152, 576] F16 & Q8_0)
    let vocab_n = 49_152usize;
    let vocab_k = 576usize;
    let xv = CpuTensor::from_vec(
        vec![1, vocab_k],
        (0..vocab_k)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect(),
    )?;
    {
        let raw_f16 = make_dense(DType::F16, vocab_n * vocab_k);
        let w_bytes = raw_f16.len() as f64;
        let w_f16 = backend.upload_dense_weight(DType::F16, vec![vocab_n, vocab_k], raw_f16)?;
        black_box(backend.matvec(&xv, &w_f16)?);
        let iters = 5;
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(backend.matvec(&xv, &w_f16)?);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        operators.push(OpMicro {
            op: "vocab_proj".into(),
            shape: format!("1x{vocab_k} * {vocab_n}x{vocab_k}"),
            encoding: "F16".into(),
            us_per_call: us,
            gflops_or_melem_s: (2.0 * vocab_n as f64 * vocab_k as f64) / (us * 1e3),
            effective_gb_s: w_bytes / (us * 1e3),
        });

        let num_blocks = (vocab_n * vocab_k) / BlockEncoding::Q8_0.block_elements();
        let packed_q8 = make_packed(BlockEncoding::Q8_0, num_blocks);
        let w_bytes_q8 = packed_q8.len() as f64;
        let w_q8 = backend.upload_quantized_weight(
            BlockEncoding::Q8_0,
            vec![vocab_n, vocab_k],
            packed_q8,
        )?;
        black_box(backend.matvec(&xv, &w_q8)?);
        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(backend.matvec(&xv, &w_q8)?);
        }
        let us_q8 = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        operators.push(OpMicro {
            op: "vocab_proj".into(),
            shape: format!("1x{vocab_k} * {vocab_n}x{vocab_k}"),
            encoding: "Q8_0".into(),
            us_per_call: us_q8,
            gflops_or_melem_s: (2.0 * vocab_n as f64 * vocab_k as f64) / (us_q8 * 1e3),
            effective_gb_s: w_bytes_q8 / (us_q8 * 1e3),
        });
    }

    // 2. Non-GEMM operators on SmolLM2-135M geometry (hidden=576, inter=1536, 9Q/3KV, d=64)
    let h = 576usize;
    let w_norm = backend.upload_dense_weight(DType::F32, vec![h], make_dense(DType::F32, h))?;
    let x_h1 = CpuTensor::from_vec(vec![1, h], vec![0.25f32; h])?;
    let x_h32 = CpuTensor::from_vec(vec![32, h], vec![0.25f32; 32 * h])?;
    for (label, tensor) in [("1x576", &x_h1), ("32x576", &x_h32)] {
        let iters = 2000;
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(backend.rms_norm(tensor, &w_norm, 1e-5)?);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let elems = tensor.as_slice().len() as f64;
        operators.push(OpMicro {
            op: "rms_norm".into(),
            shape: label.into(),
            encoding: "F32".into(),
            us_per_call: us,
            gflops_or_melem_s: elems / us,
            effective_gb_s: (elems * 8.0) / (us * 1e3),
        });
    }

    let q1 = CpuTensor::from_vec(vec![1, 9, 64], vec![0.1f32; 576])?;
    let q32 = CpuTensor::from_vec(vec![32, 9, 64], vec![0.1f32; 32 * 576])?;
    for (label, tensor) in [("1x9x64", &q1), ("32x9x64", &q32)] {
        let iters = 1000;
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(backend.rope_split_half(tensor, 100_000.0, 64)?);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let elems = tensor.as_slice().len() as f64;
        operators.push(OpMicro {
            op: "rope_split_half".into(),
            shape: label.into(),
            encoding: "F32".into(),
            us_per_call: us,
            gflops_or_melem_s: elems / us,
            effective_gb_s: (elems * 8.0) / (us * 1e3),
        });
    }

    let gate1 = CpuTensor::from_vec(vec![1, 1536], vec![0.3f32; 1536])?;
    let up1 = CpuTensor::from_vec(vec![1, 1536], vec![-0.2f32; 1536])?;
    let iters = 2000;
    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(backend.swiglu(&gate1, &up1)?);
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    operators.push(OpMicro {
        op: "swiglu".into(),
        shape: "1x1536".into(),
        encoding: "F32".into(),
        us_per_call: us,
        gflops_or_melem_s: 1536.0 / us,
        effective_gb_s: (1536.0 * 12.0) / (us * 1e3),
    });

    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(backend.reshape(&x_h32, vec![32, 9, 64])?);
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    operators.push(OpMicro {
        op: "reshape_copy".into(),
        shape: "32x576->32x9x64".into(),
        encoding: "F32".into(),
        us_per_call: us,
        gflops_or_melem_s: (32.0 * 576.0) / us,
        effective_gb_s: (32.0 * 576.0 * 8.0) / (us * 1e3),
    });

    // 3. Sampling microbenchmark on V=49,152 (greedy vs stochastic)
    let logits: Vec<f32> = (0..49_152)
        .map(|i| ((i * 17) % 1000) as f32 * 0.01 - 5.0)
        .collect();
    let history: Vec<u32> = (0..64).collect();
    let mut greedy = Sampler::new(SamplingConfig::greedy())?;
    let t0 = Instant::now();
    for _ in 0..200 {
        black_box(greedy.sample(&logits, &history)?);
    }
    let greedy_us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
    operators.push(OpMicro {
        op: "sampler_greedy".into(),
        shape: "V=49152".into(),
        encoding: "F32".into(),
        us_per_call: greedy_us,
        gflops_or_melem_s: 49_152.0 / greedy_us,
        effective_gb_s: (49_152.0 * 4.0) / (greedy_us * 1e3),
    });

    let mut stoch = Sampler::new(SamplingConfig {
        temperature: 0.7,
        top_k: Some(40),
        top_p: 0.9,
        repetition_penalty: 1.1,
        seed: 42,
    })?;
    let t0 = Instant::now();
    for _ in 0..50 {
        black_box(stoch.sample(&logits, &history)?);
    }
    let stoch_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
    operators.push(OpMicro {
        op: "sampler_stochastic".into(),
        shape: "V=49152 (T=0.7,k=40,p=0.9,rp=1.1)".into(),
        encoding: "F32".into(),
        us_per_call: stoch_us,
        gflops_or_melem_s: 49_152.0 / stoch_us,
        effective_gb_s: (49_152.0 * 4.0) / (stoch_us * 1e3),
    });

    let krep = backend.kernel_report();
    let report = MicroReport {
        kernel_selection: KernelSelectionJson::from(&krep),
        block_decode,
        operators,
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "=== CPU Kernel Selection: mode={} active_tier={} (best_hw={}) workers={} (phys={}/log={}) peak_temp={} B worker_scratch={} B ===",
            report.kernel_selection.execution_mode,
            report.kernel_selection.active_tier,
            report.kernel_selection.best_hardware_tier,
            report.kernel_selection.worker_count,
            report.kernel_selection.physical_cores,
            report.kernel_selection.logical_threads,
            report.kernel_selection.peak_temp_buffer_bytes,
            report.kernel_selection.peak_worker_scratch_bytes,
        );
        println!("=== Pure Block Decoding Microbenchmark (4M elements, 1T scalar) ===");
        println!(
            "{:<6} {:>4} {:>4} {:>10} {:>12} {:>12}",
            "Enc", "B", "S", "ns/block", "Melem/s", "Packed MB/s"
        );
        for b in &report.block_decode {
            println!(
                "{:<6} {:>4} {:>4} {:>10.1} {:>12.1} {:>12.1}",
                b.encoding,
                b.block_elements,
                b.block_bytes,
                b.ns_per_block,
                b.melem_per_s,
                b.packed_mb_per_s
            );
        }
        println!();
        println!("=== Operator Microbenchmarks (1T scalar) ===");
        println!(
            "{:<20} {:<32} {:<6} {:>10} {:>12} {:>10}",
            "Op", "Shape", "Enc", "us/call", "GF/s|Me/s", "Eff GB/s"
        );
        for o in &report.operators {
            println!(
                "{:<20} {:<32} {:<6} {:>10.1} {:>12.2} {:>10.2}",
                o.op, o.shape, o.encoding, o.us_per_call, o.gflops_or_melem_s, o.effective_gb_s
            );
        }
    }
    Ok(())
}

// ============================================================================
// Subcommand 2b: Thread-pool scheduling overhead & parallel matrix scaling
// ============================================================================

fn run_threading(json: bool) -> Result<(), Box<dyn std::error::Error>> {
    let caps = CpuCapabilities::detect();
    let thread_counts = [1usize, 2, 4, 8];
    let mut dispatch_overhead = Vec::new();
    for &t in &thread_counts {
        let pool = CpuThreadPool::try_new(t)?;
        let iters = 2000usize;
        let us = pool.benchmark_dispatch_noop(t, iters)?;
        dispatch_overhead.push(DispatchOverheadRow {
            threads: t,
            iters,
            us_per_dispatch: us,
        });
    }

    let n = 1536usize;
    let k = 1536usize;
    let x1 = CpuTensor::from_vec(
        vec![1, k],
        (0..k).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect(),
    )?;
    let x32 = CpuTensor::from_vec(
        vec![32, k],
        (0..32 * k)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect(),
    )?;
    let vocab_n = 49_152usize;
    let vocab_k = 576usize;
    let xv = CpuTensor::from_vec(
        vec![1, vocab_k],
        (0..vocab_k)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect(),
    )?;

    let f16_raw = make_dense(DType::F16, n * k);
    let q8_raw = make_packed(BlockEncoding::Q8_0, (n * k) / 32);
    let q5_raw = make_packed(BlockEncoding::Q5_0, (n * k) / 32);
    let q4k_raw = make_packed(BlockEncoding::Q4_K, (n * k) / 256);
    let q6k_raw = make_packed(BlockEncoding::Q6_K, (n * k) / 256);
    let vf16_raw = make_dense(DType::F16, vocab_n * vocab_k);
    let vq8_raw = make_packed(BlockEncoding::Q8_0, (vocab_n * vocab_k) / 32);

    let mut baselines: BTreeMap<(String, String), f64> = BTreeMap::new();
    let mut operator_scaling = Vec::new();
    let mut active_tier = String::new();

    for &t in &thread_counts {
        let backend = CpuBackend::with_threads(t)?;
        active_tier = backend.active_tier().as_str().to_string();

        let w_f16 = backend.upload_dense_weight(DType::F16, vec![n, k], f16_raw.clone())?;
        let w_q8 =
            backend.upload_quantized_weight(BlockEncoding::Q8_0, vec![n, k], q8_raw.clone())?;
        let w_q5 =
            backend.upload_quantized_weight(BlockEncoding::Q5_0, vec![n, k], q5_raw.clone())?;
        let w_q4k =
            backend.upload_quantized_weight(BlockEncoding::Q4_K, vec![n, k], q4k_raw.clone())?;
        let w_q6k =
            backend.upload_quantized_weight(BlockEncoding::Q6_K, vec![n, k], q6k_raw.clone())?;
        let w_vf16 =
            backend.upload_dense_weight(DType::F16, vec![vocab_n, vocab_k], vf16_raw.clone())?;
        let w_vq8 = backend.upload_quantized_weight(
            BlockEncoding::Q8_0,
            vec![vocab_n, vocab_k],
            vq8_raw.clone(),
        )?;

        let mut push_row = |op: &str,
                            shape: &str,
                            enc: &str,
                            us: f64,
                            flops: f64,
                            w_bytes: f64,
                            scratch_b: u64| {
            let key = (op.to_string(), enc.to_string());
            let base = *baselines.entry(key).or_insert(us);
            let speedup = base / us.max(1e-9);
            let eff = (speedup / (t as f64)) * 100.0;
            operator_scaling.push(ParallelOpScalingRow {
                op: op.into(),
                shape: shape.into(),
                encoding: enc.into(),
                threads: t,
                us_per_call: us,
                speedup_vs_1t: speedup,
                efficiency_pct: eff,
                gflops_or_melem_s: flops / (us * 1e3),
                effective_gb_s: w_bytes / (us * 1e3),
                peak_worker_scratch_bytes: scratch_b,
            });
        };

        let mv_cases = [
            ("dense_matvec", "F16", &w_f16, f16_raw.len() as f64),
            ("quantized_matvec", "Q8_0", &w_q8, q8_raw.len() as f64),
            ("quantized_matvec", "Q5_0", &w_q5, q5_raw.len() as f64),
            ("quantized_matvec", "Q4_K", &w_q4k, q4k_raw.len() as f64),
            ("quantized_matvec", "Q6_K", &w_q6k, q6k_raw.len() as f64),
        ];
        for (op, enc, w, wb) in mv_cases {
            backend.reset_temp_buffer_peak();
            black_box(backend.matvec(&x1, w)?);
            let iters = 30;
            let t0 = Instant::now();
            for _ in 0..iters {
                black_box(backend.matvec(&x1, w)?);
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            push_row(
                op,
                &format!("1x{k} * {n}x{k}"),
                enc,
                us,
                2.0 * n as f64 * k as f64,
                wb,
                backend.peak_worker_scratch_bytes(),
            );
        }

        let mm_cases = [
            ("dense_matmul", "F16", &w_f16, f16_raw.len() as f64),
            ("quantized_matmul", "Q8_0", &w_q8, q8_raw.len() as f64),
            ("quantized_matmul", "Q4_K", &w_q4k, q4k_raw.len() as f64),
            ("quantized_matmul", "Q6_K", &w_q6k, q6k_raw.len() as f64),
        ];
        for (op, enc, w, wb) in mm_cases {
            backend.reset_temp_buffer_peak();
            black_box(backend.matmul(&x32, w)?);
            let iters = 6;
            let t0 = Instant::now();
            for _ in 0..iters {
                black_box(backend.matmul(&x32, w)?);
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            push_row(
                op,
                &format!("32x{k} * {n}x{k}"),
                enc,
                us,
                2.0 * 32.0 * n as f64 * k as f64,
                wb,
                backend.peak_worker_scratch_bytes(),
            );
        }

        let vocab_cases = [
            ("vocab_proj", "F16", &w_vf16, vf16_raw.len() as f64),
            ("vocab_proj", "Q8_0", &w_vq8, vq8_raw.len() as f64),
        ];
        for (op, enc, w, wb) in vocab_cases {
            backend.reset_temp_buffer_peak();
            black_box(backend.matvec(&xv, w)?);
            let iters = 8;
            let t0 = Instant::now();
            for _ in 0..iters {
                black_box(backend.matvec(&xv, w)?);
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            push_row(
                op,
                &format!("1x{vocab_k} * {vocab_n}x{vocab_k}"),
                enc,
                us,
                2.0 * vocab_n as f64 * vocab_k as f64,
                wb,
                backend.peak_worker_scratch_bytes(),
            );
        }
    }

    let report = ThreadingReport {
        arch: caps.arch.as_str().into(),
        logical_threads: caps.logical_threads,
        physical_cores: caps.physical_cores,
        physical_cores_exact: caps.physical_cores_exact,
        recommended_default_threads: caps.recommended_default_threads(),
        active_tier,
        dispatch_overhead,
        operator_scaling,
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "=== Thread-Pool Scheduling Overhead (phys={} log={} default={} tier={}) ===",
            report.physical_cores,
            report.logical_threads,
            report.recommended_default_threads,
            report.active_tier
        );
        for d in &report.dispatch_overhead {
            println!(
                "  threads={}: {:.2} us/dispatch ({} iters)",
                d.threads, d.us_per_dispatch, d.iters
            );
        }
        println!();
        println!(
            "{:<18} {:<6} {:>4} {:>10} {:>8} {:>8} {:>10} {:>10}",
            "Op", "Enc", "Thr", "us/call", "Speedup", "Eff %", "GFLOP/s", "Scratch KiB"
        );
        for r in &report.operator_scaling {
            println!(
                "{:<18} {:<6} {:>4} {:>10.1} {:>7.2}x {:>7.1}% {:>10.2} {:>10.1}",
                r.op,
                r.encoding,
                r.threads,
                r.us_per_call,
                r.speedup_vs_1t,
                r.efficiency_pct,
                r.gflops_or_melem_s,
                r.peak_worker_scratch_bytes as f64 / 1024.0
            );
        }
    }
    Ok(())
}

// ============================================================================
// Subcommand 3 & 4: End-to-end profiling and instrumentation overhead
// ============================================================================

fn build_prompt_ids(
    tokenizer: &Tokenizer,
    prompt_text: Option<&str>,
    prompt_ids_override: Option<&[u32]>,
    prompt_len: usize,
) -> Result<(Vec<u32>, f64), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let ids = if let Some(fixed) = prompt_ids_override {
        fixed.to_vec()
    } else if let Some(text) = prompt_text {
        tokenizer.encode_prompt(text, None)?
    } else {
        let seed_ids = tokenizer.encode_prompt(BENCH_SEED_TEXT, Some(false))?;
        let mut out = Vec::with_capacity(prompt_len);
        while out.len() < prompt_len {
            for &id in &seed_ids {
                if out.len() == prompt_len {
                    break;
                }
                out.push(id);
            }
        }
        out
    };
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((ids, ms))
}

fn snapshot_to_json(snap: &CpuProfileSnapshot, wall_ms: f64) -> PhaseProfileJson {
    let top_level_ms = snap.total_top_level_backend_ns() as f64 / 1e6;
    let denom = wall_ms.max(1e-9);
    let mut ops = Vec::new();
    for op in ProfileOp::ALL {
        let s = snap.op(op);
        if s.calls == 0 {
            continue;
        }
        let inc_ms = s.inclusive_ns as f64 / 1e6;
        ops.push(OpRowJson {
            op: op.as_str().into(),
            calls: s.calls,
            inclusive_ms: inc_ms,
            exclusive_ms: s.exclusive_ns as f64 / 1e6,
            alloc_ms: s.alloc_ns as f64 / 1e6,
            alloc_count: s.alloc_count,
            alloc_bytes: s.alloc_bytes,
            elements: s.elements,
            bytes_touched: s.bytes_touched,
            pct_of_phase: (inc_ms / denom) * 100.0,
        });
    }
    let mut by_encoding = Vec::new();
    for (&(role, enc), s) in &snap.by_encoding {
        let inc_ms = s.inclusive_ns as f64 / 1e6;
        by_encoding.push(EncodingRowJson {
            role: role.into(),
            encoding: enc.into(),
            calls: s.calls,
            inclusive_ms: inc_ms,
            decode_ms: s.decode_ns as f64 / 1e6,
            alloc_ms: s.alloc_ns as f64 / 1e6,
            blocks_decoded: s.blocks_decoded,
            weight_bytes_read: s.weight_bytes_read,
            macs: s.macs,
            pct_of_phase: (inc_ms / denom) * 100.0,
        });
    }
    PhaseProfileJson {
        wall_ms,
        top_level_backend_ms: top_level_ms,
        unattributed_ms: (wall_ms - top_level_ms).max(0.0),
        ops,
        by_encoding,
    }
}

fn print_phase_table(title: &str, p: &PhaseProfileJson) {
    println!(
        "--- {title} (wall={:.2} ms, backend_top={:.2} ms, overhead/glue={:.2} ms) ---",
        p.wall_ms, p.top_level_backend_ms, p.unattributed_ms
    );
    println!(
        "{:<24} {:>8} {:>10} {:>10} {:>9} {:>7} {:>10} {:>7}",
        "Operator", "Calls", "Incl ms", "Excl ms", "Alloc ms", "Allocs", "Alloc KiB", "%Phase"
    );
    for r in &p.ops {
        println!(
            "{:<24} {:>8} {:>10.3} {:>10.3} {:>9.3} {:>7} {:>10.1} {:>6.2}%",
            r.op,
            r.calls,
            r.inclusive_ms,
            r.exclusive_ms,
            r.alloc_ms,
            r.alloc_count,
            r.alloc_bytes as f64 / 1024.0,
            r.pct_of_phase
        );
    }
    if !p.by_encoding.is_empty() {
        println!("  By role & encoding:");
        println!(
            "  {:<14} {:<6} {:>6} {:>10} {:>10} {:>10} {:>10} {:>7}",
            "Role", "Enc", "Calls", "Incl ms", "Decode ms", "Blocks", "Wt MiB", "%Phase"
        );
        for e in &p.by_encoding {
            println!(
                "  {:<14} {:<6} {:>6} {:>10.3} {:>10.3} {:>10} {:>10.2} {:>6.2}%",
                e.role,
                e.encoding,
                e.calls,
                e.inclusive_ms,
                e.decode_ms,
                e.blocks_decoded,
                e.weight_bytes_read as f64 / (1024.0 * 1024.0),
                e.pct_of_phase
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_e2e(
    model_path: PathBuf,
    snapshot_dir: Option<PathBuf>,
    prompt_text: Option<String>,
    prompt_ids_override: Option<Vec<u32>>,
    prompt_len: usize,
    gen_tokens: usize,
    max_context: Option<usize>,
    cpu_mode: CpuExecutionMode,
    threads: ThreadCount,
    prefill_threads: Option<usize>,
    decode_threads: Option<usize>,
    kv_layout: CpuKvCacheLayout,
    attn_algo: CpuAttentionAlgorithm,
    attn_tile: usize,
    grouped_proj: bool,
    residency_cfg: WeightResidencyConfig,
    uncached: bool,
    profile_mode: String,
    sampling_mode: String,
    warmup_runs: usize,
    reps: usize,
    load_only: bool,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let t_load = Instant::now();
    let mut reader =
        RifReader::open_with_limits(&model_path, Limits::default(), snapshot_dir.as_deref())?;
    let load_s = t_load.elapsed().as_secs_f64();

    let t_prep = Instant::now();
    let tokenizer = Tokenizer::from_rif(&mut reader)?;
    let profiler = match profile_mode.as_str() {
        "off" => None,
        "operator" => Some(Arc::new(CpuProfiler::new(ProfilingMode::Operator))),
        "block-decode" => Some(Arc::new(CpuProfiler::new(
            ProfilingMode::OperatorWithBlockDecode,
        ))),
        other => return Err(format!("unknown --profile {other:?}").into()),
    };
    let mut cfg_cpu = CpuBackendConfig::default()
        .with_mode(cpu_mode)
        .with_thread_count(threads)
        .with_kv_cache_layout(kv_layout)
        .with_attention_algorithm(attn_algo)
        .with_attention_tile_size(attn_tile)
        .with_grouped_projections(grouped_proj);
    if let Some(budget) = residency_cfg.weight_memory_budget {
        cfg_cpu.max_weight_bytes = budget;
    }
    if let Some(pt) = prefill_threads {
        cfg_cpu = cfg_cpu.with_prefill_threads(pt);
    }
    if let Some(dt) = decode_threads {
        cfg_cpu = cfg_cpu.with_decode_threads(dt);
    }
    let backend = match &profiler {
        Some(p) => CpuBackend::try_with_profiler(cfg_cpu, p.clone())?,
        None => CpuBackend::try_with_config(cfg_cpu)?,
    };
    let model = DecoderModel::load_from_reader_with_residency(reader, &residency_cfg, backend)?;
    if let Some(p) = &profiler {
        if let Some(out_w) = model.try_resident_output_weight() {
            p.set_output_weight(out_w.clone());
        }
    }
    let prepare_s = t_prep.elapsed().as_secs_f64();

    let (prompt_ids, prompt_tokenize_ms) = build_prompt_ids(
        &tokenizer,
        prompt_text.as_deref(),
        prompt_ids_override.as_deref(),
        prompt_len,
    )?;
    let eff_ctx = max_context
        .unwrap_or_else(|| model.effective_max_context())
        .min(model.effective_max_context());
    let total_needed = prompt_ids.len() + gen_tokens;
    let mut cache = model.create_kv_cache(
        Some(eff_ctx),
        KvCacheConfig::default().with_initial_capacity(total_needed.min(eff_ctx)),
    )?;

    let sampling_cfg = match sampling_mode.as_str() {
        "greedy" => SamplingConfig::greedy(),
        "stochastic" => SamplingConfig {
            temperature: 0.7,
            top_k: Some(40),
            top_p: 0.9,
            repetition_penalty: 1.1,
            seed: 42,
        },
        other => return Err(format!("unknown --sampling {other:?}").into()),
    };

    if load_only {
        if json {
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "load_s": load_s,
                    "prepare_s": prepare_s,
                    "prompt_tokenize_ms": prompt_tokenize_ms,
                }))?
            );
        } else {
            println!("load_s={load_s:.4} prepare_s={prepare_s:.4}");
        }
        return Ok(());
    }

    let reps = reps.max(1);
    let t_all_inf = Instant::now();

    // Optional untimed warmup runs to bring CPU frequency, OS page cache,
    // thread-pool workers, and scratch buffers into steady state.
    for _ in 0..warmup_runs {
        cache.reset();
        let mut warm_sampler = Sampler::new(sampling_cfg.clone())?;
        let mut warm_seq = prompt_ids.clone();
        let mut logits = model.prefill(&prompt_ids, &mut cache)?;
        let mut next_tok = warm_sampler.sample(&logits, &warm_seq)?;
        warm_seq.push(next_tok);
        for _ in 1..gen_tokens {
            logits = model.decode_token(next_tok, &mut cache)?;
            next_tok = warm_sampler.sample(&logits, &warm_seq)?;
            warm_seq.push(next_tok);
        }
    }

    let mut prefill_samples = Vec::with_capacity(reps);
    let mut ttft_samples = Vec::with_capacity(reps);
    let mut decode_samples = Vec::with_capacity(reps);
    let mut total_gen_samples = Vec::with_capacity(reps);
    let mut sample_ms_samples = Vec::with_capacity(reps);
    let mut detok_ms_samples = Vec::with_capacity(reps);
    let mut rep_prefill_tok_per_s = Vec::with_capacity(reps);
    let mut rep_decode_tok_per_s = Vec::with_capacity(reps);
    let mut last_step_lat_ms: Vec<f64> = Vec::new();

    let mut generated_ids = Vec::with_capacity(gen_tokens);
    let mut generated_text = String::new();
    let mut sample_calls = 0usize;
    let mut detok_calls = 0usize;
    let mut decode_steps = 0usize;
    let mut prefill_profile = None;
    let mut decode_profile = None;
    let mut prefill_dispatches_per_run = 0u64;
    let mut decode_dispatches_per_run = 0u64;
    let mut last_prefill_bytes_read = 0u64;
    let mut last_decode_bytes_read = 0u64;
    let mut last_decode_expert_bytes_read = 0u64;
    let mut last_moe_prefill: Option<MoeExecutionStats> = None;
    let mut last_moe_decode: Option<MoeExecutionStats> = None;

    model.reset_residency_counters();
    model.reset_moe_stats();

    for rep_idx in 0..reps {
        if rep_idx + 1 == reps {
            model.reset_residency_counters();
        }
        cache.reset();
        let mut sampler = Sampler::new(sampling_cfg.clone())?;
        let mut stream_decoder = tokenizer.stream_decoder(true);
        let mut stop_filter = StopSequenceFilter::new(Vec::new());

        let mut sequence = prompt_ids.clone();
        generated_ids.clear();
        generated_text.clear();
        let mut sample_ns = 0u64;
        sample_calls = 0;
        let mut detok_ns = 0u64;
        detok_calls = 0;

        let t_gen = Instant::now();

        // --- Phase 1: Prompt Prefill ---
        if let Some(p) = &profiler {
            p.reset();
        }
        model.reset_moe_stats();
        let disp_pre_before = model.backend().thread_pool_stats().parallel_dispatches;
        let read_pre_before = model.residency_stats().user_space_bytes_read;
        let t_prefill = Instant::now();
        let mut logits = if uncached {
            model.forward_last_logits(&prompt_ids)?
        } else {
            model.prefill(&prompt_ids, &mut cache)?
        };
        let rep_prefill_s = t_prefill.elapsed().as_secs_f64();
        last_moe_prefill = model.moe_stats();
        last_prefill_bytes_read = model
            .residency_stats()
            .user_space_bytes_read
            .saturating_sub(read_pre_before);
        prefill_dispatches_per_run = model
            .backend()
            .thread_pool_stats()
            .parallel_dispatches
            .saturating_sub(disp_pre_before);
        prefill_profile = profiler
            .as_ref()
            .map(|p| snapshot_to_json(&p.snapshot(), rep_prefill_s * 1000.0));

        let t_s = Instant::now();
        let mut next_tok = sampler.sample(&logits, &sequence)?;
        sample_ns += t_s.elapsed().as_nanos() as u64;
        sample_calls += 1;
        let rep_ttft_s = t_gen.elapsed().as_secs_f64();

        if gen_tokens > 0 {
            sequence.push(next_tok);
            generated_ids.push(next_tok);
            let t_d = Instant::now();
            let chunk = stream_decoder.push(next_tok)?;
            if !chunk.is_empty() {
                let (safe, _) = stop_filter.push(&chunk);
                generated_text.push_str(&safe);
            }
            detok_ns += t_d.elapsed().as_nanos() as u64;
            detok_calls += 1;
        }

        // --- Phase 2: Incremental Decode ---
        if let Some(p) = &profiler {
            p.reset();
        }
        model.reset_moe_stats();
        let disp_dec_before = model.backend().thread_pool_stats().parallel_dispatches;
        let rstats_before_dec = model.residency_stats();
        let read_dec_before = rstats_before_dec.user_space_bytes_read;
        let exp_read_dec_before = rstats_before_dec.expert_storage_bytes_read;
        let mut rep_decode_s = 0.0f64;
        let mut step_lat_ms: Vec<f64> = Vec::with_capacity(gen_tokens);
        decode_steps = 0;
        for _ in 1..gen_tokens {
            let t_dec = Instant::now();
            logits = if uncached {
                model.forward_last_logits(&sequence)?
            } else {
                model.decode_token(next_tok, &mut cache)?
            };
            let step_s = t_dec.elapsed().as_secs_f64();
            rep_decode_s += step_s;
            step_lat_ms.push(step_s * 1000.0);
            decode_steps += 1;

            let t_s = Instant::now();
            next_tok = sampler.sample(&logits, &sequence)?;
            sample_ns += t_s.elapsed().as_nanos() as u64;
            sample_calls += 1;

            sequence.push(next_tok);
            generated_ids.push(next_tok);
            let t_d = Instant::now();
            let chunk = stream_decoder.push(next_tok)?;
            if !chunk.is_empty() {
                let (safe, _) = stop_filter.push(&chunk);
                generated_text.push_str(&safe);
            }
            detok_ns += t_d.elapsed().as_nanos() as u64;
            detok_calls += 1;
        }
        last_moe_decode = model.moe_stats();
        decode_dispatches_per_run = model
            .backend()
            .thread_pool_stats()
            .parallel_dispatches
            .saturating_sub(disp_dec_before);
        let rstats_after_dec = model.residency_stats();
        last_decode_bytes_read = rstats_after_dec
            .user_space_bytes_read
            .saturating_sub(read_dec_before);
        last_decode_expert_bytes_read = rstats_after_dec
            .expert_storage_bytes_read
            .saturating_sub(exp_read_dec_before);
        let tail = stream_decoder.finish();
        if !tail.is_empty() {
            let (safe, _) = stop_filter.push(&tail);
            generated_text.push_str(&safe);
        }
        generated_text.push_str(&stop_filter.finish());
        let rep_total_gen_s = t_gen.elapsed().as_secs_f64();

        decode_profile = profiler
            .as_ref()
            .map(|p| snapshot_to_json(&p.snapshot(), rep_decode_s * 1000.0));

        prefill_samples.push(rep_prefill_s);
        ttft_samples.push(rep_ttft_s);
        decode_samples.push(rep_decode_s);
        total_gen_samples.push(rep_total_gen_s);
        sample_ms_samples.push(sample_ns as f64 / 1e6);
        detok_ms_samples.push(detok_ns as f64 / 1e6);
        rep_prefill_tok_per_s.push(if rep_prefill_s > 0.0 {
            prompt_ids.len() as f64 / rep_prefill_s
        } else {
            0.0
        });
        rep_decode_tok_per_s.push(if rep_decode_s > 0.0 && decode_steps > 0 {
            decode_steps as f64 / rep_decode_s
        } else {
            0.0
        });
        last_step_lat_ms = step_lat_ms;
    }
    let total_inference_wall_s = t_all_inf.elapsed().as_secs_f64();

    let prefill_s = median(&mut prefill_samples);
    let ttft_s = median(&mut ttft_samples);
    let decode_s = median(&mut decode_samples);
    let total_gen_s = median(&mut total_gen_samples);
    let sample_total_ms = median(&mut sample_ms_samples);
    let detokenize_total_ms = median(&mut detok_ms_samples);

    let kv = cache.memory_stats();
    let kv_det = cache.memory_details();
    let cfg = model.config();
    let actual_prompt_len = prompt_ids.len();
    let krep = model.backend().kernel_report();
    let decode_tok_per_s = if decode_s > 0.0 && decode_steps > 0 {
        decode_steps as f64 / decode_s
    } else {
        0.0
    };
    let rstats_final = model.residency_stats();
    // Logical active weight traffic during single-token decode: for dense models
    // this equals unique_weight_bytes; for sparse MoE models this uses shared +
    // router + actual per-token active expert bytes processed (NEVER the whole MoE total).
    let (
        decode_active_weight_bytes_per_token,
        decode_shared_bytes_per_tok,
        decode_expert_bytes_per_tok,
    ) = if let Some(ref md) = last_moe_decode {
        let shared_plus_router = rstats_final
            .shared_model_weight_bytes
            .saturating_add(rstats_final.router_weight_bytes);
        let exp_per_tok = if decode_steps > 0 {
            md.expert_param_bytes_processed / (decode_steps as u64)
        } else {
            0
        };
        (
            shared_plus_router.saturating_add(exp_per_tok),
            shared_plus_router,
            exp_per_tok,
        )
    } else {
        (model.unique_weight_bytes(), model.unique_weight_bytes(), 0)
    };
    let decode_effective_weight_gb_s =
        (decode_active_weight_bytes_per_token as f64 * decode_tok_per_s) / 1e9;
    let decode_shared_gb_s = (decode_shared_bytes_per_tok as f64 * decode_tok_per_s) / 1e9;
    let decode_expert_gb_s = (decode_expert_bytes_per_tok as f64 * decode_tok_per_s) / 1e9;
    let prefill_sync_overhead_ms = prefill_profile
        .as_ref()
        .and_then(|p| p.ops.iter().find(|o| o.op == "thread_pool_sync"))
        .map_or(0.0, |o| o.inclusive_ms);
    let decode_sync_overhead_ms = decode_profile
        .as_ref()
        .and_then(|p| p.ops.iter().find(|o| o.op == "thread_pool_sync"))
        .map_or(0.0, |o| o.inclusive_ms);
    let (decode_p50_ms, decode_p95_ms) = if last_step_lat_ms.is_empty() {
        (0.0, 0.0)
    } else {
        last_step_lat_ms.sort_by(|a, b| a.total_cmp(b));
        let p50 = last_step_lat_ms[last_step_lat_ms.len() / 2];
        let p95_idx = ((last_step_lat_ms.len() as f64 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(last_step_lat_ms.len() - 1);
        (p50, last_step_lat_ms[p95_idx])
    };
    let tp_stats = model.backend().thread_pool_stats();
    let report = E2eReport {
        model_path: model_path.display().to_string(),
        cpu_mode: krep.execution_mode.as_str().into(),
        kernel_selection: KernelSelectionJson::from(&krep),
        profile_mode,
        sampling_mode,
        architecture_profile: format!("{:?}", model.profile()),
        is_moe: cfg.is_moe(),
        expert_count: cfg.moe().map(|m| m.expert_count),
        experts_per_token: cfg.moe().map(|m| m.experts_per_token),
        expert_intermediate_size: cfg.moe().map(|m| m.expert_intermediate_size),
        layers: cfg.layer_count,
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
        query_heads: cfg.query_heads,
        kv_heads: cfg.kv_heads,
        head_dim: cfg.head_dim,
        vocab_size: cfg.vocab_size,
        tied_embeddings: cfg.tied_embeddings,
        unique_weight_bytes: model.unique_weight_bytes(),
        dense_weight_bytes: model.dense_weight_bytes(),
        quantized_weight_bytes: model.quantized_weight_bytes(),
        weight_encodings: model
            .weight_encoding_summary()
            .iter()
            .map(|s| (s.encoding.name().into(), s.owner_count, s.byte_len))
            .collect(),
        prompt_len: actual_prompt_len,
        gen_tokens: generated_ids.len(),
        decode_steps,
        max_context: eff_ctx,
        prompt_token_ids: prompt_ids,
        generated_token_ids: generated_ids,
        generated_text,
        load_s,
        prepare_s,
        prompt_tokenize_ms,
        prefill_s,
        prefill_tok_per_s: if prefill_s > 0.0 {
            actual_prompt_len as f64 / prefill_s
        } else {
            0.0
        },
        ttft_s,
        decode_s,
        decode_ms_per_tok: if decode_steps > 0 {
            (decode_s * 1000.0) / decode_steps as f64
        } else {
            0.0
        },
        decode_p50_ms,
        decode_p95_ms,
        decode_tok_per_s,
        decode_active_weight_bytes_per_token,
        decode_effective_weight_gb_s,
        decode_shared_gb_s,
        decode_expert_gb_s,
        transformed_weight_bytes: krep.transformed_weight_bytes,
        peak_temp_buffer_bytes: krep.peak_temp_buffer_bytes,
        peak_temp_act_quant_bytes: krep.peak_temp_act_quant_bytes,
        peak_worker_scratch_bytes: krep.peak_worker_scratch_bytes,
        peak_attention_scratch_bytes: krep.peak_attention_scratch_bytes,
        rope_table_bytes: krep.rope_table_bytes,
        buffer_pool_peak_bytes: krep.buffer_pool_peak_bytes,
        buffer_pool_reuse_hits: krep.buffer_pool_reuse_hits,
        buffer_pool_alloc_misses: krep.buffer_pool_alloc_misses,
        worker_count: krep.worker_count,
        decode_threads: krep.decode_threads,
        prefill_threads: krep.prefill_threads,
        parallel_dispatches: krep.parallel_dispatches,
        serial_executions: krep.serial_executions,
        worker_imbalance_ratio: tp_stats.worker_imbalance_ratio(),
        activation_pack_calls: krep.activation_pack_calls,
        activation_pack_reuses: krep.activation_pack_reuses,
        quant_int_dot_calls: krep.quant_int_dot_calls,
        quant_exact_simd_calls: krep.quant_exact_simd_calls,
        quant_scalar_calls: krep.quant_scalar_calls,
        int_dot_fallback_to_exact_calls: krep.int_dot_fallback_to_exact_calls,
        prefill_dispatches_per_run,
        decode_dispatches_per_run,
        prefill_sync_overhead_ms,
        decode_sync_overhead_ms,
        sample_total_ms,
        sample_calls,
        detokenize_total_ms,
        detokenize_calls: detok_calls,
        total_gen_s,
        warmup_runs,
        reps,
        total_inference_wall_s,
        rep_prefill_tok_per_s,
        rep_decode_tok_per_s,
        kv_layout: kv_det.layout.as_str().into(),
        kv_seq_len: kv.seq_len,
        kv_capacity_tokens: kv.capacity_tokens,
        kv_utilized_bytes: kv.utilized_bytes,
        kv_allocated_bytes: kv.allocated_bytes,
        kv_key_allocated_bytes: kv_det.key_allocated_bytes,
        kv_value_allocated_bytes: kv_det.value_allocated_bytes,
        kv_physical_padding_bytes: kv_det.physical_padding_bytes,
        kv_actual_vec_capacity_bytes: kv_det.actual_vec_capacity_bytes,
        kv_growth_count: kv_det.growth_count,
        kv_growth_copied_bytes: kv_det.growth_copied_bytes,
        kv_growth_time_ms: kv_det.growth_time_ns as f64 / 1e6,
        residency: ResidencyReportJson::from_stats(
            &rstats_final,
            last_prefill_bytes_read,
            last_decode_bytes_read,
            last_decode_expert_bytes_read,
            decode_steps,
        ),
        moe_prefill: last_moe_prefill.map(MoeStatsJson::from),
        moe_decode: last_moe_decode.map(MoeStatsJson::from),
        prefill_profile,
        decode_profile,
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "=== E2E CPU Profile: {} (cpu_mode={}, tier={}, profile={}, sampling={}) ===",
            report.model_path,
            report.cpu_mode,
            report.kernel_selection.active_tier,
            report.profile_mode,
            report.sampling_mode
        );
        println!(
            "geometry: {}L hidden={} inter={} {}Q/{}KV d={} vocab={} tied={} weights={:.2} MiB transformed_wt={} B peak_temp={} B",
            report.layers,
            report.hidden_size,
            report.intermediate_size,
            report.query_heads,
            report.kv_heads,
            report.head_dim,
            report.vocab_size,
            report.tied_embeddings,
            report.unique_weight_bytes as f64 / (1024.0 * 1024.0),
            report.transformed_weight_bytes,
            report.peak_temp_buffer_bytes,
        );
        println!(
            "timing: load={:.3}s prep={:.3}s tok={:.3}ms prefill={:.4}s ({:.2} tok/s) ttft={:.4}s decode={:.4}s ({:.2} ms/tok, {:.2} tok/s, {:.2} GB/s) sample={:.3}ms detok={:.3}ms",
            report.load_s,
            report.prepare_s,
            report.prompt_tokenize_ms,
            report.prefill_s,
            report.prefill_tok_per_s,
            report.ttft_s,
            report.decode_s,
            report.decode_ms_per_tok,
            report.decode_tok_per_s,
            report.decode_effective_weight_gb_s,
            report.sample_total_ms,
            report.detokenize_total_ms,
        );
        println!("generated_text: {:?}", report.generated_text);
        if let Some(p) = &report.prefill_profile {
            println!();
            print_phase_table("PREFILL OPERATOR BREAKDOWN", p);
        }
        if let Some(d) = &report.decode_profile {
            println!();
            print_phase_table("INCREMENTAL DECODE OPERATOR BREAKDOWN", d);
        }
    }
    Ok(())
}

fn logit_metrics(a: &[f32], b: &[f32]) -> (f64, f64, f64, bool, bool) {
    let mut max_abs = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let fa = f64::from(va);
        let fb = f64::from(vb);
        let d = (fa - fb).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_abs += d;
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    let top_k = |v: &[f32], k: usize| -> Vec<usize> {
        let mut idx: Vec<(usize, f32)> = v.iter().copied().enumerate().collect();
        idx.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
        idx.into_iter().take(k).map(|(i, _)| i).collect()
    };
    let mut ta = top_k(a, 5);
    let mut tb = top_k(b, 5);
    let top1 = ta.first() == tb.first();
    ta.sort_unstable();
    tb.sort_unstable();
    let top5 = ta == tb;
    (max_abs, sum_abs / (a.len().max(1) as f64), cos, top1, top5)
}

#[allow(clippy::too_many_arguments)]
fn run_verify(
    model_path: PathBuf,
    snapshot_dir: Option<PathBuf>,
    prompt_text: Option<String>,
    prompt_len: usize,
    gen_tokens: usize,
    max_context: Option<usize>,
    threads: ThreadCount,
    kv_layout: CpuKvCacheLayout,
    attn_algo: CpuAttentionAlgorithm,
    attn_tile: usize,
    grouped_proj: bool,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Run each backend sequentially and drop its weights before loading the next
    // so large models (e.g. SmolLM2-1.7B) stay within ~1 GiB RAM instead of 3x RAM.
    struct VerifyRunResult {
        prompt_ids: Vec<u32>,
        pre_logits: Vec<f32>,
        dec1_logits: Vec<f32>,
        toks: Vec<u32>,
        active_tier: String,
        actual_threads: usize,
    }
    let run_one = |backend: CpuBackend,
                   prompt_ids_in: Option<&[u32]>|
     -> Result<VerifyRunResult, Box<dyn std::error::Error>> {
        let mut reader =
            RifReader::open_with_limits(&model_path, Limits::default(), snapshot_dir.as_deref())?;
        let prompt_ids = match prompt_ids_in {
            Some(ids) => ids.to_vec(),
            None => {
                let tokenizer = Tokenizer::from_rif(&mut reader)?;
                build_prompt_ids(&tokenizer, prompt_text.as_deref(), None, prompt_len)?.0
            }
        };
        let actual_threads = backend.worker_count();
        let active_tier = backend.active_tier().as_str().to_string();
        let model = DecoderModel::load_from_reader(reader, backend)?;
        let eff_ctx = max_context
            .unwrap_or_else(|| model.effective_max_context())
            .min(model.effective_max_context());
        let total_needed = (prompt_ids.len() + gen_tokens).min(eff_ctx);
        let mut cache = model.create_kv_cache(
            Some(eff_ctx),
            KvCacheConfig::default().with_initial_capacity(total_needed),
        )?;
        let pre_logits = model.prefill(&prompt_ids, &mut cache)?;
        let mut sampler = Sampler::new(SamplingConfig::greedy())?;
        let mut seq = prompt_ids.clone();
        let mut toks = Vec::with_capacity(gen_tokens);
        let mut dec1_logits = Vec::new();
        if gen_tokens > 0 {
            let mut tok = sampler.sample(&pre_logits, &seq)?;
            toks.push(tok);
            seq.push(tok);
            for step in 1..gen_tokens {
                let logits = model.decode_token(tok, &mut cache)?;
                if step == 1 {
                    dec1_logits = logits.clone();
                }
                tok = sampler.sample(&logits, &seq)?;
                toks.push(tok);
                seq.push(tok);
            }
        }
        Ok(VerifyRunResult {
            prompt_ids,
            pre_logits,
            dec1_logits,
            toks,
            active_tier,
            actual_threads,
        })
    };

    let res_s = run_one(CpuBackend::scalar(), None)?;
    let prompt_ids = res_s.prompt_ids;
    let (l_s_pre, l_s_dec1, toks_s) = (res_s.pre_logits, res_s.dec1_logits, res_s.toks);
    let res_1t = run_one(
        CpuBackend::try_with_config(
            CpuBackendConfig::default()
                .with_mode(CpuExecutionMode::Optimized)
                .with_threads(1)
                .with_kv_cache_layout(kv_layout)
                .with_attention_algorithm(attn_algo)
                .with_attention_tile_size(attn_tile)
                .with_grouped_projections(grouped_proj),
        )?,
        Some(&prompt_ids),
    )?;
    let (l_1t_pre, l_1t_dec1, toks_1t) = (res_1t.pre_logits, res_1t.dec1_logits, res_1t.toks);
    let res_o = run_one(
        CpuBackend::try_with_config(
            CpuBackendConfig::default()
                .with_mode(CpuExecutionMode::Optimized)
                .with_thread_count(threads)
                .with_kv_cache_layout(kv_layout)
                .with_attention_algorithm(attn_algo)
                .with_attention_tile_size(attn_tile)
                .with_grouped_projections(grouped_proj),
        )?,
        Some(&prompt_ids),
    )?;
    let (l_o_pre, l_o_dec1, toks_o, active_tier, actual_threads) = (
        res_o.pre_logits,
        res_o.dec1_logits,
        res_o.toks,
        res_o.active_tier,
        res_o.actual_threads,
    );

    let (pre_max, pre_mean, pre_cos, pre_top1, pre_top5) = logit_metrics(&l_o_pre, &l_s_pre);
    let bit_exact_pre = l_o_pre
        .iter()
        .zip(l_1t_pre.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    let (max_1t_pre, _, _, _, _) = logit_metrics(&l_o_pre, &l_1t_pre);

    let (dec1_max, dec1_cos, bit_exact_dec1, max_1t_dec1) = if !l_o_dec1.is_empty() {
        let (m, _, c, _, _) = logit_metrics(&l_o_dec1, &l_s_dec1);
        let be = l_o_dec1
            .iter()
            .zip(l_1t_dec1.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let (m1, _, _, _, _) = logit_metrics(&l_o_dec1, &l_1t_dec1);
        (m, c, be, m1)
    } else {
        (0.0, 1.0, true, 0.0)
    };

    let matched = toks_s
        .iter()
        .zip(toks_o.iter())
        .filter(|(a, b)| a == b)
        .count();
    let matched_1t = toks_1t
        .iter()
        .zip(toks_o.iter())
        .filter(|(a, b)| a == b)
        .count();
    let report = VerifyReport {
        model_path: model_path.display().to_string(),
        active_tier,
        threads: actual_threads,
        kv_layout: kv_layout.as_str().into(),
        attention_algorithm: attn_algo.as_str().into(),
        attention_tile_size: attn_tile,
        grouped_projections_enabled: grouped_proj,
        prompt_len: prompt_ids.len(),
        gen_tokens: toks_o.len(),
        prefill_max_abs_err: pre_max,
        prefill_mean_abs_err: pre_mean,
        prefill_cosine_sim: pre_cos,
        prefill_top1_match: pre_top1,
        prefill_top5_set_match: pre_top5,
        decode_step1_max_abs_err: dec1_max,
        decode_step1_cosine_sim: dec1_cos,
        bit_exact_vs_1t_prefill: bit_exact_pre,
        bit_exact_vs_1t_decode1: bit_exact_dec1,
        max_abs_vs_1t_prefill: max_1t_pre,
        max_abs_vs_1t_decode1: max_1t_dec1,
        greedy_tokens_matched: matched,
        greedy_tokens_total: toks_o.len(),
        greedy_tokens_matched_vs_1t: matched_1t,
        scalar_token_ids: toks_s,
        opt_1t_token_ids: toks_1t,
        optimized_token_ids: toks_o,
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "=== Verify Optimized ({}, {}T) vs 1T & Scalar: {} ===",
            report.active_tier, report.threads, report.model_path
        );
        println!(
            "prefill vs scalar: max_abs={:.3e} mean_abs={:.3e} cos={:.9} top1={} top5={} | vs 1T: bit_exact={} max_abs={:.3e}",
            report.prefill_max_abs_err,
            report.prefill_mean_abs_err,
            report.prefill_cosine_sim,
            report.prefill_top1_match,
            report.prefill_top5_set_match,
            report.bit_exact_vs_1t_prefill,
            report.max_abs_vs_1t_prefill
        );
        println!(
            "decode1 vs scalar: max_abs={:.3e} cos={:.9} greedy_match={}/{} | vs 1T: bit_exact={} greedy_match={}/{}",
            report.decode_step1_max_abs_err,
            report.decode_step1_cosine_sim,
            report.greedy_tokens_matched,
            report.greedy_tokens_total,
            report.bit_exact_vs_1t_decode1,
            report.greedy_tokens_matched_vs_1t,
            report.greedy_tokens_total
        );
    }
    Ok(())
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    }
}

#[allow(clippy::too_many_arguments)]
fn run_overhead(
    model_path: PathBuf,
    snapshot_dir: Option<PathBuf>,
    prompt_len: usize,
    gen_tokens: usize,
    cpu_mode: CpuExecutionMode,
    threads: ThreadCount,
    iters: usize,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let modes = ["off", "operator", "block-decode"];
    let mut rows = Vec::new();
    let mut base_pre = 0.0f64;
    let mut base_dec = 0.0f64;
    let mut base_tot = 0.0f64;

    for mode in modes {
        let mut reader =
            RifReader::open_with_limits(&model_path, Limits::default(), snapshot_dir.as_deref())?;
        let tokenizer = Tokenizer::from_rif(&mut reader)?;
        let profiler = match mode {
            "off" => None,
            "operator" => Some(Arc::new(CpuProfiler::new(ProfilingMode::Operator))),
            "block-decode" => Some(Arc::new(CpuProfiler::new(
                ProfilingMode::OperatorWithBlockDecode,
            ))),
            _ => unreachable!(),
        };
        let cfg_cpu = CpuBackendConfig::default()
            .with_mode(cpu_mode)
            .with_thread_count(threads);
        let backend = match &profiler {
            Some(p) => CpuBackend::try_with_profiler(cfg_cpu, p.clone())?,
            None => CpuBackend::try_with_config(cfg_cpu)?,
        };
        let model = DecoderModel::load_from_reader(reader, backend)?;
        if let Some(p) = &profiler {
            p.set_output_weight(model.output_weight().clone());
        }
        let (prompt_ids, _) = build_prompt_ids(&tokenizer, None, None, prompt_len)?;
        let mut cache = model.create_kv_cache(
            None,
            KvCacheConfig::default().with_initial_capacity(prompt_len + gen_tokens),
        )?;

        // Warmup iteration
        let logits0 = model.prefill(&prompt_ids, &mut cache)?;
        let mut tok = Sampler::new(SamplingConfig::greedy())?.sample(&logits0, &prompt_ids)?;
        for _ in 1..gen_tokens {
            let l = model.decode_token(tok, &mut cache)?;
            tok = Sampler::new(SamplingConfig::greedy())?.sample(&l, &prompt_ids)?;
        }

        let mut pre_samples = Vec::with_capacity(iters);
        let mut dec_samples = Vec::with_capacity(iters);
        let mut tot_samples = Vec::with_capacity(iters);
        let mut blks_pre = 0u64;
        let mut blks_dec = 0u64;
        let mut dec_ns_pre = 0u64;
        let mut dec_ns_dec = 0u64;

        for _ in 0..iters {
            cache.reset();
            let mut sampler = Sampler::new(SamplingConfig::greedy())?;
            if let Some(p) = &profiler {
                p.reset();
            }
            let t_pre = Instant::now();
            let mut logits = model.prefill(&prompt_ids, &mut cache)?;
            let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
            if let Some(p) = &profiler {
                let s = p.snapshot().op(ProfileOp::QuantizedBlockDecode);
                blks_pre = s.calls;
                dec_ns_pre = s.inclusive_ns;
                p.reset();
            }
            let mut next_tok = sampler.sample(&logits, &prompt_ids)?;
            let t_dec = Instant::now();
            for _ in 1..gen_tokens {
                logits = model.decode_token(next_tok, &mut cache)?;
                next_tok = sampler.sample(&logits, &prompt_ids)?;
            }
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            if let Some(p) = &profiler {
                let s = p.snapshot().op(ProfileOp::QuantizedBlockDecode);
                blks_dec = s.calls;
                dec_ns_dec = s.inclusive_ns;
            }
            pre_samples.push(pre_ms);
            dec_samples.push(dec_ms);
            tot_samples.push(pre_ms + dec_ms);
        }

        let pre_med = median(&mut pre_samples);
        let dec_med = median(&mut dec_samples);
        let tot_med = median(&mut tot_samples);
        if mode == "off" {
            base_pre = pre_med;
            base_dec = dec_med;
            base_tot = tot_med;
        }
        rows.push(OverheadRow {
            mode: mode.into(),
            iters,
            prefill_median_ms: pre_med,
            decode_median_ms: dec_med,
            total_median_ms: tot_med,
            prefill_overhead_pct: ((pre_med - base_pre) / base_pre) * 100.0,
            decode_overhead_pct: ((dec_med - base_dec) / base_dec) * 100.0,
            total_overhead_pct: ((tot_med - base_tot) / base_tot) * 100.0,
            blocks_decoded_prefill: blks_pre,
            blocks_decoded_decode: blks_dec,
            block_decode_reported_prefill_ms: dec_ns_pre as f64 / 1e6,
            block_decode_reported_decode_ms: dec_ns_dec as f64 / 1e6,
        });
    }

    let report = OverheadReport {
        model_path: model_path.display().to_string(),
        prompt_len,
        gen_tokens,
        iters,
        rows,
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "=== Profiling Instrumentation Overhead: {} (prompt={}, gen={}, iters={}) ===",
            report.model_path, report.prompt_len, report.gen_tokens, report.iters
        );
        println!(
            "{:<14} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
            "Mode", "Pre ms", "Pre +%", "Dec ms", "Dec +%", "Tot ms", "Tot +%"
        );
        for r in &report.rows {
            println!(
                "{:<14} {:>10.2} {:>+9.2}% {:>10.2} {:>+9.2}% {:>10.2} {:>+9.2}%",
                r.mode,
                r.prefill_median_ms,
                r.prefill_overhead_pct,
                r.decode_median_ms,
                r.decode_overhead_pct,
                r.total_median_ms,
                r.total_overhead_pct
            );
        }
    }
    Ok(())
}

// ============================================================================
// Subcommand 5: Runtime 5D Elementwise Microbenchmarks & Numerical Audit
// ============================================================================

#[derive(Serialize)]
struct ElemBenchRow {
    op: String,
    shape: String,
    dtype: String,
    scalar_1t_us: f64,
    simd_1t_us: f64,
    simd_4t_us: f64,
    speedup_1t_vs_scalar: f64,
    speedup_4t_vs_scalar: f64,
    simd_1t_melem_per_s: f64,
    simd_4t_melem_per_s: f64,
    max_abs_err_vs_scalar: f64,
    max_rel_err_vs_scalar: f64,
    bit_exact_4t_vs_1t: bool,
}

#[derive(Serialize)]
struct SiluBoundarySample {
    x: f32,
    scalar_silu: f32,
    simd_silu: f32,
    abs_err: f64,
    rel_err: f64,
    ulp_diff: u32,
}

#[derive(Serialize)]
struct SiluAccuracyAudit {
    total_samples: usize,
    domain_min: f32,
    domain_max: f32,
    max_abs_err: f64,
    max_rel_err_nonzero: f64,
    max_ulp_err_nonzero: u32,
    worst_abs_x: f32,
    worst_rel_x: f32,
    worst_ulp_x: f32,
    signed_zero_exact: bool,
    pos_inf_exact: bool,
    neg_inf_exact: bool,
    nan_exact: bool,
    boundary_samples: Vec<SiluBoundarySample>,
}

#[derive(Serialize)]
struct ElementwiseBenchReport {
    active_tier: String,
    rms_norm_kernels: BTreeMap<String, String>,
    swiglu_kernel: String,
    rope_kernel: String,
    add_kernel: String,
    rope_table_bytes_after_bench: u64,
    silu_accuracy: SiluAccuracyAudit,
    rows: Vec<ElemBenchRow>,
}

fn ulp_distance_f32(a: f32, b: f32) -> u32 {
    if a.is_nan() || b.is_nan() {
        return u32::MAX;
    }
    if a == b {
        return 0;
    }
    let to_ordered = |x: f32| -> i64 {
        let bits = x.to_bits() as i32;
        if bits < 0 {
            i64::from((bits & 0x7fff_ffff) ^ 0x7fff_ffff) - 0x8000_0000i64
        } else {
            i64::from(bits)
        }
    };
    to_ordered(a)
        .abs_diff(to_ordered(b))
        .min(u64::from(u32::MAX)) as u32
}

fn diff_stats(actual: &[f32], expected: &[f32]) -> (f64, f64) {
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        let d = (f64::from(a) - f64::from(e)).abs();
        if d > max_abs {
            max_abs = d;
        }
        let ea = f64::from(e).abs();
        if ea >= 1e-6 {
            let r = d / ea;
            if r > max_rel {
                max_rel = r;
            }
        }
    }
    (max_abs, max_rel)
}

fn bench_median_us<F: FnMut() -> Result<(), Box<dyn std::error::Error>>>(
    warmup: usize,
    reps: usize,
    inner_iters: usize,
    mut f: F,
) -> Result<f64, Box<dyn std::error::Error>> {
    for _ in 0..warmup {
        f()?;
    }
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        for _ in 0..inner_iters {
            f()?;
        }
        samples.push(t0.elapsed().as_secs_f64() * 1e6 / inner_iters as f64);
    }
    Ok(median(&mut samples))
}

fn run_bench_elementwise(json: bool) -> Result<(), Box<dyn std::error::Error>> {
    let scalar_ref = CpuReferenceBackend::new();
    let simd_1t = CpuBackend::with_threads(1)?;
    let simd_4t = CpuBackend::with_threads(4)?;
    let krep = simd_4t.kernel_report();

    // 1. Exhaustive SiLU / exp numerical accuracy audit via SwiGLU(x, 1.0).
    let n_sweep = 200_001usize;
    let d_min = -110.0f32;
    let d_max = 95.0f32;
    let mut sweep_x = Vec::with_capacity(n_sweep);
    for i in 0..n_sweep {
        let frac = (i as f64) / ((n_sweep - 1) as f64);
        sweep_x.push((f64::from(d_min) + frac * f64::from(d_max - d_min)) as f32);
    }
    let sweep_ones = vec![1.0f32; n_sweep];
    let xg = CpuTensor::from_vec(vec![1, n_sweep], sweep_x.clone())?;
    let xu = CpuTensor::from_vec(vec![1, n_sweep], sweep_ones)?;
    let sy_ref = scalar_ref.swiglu(&xg, &xu)?;
    let sy_simd = simd_1t.swiglu(&xg, &xu)?;

    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut max_ulp = 0u32;
    let mut worst_abs_x = 0.0f32;
    let mut worst_rel_x = 0.0f32;
    let mut worst_ulp_x = 0.0f32;
    for ((&x, &a), &e) in sweep_x
        .iter()
        .zip(sy_simd.as_slice().iter())
        .zip(sy_ref.as_slice().iter())
    {
        let abs = (f64::from(a) - f64::from(e)).abs();
        if abs > max_abs {
            max_abs = abs;
            worst_abs_x = x;
        }
        if e.abs() >= 1e-6 {
            let rel = abs / f64::from(e).abs();
            if rel > max_rel {
                max_rel = rel;
                worst_rel_x = x;
            }
            let ulp = ulp_distance_f32(a, e);
            if ulp > max_ulp {
                max_ulp = ulp;
                worst_ulp_x = x;
            }
        }
    }

    let boundary_xs = [
        -104.0f32, -103.972, -88.72283, -88.0, -20.0, -10.0, -1.0, -1e-6, -0.0, 0.0, 1e-6, 1.0,
        10.0, 20.0, 88.72283, 100.0,
    ];
    let b_g = CpuTensor::from_vec(vec![1, boundary_xs.len()], boundary_xs.to_vec())?;
    let b_u = CpuTensor::from_vec(vec![1, boundary_xs.len()], vec![1.0f32; boundary_xs.len()])?;
    let b_ref = scalar_ref.swiglu(&b_g, &b_u)?;
    let b_opt = simd_1t.swiglu(&b_g, &b_u)?;
    let boundary_samples: Vec<SiluBoundarySample> = boundary_xs
        .iter()
        .zip(b_ref.as_slice().iter())
        .zip(b_opt.as_slice().iter())
        .map(|((&x, &e), &a)| {
            let abs_err = (f64::from(a) - f64::from(e)).abs();
            let rel_err = if e.abs() > 0.0 {
                abs_err / f64::from(e).abs()
            } else {
                0.0
            };
            SiluBoundarySample {
                x,
                scalar_silu: e,
                simd_silu: a,
                abs_err,
                rel_err,
                ulp_diff: ulp_distance_f32(a, e),
            }
        })
        .collect();

    let spec_g = CpuTensor::from_vec(
        vec![1, 5],
        vec![0.0f32, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
    )?;
    let spec_u = CpuTensor::from_vec(vec![1, 5], vec![1.0f32; 5])?;
    let sr = scalar_ref.swiglu(&spec_g, &spec_u)?;
    let so = simd_1t.swiglu(&spec_g, &spec_u)?;
    let silu_accuracy = SiluAccuracyAudit {
        total_samples: n_sweep,
        domain_min: d_min,
        domain_max: d_max,
        max_abs_err: max_abs,
        max_rel_err_nonzero: max_rel,
        max_ulp_err_nonzero: max_ulp,
        worst_abs_x,
        worst_rel_x,
        worst_ulp_x,
        signed_zero_exact: so.as_slice()[0].to_bits() == sr.as_slice()[0].to_bits()
            && so.as_slice()[1].to_bits() == sr.as_slice()[1].to_bits(),
        pos_inf_exact: so.as_slice()[2].to_bits() == sr.as_slice()[2].to_bits(),
        neg_inf_exact: so.as_slice()[3].to_bits() == sr.as_slice()[3].to_bits(),
        nan_exact: so.as_slice()[4].is_nan() && sr.as_slice()[4].is_nan(),
        boundary_samples,
    };

    let mut rows = Vec::new();
    let make_input = |shape: &[usize], scale: f32| -> CpuTensor {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| (((i * 31 + 7) % 101) as f32 / 50.0 - 1.0) * scale)
            .collect();
        CpuTensor::from_vec(shape.to_vec(), data).unwrap()
    };

    // 2. RMSNorm benchmarks across model shapes & F32/F16/BF16 + 3D Dhir per-head.
    let norm_cases: &[(&str, Vec<usize>, DType, usize)] = &[
        ("1x576", vec![1, 576], DType::F32, 400),
        ("34x576", vec![34, 576], DType::F32, 80),
        ("34x576", vec![34, 576], DType::F16, 80),
        ("34x576", vec![34, 576], DType::BF16, 80),
        ("34x2048", vec![34, 2048], DType::F32, 40),
        ("34x2048", vec![34, 2048], DType::F16, 40),
        ("34x9x64 (Dhir QK)", vec![34, 9, 64], DType::F32, 80),
        ("34x9x64 (Dhir QK)", vec![34, 9, 64], DType::BF16, 80),
    ];
    for (label, shape, dt, iters) in norm_cases {
        let last = *shape.last().unwrap();
        let x = make_input(shape, 2.0);
        let raw = make_dense(*dt, last);
        let ws = scalar_ref.upload_dense_weight(*dt, vec![last], raw.clone())?;
        let w1 = simd_1t.upload_dense_weight(*dt, vec![last], raw.clone())?;
        let w4 = simd_4t.upload_dense_weight(*dt, vec![last], raw)?;

        let ys = scalar_ref.rms_norm(&x, &ws, 1e-5)?;
        let y1 = simd_1t.rms_norm(&x, &w1, 1e-5)?;
        let y4 = simd_4t.rms_norm(&x, &w4, 1e-5)?;
        let (ma, mr) = diff_stats(y1.as_slice(), ys.as_slice());
        let bit_eq = y4
            .as_slice()
            .iter()
            .zip(y1.as_slice().iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());

        let sc_us = bench_median_us(2, 5, *iters, || {
            black_box(scalar_ref.rms_norm(&x, &ws, 1e-5)?);
            Ok(())
        })?;
        let s1_us = bench_median_us(2, 5, *iters, || {
            black_box(simd_1t.rms_norm(&x, &w1, 1e-5)?);
            Ok(())
        })?;
        let s4_us = bench_median_us(2, 5, *iters, || {
            black_box(simd_4t.rms_norm(&x, &w4, 1e-5)?);
            Ok(())
        })?;
        let elems = x.as_slice().len() as f64;
        rows.push(ElemBenchRow {
            op: "rms_norm".into(),
            shape: (*label).into(),
            dtype: dt.as_str().into(),
            scalar_1t_us: sc_us,
            simd_1t_us: s1_us,
            simd_4t_us: s4_us,
            speedup_1t_vs_scalar: sc_us / s1_us.max(1e-9),
            speedup_4t_vs_scalar: sc_us / s4_us.max(1e-9),
            simd_1t_melem_per_s: elems / s1_us.max(1e-9),
            simd_4t_melem_per_s: elems / s4_us.max(1e-9),
            max_abs_err_vs_scalar: ma,
            max_rel_err_vs_scalar: mr,
            bit_exact_4t_vs_1t: bit_eq,
        });
    }

    // 3. SwiGLU benchmarks.
    let swiglu_cases: &[(&str, Vec<usize>, usize)] = &[
        ("1x1536", vec![1, 1536], 300),
        ("34x1536", vec![34, 1536], 40),
        ("128x1536", vec![128, 1536], 15),
        ("1x8192", vec![1, 8192], 120),
        ("34x8192", vec![34, 8192], 15),
    ];
    for (label, shape, iters) in swiglu_cases {
        let g = make_input(shape, 4.0);
        let u = make_input(shape, 2.0);
        let ys = scalar_ref.swiglu(&g, &u)?;
        let y1 = simd_1t.swiglu(&g, &u)?;
        let y4 = simd_4t.swiglu(&g, &u)?;
        let (ma, mr) = diff_stats(y1.as_slice(), ys.as_slice());
        let bit_eq = y4
            .as_slice()
            .iter()
            .zip(y1.as_slice().iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());

        let sc_us = bench_median_us(2, 5, *iters, || {
            black_box(scalar_ref.swiglu(&g, &u)?);
            Ok(())
        })?;
        let s1_us = bench_median_us(2, 5, *iters, || {
            black_box(simd_1t.swiglu(&g, &u)?);
            Ok(())
        })?;
        let s4_us = bench_median_us(2, 5, *iters, || {
            black_box(simd_4t.swiglu(&g, &u)?);
            Ok(())
        })?;
        let elems = g.as_slice().len() as f64;
        rows.push(ElemBenchRow {
            op: "swiglu".into(),
            shape: (*label).into(),
            dtype: "F32".into(),
            scalar_1t_us: sc_us,
            simd_1t_us: s1_us,
            simd_4t_us: s4_us,
            speedup_1t_vs_scalar: sc_us / s1_us.max(1e-9),
            speedup_4t_vs_scalar: sc_us / s4_us.max(1e-9),
            simd_1t_melem_per_s: elems / s1_us.max(1e-9),
            simd_4t_melem_per_s: elems / s4_us.max(1e-9),
            max_abs_err_vs_scalar: ma,
            max_rel_err_vs_scalar: mr,
            bit_exact_4t_vs_1t: bit_eq,
        });
    }

    // 4. Split-half RoPE benchmarks (after table warm-up).
    let rope_cases: &[(&str, Vec<usize>, usize, usize)] = &[
        ("1x9x64 (pos=64)", vec![1, 9, 64], 64, 400),
        ("34x9x64 (pos=0)", vec![34, 9, 64], 0, 80),
        ("128x9x64 (pos=0)", vec![128, 9, 64], 0, 30),
        ("34x32x64 (pos=0)", vec![34, 32, 64], 0, 30),
    ];
    for (label, shape, start_pos, iters) in rope_cases {
        let x = make_input(shape, 1.5);
        let ys = scalar_ref.rope_split_half(&x, 100_000.0, *start_pos)?;
        let y1 = simd_1t.rope_split_half(&x, 100_000.0, *start_pos)?;
        let y4 = simd_4t.rope_split_half(&x, 100_000.0, *start_pos)?;
        let (ma, mr) = diff_stats(y1.as_slice(), ys.as_slice());
        let bit_eq = y4
            .as_slice()
            .iter()
            .zip(y1.as_slice().iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());

        let sc_us = bench_median_us(2, 5, *iters, || {
            black_box(scalar_ref.rope_split_half(&x, 100_000.0, *start_pos)?);
            Ok(())
        })?;
        let s1_us = bench_median_us(2, 5, *iters, || {
            black_box(simd_1t.rope_split_half(&x, 100_000.0, *start_pos)?);
            Ok(())
        })?;
        let s4_us = bench_median_us(2, 5, *iters, || {
            black_box(simd_4t.rope_split_half(&x, 100_000.0, *start_pos)?);
            Ok(())
        })?;
        let elems = x.as_slice().len() as f64;
        rows.push(ElemBenchRow {
            op: "rope_split_half".into(),
            shape: (*label).into(),
            dtype: "F32".into(),
            scalar_1t_us: sc_us,
            simd_1t_us: s1_us,
            simd_4t_us: s4_us,
            speedup_1t_vs_scalar: sc_us / s1_us.max(1e-9),
            speedup_4t_vs_scalar: sc_us / s4_us.max(1e-9),
            simd_1t_melem_per_s: elems / s1_us.max(1e-9),
            simd_4t_melem_per_s: elems / s4_us.max(1e-9),
            max_abs_err_vs_scalar: ma,
            max_rel_err_vs_scalar: mr,
            bit_exact_4t_vs_1t: bit_eq,
        });
    }

    // 5. Residual Add benchmarks.
    for (label, shape, iters) in [
        ("1x576", vec![1, 576], 600),
        ("34x576", vec![34, 576], 150),
        ("34x2048", vec![34, 2048], 60),
    ] {
        let a = make_input(&shape, 1.0);
        let b = make_input(&shape, 1.0);
        let ys = scalar_ref.add(&a, &b)?;
        let y1 = simd_1t.add(&a, &b)?;
        let y4 = simd_4t.add(&a, &b)?;
        let (ma, mr) = diff_stats(y1.as_slice(), ys.as_slice());
        let bit_eq = y4
            .as_slice()
            .iter()
            .zip(y1.as_slice().iter())
            .all(|(x, y)| x.to_bits() == y.to_bits());

        let sc_us = bench_median_us(2, 5, iters, || {
            black_box(scalar_ref.add(&a, &b)?);
            Ok(())
        })?;
        let s1_us = bench_median_us(2, 5, iters, || {
            black_box(simd_1t.add(&a, &b)?);
            Ok(())
        })?;
        let s4_us = bench_median_us(2, 5, iters, || {
            black_box(simd_4t.add(&a, &b)?);
            Ok(())
        })?;
        let elems = a.as_slice().len() as f64;
        rows.push(ElemBenchRow {
            op: "residual_add".into(),
            shape: label.into(),
            dtype: "F32".into(),
            scalar_1t_us: sc_us,
            simd_1t_us: s1_us,
            simd_4t_us: s4_us,
            speedup_1t_vs_scalar: sc_us / s1_us.max(1e-9),
            speedup_4t_vs_scalar: sc_us / s4_us.max(1e-9),
            simd_1t_melem_per_s: elems / s1_us.max(1e-9),
            simd_4t_melem_per_s: elems / s4_us.max(1e-9),
            max_abs_err_vs_scalar: ma,
            max_rel_err_vs_scalar: mr,
            bit_exact_4t_vs_1t: bit_eq,
        });
    }

    let report = ElementwiseBenchReport {
        active_tier: krep.active_tier.as_str().into(),
        rms_norm_kernels: krep
            .rms_norm_kernels
            .iter()
            .map(|(d, k)| (d.as_str().into(), (*k).into()))
            .collect(),
        swiglu_kernel: krep.swiglu_kernel.into(),
        rope_kernel: krep.rope_kernel.into(),
        add_kernel: krep.add_kernel.into(),
        rope_table_bytes_after_bench: simd_4t.rope_table_bytes(),
        silu_accuracy,
        rows,
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "=== Elementwise Microbenchmarks (tier={}) ===",
            report.active_tier
        );
        println!(
            "SiLU accuracy (N={}): max_abs={:.3e} max_rel={:.3e} max_ulp={}",
            report.silu_accuracy.total_samples,
            report.silu_accuracy.max_abs_err,
            report.silu_accuracy.max_rel_err_nonzero,
            report.silu_accuracy.max_ulp_err_nonzero
        );
        for r in &report.rows {
            println!(
                "{:<16} {:<18} {:<4} sc={:>7.2}us s1={:>7.2}us ({:.2}x) s4={:>7.2}us ({:.2}x) max_abs={:.2e}",
                r.op, r.shape, r.dtype, r.scalar_1t_us, r.simd_1t_us, r.speedup_1t_vs_scalar,
                r.simd_4t_us, r.speedup_4t_vs_scalar, r.max_abs_err_vs_scalar
            );
        }
    }
    Ok(())
}

// ============================================================================
// Subcommand 6: Runtime 5D Attention & Tiled Online Softmax A/B Microbenchmarks
// ============================================================================

#[derive(Serialize)]
struct AttentionBenchRow {
    phase: String,
    geometry: String,
    context_tokens: usize,
    variant: String,
    kv_layout: String,
    algorithm: String,
    tile_size: usize,
    threads: usize,
    us_per_call: f64,
    speedup_vs_5c_baseline: f64,
    peak_attention_scratch_bytes: u64,
    qk_dot_us: f64,
    softmax_us: f64,
    pv_accum_us: f64,
    kv_append_us: f64,
    max_abs_err_vs_scalar: f64,
    max_rel_err_vs_scalar: f64,
}

#[derive(Serialize)]
struct AttentionBenchReport {
    active_tier: String,
    rows: Vec<AttentionBenchRow>,
}

fn run_bench_attention(json: bool, dhir: bool) -> Result<(), Box<dyn std::error::Error>> {
    let mut rows = Vec::new();
    let variants: &[(&str, CpuKvCacheLayout, CpuAttentionAlgorithm, usize, usize)] = &[
        (
            "5c_scalar_4t",
            CpuKvCacheLayout::TokenMajor,
            CpuAttentionAlgorithm::ScalarBaseline,
            64,
            4,
        ),
        (
            "token_simd_4t",
            CpuKvCacheLayout::TokenMajor,
            CpuAttentionAlgorithm::SimdStandard,
            64,
            4,
        ),
        (
            "head_simd_1t",
            CpuKvCacheLayout::HeadMajor,
            CpuAttentionAlgorithm::SimdStandard,
            64,
            1,
        ),
        (
            "head_simd_4t",
            CpuKvCacheLayout::HeadMajor,
            CpuAttentionAlgorithm::SimdStandard,
            64,
            4,
        ),
        (
            "head_tiled16_4t",
            CpuKvCacheLayout::HeadMajor,
            CpuAttentionAlgorithm::SimdTiled,
            16,
            4,
        ),
        (
            "head_tiled32_4t",
            CpuKvCacheLayout::HeadMajor,
            CpuAttentionAlgorithm::SimdTiled,
            32,
            4,
        ),
        (
            "head_tiled64_1t",
            CpuKvCacheLayout::HeadMajor,
            CpuAttentionAlgorithm::SimdTiled,
            64,
            1,
        ),
        (
            "head_tiled64_4t",
            CpuKvCacheLayout::HeadMajor,
            CpuAttentionAlgorithm::SimdTiled,
            64,
            4,
        ),
        (
            "head_tiled128_4t",
            CpuKvCacheLayout::HeadMajor,
            CpuAttentionAlgorithm::SimdTiled,
            128,
            4,
        ),
    ];

    let active_tier = CpuBackend::with_threads(4)?
        .active_tier()
        .as_str()
        .to_string();

    // Test SmolLM2-135M GQA (9Q/3KV d=64) across ctx = 32..=2048 (prefill) and 32..=4096 (decode),
    // plus SmolLM2-1.7B MHA (32Q/32KV d=64) at ctx = 128, 512.
    let smollm_prefill: &[(&str, usize, usize, usize, usize)] = &[
        ("9Q/3KV d=64", 9, 3, 64, 32),
        ("9Q/3KV d=64", 9, 3, 64, 128),
        ("9Q/3KV d=64", 9, 3, 64, 256),
        ("9Q/3KV d=64", 9, 3, 64, 512),
        ("9Q/3KV d=64", 9, 3, 64, 1024),
        ("9Q/3KV d=64", 9, 3, 64, 2048),
        ("32Q/32KV d=64", 32, 32, 64, 128),
        ("32Q/32KV d=64", 32, 32, 64, 512),
    ];

    let dhir_prefill = [
        ("Dhir-2B 16Q/8KV d=128", 16, 8, 128, 128),
        ("Dhir-2B 16Q/8KV d=128", 16, 8, 128, 512),
        ("Dhir-5B 20Q/5KV d=128", 20, 5, 128, 128),
        ("Dhir-5B 20Q/5KV d=128", 20, 5, 128, 512),
    ];
    let prefill_cases = if dhir { &dhir_prefill } else { smollm_prefill };
    for &(geom, qh, kvh, hd, seq) in prefill_cases {
        let scale = (hd as f32).powf(-0.5);
        let q = CpuTensor::from_vec(
            vec![seq, qh, hd],
            (0..seq * qh * hd)
                .map(|i| ((i % 41) as f32 - 20.0) * 0.05)
                .collect(),
        )?;
        let k = CpuTensor::from_vec(
            vec![seq, kvh, hd],
            (0..seq * kvh * hd)
                .map(|i| ((i % 37) as f32 - 18.0) * 0.05)
                .collect(),
        )?;
        let v = CpuTensor::from_vec(
            vec![seq, kvh, hd],
            (0..seq * kvh * hd)
                .map(|i| ((i % 43) as f32 - 21.0) * 0.05)
                .collect(),
        )?;
        let spec = KvCacheSpec::f32(1, kvh, hd, seq + 8);
        let cfg = KvCacheConfig::default().with_initial_capacity(seq + 8);

        let mut ref_out: Option<Vec<f32>> = None;
        let mut base_us = 1.0f64;

        for &(vname, layout, algo, tile, thr) in variants {
            let b_fast = CpuBackend::try_with_config(
                CpuBackendConfig::default()
                    .with_mode(CpuExecutionMode::Optimized)
                    .with_threads(thr)
                    .with_kv_cache_layout(layout)
                    .with_attention_algorithm(algo)
                    .with_attention_tile_size(tile),
            )?;
            let mut cache = b_fast.create_kv_cache(spec, cfg)?;
            let out = b_fast.cached_causal_gqa(&mut cache, 0, &q, &k, &v, 0, scale)?;
            let (ma, mr) = if let Some(ref r) = ref_out {
                diff_stats(out.as_slice(), r)
            } else {
                ref_out = Some(out.as_slice().to_vec());
                (0.0, 0.0)
            };

            let inner = if seq >= 1024 {
                1
            } else if seq >= 256 {
                2
            } else {
                5
            };
            let reps = if seq >= 1024 { 3 } else { 5 };
            let us = bench_median_us(1, reps, inner, || {
                cache.reset();
                black_box(b_fast.cached_causal_gqa(&mut cache, 0, &q, &k, &v, 0, scale)?);
                Ok(())
            })?;
            if vname == "5c_scalar_4t" {
                base_us = us;
            }
            let scratch_b = b_fast.kernel_report().peak_attention_scratch_bytes;

            // Capture sub-stage breakdown with profiler enabled.
            let prof = Arc::new(CpuProfiler::new(ProfilingMode::Operator));
            let b_prof = CpuBackend::try_with_profiler(
                CpuBackendConfig::default()
                    .with_mode(CpuExecutionMode::Optimized)
                    .with_threads(thr)
                    .with_kv_cache_layout(layout)
                    .with_attention_algorithm(algo)
                    .with_attention_tile_size(tile),
                prof.clone(),
            )?;
            let mut c_prof = b_prof.create_kv_cache(spec, cfg)?;
            prof.reset();
            let _ = b_prof.cached_causal_gqa(&mut c_prof, 0, &q, &k, &v, 0, scale)?;
            let snap = prof.snapshot();

            rows.push(AttentionBenchRow {
                phase: "prefill".into(),
                geometry: geom.into(),
                context_tokens: seq,
                variant: vname.into(),
                kv_layout: layout.as_str().into(),
                algorithm: algo.as_str().into(),
                tile_size: tile,
                threads: thr,
                us_per_call: us,
                speedup_vs_5c_baseline: base_us / us.max(1e-9),
                peak_attention_scratch_bytes: scratch_b,
                qk_dot_us: snap.op(ProfileOp::AttentionQkScores).inclusive_ns as f64 / 1e3,
                softmax_us: snap.op(ProfileOp::AttentionSoftmax).inclusive_ns as f64 / 1e3,
                pv_accum_us: snap.op(ProfileOp::AttentionPvAccum).inclusive_ns as f64 / 1e3,
                kv_append_us: snap.op(ProfileOp::KvCacheAppend).inclusive_ns as f64 / 1e3,
                max_abs_err_vs_scalar: ma,
                max_rel_err_vs_scalar: mr,
            });
        }
    }

    let smollm_decode: &[(&str, usize, usize, usize, usize)] = &[
        ("9Q/3KV d=64", 9, 3, 64, 32),
        ("9Q/3KV d=64", 9, 3, 64, 128),
        ("9Q/3KV d=64", 9, 3, 64, 256),
        ("9Q/3KV d=64", 9, 3, 64, 512),
        ("9Q/3KV d=64", 9, 3, 64, 1024),
        ("9Q/3KV d=64", 9, 3, 64, 2048),
        ("9Q/3KV d=64", 9, 3, 64, 4096),
        ("32Q/32KV d=64", 32, 32, 64, 128),
        ("32Q/32KV d=64", 32, 32, 64, 512),
        ("32Q/32KV d=64", 32, 32, 64, 1024),
    ];

    let dhir_decode = [
        ("Dhir-2B 16Q/8KV d=128", 16, 8, 128, 128),
        ("Dhir-2B 16Q/8KV d=128", 16, 8, 128, 512),
        ("Dhir-2B 16Q/8KV d=128", 16, 8, 128, 1024),
        ("Dhir-2B 16Q/8KV d=128", 16, 8, 128, 2048),
        ("Dhir-5B 20Q/5KV d=128", 20, 5, 128, 128),
        ("Dhir-5B 20Q/5KV d=128", 20, 5, 128, 512),
        ("Dhir-5B 20Q/5KV d=128", 20, 5, 128, 1024),
        ("Dhir-5B 20Q/5KV d=128", 20, 5, 128, 2048),
    ];
    let decode_cases = if dhir { &dhir_decode } else { smollm_decode };
    for &(geom, qh, kvh, hd, ctx) in decode_cases {
        let scale = (hd as f32).powf(-0.5);
        let q_pre = CpuTensor::from_vec(vec![ctx, qh, hd], vec![0.05; ctx * qh * hd])?;
        let k_pre = CpuTensor::from_vec(
            vec![ctx, kvh, hd],
            (0..ctx * kvh * hd)
                .map(|i| ((i % 37) as f32 - 18.0) * 0.05)
                .collect(),
        )?;
        let v_pre = CpuTensor::from_vec(
            vec![ctx, kvh, hd],
            (0..ctx * kvh * hd)
                .map(|i| ((i % 43) as f32 - 21.0) * 0.05)
                .collect(),
        )?;
        let q1 = CpuTensor::from_vec(
            vec![1, qh, hd],
            (0..qh * hd)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
                .collect(),
        )?;
        let k1 = CpuTensor::from_vec(
            vec![1, kvh, hd],
            (0..kvh * hd)
                .map(|i| ((i % 31) as f32 - 15.0) * 0.05)
                .collect(),
        )?;
        let v1 = CpuTensor::from_vec(
            vec![1, kvh, hd],
            (0..kvh * hd)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
                .collect(),
        )?;
        let spec = KvCacheSpec::f32(1, kvh, hd, ctx + 8);
        let cfg = KvCacheConfig::default().with_initial_capacity(ctx + 8);

        let mut ref_out: Option<Vec<f32>> = None;
        let mut base_us = 1.0f64;

        for &(vname, layout, algo, tile, thr) in variants {
            let b_fast = CpuBackend::try_with_config(
                CpuBackendConfig::default()
                    .with_mode(CpuExecutionMode::Optimized)
                    .with_threads(thr)
                    .with_kv_cache_layout(layout)
                    .with_attention_algorithm(algo)
                    .with_attention_tile_size(tile),
            )?;
            let mut cache = b_fast.create_kv_cache(spec, cfg)?;
            let _ = b_fast.cached_causal_gqa(&mut cache, 0, &q_pre, &k_pre, &v_pre, 0, scale)?;
            b_fast.commit_kv_cache(&mut cache, ctx)?;

            let out = b_fast.cached_causal_gqa(&mut cache, 0, &q1, &k1, &v1, ctx, scale)?;
            b_fast.rollback_kv_cache(&mut cache);
            let (ma, mr) = if let Some(ref r) = ref_out {
                diff_stats(out.as_slice(), r)
            } else {
                ref_out = Some(out.as_slice().to_vec());
                (0.0, 0.0)
            };

            let inner = if ctx >= 2048 {
                10
            } else if ctx >= 512 {
                25
            } else {
                60
            };
            let us = bench_median_us(2, 5, inner, || {
                black_box(b_fast.cached_causal_gqa(&mut cache, 0, &q1, &k1, &v1, ctx, scale)?);
                b_fast.rollback_kv_cache(&mut cache);
                Ok(())
            })?;
            if vname == "5c_scalar_4t" {
                base_us = us;
            }
            let scratch_b = b_fast.kernel_report().peak_attention_scratch_bytes;

            let prof = Arc::new(CpuProfiler::new(ProfilingMode::Operator));
            let b_prof = CpuBackend::try_with_profiler(
                CpuBackendConfig::default()
                    .with_mode(CpuExecutionMode::Optimized)
                    .with_threads(thr)
                    .with_kv_cache_layout(layout)
                    .with_attention_algorithm(algo)
                    .with_attention_tile_size(tile),
                prof.clone(),
            )?;
            let mut c_prof = b_prof.create_kv_cache(spec, cfg)?;
            let _ = b_prof.cached_causal_gqa(&mut c_prof, 0, &q_pre, &k_pre, &v_pre, 0, scale)?;
            b_prof.commit_kv_cache(&mut c_prof, ctx)?;
            prof.reset();
            let _ = b_prof.cached_causal_gqa(&mut c_prof, 0, &q1, &k1, &v1, ctx, scale)?;
            let snap = prof.snapshot();

            rows.push(AttentionBenchRow {
                phase: "decode".into(),
                geometry: geom.into(),
                context_tokens: ctx,
                variant: vname.into(),
                kv_layout: layout.as_str().into(),
                algorithm: algo.as_str().into(),
                tile_size: tile,
                threads: thr,
                us_per_call: us,
                speedup_vs_5c_baseline: base_us / us.max(1e-9),
                peak_attention_scratch_bytes: scratch_b,
                qk_dot_us: snap.op(ProfileOp::AttentionQkScores).inclusive_ns as f64 / 1e3,
                softmax_us: snap.op(ProfileOp::AttentionSoftmax).inclusive_ns as f64 / 1e3,
                pv_accum_us: snap.op(ProfileOp::AttentionPvAccum).inclusive_ns as f64 / 1e3,
                kv_append_us: snap.op(ProfileOp::KvCacheAppend).inclusive_ns as f64 / 1e3,
                max_abs_err_vs_scalar: ma,
                max_rel_err_vs_scalar: mr,
            });
        }
    }

    let report = AttentionBenchReport { active_tier, rows };
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "=== Attention Microbenchmarks (tier={}) ===",
            report.active_tier
        );
        for r in &report.rows {
            println!(
                "{:<7} {:<13} ctx={:>4} {:<16} {:>9.2}us ({:.2}x) scratch={:>7}B max_abs={:.2e}",
                r.phase,
                r.geometry,
                r.context_tokens,
                r.variant,
                r.us_per_call,
                r.speedup_vs_5c_baseline,
                r.peak_attention_scratch_bytes,
                r.max_abs_err_vs_scalar
            );
        }
    }
    Ok(())
}

// ============================================================================
// Subcommand 7: KV Cache Append & Capacity Growth Microbenchmark
// ============================================================================

#[derive(Serialize)]
struct KvGrowthEvent {
    at_token: usize,
    old_capacity: usize,
    new_capacity: usize,
    growth_us: f64,
    copied_bytes: u64,
    logical_allocated_bytes: u64,
    actual_vec_capacity_bytes: u64,
}

#[derive(Serialize)]
struct KvLayoutBenchSummary {
    geometry: String,
    layers: usize,
    kv_heads: usize,
    head_dim: usize,
    layout: String,
    target_tokens: usize,
    total_append_and_growth_ms: f64,
    steady_state_append_ns_per_token_layer: f64,
    growth_count: u64,
    total_growth_time_ms: f64,
    total_growth_copied_bytes: u64,
    final_logical_allocated_bytes: u64,
    final_key_allocated_bytes: u64,
    final_value_allocated_bytes: u64,
    final_physical_padding_bytes: u64,
    final_actual_vec_capacity_bytes: u64,
    growth_events: Vec<KvGrowthEvent>,
}

#[derive(Serialize)]
struct KvCacheBenchReport {
    summaries: Vec<KvLayoutBenchSummary>,
}

fn run_bench_kvcache(json: bool) -> Result<(), Box<dyn std::error::Error>> {
    let mut summaries = Vec::new();
    let geometries: &[(&str, usize, usize, usize, usize)] = &[
        ("SmolLM2-135M (30L, 3KV, d=64)", 30, 3, 64, 4096),
        ("SmolLM2-1.7B (24L, 32KV, d=64)", 24, 32, 64, 2048),
    ];

    for &(geom, layers, kv_heads, head_dim, target_tokens) in geometries {
        let kv_width = kv_heads * head_dim;
        let k_tok = vec![0.125f32; kv_width];
        let v_tok = vec![-0.25f32; kv_width];
        let spec = KvCacheSpec::f32(layers, kv_heads, head_dim, target_tokens);
        let cfg = KvCacheConfig::default()
            .with_initial_capacity(64)
            .with_growth_chunk(64);

        for layout in [CpuKvCacheLayout::TokenMajor, CpuKvCacheLayout::HeadMajor] {
            let backend = CpuBackend::try_with_config(
                CpuBackendConfig::default()
                    .with_mode(CpuExecutionMode::Optimized)
                    .with_threads(1)
                    .with_kv_cache_layout(layout),
            )?;
            let mut cache = backend.create_kv_cache(spec, cfg)?;
            let mut events = Vec::new();
            let mut steady_append_ns = 0u64;
            let mut steady_append_ops = 0u64;

            let t_all = Instant::now();
            for pos in 0..target_tokens {
                let old_cap = cache.capacity_tokens();
                let (grew, copied, g_ns, app_ns) =
                    cache.benchmark_append_token_all_layers(&k_tok, &v_tok)?;
                if grew {
                    let d = cache.memory_details();
                    events.push(KvGrowthEvent {
                        at_token: pos,
                        old_capacity: old_cap,
                        new_capacity: cache.capacity_tokens(),
                        growth_us: g_ns as f64 / 1e3,
                        copied_bytes: copied,
                        logical_allocated_bytes: d.total_logical_allocated_bytes,
                        actual_vec_capacity_bytes: d.actual_vec_capacity_bytes,
                    });
                }
                if pos >= 64 {
                    steady_append_ns += app_ns;
                    steady_append_ops += layers as u64;
                }
            }
            let total_ms = t_all.elapsed().as_secs_f64() * 1e3;
            let det = cache.memory_details();
            summaries.push(KvLayoutBenchSummary {
                geometry: geom.into(),
                layers,
                kv_heads,
                head_dim,
                layout: layout.as_str().into(),
                target_tokens,
                total_append_and_growth_ms: total_ms,
                steady_state_append_ns_per_token_layer: (steady_append_ns as f64)
                    / (steady_append_ops.max(1) as f64),
                growth_count: det.growth_count,
                total_growth_time_ms: det.growth_time_ns as f64 / 1e6,
                total_growth_copied_bytes: det.growth_copied_bytes,
                final_logical_allocated_bytes: det.total_logical_allocated_bytes,
                final_key_allocated_bytes: det.key_allocated_bytes,
                final_value_allocated_bytes: det.value_allocated_bytes,
                final_physical_padding_bytes: det.physical_padding_bytes,
                final_actual_vec_capacity_bytes: det.actual_vec_capacity_bytes,
                growth_events: events,
            });
        }
    }

    let report = KvCacheBenchReport { summaries };
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("=== KV Cache Append & Growth Microbenchmarks ===");
        for s in &report.summaries {
            println!(
                "{:<30} {:<11} total={:.2}ms growth={:.2}ms ({}x, {:.2}MiB copied) steady={:.1}ns/tok/L",
                s.geometry, s.layout, s.total_append_and_growth_ms, s.total_growth_time_ms,
                s.growth_count, s.total_growth_copied_bytes as f64 / 1048576.0,
                s.steady_state_append_ns_per_token_layer
            );
        }
    }
    Ok(())
}

// ============================================================================
// Subcommand 8: Grouped Independent Linear Projections Microbenchmark
// ============================================================================

#[derive(Serialize)]
struct GroupedBenchRow {
    group: String,
    m: usize,
    k: usize,
    n_dims: Vec<usize>,
    encoding: String,
    threads: usize,
    independent_us: f64,
    grouped_us: f64,
    speedup: f64,
    independent_dispatches_per_call: u64,
    grouped_dispatches_per_call: u64,
    independent_sync_us: f64,
    grouped_sync_us: f64,
    bit_exact: bool,
}

#[derive(Serialize)]
struct GroupedBenchReport {
    active_tier: String,
    rows: Vec<GroupedBenchRow>,
}

fn run_bench_grouped(json: bool) -> Result<(), Box<dyn std::error::Error>> {
    let mut rows = Vec::new();
    let active_tier = CpuBackend::with_threads(4)?
        .active_tier()
        .as_str()
        .to_string();

    enum EncSpec {
        Dense(DType),
        Block(BlockEncoding),
    }
    impl EncSpec {
        fn name(&self) -> &'static str {
            match self {
                Self::Dense(d) => d.as_str(),
                Self::Block(b) => b.name(),
            }
        }
    }

    // Representative SmolLM2-135M (K=576 -> QKV 576/192/192, Gate/Up 1536/1536)
    // and SmolLM2-1.7B (K=2048 -> QKV 2048/2048/2048, Gate/Up 8192/8192; GQA 2048/512/512).
    // Note: Q4_K / Q6_K require K % 256 == 0, so use K=512 (or K=2048) for K-quants!
    let specs: &[(&str, usize, &[usize], EncSpec)] = &[
        (
            "135M_QKV",
            576,
            &[576, 192, 192],
            EncSpec::Dense(DType::F16),
        ),
        (
            "135M_QKV",
            576,
            &[576, 192, 192],
            EncSpec::Block(BlockEncoding::Q8_0),
        ),
        (
            "135M_GateUp",
            576,
            &[1536, 1536],
            EncSpec::Dense(DType::F16),
        ),
        (
            "135M_GateUp",
            576,
            &[1536, 1536],
            EncSpec::Block(BlockEncoding::Q8_0),
        ),
        (
            "512_QKV",
            512,
            &[512, 256, 256],
            EncSpec::Block(BlockEncoding::Q4_K),
        ),
        (
            "512_GateUp",
            512,
            &[1536, 1536],
            EncSpec::Block(BlockEncoding::Q4_K),
        ),
        (
            "512_GateUp",
            512,
            &[1536, 1536],
            EncSpec::Block(BlockEncoding::Q6_K),
        ),
        (
            "1.7B_QKV",
            2048,
            &[2048, 2048, 2048],
            EncSpec::Block(BlockEncoding::Q4_K),
        ),
        (
            "1.7B_GateUp",
            2048,
            &[8192, 8192],
            EncSpec::Block(BlockEncoding::Q4_K),
        ),
    ];

    for (gname, k, n_dims, enc) in specs {
        for m in [1usize, 34] {
            let x = CpuTensor::from_vec(
                vec![m, *k],
                (0..m * *k)
                    .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
                    .collect(),
            )?;
            for thr in [1usize, 4] {
                let b_ind = CpuBackend::try_with_config(
                    CpuBackendConfig::default()
                        .with_mode(CpuExecutionMode::Optimized)
                        .with_threads(thr)
                        .with_grouped_projections(false),
                )?;
                let b_grp = CpuBackend::try_with_config(
                    CpuBackendConfig::default()
                        .with_mode(CpuExecutionMode::Optimized)
                        .with_threads(thr)
                        .with_grouped_projections(true),
                )?;
                let mut w_ind = Vec::with_capacity(n_dims.len());
                let mut w_grp = Vec::with_capacity(n_dims.len());
                for &n in *n_dims {
                    match enc {
                        EncSpec::Dense(dt) => {
                            let raw = make_dense(*dt, n * *k);
                            w_ind.push(b_ind.upload_dense_weight(*dt, vec![n, *k], raw.clone())?);
                            w_grp.push(b_grp.upload_dense_weight(*dt, vec![n, *k], raw)?);
                        }
                        EncSpec::Block(be) => {
                            let raw = make_packed(*be, (n * *k) / be.block_elements());
                            w_ind.push(b_ind.upload_quantized_weight(
                                *be,
                                vec![n, *k],
                                raw.clone(),
                            )?);
                            w_grp.push(b_grp.upload_quantized_weight(*be, vec![n, *k], raw)?);
                        }
                    }
                }
                let p_ind: Vec<_> = w_ind
                    .iter()
                    .map(|w| LinearProjection::new(w, None))
                    .collect();
                let p_grp: Vec<_> = w_grp
                    .iter()
                    .map(|w| LinearProjection::new(w, None))
                    .collect();

                let out_ind = b_ind.linear_grouped(&x, &p_ind)?;
                let out_grp = b_grp.linear_grouped(&x, &p_grp)?;
                let bit_exact = out_ind.iter().zip(out_grp.iter()).all(|(a, b)| {
                    a.as_slice()
                        .iter()
                        .zip(b.as_slice().iter())
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                });

                let inner = if *k >= 2048 && m >= 34 {
                    2
                } else if *k >= 2048 || m >= 34 {
                    6
                } else {
                    30
                };
                let d_ind_0 = b_ind.thread_pool_stats().parallel_dispatches;
                let _ = b_ind.linear_grouped(&x, &p_ind)?;
                let ind_disp = b_ind.thread_pool_stats().parallel_dispatches - d_ind_0;

                let d_grp_0 = b_grp.thread_pool_stats().parallel_dispatches;
                let _ = b_grp.linear_grouped(&x, &p_grp)?;
                let grp_disp = b_grp.thread_pool_stats().parallel_dispatches - d_grp_0;

                let ind_us = bench_median_us(2, 5, inner, || {
                    black_box(b_ind.linear_grouped(&x, &p_ind)?);
                    Ok(())
                })?;
                let grp_us = bench_median_us(2, 5, inner, || {
                    black_box(b_grp.linear_grouped(&x, &p_grp)?);
                    Ok(())
                })?;

                // Measure sync time via operator profiler.
                let p1 = Arc::new(CpuProfiler::new(ProfilingMode::Operator));
                let p2 = Arc::new(CpuProfiler::new(ProfilingMode::Operator));
                let bp_ind = CpuBackend::try_with_profiler(
                    CpuBackendConfig::default()
                        .with_mode(CpuExecutionMode::Optimized)
                        .with_threads(thr)
                        .with_grouped_projections(false),
                    p1.clone(),
                )?;
                let bp_grp = CpuBackend::try_with_profiler(
                    CpuBackendConfig::default()
                        .with_mode(CpuExecutionMode::Optimized)
                        .with_threads(thr)
                        .with_grouped_projections(true),
                    p2.clone(),
                )?;
                let sync_iters = inner.max(4);
                p1.reset();
                for _ in 0..sync_iters {
                    black_box(bp_ind.linear_grouped(&x, &p_ind)?);
                }
                let ind_sync_us = p1.snapshot().op(ProfileOp::ThreadPoolSync).inclusive_ns as f64
                    / (sync_iters as f64 * 1e3);
                p2.reset();
                for _ in 0..sync_iters {
                    black_box(bp_grp.linear_grouped(&x, &p_grp)?);
                }
                let grp_sync_us = p2.snapshot().op(ProfileOp::ThreadPoolSync).inclusive_ns as f64
                    / (sync_iters as f64 * 1e3);

                rows.push(GroupedBenchRow {
                    group: (*gname).into(),
                    m,
                    k: *k,
                    n_dims: n_dims.to_vec(),
                    encoding: enc.name().into(),
                    threads: thr,
                    independent_us: ind_us,
                    grouped_us: grp_us,
                    speedup: ind_us / grp_us.max(1e-9),
                    independent_dispatches_per_call: ind_disp,
                    grouped_dispatches_per_call: grp_disp,
                    independent_sync_us: ind_sync_us,
                    grouped_sync_us: grp_sync_us,
                    bit_exact,
                });
            }
        }
    }

    let report = GroupedBenchReport { active_tier, rows };
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "=== Grouped Projection Microbenchmarks (tier={}) ===",
            report.active_tier
        );
        for r in &report.rows {
            println!(
                "{:<12} M={:>2} {:<4} {:>1}T ind={:>8.1}us (d={}) grp={:>8.1}us (d={}) {:.2}x exact={}",
                r.group, r.m, r.encoding, r.threads, r.independent_us,
                r.independent_dispatches_per_call, r.grouped_us,
                r.grouped_dispatches_per_call, r.speedup, r.bit_exact
            );
        }
    }
    Ok(())
}

#[derive(Serialize)]
struct StabilityRequestRow {
    request_index: usize,
    prompt_len: usize,
    gen_tokens: usize,
    prefill_tok_per_s: f64,
    decode_tok_per_s: f64,
    kv_allocated_bytes: u64,
    buffer_pool_retained_bytes: u64,
    buffer_pool_peak_bytes: u64,
    buffer_pool_reuse_hits: u64,
    buffer_pool_alloc_misses: u64,
    rope_table_bytes: u64,
    peak_worker_scratch_bytes: u64,
    peak_attention_scratch_bytes: u64,
    transformed_weight_bytes: u64,
    active_leased_bytes: u64,
    in_flight_reserved_bytes: u64,
    evictable_cached_bytes: u64,
    currently_resident_expert_bytes: u64,
    peak_explicitly_resident_bytes: u64,
    sampling_mode: String,
    generated_token_ids: Vec<u32>,
}

#[derive(Serialize)]
struct StabilityReport {
    model_path: String,
    residency_policy: String,
    unique_weight_bytes: u64,
    shared_output_handle: bool,
    load_s: f64,
    prepare_s: f64,
    requests: Vec<StabilityRequestRow>,
    repeat_prompt_bit_exact: bool,
    sequence_isolation_exact: bool,
    tight_kv_budget_rejected_cleanly: bool,
    tight_kv_budget_error: Option<String>,
}

#[allow(clippy::too_many_arguments)]
fn run_stability(
    model_path: PathBuf,
    snapshot_dir: Option<PathBuf>,
    prompt_len: usize,
    gen_tokens: usize,
    requests_count: usize,
    threads: ThreadCount,
    residency_cfg: WeightResidencyConfig,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let t_load = Instant::now();
    let mut reader =
        RifReader::open_with_limits(&model_path, Limits::default(), snapshot_dir.as_deref())?;
    let load_s = t_load.elapsed().as_secs_f64();

    let t_prep = Instant::now();
    let tokenizer = Tokenizer::from_rif(&mut reader)?;
    let max_weight_bytes = residency_cfg
        .weight_memory_budget
        .unwrap_or(CpuReferenceConfig::default().max_weight_bytes)
        .max(CpuReferenceConfig::default().max_weight_bytes);
    let backend = CpuBackend::try_with_config(
        CpuBackendConfig {
            max_weight_bytes,
            ..CpuBackendConfig::default()
        }
        .with_mode(CpuExecutionMode::Optimized)
        .with_thread_count(threads),
    )?;
    let model = DecoderModel::load_from_reader_with_residency(reader, &residency_cfg, backend)?;
    let prepare_s = t_prep.elapsed().as_secs_f64();

    let prompts = [
        "Explain gravity in one simple sentence.",
        "List three prime numbers greater than twenty.",
        "What is the capital of India and why is it famous?",
        "Write a short greeting in Hindi and English.",
        "Summarize why water freezes at zero degrees Celsius.",
        "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
        "{\"status\": \"ok\", \"items\": [1, 2, 3]}",
    ];
    let n_reqs = requests_count.max(3);
    let max_ctx = (prompt_len + gen_tokens + 64).max(256);
    let mut cache = model.create_kv_cache(
        Some(max_ctx),
        KvCacheConfig::default().with_initial_capacity(prompt_len + gen_tokens + 16),
    )?;

    let mut rows = Vec::with_capacity(n_reqs);
    for idx in 0..n_reqs {
        // First and last request share the exact same prompt & greedy config to confirm zero state leakage.
        let is_anchor = idx == 0 || idx + 1 == n_reqs;
        let text = if is_anchor {
            prompts[0]
        } else {
            prompts[idx % prompts.len()]
        };
        let req_prompt_len = if is_anchor {
            prompt_len
        } else if idx % 3 == 1 {
            (prompt_len / 2).max(6)
        } else {
            prompt_len
        };
        let req_gen_tokens = if is_anchor {
            gen_tokens
        } else if idx % 4 == 2 {
            (gen_tokens / 2).max(2)
        } else {
            gen_tokens
        };
        let (sampling_cfg, sampling_label) = if is_anchor || idx % 5 != 3 {
            (SamplingConfig::greedy(), "greedy")
        } else {
            (
                SamplingConfig {
                    temperature: 0.7,
                    top_k: Some(20),
                    top_p: 0.9,
                    repetition_penalty: 1.05,
                    seed: 42 + idx as u64,
                },
                "stochastic",
            )
        };
        let (pids, _) = build_prompt_ids(&tokenizer, Some(text), None, req_prompt_len)?;
        cache.reset();
        let mut sampler = Sampler::new(sampling_cfg)?;
        let mut seq = pids.clone();
        let mut gen = Vec::with_capacity(req_gen_tokens);
        let t_pre = Instant::now();
        let mut logits = model.prefill(&pids, &mut cache)?;
        let pre_s = t_pre.elapsed().as_secs_f64();
        let mut next = sampler.sample(&logits, &seq)?;
        seq.push(next);
        gen.push(next);
        let t_dec = Instant::now();
        for _ in 1..req_gen_tokens {
            logits = model.decode_token(next, &mut cache)?;
            next = sampler.sample(&logits, &seq)?;
            seq.push(next);
            gen.push(next);
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let krep = model.backend().kernel_report();
        let kv = cache.memory_stats();
        let rstats = model.residency_stats();
        rows.push(StabilityRequestRow {
            request_index: idx,
            prompt_len: pids.len(),
            gen_tokens: gen.len(),
            prefill_tok_per_s: pids.len() as f64 / pre_s.max(1e-9),
            decode_tok_per_s: (req_gen_tokens.saturating_sub(1)) as f64 / dec_s.max(1e-9),
            kv_allocated_bytes: kv.allocated_bytes,
            buffer_pool_retained_bytes: krep.buffer_pool_retained_bytes,
            buffer_pool_peak_bytes: krep.buffer_pool_peak_bytes,
            buffer_pool_reuse_hits: krep.buffer_pool_reuse_hits,
            buffer_pool_alloc_misses: krep.buffer_pool_alloc_misses,
            rope_table_bytes: krep.rope_table_bytes,
            peak_worker_scratch_bytes: krep.peak_worker_scratch_bytes,
            peak_attention_scratch_bytes: krep.peak_attention_scratch_bytes,
            transformed_weight_bytes: krep.transformed_weight_bytes,
            active_leased_bytes: rstats.active_leased_bytes,
            in_flight_reserved_bytes: rstats.in_flight_reserved_bytes,
            evictable_cached_bytes: rstats.evictable_cached_bytes,
            currently_resident_expert_bytes: rstats.currently_resident_expert_bytes,
            peak_explicitly_resident_bytes: rstats.peak_explicitly_resident_bytes,
            sampling_mode: sampling_label.into(),
            generated_token_ids: gen,
        });
    }
    let repeat_prompt_bit_exact =
        rows.first().map(|r| &r.generated_token_ids) == rows.last().map(|r| &r.generated_token_ids);

    // Independent SequenceId isolation check.
    let (p_a, _) = build_prompt_ids(&tokenizer, Some(prompts[0]), None, prompt_len)?;
    let (p_b, _) = build_prompt_ids(&tokenizer, Some(prompts[1]), None, prompt_len)?;
    let default_budget = KvCacheConfig::default().max_memory_bytes;
    let mut ca = model.create_kv_cache(
        Some(max_ctx),
        KvCacheConfig::for_sequence(SequenceId(11), default_budget),
    )?;
    let mut cb = model.create_kv_cache(
        Some(max_ctx),
        KvCacheConfig::for_sequence(SequenceId(22), default_budget),
    )?;
    let la0 = model.prefill(&p_a, &mut ca)?;
    let _ = model.prefill(&p_b, &mut cb)?;
    let mut s_iso = Sampler::new(SamplingConfig::greedy())?;
    let t0 = s_iso.sample(&la0, &p_a)?;
    let la1 = model.decode_token(t0, &mut ca)?;
    let mut seq_a = p_a.clone();
    seq_a.push(t0);
    let t1 = s_iso.sample(&la1, &seq_a)?;
    let sequence_isolation_exact = rows[0].generated_token_ids.len() >= 2
        && rows[0].generated_token_ids[0] == t0
        && rows[0].generated_token_ids[1] == t1;

    // Tight KV memory budget check fails gracefully.
    let tight_bytes = model.kv_cache_spec(Some(16))?.bytes_per_token()? * 2;
    let tight_res = model.create_kv_cache(
        Some(32),
        KvCacheConfig::with_budget(tight_bytes).with_initial_capacity(2),
    );
    let (tight_kv_budget_rejected_cleanly, tight_kv_budget_error) = match tight_res {
        Err(e) => (true, Some(e.to_string())),
        Ok(mut c_t) => {
            let err = model.prefill(&p_a, &mut c_t).err().map(|e| e.to_string());
            (err.is_some() && c_t.seq_len() == 0, err)
        }
    };

    let report = StabilityReport {
        model_path: model_path.display().to_string(),
        residency_policy: model.residency_policy().to_string(),
        unique_weight_bytes: model.unique_weight_bytes(),
        shared_output_handle: model.has_shared_output_owner(),
        load_s,
        prepare_s,
        requests: rows,
        repeat_prompt_bit_exact,
        sequence_isolation_exact,
        tight_kv_budget_rejected_cleanly,
        tight_kv_budget_error,
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "stability requests={} repeat_exact={} iso_exact={} budget_rejected={}",
            report.requests.len(),
            report.repeat_prompt_bit_exact,
            report.sequence_isolation_exact,
            report.tight_kv_budget_rejected_cleanly
        );
    }
    Ok(())
}

#[derive(Deserialize)]
struct CorpusBatchInput {
    cases: Vec<CorpusCaseInput>,
}

#[derive(Deserialize)]
struct CorpusCaseInput {
    id: String,
    #[serde(default)]
    category: String,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    token_ids: Option<Vec<u32>>,
    #[serde(default)]
    gen_tokens: usize,
    #[serde(default)]
    compute_nll: bool,
    #[serde(default)]
    record_routing: bool,
    #[serde(default)]
    reset_residency_before: bool,
}

#[derive(Serialize)]
struct CorpusCaseResult {
    id: String,
    category: String,
    prompt_len: usize,
    gen_tokens: usize,
    prompt_token_ids: Vec<u32>,
    generated_token_ids: Vec<u32>,
    generated_text: String,
    prefill_ms: f64,
    decode_ms: f64,
    prefill_tok_per_s: f64,
    decode_tok_per_s: f64,
    nll_sum: Option<f64>,
    nll_tokens: usize,
    mean_nll: Option<f64>,
    perplexity: Option<f64>,
    top1_hits: usize,
    top5_hits: usize,
    teacher_top1_ids: Vec<u32>,
    teacher_top5_ids: Vec<Vec<u32>>,
    routing_selected_experts: Vec<Vec<Vec<usize>>>,
    routing_min_margin: Option<f32>,
    prefill_residency_delta: Option<ResidencyDeltaJson>,
    decode_residency_delta: Option<ResidencyDeltaJson>,
    residency_snapshot: ResidencyReportJson,
}

#[derive(Serialize)]
struct ResidencyDeltaJson {
    acquisitions: u64,
    cache_hits: u64,
    cache_hit_bytes: u64,
    cache_misses: u64,
    cache_miss_bytes: u64,
    expert_acquisitions: u64,
    expert_cache_hits: u64,
    expert_cache_hit_bytes: u64,
    expert_cache_misses: u64,
    expert_cache_miss_bytes: u64,
    expert_evictions: u64,
    expert_storage_bytes_read: u64,
    user_space_bytes_read: u64,
    expert_acquisition_ms: f64,
    expert_hit_rate_pct: f64,
    expert_byte_hit_rate_pct: f64,
}

#[derive(Serialize)]
struct CorpusBatchReport {
    model_path: String,
    residency_policy: String,
    hybrid_cache_policy: String,
    configured_budget_bytes: u64,
    unique_weight_bytes: u64,
    load_s: f64,
    prepare_s: f64,
    total_nll_sum: f64,
    total_nll_tokens: usize,
    aggregate_mean_nll: Option<f64>,
    aggregate_perplexity: Option<f64>,
    aggregate_top1_acc: Option<f64>,
    aggregate_top5_acc: Option<f64>,
    cases: Vec<CorpusCaseResult>,
    final_residency: ResidencyReportJson,
}

fn residency_delta(before: &ResidencyStats, after: &ResidencyStats) -> ResidencyDeltaJson {
    let e_hits = after
        .expert_cache_hits
        .saturating_sub(before.expert_cache_hits);
    let e_misses = after
        .expert_cache_misses
        .saturating_sub(before.expert_cache_misses);
    let e_hit_b = after
        .expert_cache_hit_bytes
        .saturating_sub(before.expert_cache_hit_bytes);
    let e_miss_b = after
        .expert_cache_miss_bytes
        .saturating_sub(before.expert_cache_miss_bytes);
    let e_total = e_hits + e_misses;
    let e_total_b = e_hit_b + e_miss_b;
    ResidencyDeltaJson {
        acquisitions: after.acquisitions.saturating_sub(before.acquisitions),
        cache_hits: after.cache_hits.saturating_sub(before.cache_hits),
        cache_hit_bytes: after.cache_hit_bytes.saturating_sub(before.cache_hit_bytes),
        cache_misses: after.cache_misses.saturating_sub(before.cache_misses),
        cache_miss_bytes: after
            .cache_miss_bytes
            .saturating_sub(before.cache_miss_bytes),
        expert_acquisitions: after
            .expert_acquisitions
            .saturating_sub(before.expert_acquisitions),
        expert_cache_hits: e_hits,
        expert_cache_hit_bytes: e_hit_b,
        expert_cache_misses: e_misses,
        expert_cache_miss_bytes: e_miss_b,
        expert_evictions: after
            .expert_evictions
            .saturating_sub(before.expert_evictions),
        expert_storage_bytes_read: after
            .expert_storage_bytes_read
            .saturating_sub(before.expert_storage_bytes_read),
        user_space_bytes_read: after
            .user_space_bytes_read
            .saturating_sub(before.user_space_bytes_read),
        expert_acquisition_ms: after
            .expert_acquisition_ns
            .saturating_sub(before.expert_acquisition_ns) as f64
            / 1e6,
        expert_hit_rate_pct: if e_total == 0 {
            0.0
        } else {
            e_hits as f64 * 100.0 / e_total as f64
        },
        expert_byte_hit_rate_pct: if e_total_b == 0 {
            0.0
        } else {
            e_hit_b as f64 * 100.0 / e_total_b as f64
        },
    }
}

fn score_logits_nll(logits: &[f32], target: u32) -> (f64, u32, Vec<u32>, bool, bool) {
    let mut max_v = f64::NEG_INFINITY;
    for &v in logits {
        let vf = f64::from(v);
        if vf > max_v {
            max_v = vf;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += (f64::from(v) - max_v).exp();
    }
    let log_z = max_v + sum_exp.ln();
    let target_logit = f64::from(logits[target as usize]);
    let nll = -(target_logit - log_z);

    // Top-5 descending by (value, lower index tie-break)
    let mut top5: Vec<(usize, f32)> = Vec::with_capacity(6);
    for (idx, &v) in logits.iter().enumerate() {
        if top5.len() < 5 || v > top5.last().unwrap().1 {
            top5.push((idx, v));
            top5.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if top5.len() > 5 {
                top5.pop();
            }
        }
    }
    let top5_ids: Vec<u32> = top5.iter().map(|&(i, _)| i as u32).collect();
    let top1 = top5_ids[0];
    let hit1 = top1 == target;
    let hit5 = top5_ids.contains(&target);
    (nll, top1, top5_ids, hit1, hit5)
}

#[allow(clippy::too_many_arguments)]
fn run_eval_corpus(
    model_path: PathBuf,
    snapshot_dir: Option<PathBuf>,
    cpu_mode: CpuExecutionMode,
    threads: ThreadCount,
    residency_cfg: WeightResidencyConfig,
    max_context: Option<usize>,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Read;
    let mut stdin_buf = String::new();
    std::io::stdin().read_to_string(&mut stdin_buf)?;
    let batch: CorpusBatchInput = serde_json::from_str(&stdin_buf)?;

    let t_load = Instant::now();
    let mut reader =
        RifReader::open_with_limits(&model_path, Limits::default(), snapshot_dir.as_deref())?;
    let load_s = t_load.elapsed().as_secs_f64();

    let t_prep = Instant::now();
    let tokenizer = Tokenizer::from_rif(&mut reader)?;
    let max_weight_bytes = residency_cfg
        .weight_memory_budget
        .unwrap_or(CpuReferenceConfig::default().max_weight_bytes)
        .max(CpuReferenceConfig::default().max_weight_bytes);
    let backend = CpuBackend::try_with_config(
        CpuBackendConfig {
            max_weight_bytes,
            ..CpuBackendConfig::default()
        }
        .with_mode(cpu_mode)
        .with_thread_count(threads),
    )?;
    let model = DecoderModel::load_from_reader_with_residency(reader, &residency_cfg, backend)?;
    let prepare_s = t_prep.elapsed().as_secs_f64();

    let mut needed_ctx = 64usize;
    let mut resolved_cases = Vec::with_capacity(batch.cases.len());
    for c in batch.cases {
        let ids = if let Some(tids) = c.token_ids {
            tids
        } else if let Some(ref text) = c.prompt {
            tokenizer.encode(text, false)?
        } else {
            return Err(format!("case {:?} requires prompt or token_ids", c.id).into());
        };
        needed_ctx = needed_ctx.max(ids.len() + c.gen_tokens + 4);
        resolved_cases.push((
            c.id,
            c.category,
            ids,
            c.gen_tokens,
            c.compute_nll,
            c.record_routing,
            c.reset_residency_before,
        ));
    }
    let eff_ctx = max_context
        .unwrap_or(needed_ctx)
        .min(model.effective_max_context())
        .max(needed_ctx.min(model.effective_max_context()));
    let mut cache = model.create_kv_cache(
        Some(eff_ctx),
        KvCacheConfig::default().with_initial_capacity(eff_ctx.min(1024)),
    )?;

    let mut case_results = Vec::with_capacity(resolved_cases.len());
    let mut total_nll_sum = 0.0f64;
    let mut total_nll_tokens = 0usize;
    let mut total_top1_hits = 0usize;
    let mut total_top5_hits = 0usize;

    for (id, category, pids, gen_tokens, compute_nll, record_routing, reset_residency_before) in
        resolved_cases
    {
        if reset_residency_before {
            model.reset_residency_counters();
            model.reset_moe_stats();
        }
        cache.reset();
        let mut sampler = Sampler::new(SamplingConfig::greedy())?;
        let mut routing_layers: Vec<Vec<Vec<usize>>> = Vec::new();
        let mut min_margin: Option<f32> = None;
        let mut nll_sum = 0.0f64;
        let mut nll_tokens = 0usize;
        let mut top1_hits = 0usize;
        let mut top5_hits = 0usize;
        let mut teacher_top1_ids = Vec::new();
        let mut teacher_top5_ids = Vec::new();

        let update_margin = |trace: &engine_models::LayerRoutingTrace, mm: &mut Option<f32>| {
            let e = trace.expert_count;
            let k = trace.experts_per_token;
            if k < e {
                for tok in 0..trace.num_tokens {
                    let row = &trace.routing_probs[tok * e..(tok + 1) * e];
                    let mut sorted: Vec<f32> = row.to_vec();
                    sorted.sort_by(|a, b| b.total_cmp(a));
                    let margin = sorted[k - 1] - sorted[k];
                    *mm = Some(match *mm {
                        Some(prev) => prev.min(margin),
                        None => margin,
                    });
                }
            }
        };

        let r_before_pre = model.residency_stats();
        let t_pre = Instant::now();
        let mut last_logits = if compute_nll && pids.len() >= 2 {
            // Step-by-step teacher-forced evaluation using exact cached prefill(tok0) + decode(tok1..n-1).
            let mut logits = if record_routing {
                model.prefill_observed_routing(&pids[..1], &mut cache, |tr| {
                    update_margin(&tr, &mut min_margin);
                    if tr.layer_index >= routing_layers.len() {
                        routing_layers.resize_with(tr.layer_index + 1, Vec::new);
                    }
                    routing_layers[tr.layer_index].extend(tr.selected_experts);
                })?
            } else {
                model.prefill(&pids[..1], &mut cache)?
            };
            for &target in pids.iter().skip(1) {
                let (nll, t1, t5, h1, h5) = score_logits_nll(&logits, target);
                nll_sum += nll;
                nll_tokens += 1;
                if h1 {
                    top1_hits += 1;
                }
                if h5 {
                    top5_hits += 1;
                }
                teacher_top1_ids.push(t1);
                teacher_top5_ids.push(t5);
                logits = if record_routing {
                    model.decode_token_observed_routing(target, &mut cache, |tr| {
                        update_margin(&tr, &mut min_margin);
                        if tr.layer_index >= routing_layers.len() {
                            routing_layers.resize_with(tr.layer_index + 1, Vec::new);
                        }
                        routing_layers[tr.layer_index].extend(tr.selected_experts);
                    })?
                } else {
                    model.decode_token(target, &mut cache)?
                };
            }
            logits
        } else if record_routing {
            model.prefill_observed_routing(&pids, &mut cache, |tr| {
                update_margin(&tr, &mut min_margin);
                if tr.layer_index >= routing_layers.len() {
                    routing_layers.resize_with(tr.layer_index + 1, Vec::new);
                }
                routing_layers[tr.layer_index].extend(tr.selected_experts);
            })?
        } else {
            model.prefill(&pids, &mut cache)?
        };
        let pre_s = t_pre.elapsed().as_secs_f64();
        let r_after_pre = model.residency_stats();

        let mut seq = pids.clone();
        let mut gen_ids = Vec::with_capacity(gen_tokens);
        let r_before_dec = model.residency_stats();
        let t_dec = Instant::now();
        if gen_tokens > 0 {
            let mut next = sampler.sample(&last_logits, &seq)?;
            seq.push(next);
            gen_ids.push(next);
            for _ in 1..gen_tokens {
                last_logits = if record_routing {
                    model.decode_token_observed_routing(next, &mut cache, |tr| {
                        update_margin(&tr, &mut min_margin);
                        if tr.layer_index >= routing_layers.len() {
                            routing_layers.resize_with(tr.layer_index + 1, Vec::new);
                        }
                        routing_layers[tr.layer_index].extend(tr.selected_experts);
                    })?
                } else {
                    model.decode_token(next, &mut cache)?
                };
                next = sampler.sample(&last_logits, &seq)?;
                seq.push(next);
                gen_ids.push(next);
            }
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let r_after_dec = model.residency_stats();

        total_nll_sum += nll_sum;
        total_nll_tokens += nll_tokens;
        total_top1_hits += top1_hits;
        total_top5_hits += top5_hits;

        let generated_text = tokenizer.decode(&gen_ids, true).unwrap_or_default();
        let pre_delta = residency_delta(&r_before_pre, &r_after_pre);
        let dec_delta = residency_delta(&r_before_dec, &r_after_dec);
        let dec_steps = gen_ids.len().saturating_sub(1);
        let snap = ResidencyReportJson::from_stats(
            &r_after_dec,
            pre_delta.user_space_bytes_read,
            dec_delta.user_space_bytes_read,
            dec_delta.expert_storage_bytes_read,
            dec_steps,
        );
        case_results.push(CorpusCaseResult {
            id,
            category,
            prompt_len: pids.len(),
            gen_tokens: gen_ids.len(),
            prompt_token_ids: pids,
            generated_token_ids: gen_ids,
            generated_text,
            prefill_ms: pre_s * 1000.0,
            decode_ms: dec_s * 1000.0,
            prefill_tok_per_s: if pre_s > 0.0 {
                seq.len().saturating_sub(gen_tokens) as f64 / pre_s
            } else {
                0.0
            },
            decode_tok_per_s: if gen_tokens > 1 && dec_s > 0.0 {
                (gen_tokens - 1) as f64 / dec_s
            } else {
                0.0
            },
            nll_sum: (nll_tokens > 0).then_some(nll_sum),
            nll_tokens,
            mean_nll: (nll_tokens > 0).then_some(nll_sum / nll_tokens as f64),
            perplexity: (nll_tokens > 0).then_some((nll_sum / nll_tokens as f64).exp()),
            top1_hits,
            top5_hits,
            teacher_top1_ids,
            teacher_top5_ids,
            routing_selected_experts: routing_layers,
            routing_min_margin: min_margin,
            prefill_residency_delta: Some(pre_delta),
            decode_residency_delta: Some(dec_delta),
            residency_snapshot: snap,
        });
    }

    let final_stats = model.residency_stats();
    let total_pre_read: u64 = case_results
        .iter()
        .filter_map(|c| c.prefill_residency_delta.as_ref())
        .map(|d| d.user_space_bytes_read)
        .sum();
    let total_dec_read: u64 = case_results
        .iter()
        .filter_map(|c| c.decode_residency_delta.as_ref())
        .map(|d| d.user_space_bytes_read)
        .sum();
    let total_dec_exp_read: u64 = case_results
        .iter()
        .filter_map(|c| c.decode_residency_delta.as_ref())
        .map(|d| d.expert_storage_bytes_read)
        .sum();
    let total_dec_steps: usize = case_results
        .iter()
        .map(|c| c.gen_tokens.saturating_sub(1))
        .sum();
    let report = CorpusBatchReport {
        model_path: model_path.display().to_string(),
        residency_policy: final_stats.selected_policy.to_string(),
        hybrid_cache_policy: final_stats.hybrid_cache_policy.to_string(),
        configured_budget_bytes: final_stats.configured_budget_bytes,
        unique_weight_bytes: model.unique_weight_bytes(),
        load_s,
        prepare_s,
        total_nll_sum,
        total_nll_tokens,
        aggregate_mean_nll: (total_nll_tokens > 0)
            .then_some(total_nll_sum / total_nll_tokens as f64),
        aggregate_perplexity: (total_nll_tokens > 0)
            .then_some((total_nll_sum / total_nll_tokens as f64).exp()),
        aggregate_top1_acc: (total_nll_tokens > 0)
            .then_some(total_top1_hits as f64 / total_nll_tokens as f64),
        aggregate_top5_acc: (total_nll_tokens > 0)
            .then_some(total_top5_hits as f64 / total_nll_tokens as f64),
        cases: case_results,
        final_residency: ResidencyReportJson::from_stats(
            &final_stats,
            total_pre_read,
            total_dec_read,
            total_dec_exp_read,
            total_dec_steps,
        ),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[derive(Serialize)]
struct MoeGroupingRow {
    prompt_len: usize,
    per_token_ms: f64,
    grouped_ms: f64,
    speedup: f64,
    per_token_tok_per_s: f64,
    grouped_tok_per_s: f64,
    max_abs_err: f64,
    cosine_sim: f64,
    top1_match: bool,
    moe_grouped_stats: Option<MoeStatsJson>,
}

#[derive(Serialize)]
struct MoeGroupingReport {
    model_path: String,
    cpu_mode: String,
    active_tier: String,
    threads: usize,
    residency_policy: String,
    rows: Vec<MoeGroupingRow>,
}

#[allow(clippy::too_many_arguments)]
fn run_bench_moe_grouping(
    model_path: PathBuf,
    snapshot_dir: Option<PathBuf>,
    prompt_text: Option<String>,
    prompt_ids_override: Option<Vec<u32>>,
    prompt_len: usize,
    cpu_mode: CpuExecutionMode,
    threads: ThreadCount,
    residency_cfg: WeightResidencyConfig,
    reps: usize,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut reader =
        RifReader::open_with_limits(&model_path, Limits::default(), snapshot_dir.as_deref())?;
    let tokenizer = Tokenizer::from_rif(&mut reader)?;
    let max_weight_bytes = residency_cfg.weight_memory_budget.unwrap_or(16 << 30);
    let backend = CpuBackend::try_with_config(
        CpuBackendConfig {
            max_weight_bytes,
            ..CpuBackendConfig::default()
        }
        .with_mode(cpu_mode)
        .with_thread_count(threads),
    )?;
    let model = DecoderModel::load_from_reader_with_residency(reader, &residency_cfg, backend)?;
    let (pids, _) = build_prompt_ids(
        &tokenizer,
        prompt_text.as_deref(),
        prompt_ids_override.as_deref(),
        prompt_len,
    )?;

    let reps = reps.max(1);
    let mut per_tok_samples = Vec::with_capacity(reps);
    let mut grouped_samples = Vec::with_capacity(reps);
    let mut per_tok_logits = Vec::new();
    let mut grouped_logits = Vec::new();

    for _ in 0..reps {
        model.reset_moe_stats();
        let t0 = Instant::now();
        per_tok_logits = model.forward_moe_per_token_last_logits(&pids)?;
        per_tok_samples.push(t0.elapsed().as_secs_f64() * 1000.0);

        model.reset_moe_stats();
        let t1 = Instant::now();
        grouped_logits = model.forward_last_logits(&pids)?;
        grouped_samples.push(t1.elapsed().as_secs_f64() * 1000.0);
    }
    let moe_grouped_stats = model.moe_stats().map(MoeStatsJson::from);
    let (max_abs, _mean_abs, cos, top1, _) = logit_metrics(&per_tok_logits, &grouped_logits);
    let pt_ms = median(&mut per_tok_samples);
    let grp_ms = median(&mut grouped_samples);
    let krep = model.backend().kernel_report();
    let row = MoeGroupingRow {
        prompt_len: pids.len(),
        per_token_ms: pt_ms,
        grouped_ms: grp_ms,
        speedup: pt_ms / grp_ms.max(1e-9),
        per_token_tok_per_s: pids.len() as f64 / (pt_ms / 1000.0).max(1e-9),
        grouped_tok_per_s: pids.len() as f64 / (grp_ms / 1000.0).max(1e-9),
        max_abs_err: max_abs,
        cosine_sim: cos,
        top1_match: top1,
        moe_grouped_stats,
    };
    let report = MoeGroupingReport {
        model_path: model_path.display().to_string(),
        cpu_mode: krep.execution_mode.as_str().into(),
        active_tier: krep.active_tier.as_str().into(),
        threads: krep.worker_count,
        residency_policy: model.residency_policy().as_str().into(),
        rows: vec![row],
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        let r = &report.rows[0];
        println!(
            "moe_grouping len={} per_tok={:.2}ms grouped={:.2}ms speedup={:.2}x max_abs={:.2e} top1={}",
            r.prompt_len, r.per_token_ms, r.grouped_ms, r.speedup, r.max_abs_err, r.top1_match
        );
    }
    Ok(())
}

#[derive(Serialize)]
struct SyntheticRoutingDistRow {
    distribution: String,
    encoding: String,
    tokens: usize,
    expert_count: usize,
    top_k: usize,
    active_experts: usize,
    min_batch: usize,
    max_batch: usize,
    topk_ms: f64,
    dispatch_ms: f64,
    compute_ms: f64,
    aggregation_ms: f64,
    total_ms: f64,
    per_token_total_ms: f64,
    grouping_speedup: f64,
}

#[derive(Serialize)]
struct SyntheticRoutingDistReport {
    note: String,
    active_tier: String,
    threads: usize,
    hidden_size: usize,
    expert_intermediate_size: usize,
    rows: Vec<SyntheticRoutingDistRow>,
}

fn run_bench_moe_routing_dist(
    threads: ThreadCount,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Synthetic Dhir-5B single-layer geometry (H=2560, I=1536, E=12, k=2, M=32)
    // kept strictly separate from real trained-model routing traces.
    let hidden = 2560usize;
    let inter = 1536usize;
    let expert_count = 12usize;
    let top_k = 2usize;
    let seq_len = 32usize;
    let moe_cfg = MoeConfig {
        expert_count,
        experts_per_token: top_k,
        expert_intermediate_size: inter,
        routing: RoutingConfig {
            function: RouterScoreFunction::Softmax,
            selection: TopKSelectionOrder::AfterScoring,
            normalize_topk_weights: true,
            scale: 1.0,
            router_bias: false,
        },
    };
    let backend = CpuBackend::try_with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_thread_count(threads),
    )?;
    let krep = backend.kernel_report();
    let x = CpuTensor::from_vec(
        vec![seq_len, hidden],
        (0..seq_len * hidden)
            .map(|i| ((i % 37) as f32 - 18.0) * 0.03)
            .collect(),
    )?;

    // Build synthetic router logits producing each required Workload H distribution.
    let build_logits = |kind: &str| -> Vec<f32> {
        let mut logits = vec![-10.0f32; seq_len * expert_count];
        for t in 0..seq_len {
            let (e0, e1) = match kind {
                "concentrated" | "repeated" => (0, 1),
                "uniform" | "balanced" => ((t * 2) % expert_count, (t * 2 + 1) % expert_count),
                "changing" => (t % expert_count, (t + 5) % expert_count),
                "imbalanced" => {
                    if t < 24 {
                        (0, 1)
                    } else {
                        ((t - 22) % expert_count, (t - 21) % expert_count)
                    }
                }
                _ => unreachable!(),
            };
            logits[t * expert_count + e0] = 6.0;
            logits[t * expert_count + e1] = 4.5;
        }
        logits
    };

    let mut rows = Vec::new();
    for enc_label in ["Q4_K", "Q8_0"] {
        let block_enc = if enc_label == "Q4_K" {
            BlockEncoding::Q4_K
        } else {
            BlockEncoding::Q8_0
        };
        let mut experts = Vec::with_capacity(expert_count);
        for e in 0..expert_count {
            let g_raw = make_packed(block_enc, (inter * hidden) / block_enc.block_elements());
            let u_raw = make_packed(block_enc, (inter * hidden) / block_enc.block_elements());
            let d_raw = make_packed(block_enc, (hidden * inter) / block_enc.block_elements());
            let _ = e;
            experts.push((
                backend.upload_quantized_weight(block_enc, vec![inter, hidden], g_raw)?,
                backend.upload_quantized_weight(block_enc, vec![inter, hidden], u_raw)?,
                backend.upload_quantized_weight(block_enc, vec![hidden, inter], d_raw)?,
            ));
        }

        for dist in [
            "concentrated",
            "uniform",
            "repeated",
            "changing",
            "balanced",
            "imbalanced",
        ] {
            let logits = build_logits(dist);
            let t_topk = Instant::now();
            let (plan, _) = compute_routing_plan(&logits, seq_len, &moe_cfg, false)?;
            let topk_ms = t_topk.elapsed().as_secs_f64() * 1000.0;

            let min_b = plan
                .active_batches
                .iter()
                .map(|b| b.token_indices.len())
                .min()
                .unwrap_or(0);
            let max_b = plan
                .active_batches
                .iter()
                .map(|b| b.token_indices.len())
                .max()
                .unwrap_or(0);

            let mut disp_samples = Vec::new();
            let mut comp_samples = Vec::new();
            let mut agg_samples = Vec::new();
            let mut tot_samples = Vec::new();
            for _ in 0..3 {
                let mut accum = backend.zeros(vec![seq_len, hidden])?;
                let mut d_ns = 0u64;
                let mut c_ns = 0u64;
                let mut a_ns = 0u64;
                let t_all = Instant::now();
                for batch in &plan.active_batches {
                    let (ref gw, ref uw, ref dw) = experts[batch.expert_id];
                    let td = Instant::now();
                    let xin = backend.gather_rows(&x, &batch.token_indices)?;
                    d_ns += td.elapsed().as_nanos() as u64;

                    let tc = Instant::now();
                    let mut gu = backend.linear_grouped(
                        &xin,
                        &[
                            LinearProjection::new(gw, None),
                            LinearProjection::new(uw, None),
                        ],
                    )?;
                    let up = gu.pop().unwrap();
                    let gate = gu.pop().unwrap();
                    let act = backend.swiglu(&gate, &up)?;
                    let out = backend.linear(&act, dw, None)?;
                    c_ns += tc.elapsed().as_nanos() as u64;

                    let ta = Instant::now();
                    backend.scatter_add_weighted_rows(
                        &mut accum,
                        &out,
                        &batch.token_indices,
                        &batch.weights,
                    )?;
                    a_ns += ta.elapsed().as_nanos() as u64;
                }
                tot_samples.push(t_all.elapsed().as_secs_f64() * 1000.0);
                disp_samples.push(d_ns as f64 / 1e6);
                comp_samples.push(c_ns as f64 / 1e6);
                agg_samples.push(a_ns as f64 / 1e6);
                black_box(accum);
            }

            // Per-token baseline for identical synthetic route assignments.
            let mut pt_samples = Vec::new();
            for _ in 0..2 {
                let mut accum = backend.zeros(vec![seq_len, hidden])?;
                let t_pt = Instant::now();
                for tok in 0..seq_len {
                    let xin = backend.gather_rows(&x, &[tok])?;
                    for (&eid, &w) in plan.selected_experts[tok]
                        .iter()
                        .zip(plan.selected_weights[tok].iter())
                    {
                        let (ref gw, ref uw, ref dw) = experts[eid];
                        let mut gu = backend.linear_grouped(
                            &xin,
                            &[
                                LinearProjection::new(gw, None),
                                LinearProjection::new(uw, None),
                            ],
                        )?;
                        let up = gu.pop().unwrap();
                        let gate = gu.pop().unwrap();
                        let act = backend.swiglu(&gate, &up)?;
                        let out = backend.linear(&act, dw, None)?;
                        backend.scatter_add_weighted_rows(&mut accum, &out, &[tok], &[w])?;
                    }
                }
                pt_samples.push(t_pt.elapsed().as_secs_f64() * 1000.0);
                black_box(accum);
            }

            let tot_ms = median(&mut tot_samples);
            let pt_ms = median(&mut pt_samples);
            rows.push(SyntheticRoutingDistRow {
                distribution: dist.into(),
                encoding: enc_label.into(),
                tokens: seq_len,
                expert_count,
                top_k,
                active_experts: plan.active_expert_count(),
                min_batch: min_b,
                max_batch: max_b,
                topk_ms,
                dispatch_ms: median(&mut disp_samples),
                compute_ms: median(&mut comp_samples),
                aggregation_ms: median(&mut agg_samples),
                total_ms: tot_ms,
                per_token_total_ms: pt_ms,
                grouping_speedup: pt_ms / tot_ms.max(1e-9),
            });
        }
    }

    let report = SyntheticRoutingDistReport {
        note: "Synthetic routing distributions (Workload H), separate from trained-model routing"
            .into(),
        active_tier: krep.active_tier.as_str().into(),
        threads: krep.worker_count,
        hidden_size: hidden,
        expert_intermediate_size: inter,
        rows,
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        for r in &report.rows {
            println!(
                "{:<13} {:<4} active={:>2} batch=[{},{}] grouped={:>6.2}ms per_tok={:>6.2}ms ({:.2}x)",
                r.distribution, r.encoding, r.active_experts, r.min_batch, r.max_batch,
                r.total_ms, r.per_token_total_ms, r.grouping_speedup
            );
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(subcmd) = args.first().map(String::as_str) else {
        return Err(
            "expected subcommand: hardware | micro | threading | bench-elementwise | bench-attention | bench-dhir-attention | bench-kvcache | bench-grouped | bench-moe-grouping | bench-moe-routing-dist | e2e | overhead | verify | stability"
                .into(),
        );
    };
    let mut json = false;
    let mut model_path: Option<PathBuf> = None;
    let mut snapshot_dir: Option<PathBuf> = None;
    let mut prompt_text: Option<String> = None;
    let mut prompt_ids_override: Option<Vec<u32>> = None;
    let mut prompt_len = 32usize;
    let mut gen_tokens = 16usize;
    let mut max_context: Option<usize> = None;
    let mut cpu_mode = CpuExecutionMode::Auto;
    let mut threads = ThreadCount::Auto;
    let mut prefill_threads: Option<usize> = None;
    let mut decode_threads: Option<usize> = None;
    let mut kv_layout = CpuKvCacheLayout::HeadMajor;
    let mut attn_algo = CpuAttentionAlgorithm::Auto;
    let mut attn_tile = DEFAULT_ATTENTION_TILE_SIZE;
    let mut grouped_proj = true;
    let mut weight_residency = WeightResidencyPolicy::Resident;
    let mut weight_memory_budget: Option<u64> = None;
    let mut weight_prefetch_depth: Option<usize> = None;
    let mut hybrid_cache_policy = HybridCachePolicy::StablePinned;
    let mut vocab_streaming_mode: Option<VocabStreamingMode> = None;
    let mut range_embedding: Option<bool> = None;
    let mut io_buffer_bytes: Option<usize> = None;
    let mut uncached = false;
    let mut profile_mode = String::from("operator");
    let mut sampling_mode = String::from("greedy");
    let mut iters = 3usize;
    let mut warmup_runs = 0usize;
    let mut reps = 1usize;
    let mut requests_count = 6usize;
    let mut load_only = false;
    let mut skip_scalar = false;
    let mut eval_tokens = 64usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json = true,
            "--cpu-mode" => {
                i += 1;
                cpu_mode = CpuExecutionMode::parse_str(&args[i])
                    .ok_or_else(|| format!("unknown --cpu-mode {:?}", args[i]))?;
            }
            "--threads" => {
                i += 1;
                threads = ThreadCount::parse_str(&args[i])
                    .ok_or_else(|| format!("invalid --threads {:?}", args[i]))?;
            }
            "--threads-prefill" => {
                i += 1;
                prefill_threads = Some(args[i].parse()?);
            }
            "--threads-decode" => {
                i += 1;
                decode_threads = Some(args[i].parse()?);
            }
            "--kv-layout" => {
                i += 1;
                kv_layout = CpuKvCacheLayout::parse_str(&args[i])
                    .ok_or_else(|| format!("unknown --kv-layout {:?}", args[i]))?;
            }
            "--attn-algo" => {
                i += 1;
                attn_algo = CpuAttentionAlgorithm::parse_str(&args[i])
                    .ok_or_else(|| format!("unknown --attn-algo {:?}", args[i]))?;
            }
            "--attn-tile" => {
                i += 1;
                attn_tile = args[i].parse()?;
            }
            "--grouped-proj" => {
                i += 1;
                grouped_proj = match args[i].as_str() {
                    "on" | "true" | "1" => true,
                    "off" | "false" | "0" => false,
                    other => return Err(format!("unknown --grouped-proj {other:?}").into()),
                };
            }
            "--weight-residency" => {
                i += 1;
                weight_residency = WeightResidencyPolicy::parse_str(&args[i])
                    .ok_or_else(|| format!("unknown --weight-residency {:?}", args[i]))?;
            }
            "--weight-memory-budget" | "--max-weight-bytes" => {
                i += 1;
                weight_memory_budget = Some(args[i].parse()?);
            }
            "--weight-prefetch-depth" => {
                i += 1;
                weight_prefetch_depth = Some(args[i].parse()?);
            }
            "--hybrid-cache-policy" => {
                i += 1;
                hybrid_cache_policy = HybridCachePolicy::parse_str(&args[i])
                    .ok_or_else(|| format!("unknown --hybrid-cache-policy {:?}", args[i]))?;
            }
            "--vocab-streaming" => {
                i += 1;
                vocab_streaming_mode = Some(match args[i].as_str() {
                    "auto" => VocabStreamingMode::Auto,
                    "full" => VocabStreamingMode::FullTensorOnly,
                    "tiled" => VocabStreamingMode::ForceTiled,
                    other => return Err(format!("unknown --vocab-streaming {other:?}").into()),
                });
            }
            "--range-embedding" => {
                i += 1;
                range_embedding = Some(match args[i].as_str() {
                    "on" | "true" | "1" => true,
                    "off" | "false" | "0" => false,
                    other => return Err(format!("unknown --range-embedding {other:?}").into()),
                });
            }
            "--io-buffer-bytes" => {
                i += 1;
                io_buffer_bytes = Some(args[i].parse()?);
            }
            "--model" => {
                i += 1;
                model_path = Some(PathBuf::from(&args[i]));
            }
            "--snapshot-dir" => {
                i += 1;
                snapshot_dir = Some(PathBuf::from(&args[i]));
            }
            "--prompt" => {
                i += 1;
                prompt_text = Some(args[i].clone());
            }
            "--prompt-ids" => {
                i += 1;
                let parsed: Vec<u32> = args[i]
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse::<u32>())
                    .collect::<Result<Vec<_>, _>>()?;
                prompt_ids_override = Some(parsed);
            }
            "--uncached" => uncached = true,
            "--requests" => {
                i += 1;
                requests_count = args[i].parse()?;
            }
            "--prompt-len" => {
                i += 1;
                prompt_len = args[i].parse()?;
            }
            "--gen-tokens" => {
                i += 1;
                gen_tokens = args[i].parse()?;
            }
            "--max-context" => {
                i += 1;
                max_context = Some(args[i].parse()?);
            }
            "--profile" => {
                i += 1;
                profile_mode = args[i].clone();
            }
            "--sampling" => {
                i += 1;
                sampling_mode = args[i].clone();
            }
            "--iters" => {
                i += 1;
                iters = args[i].parse()?;
            }
            "--warmup" => {
                i += 1;
                warmup_runs = args[i].parse()?;
            }
            "--reps" => {
                i += 1;
                reps = args[i].parse()?;
            }
            "--load-only" => load_only = true,
            "--skip-scalar" => skip_scalar = true,
            "--eval-tokens" => {
                i += 1;
                eval_tokens = args[i].parse()?;
            }
            other => return Err(format!("unexpected option {other:?}").into()),
        }
        i += 1;
    }

    match subcmd {
        "hardware" => run_hardware(json),
        "micro" => run_micro(cpu_mode, threads, json),
        "threading" => run_threading(json),
        "bench-elementwise" => run_bench_elementwise(json),
        "bench-attention" => run_bench_attention(json, false),
        "bench-dhir-attention" => run_bench_attention(json, true),
        "bench-kvcache" => run_bench_kvcache(json),
        "bench-grouped" => run_bench_grouped(json),
        "bench-moe-routing-dist" => run_bench_moe_routing_dist(threads, json),
        "bench-moe-grouping" => {
            let mut residency_cfg = match weight_residency {
                WeightResidencyPolicy::Resident => WeightResidencyConfig::resident(),
                WeightResidencyPolicy::Mapped => WeightResidencyConfig::mapped(),
                WeightResidencyPolicy::Streaming => {
                    WeightResidencyConfig::streaming(weight_memory_budget.unwrap_or(1 << 30))
                }
                WeightResidencyPolicy::Hybrid => {
                    WeightResidencyConfig::hybrid(weight_memory_budget.unwrap_or(2 << 30))
                        .with_hybrid_cache_policy(hybrid_cache_policy)
                }
            };
            if let Some(budget) = weight_memory_budget {
                residency_cfg = residency_cfg.with_budget(budget);
            }
            if let Some(depth) = weight_prefetch_depth {
                residency_cfg = residency_cfg.with_prefetch_depth(depth);
            }
            run_bench_moe_grouping(
                model_path.ok_or("missing --model")?,
                snapshot_dir,
                prompt_text,
                prompt_ids_override,
                prompt_len,
                cpu_mode,
                threads,
                residency_cfg,
                reps,
                json,
            )
        }
        "e2e" => {
            let mut residency_cfg = match weight_residency {
                WeightResidencyPolicy::Resident => WeightResidencyConfig::resident(),
                WeightResidencyPolicy::Mapped => WeightResidencyConfig::mapped(),
                WeightResidencyPolicy::Streaming => {
                    WeightResidencyConfig::streaming(weight_memory_budget.unwrap_or(1 << 30))
                }
                WeightResidencyPolicy::Hybrid => {
                    WeightResidencyConfig::hybrid(weight_memory_budget.unwrap_or(2 << 30))
                        .with_hybrid_cache_policy(hybrid_cache_policy)
                }
            };
            if let Some(budget) = weight_memory_budget {
                residency_cfg = residency_cfg.with_budget(budget);
            }
            if let Some(depth) = weight_prefetch_depth {
                residency_cfg = residency_cfg.with_prefetch_depth(depth);
            }
            if let Some(vs) = vocab_streaming_mode {
                residency_cfg = residency_cfg.with_vocab_streaming_mode(vs);
            }
            if let Some(re) = range_embedding {
                residency_cfg = residency_cfg.with_range_embedding_lookup(re);
            }
            if let Some(io_b) = io_buffer_bytes {
                residency_cfg = residency_cfg.with_io_buffer_bytes(io_b);
            }
            run_e2e(
                model_path.ok_or("missing --model")?,
                snapshot_dir,
                prompt_text,
                prompt_ids_override,
                prompt_len,
                gen_tokens,
                max_context,
                cpu_mode,
                threads,
                prefill_threads,
                decode_threads,
                kv_layout,
                attn_algo,
                attn_tile,
                grouped_proj,
                residency_cfg,
                uncached,
                profile_mode,
                sampling_mode,
                warmup_runs,
                reps,
                load_only,
                json,
            )
        }
        "stability" => {
            let mut residency_cfg = match weight_residency {
                WeightResidencyPolicy::Resident => WeightResidencyConfig::resident(),
                WeightResidencyPolicy::Mapped => WeightResidencyConfig::mapped(),
                WeightResidencyPolicy::Streaming => {
                    WeightResidencyConfig::streaming(weight_memory_budget.unwrap_or(1 << 30))
                }
                WeightResidencyPolicy::Hybrid => {
                    WeightResidencyConfig::hybrid(weight_memory_budget.unwrap_or(2 << 30))
                        .with_hybrid_cache_policy(hybrid_cache_policy)
                }
            };
            if let Some(budget) = weight_memory_budget {
                residency_cfg = residency_cfg.with_budget(budget);
            }
            if let Some(depth) = weight_prefetch_depth {
                residency_cfg = residency_cfg.with_prefetch_depth(depth);
            }
            run_stability(
                model_path.ok_or("missing --model")?,
                snapshot_dir,
                prompt_len,
                gen_tokens,
                requests_count,
                threads,
                residency_cfg,
                json,
            )
        }
        "eval-corpus" => {
            let mut residency_cfg = match weight_residency {
                WeightResidencyPolicy::Resident => WeightResidencyConfig::resident(),
                WeightResidencyPolicy::Mapped => WeightResidencyConfig::mapped(),
                WeightResidencyPolicy::Streaming => {
                    WeightResidencyConfig::streaming(weight_memory_budget.unwrap_or(1 << 30))
                }
                WeightResidencyPolicy::Hybrid => {
                    WeightResidencyConfig::hybrid(weight_memory_budget.unwrap_or(2 << 30))
                        .with_hybrid_cache_policy(hybrid_cache_policy)
                }
            };
            if let Some(budget) = weight_memory_budget {
                residency_cfg = residency_cfg.with_budget(budget);
            }
            if let Some(depth) = weight_prefetch_depth {
                residency_cfg = residency_cfg.with_prefetch_depth(depth);
            }
            if let Some(vs) = vocab_streaming_mode {
                residency_cfg = residency_cfg.with_vocab_streaming_mode(vs);
            }
            if let Some(re) = range_embedding {
                residency_cfg = residency_cfg.with_range_embedding_lookup(re);
            }
            if let Some(io_b) = io_buffer_bytes {
                residency_cfg = residency_cfg.with_io_buffer_bytes(io_b);
            }
            run_eval_corpus(
                model_path.ok_or("missing --model")?,
                snapshot_dir,
                cpu_mode,
                threads,
                residency_cfg,
                max_context,
            )
        }
        "overhead" => run_overhead(
            model_path.ok_or("missing --model")?,
            snapshot_dir,
            prompt_len,
            gen_tokens,
            cpu_mode,
            threads,
            iters,
            json,
        ),
        "bench-5e-micro" => run_bench_5e_micro(threads, json),
        "qualify-5e-accuracy" => {
            let mut residency_cfg = match weight_residency {
                WeightResidencyPolicy::Resident => WeightResidencyConfig::resident(),
                WeightResidencyPolicy::Mapped => WeightResidencyConfig::mapped(),
                WeightResidencyPolicy::Streaming => {
                    WeightResidencyConfig::streaming(weight_memory_budget.unwrap_or(1 << 30))
                }
                WeightResidencyPolicy::Hybrid => {
                    WeightResidencyConfig::hybrid(weight_memory_budget.unwrap_or(2 << 30))
                        .with_hybrid_cache_policy(hybrid_cache_policy)
                }
            };
            if let Some(budget) = weight_memory_budget {
                residency_cfg = residency_cfg.with_budget(budget);
            }
            if let Some(depth) = weight_prefetch_depth {
                residency_cfg = residency_cfg.with_prefetch_depth(depth);
            }
            run_qualify_5e_accuracy(
                model_path.ok_or("missing --model")?,
                snapshot_dir,
                prompt_ids_override,
                eval_tokens,
                gen_tokens,
                max_context,
                threads,
                residency_cfg,
                skip_scalar,
                json,
            )
        }
        "verify" => run_verify(
            model_path.ok_or("missing --model")?,
            snapshot_dir,
            prompt_text,
            prompt_len,
            gen_tokens,
            max_context,
            threads,
            kv_layout,
            attn_algo,
            attn_tile,
            grouped_proj,
            json,
        ),
        other => Err(format!("unknown subcommand {other:?}").into()),
    }
}

// ============================================================================
// Runtime 5E: Complete 10-Encoding Microbenchmark & Three-Way Accuracy Suite
// ============================================================================

#[derive(Serialize)]
struct Bench5eMicroRow {
    encoding: String,
    shape_label: String,
    cache_regime: String,
    m: usize,
    n: usize,
    k: usize,
    weight_bytes: usize,
    blocks_total: usize,
    threads: usize,
    scalar_us: f64,
    exact_simd_us: f64,
    int_dot_us: f64,
    scalar_ns_per_block: f64,
    exact_simd_ns_per_block: f64,
    int_dot_ns_per_block: f64,
    exact_simd_gflops: f64,
    int_dot_gflops: f64,
    exact_simd_packed_gb_s: f64,
    int_dot_packed_gb_s: f64,
    speedup_exact_vs_scalar: f64,
    speedup_int_vs_scalar: f64,
    speedup_int_vs_exact: f64,
    exact_scratch_bytes: u64,
    int_dot_temp_act_bytes: u64,
    exact_vs_scalar_max_abs: f64,
    exact_vs_scalar_rel_l2: f64,
    int_vs_intref_max_abs: f64,
    int_vs_exact_max_abs: f64,
    int_vs_exact_rel_l2: f64,
}

#[derive(Serialize)]
struct Bench5eMicroReport {
    arch: String,
    active_tier: String,
    threads: usize,
    rows: Vec<Bench5eMicroRow>,
}

fn bench_linear_us(
    backend: &CpuBackend,
    x: &CpuTensor,
    w: &engine_backend_cpu::CpuWeight,
    iters: usize,
) -> (f64, Vec<f32>) {
    let warm = backend.linear(x, w, None).unwrap();
    let out_sample = warm.as_slice().to_vec();
    black_box(&warm);
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let y = backend.linear(x, w, None).unwrap();
        black_box(y.as_slice()[0]);
        samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    (median(&mut samples), out_sample)
}

fn run_bench_5e_micro(threads: ThreadCount, json: bool) -> Result<(), Box<dyn std::error::Error>> {
    let scalar_be = CpuBackend::scalar();
    let exact_be = CpuBackend::try_with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_thread_count(threads),
    )?;
    let int_be = CpuBackend::try_with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::FastIntDotSimd)
            .with_thread_count(threads),
    )?;

    let krep = exact_be.kernel_report();
    let shapes: &[(&str, &str, usize, usize, usize, usize, usize)] = &[
        ("small_matvec", "L1/L2-cache-resident", 1, 256, 256, 15, 40),
        ("attn_decode", "L2/L3-cache-resident", 1, 1024, 1024, 5, 25),
        ("ffn_decode", "L3/DRAM-transition", 1, 4096, 1536, 3, 15),
        ("vocab_decode", "DRAM-streaming", 1, 32768, 1024, 1, 7),
        (
            "attn_prefill_m32",
            "compute-bound-cache",
            32,
            1024,
            1024,
            1,
            7,
        ),
        (
            "ffn_prefill_m32",
            "compute-bound-DRAM",
            32,
            4096,
            1536,
            1,
            5,
        ),
    ];

    let mut rows = Vec::new();
    for &enc in &BlockEncoding::ALL {
        let blk_elems = enc.block_elements();
        for &(label, regime, m, n, k, sc_iters, opt_iters) in shapes {
            let num_blocks = n * (k / blk_elems);
            let w_bytes = make_packed(enc, num_blocks);
            let weight_bytes = w_bytes.len();
            let x_vals: Vec<f32> = (0..(m * k))
                .map(|i| (((i * 37 + 13) % 1024) as f32 / 512.0 - 1.0) * 0.75)
                .collect();
            let x = CpuTensor::from_vec(vec![m, k], x_vals.clone())?;

            let w_s = scalar_be.upload_quantized_weight(enc, vec![n, k], w_bytes.clone())?;
            let w_e = exact_be.upload_quantized_weight(enc, vec![n, k], w_bytes.clone())?;
            let w_i = int_be.upload_quantized_weight(enc, vec![n, k], w_bytes.clone())?;

            exact_be.reset_temp_buffer_peak();
            int_be.reset_temp_buffer_peak();

            let (scalar_us, y_s) = bench_linear_us(&scalar_be, &x, &w_s, sc_iters);
            let (exact_us, y_e) = bench_linear_us(&exact_be, &x, &w_e, opt_iters);
            let (int_us, y_i) = bench_linear_us(&int_be, &x, &w_i, opt_iters);

            let mut exact_vs_scalar_max_abs = 0.0f64;
            let mut ex_sq_diff = 0.0f64;
            let mut sc_sq_ref = 0.0f64;
            for (&a, &b) in y_s.iter().zip(y_e.iter()) {
                let d = f64::from(b) - f64::from(a);
                exact_vs_scalar_max_abs = exact_vs_scalar_max_abs.max(d.abs());
                ex_sq_diff += d * d;
                sc_sq_ref += f64::from(a) * f64::from(a);
            }
            let exact_vs_scalar_rel_l2 = if sc_sq_ref > 0.0 {
                (ex_sq_diff / sc_sq_ref).sqrt()
            } else {
                0.0
            };

            let mut int_vs_intref_max_abs = 0.0f64;
            if m == 1 {
                let mut y_ref = vec![0.0f32; n];
                engine_backend_cpu::int_dot_ops::matvec_int_ref(
                    enc, &w_bytes, &x_vals, &mut y_ref,
                )?;
                int_vs_intref_max_abs = y_ref
                    .iter()
                    .zip(y_i.iter())
                    .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
                    .fold(0.0f64, f64::max);
            }

            let mut int_vs_exact_max_abs = 0.0f64;
            let mut sq_diff = 0.0f64;
            let mut sq_ref = 0.0f64;
            for (&e, &i_v) in y_e.iter().zip(y_i.iter()) {
                let d = f64::from(i_v) - f64::from(e);
                int_vs_exact_max_abs = int_vs_exact_max_abs.max(d.abs());
                sq_diff += d * d;
                sq_ref += f64::from(e) * f64::from(e);
            }
            let int_vs_exact_rel_l2 = if sq_ref > 0.0 {
                (sq_diff / sq_ref).sqrt()
            } else {
                0.0
            };

            let ops = 2.0 * (m as f64) * (n as f64) * (k as f64);
            let blocks_f = num_blocks as f64;
            let exact_gflops = ops / (exact_us * 1e3);
            let int_gflops = ops / (int_us * 1e3);
            let exact_gb_s = (weight_bytes as f64) / (exact_us * 1e3);
            let int_gb_s = (weight_bytes as f64) / (int_us * 1e3);

            rows.push(Bench5eMicroRow {
                encoding: enc.name().into(),
                shape_label: label.into(),
                cache_regime: regime.into(),
                m,
                n,
                k,
                weight_bytes,
                blocks_total: num_blocks,
                threads: krep.worker_count,
                scalar_us,
                exact_simd_us: exact_us,
                int_dot_us: int_us,
                scalar_ns_per_block: (scalar_us * 1e3) / blocks_f,
                exact_simd_ns_per_block: (exact_us * 1e3) / blocks_f,
                int_dot_ns_per_block: (int_us * 1e3) / blocks_f,
                exact_simd_gflops: exact_gflops,
                int_dot_gflops: int_gflops,
                exact_simd_packed_gb_s: exact_gb_s,
                int_dot_packed_gb_s: int_gb_s,
                speedup_exact_vs_scalar: scalar_us / exact_us.max(1e-9),
                speedup_int_vs_scalar: scalar_us / int_us.max(1e-9),
                speedup_int_vs_exact: exact_us / int_us.max(1e-9),
                exact_scratch_bytes: exact_be.peak_worker_scratch_bytes(),
                int_dot_temp_act_bytes: int_be.peak_temp_act_quant_bytes(),
                exact_vs_scalar_max_abs,
                exact_vs_scalar_rel_l2,
                int_vs_intref_max_abs,
                int_vs_exact_max_abs,
                int_vs_exact_rel_l2,
            });
        }
    }

    let report = Bench5eMicroReport {
        arch: krep.capabilities.arch.as_str().into(),
        active_tier: krep.active_tier.as_str().into(),
        threads: krep.worker_count,
        rows,
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        for r in &report.rows {
            println!(
                "{:<5} {:<18} m={:<2} sc={:8.1}us ex={:7.1}us ({:5.2}x) int={:7.1}us ({:5.2}x vs ex) gb/s={:5.2}/{:5.2}",
                r.encoding,
                r.shape_label,
                r.m,
                r.scalar_us,
                r.exact_simd_us,
                r.speedup_exact_vs_scalar,
                r.int_dot_us,
                r.speedup_int_vs_exact,
                r.exact_simd_packed_gb_s,
                r.int_dot_packed_gb_s,
            );
        }
    }
    Ok(())
}

#[derive(Serialize)]
struct LogitPairMetrics {
    positions_evaluated: usize,
    max_abs_err: f64,
    mean_abs_err: f64,
    rmse: f64,
    rel_l2_err: f64,
    min_cosine_sim: f64,
    mean_cosine_sim: f64,
    top1_matches: usize,
    top1_agreement_pct: f64,
    top1_mismatches_near_tie: usize,
    top5_set_overlap_mean: f64,
    top5_exact_order_matches: usize,
}

#[derive(Serialize)]
struct MoeRoutingAccuracyReport {
    total_decisions: usize,
    exact_set_matches: usize,
    exact_order_matches: usize,
    exact_set_agreement_pct: f64,
    slot_overlap_pct: f64,
    max_weight_diff: f64,
    mean_weight_diff: f64,
    mismatched_routes: usize,
    mismatched_near_tie_lt_0_05: usize,
    mismatched_near_tie_lt_0_20: usize,
    mismatched_min_margin: Option<f64>,
    mismatched_median_margin: Option<f64>,
    mismatched_max_margin: Option<f64>,
}

#[derive(Serialize)]
struct Qualify5eAccuracyReport {
    model_path: String,
    architecture_profile: String,
    is_moe: bool,
    threads: usize,
    eval_token_ids: Vec<u32>,
    eval_positions: usize,
    gen_tokens: usize,
    scalar_vs_exact: Option<LogitPairMetrics>,
    exact_vs_int_dot: LogitPairMetrics,
    scalar_nll: Option<f64>,
    scalar_ppl: Option<f64>,
    exact_nll: f64,
    exact_ppl: f64,
    int_dot_nll: f64,
    int_dot_ppl: f64,
    int_dot_relative_ppl_delta_pct: f64,
    ppl_gate_2pct_pass: bool,
    greedy_exact_tokens: Vec<u32>,
    greedy_int_dot_tokens: Vec<u32>,
    greedy_scalar_tokens: Option<Vec<u32>>,
    greedy_exact_vs_int_matched: usize,
    greedy_first_divergent_step: Option<usize>,
    moe_exact_vs_int_dot: Option<MoeRoutingAccuracyReport>,
    int_dot_kernel_report: KernelSelectionJson,
}

fn log_softmax_target_nll(logits: &[f32], target: u32) -> f64 {
    let mut max_v = f64::NEG_INFINITY;
    for &v in logits {
        let vf = f64::from(v);
        if vf > max_v {
            max_v = vf;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += (f64::from(v) - max_v).exp();
    }
    let log_z = max_v + sum_exp.ln();
    log_z - f64::from(logits[target as usize])
}

fn top_k_indices(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut best: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    for (idx, &v) in logits.iter().enumerate() {
        if best.len() < k || v > best.last().unwrap().1 {
            best.push((idx, v));
            best.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if best.len() > k {
                best.pop();
            }
        }
    }
    best
}

fn compare_logit_sequences(ref_seq: &[Vec<f32>], act_seq: &[Vec<f32>]) -> LogitPairMetrics {
    assert_eq!(ref_seq.len(), act_seq.len());
    let n_pos = ref_seq.len();
    let mut max_abs = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut sum_ref_sq = 0.0f64;
    let mut total_elems = 0usize;
    let mut min_cos = 1.0f64;
    let mut sum_cos = 0.0f64;
    let mut top1_matches = 0usize;
    let mut top1_near_tie = 0usize;
    let mut top5_overlap_sum = 0.0f64;
    let mut top5_exact_order = 0usize;

    for (r, a) in ref_seq.iter().zip(act_seq.iter()) {
        let mut dot = 0.0f64;
        let mut nr = 0.0f64;
        let mut na = 0.0f64;
        for (&rv, &av) in r.iter().zip(a.iter()) {
            let rf = f64::from(rv);
            let af = f64::from(av);
            let d = (af - rf).abs();
            max_abs = max_abs.max(d);
            sum_abs += d;
            sum_sq += d * d;
            sum_ref_sq += rf * rf;
            dot += rf * af;
            nr += rf * rf;
            na += af * af;
            total_elems += 1;
        }
        let cos = if nr > 0.0 && na > 0.0 {
            dot / (nr.sqrt() * na.sqrt())
        } else {
            1.0
        };
        min_cos = min_cos.min(cos);
        sum_cos += cos;

        let rt5 = top_k_indices(r, 5);
        let at5 = top_k_indices(a, 5);
        if rt5[0].0 == at5[0].0 {
            top1_matches += 1;
        } else if rt5.len() >= 2 && f64::from(rt5[0].1 - rt5[1].1) < 0.05 {
            top1_near_tie += 1;
        }
        let overlap = at5
            .iter()
            .filter(|(id, _)| rt5.iter().any(|(rid, _)| rid == id))
            .count();
        top5_overlap_sum += overlap as f64 / rt5.len().max(1) as f64;
        if rt5.iter().map(|p| p.0).eq(at5.iter().map(|p| p.0)) {
            top5_exact_order += 1;
        }
    }

    LogitPairMetrics {
        positions_evaluated: n_pos,
        max_abs_err: max_abs,
        mean_abs_err: sum_abs / total_elems.max(1) as f64,
        rmse: (sum_sq / total_elems.max(1) as f64).sqrt(),
        rel_l2_err: if sum_ref_sq > 0.0 {
            (sum_sq / sum_ref_sq).sqrt()
        } else {
            0.0
        },
        min_cosine_sim: min_cos,
        mean_cosine_sim: sum_cos / n_pos.max(1) as f64,
        top1_matches,
        top1_agreement_pct: (top1_matches as f64 * 100.0) / n_pos.max(1) as f64,
        top1_mismatches_near_tie: top1_near_tie,
        top5_set_overlap_mean: top5_overlap_sum / n_pos.max(1) as f64,
        top5_exact_order_matches: top5_exact_order,
    }
}

fn compare_moe_traces(
    ref_traces: &[LayerRoutingTrace],
    act_traces: &[LayerRoutingTrace],
) -> Option<MoeRoutingAccuracyReport> {
    if ref_traces.is_empty() || ref_traces.len() != act_traces.len() {
        return None;
    }
    let mut total_decisions = 0usize;
    let mut exact_set = 0usize;
    let mut exact_order = 0usize;
    let mut slot_matches = 0usize;
    let mut slot_total = 0usize;
    let mut max_w_diff = 0.0f64;
    let mut sum_w_diff = 0.0f64;
    let mut w_count = 0usize;
    let mut mismatch_margins: Vec<f64> = Vec::new();

    for (rt, at) in ref_traces.iter().zip(act_traces.iter()) {
        let k = rt.experts_per_token;
        let ne = rt.expert_count;
        for tok in 0..rt.num_tokens {
            let re = &rt.selected_experts[tok];
            let ae = &at.selected_experts[tok];
            let rw = &rt.selected_weights[tok];
            let aw = &at.selected_weights[tok];
            total_decisions += 1;
            slot_total += k;
            if re == ae {
                exact_order += 1;
            }
            let mut re_s = re.to_vec();
            let mut ae_s = ae.to_vec();
            re_s.sort_unstable();
            ae_s.sort_unstable();
            if re_s == ae_s {
                exact_set += 1;
            } else {
                let mut scores: Vec<f32> = rt.router_logits[tok * ne..(tok + 1) * ne].to_vec();
                scores.sort_by(|a, b| b.total_cmp(a));
                if k < scores.len() {
                    mismatch_margins.push(f64::from(scores[k - 1] - scores[k]));
                }
            }
            for &e in ae {
                if re.contains(&e) {
                    slot_matches += 1;
                }
            }
            for (&a_id, &a_wt) in ae.iter().zip(aw.iter()) {
                if let Some(pos) = re.iter().position(|&r_id| r_id == a_id) {
                    let diff = (f64::from(a_wt) - f64::from(rw[pos])).abs();
                    max_w_diff = max_w_diff.max(diff);
                    sum_w_diff += diff;
                    w_count += 1;
                }
            }
        }
    }
    mismatch_margins.sort_by(|a, b| a.total_cmp(b));
    let near_05 = mismatch_margins.iter().filter(|&&m| m < 0.05).count();
    let near_20 = mismatch_margins.iter().filter(|&&m| m < 0.20).count();
    let min_m = mismatch_margins.first().copied();
    let med_m =
        (!mismatch_margins.is_empty()).then(|| mismatch_margins[mismatch_margins.len() / 2]);
    let max_m = mismatch_margins.last().copied();
    Some(MoeRoutingAccuracyReport {
        total_decisions,
        exact_set_matches: exact_set,
        exact_order_matches: exact_order,
        exact_set_agreement_pct: (exact_set as f64 * 100.0) / total_decisions.max(1) as f64,
        slot_overlap_pct: (slot_matches as f64 * 100.0) / slot_total.max(1) as f64,
        max_weight_diff: max_w_diff,
        mean_weight_diff: sum_w_diff / w_count.max(1) as f64,
        mismatched_routes: total_decisions - exact_set,
        mismatched_near_tie_lt_0_05: near_05,
        mismatched_near_tie_lt_0_20: near_20,
        mismatched_min_margin: min_m,
        mismatched_median_margin: med_m,
        mismatched_max_margin: max_m,
    })
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn eval_model_accuracy_mode(
    model_path: &PathBuf,
    snapshot_dir: &Option<PathBuf>,
    eval_ids: &[u32],
    gen_tokens: usize,
    max_context: Option<usize>,
    mode: CpuExecutionMode,
    threads: ThreadCount,
    residency_cfg: &WeightResidencyConfig,
) -> Result<
    (
        Vec<Vec<f32>>,
        f64,
        Vec<u32>,
        Vec<LayerRoutingTrace>,
        CpuKernelReport,
        String,
        bool,
    ),
    Box<dyn std::error::Error>,
> {
    let reader =
        RifReader::open_with_limits(model_path, Limits::default(), snapshot_dir.as_deref())?;
    let mut cfg = CpuBackendConfig::default()
        .with_mode(mode)
        .with_thread_count(threads);
    if let Some(mc) = max_context {
        cfg.max_context_len = cfg.max_context_len.max(mc);
    }
    let backend = CpuBackend::try_with_config(cfg)?;
    let model = DecoderModel::load_from_reader_with_residency(reader, residency_cfg, backend)?;
    let arch = format!("{:?}", model.profile());
    let is_moe = model.config().is_moe();
    let max_ctx = max_context
        .unwrap_or_else(|| model.config().max_position_embeddings.min(4096))
        .max(eval_ids.len() + gen_tokens + 8);
    let mut cache = model.create_kv_cache(
        Some(max_ctx),
        KvCacheConfig::default().with_initial_capacity(eval_ids.len() + 4),
    )?;

    let mut traces: Vec<LayerRoutingTrace> = Vec::new();
    let mut step_logits: Vec<Vec<f32>> = Vec::with_capacity(eval_ids.len() - 1);
    let mut nll_sum = 0.0f64;

    let mut first_logits = model.prefill_observed_routing(&eval_ids[..1], &mut cache, |tr| {
        traces.push(tr);
    })?;
    nll_sum += log_softmax_target_nll(&first_logits, eval_ids[1]);
    step_logits.push(first_logits);

    for pos in 1..(eval_ids.len() - 1) {
        first_logits = model.decode_token_observed_routing(eval_ids[pos], &mut cache, |tr| {
            traces.push(tr);
        })?;
        nll_sum += log_softmax_target_nll(&first_logits, eval_ids[pos + 1]);
        step_logits.push(first_logits);
    }
    let mean_nll = nll_sum / (eval_ids.len() - 1) as f64;

    let prompt_len = eval_ids.len().min(16);
    let mut gen_cache = model.create_kv_cache(
        Some(max_ctx),
        KvCacheConfig::default().with_initial_capacity(prompt_len + gen_tokens + 4),
    )?;
    let mut greedy_tokens = Vec::with_capacity(gen_tokens);
    let mut logits = model.prefill(&eval_ids[..prompt_len], &mut gen_cache)?;
    let mut next_tok = top_k_indices(&logits, 1)[0].0 as u32;
    greedy_tokens.push(next_tok);
    for _ in 1..gen_tokens {
        logits = model.decode_token(next_tok, &mut gen_cache)?;
        next_tok = top_k_indices(&logits, 1)[0].0 as u32;
        greedy_tokens.push(next_tok);
    }

    let krep = model.backend().kernel_report();
    Ok((
        step_logits,
        mean_nll,
        greedy_tokens,
        traces,
        krep,
        arch,
        is_moe,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_qualify_5e_accuracy(
    model_path: PathBuf,
    snapshot_dir: Option<PathBuf>,
    prompt_ids_override: Option<Vec<u32>>,
    eval_tokens: usize,
    gen_tokens: usize,
    max_context: Option<usize>,
    threads: ThreadCount,
    residency_cfg: WeightResidencyConfig,
    skip_scalar: bool,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    const EVAL_CORPUS: &str = "Neural networks learn distributed representations by optimizing differentiable loss functions over large datasets. In modern transformer language models, each layer applies RMS normalization, multi-head grouped-query attention with rotary positional embeddings, and gated feed-forward networks. Quantized matrix multiplication compresses weights to low-bit integer formats while preserving predictive accuracy across reasoning, code generation, and factual recall tasks. Sparse mixture-of-experts architectures route each token to a small subset of specialized experts so model capacity scales without proportionally increasing per-token floating-point operations.";

    let eval_ids = if let Some(ids) = prompt_ids_override {
        ids
    } else {
        let mut reader =
            RifReader::open_with_limits(&model_path, Limits::default(), snapshot_dir.as_deref())?;
        let tokenizer = Tokenizer::from_rif(&mut reader)?;
        let mut ids = tokenizer.encode(EVAL_CORPUS, true)?;
        while ids.len() < eval_tokens {
            let more = tokenizer.encode(EVAL_CORPUS, false)?;
            ids.extend_from_slice(&more);
        }
        ids.truncate(eval_tokens.max(4));
        ids
    };

    let (exact_logits, exact_nll, greedy_exact, exact_traces, _, arch, is_moe) =
        eval_model_accuracy_mode(
            &model_path,
            &snapshot_dir,
            &eval_ids,
            gen_tokens,
            max_context,
            CpuExecutionMode::Optimized,
            threads,
            &residency_cfg,
        )?;

    let (int_logits, int_nll, greedy_int, int_traces, int_krep, _, _) = eval_model_accuracy_mode(
        &model_path,
        &snapshot_dir,
        &eval_ids,
        gen_tokens,
        max_context,
        CpuExecutionMode::FastIntDotSimd,
        threads,
        &residency_cfg,
    )?;

    let (scalar_vs_exact, scalar_nll, scalar_ppl, greedy_scalar) = if !skip_scalar {
        let (sc_logits, sc_nll, sc_greedy, _, _, _, _) = eval_model_accuracy_mode(
            &model_path,
            &snapshot_dir,
            &eval_ids,
            gen_tokens,
            max_context,
            CpuExecutionMode::ScalarReference,
            ThreadCount::Fixed(1),
            &residency_cfg,
        )?;
        (
            Some(compare_logit_sequences(&sc_logits, &exact_logits)),
            Some(sc_nll),
            Some(sc_nll.exp()),
            Some(sc_greedy),
        )
    } else {
        (None, None, None, None)
    };

    let exact_vs_int_dot = compare_logit_sequences(&exact_logits, &int_logits);
    let exact_ppl = exact_nll.exp();
    let int_dot_ppl = int_nll.exp();
    let rel_ppl_delta_pct = ((int_dot_ppl - exact_ppl) / exact_ppl.max(1e-12)) * 100.0;
    let greedy_matched = greedy_exact
        .iter()
        .zip(greedy_int.iter())
        .filter(|(a, b)| a == b)
        .count();
    let first_div = greedy_exact
        .iter()
        .zip(greedy_int.iter())
        .position(|(a, b)| a != b);
    let moe_report = if is_moe {
        compare_moe_traces(&exact_traces, &int_traces)
    } else {
        None
    };

    let report = Qualify5eAccuracyReport {
        model_path: model_path.display().to_string(),
        architecture_profile: arch,
        is_moe,
        threads: int_krep.worker_count,
        eval_token_ids: eval_ids.clone(),
        eval_positions: eval_ids.len() - 1,
        gen_tokens,
        scalar_vs_exact,
        exact_vs_int_dot,
        scalar_nll,
        scalar_ppl,
        exact_nll,
        exact_ppl,
        int_dot_nll: int_nll,
        int_dot_ppl,
        int_dot_relative_ppl_delta_pct: rel_ppl_delta_pct,
        ppl_gate_2pct_pass: rel_ppl_delta_pct <= 2.0,
        greedy_exact_tokens: greedy_exact,
        greedy_int_dot_tokens: greedy_int,
        greedy_scalar_tokens: greedy_scalar,
        greedy_exact_vs_int_matched: greedy_matched,
        greedy_first_divergent_step: first_div,
        moe_exact_vs_int_dot: moe_report,
        int_dot_kernel_report: KernelSelectionJson::from(&int_krep),
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "model={} exact_ppl={:.4} int_dot_ppl={:.4} delta={:+.3}% gate_2pct={} top1={:.1}% cos_min={:.6} greedy={}/{}",
            report.model_path,
            report.exact_ppl,
            report.int_dot_ppl,
            report.int_dot_relative_ppl_delta_pct,
            report.ppl_gate_2pct_pass,
            report.exact_vs_int_dot.top1_agreement_pct,
            report.exact_vs_int_dot.min_cosine_sim,
            report.greedy_exact_vs_int_matched,
            report.gen_tokens,
        );
    }
    Ok(())
}
