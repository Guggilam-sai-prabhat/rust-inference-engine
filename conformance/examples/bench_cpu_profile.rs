//! Runtime Milestones 5A, 5B & 5C reproducible CPU profiling & benchmark harness.
//!
//! Subcommands:
//!   bench_cpu_profile hardware [--cpu-mode <auto|scalar|optimized>] [--json]
//!   bench_cpu_profile micro [--cpu-mode <auto|scalar|optimized>] [--threads <auto|N>] [--json]
//!   bench_cpu_profile threading [--json]
//!   bench_cpu_profile e2e --model <RIF> [--prompt <TEXT> | --prompt-len <N>]
//!                         [--gen-tokens <N>] [--max-context <N>]
//!                         [--cpu-mode <auto|scalar|optimized>]
//!                         [--threads <auto|N>] [--threads-prefill <N>] [--threads-decode <N>]
//!                         [--profile <off|operator|block-decode>]
//!                         [--sampling <greedy|stochastic>]
//!                         [--snapshot-dir <DIR>] [--json]
//!   bench_cpu_profile verify --model <RIF> [--prompt <TEXT> | --prompt-len <N>]
//!                            [--gen-tokens <N>] [--max-context <N>]
//!                            [--threads <auto|N>] [--snapshot-dir <DIR>] [--json]
//!   bench_cpu_profile overhead --model <RIF> [--prompt-len <N>] [--gen-tokens <N>]
//!                              [--cpu-mode <auto|scalar|optimized>]
//!                              [--threads <auto|N>] [--iters <N>]
//!                              [--snapshot-dir <DIR>] [--json]
#![forbid(unsafe_code)]

use engine_backend::{Backend, BlockEncoding, KvCache, KvCacheConfig};
use engine_backend_cpu::{
    CpuBackend, CpuBackendConfig, CpuCapabilities, CpuExecutionMode, CpuKernelReport,
    CpuProfileSnapshot, CpuProfiler, CpuTensor, CpuThreadPool, ProfileOp, ProfilingMode,
    ThreadCount,
};
use engine_format::{Limits, RifReader};
use engine_models::DecoderModel;
use engine_sampler::{Sampler, SamplingConfig, StopSequenceFilter};
use engine_tensor::{decode_block_validated, BlockFieldType, DType};
use engine_tokenizer::Tokenizer;
use serde::Serialize;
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
    transformed_weight_bytes: u64,
    peak_temp_buffer_bytes: u64,
    peak_worker_scratch_bytes: u64,
    buffer_pool_retained_bytes: u64,
    buffer_pool_peak_bytes: u64,
    parallel_dispatches: u64,
    serial_executions: u64,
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
            transformed_weight_bytes: r.transformed_weight_bytes,
            peak_temp_buffer_bytes: r.peak_temp_buffer_bytes,
            peak_worker_scratch_bytes: r.peak_worker_scratch_bytes,
            buffer_pool_retained_bytes: r.buffer_pool_retained_bytes,
            buffer_pool_peak_bytes: r.buffer_pool_peak_bytes,
            parallel_dispatches: r.parallel_dispatches,
            serial_executions: r.serial_executions,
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
struct E2eReport {
    model_path: String,
    cpu_mode: String,
    kernel_selection: KernelSelectionJson,
    profile_mode: String,
    sampling_mode: String,
    architecture_profile: String,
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
    decode_tok_per_s: f64,
    decode_effective_weight_gb_s: f64,
    transformed_weight_bytes: u64,
    peak_temp_buffer_bytes: u64,
    peak_worker_scratch_bytes: u64,
    buffer_pool_peak_bytes: u64,
    worker_count: usize,
    decode_threads: usize,
    prefill_threads: usize,
    parallel_dispatches: u64,
    serial_executions: u64,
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
    kv_seq_len: usize,
    kv_capacity_tokens: usize,
    kv_utilized_bytes: u64,
    kv_allocated_bytes: u64,
    prefill_profile: Option<PhaseProfileJson>,
    decode_profile: Option<PhaseProfileJson>,
}

#[derive(Serialize)]
struct VerifyReport {
    model_path: String,
    active_tier: String,
    threads: usize,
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
    prompt_len: usize,
) -> Result<(Vec<u32>, f64), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let ids = if let Some(text) = prompt_text {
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
    prompt_len: usize,
    gen_tokens: usize,
    max_context: Option<usize>,
    cpu_mode: CpuExecutionMode,
    threads: ThreadCount,
    prefill_threads: Option<usize>,
    decode_threads: Option<usize>,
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
        .with_thread_count(threads);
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
    let model = DecoderModel::load_from_reader(reader, backend)?;
    if let Some(p) = &profiler {
        p.set_output_weight(model.output_weight().clone());
    }
    let prepare_s = t_prep.elapsed().as_secs_f64();

    let (prompt_ids, prompt_tokenize_ms) =
        build_prompt_ids(&tokenizer, prompt_text.as_deref(), prompt_len)?;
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

    let mut generated_ids = Vec::with_capacity(gen_tokens);
    let mut generated_text = String::new();
    let mut sample_calls = 0usize;
    let mut detok_calls = 0usize;
    let mut decode_steps = 0usize;
    let mut prefill_profile = None;
    let mut decode_profile = None;

    for _ in 0..reps {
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
        let t_prefill = Instant::now();
        let mut logits = model.prefill(&prompt_ids, &mut cache)?;
        let rep_prefill_s = t_prefill.elapsed().as_secs_f64();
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
        let mut rep_decode_s = 0.0f64;
        decode_steps = 0;
        for _ in 1..gen_tokens {
            let t_dec = Instant::now();
            logits = model.decode_token(next_tok, &mut cache)?;
            rep_decode_s += t_dec.elapsed().as_secs_f64();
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
    }
    let total_inference_wall_s = t_all_inf.elapsed().as_secs_f64();

    let prefill_s = median(&mut prefill_samples);
    let ttft_s = median(&mut ttft_samples);
    let decode_s = median(&mut decode_samples);
    let total_gen_s = median(&mut total_gen_samples);
    let sample_total_ms = median(&mut sample_ms_samples);
    let detokenize_total_ms = median(&mut detok_ms_samples);

    let kv = cache.memory_stats();
    let cfg = model.config();
    let actual_prompt_len = prompt_ids.len();
    let krep = model.backend().kernel_report();
    let decode_tok_per_s = if decode_s > 0.0 && decode_steps > 0 {
        decode_steps as f64 / decode_s
    } else {
        0.0
    };
    // Effective unique weight bandwidth during single-token decode (bytes/tok * tok/s).
    let decode_effective_weight_gb_s =
        (model.unique_weight_bytes() as f64 * decode_tok_per_s) / 1e9;
    let prefill_sync_overhead_ms = prefill_profile
        .as_ref()
        .and_then(|p| p.ops.iter().find(|o| o.op == "thread_pool_sync"))
        .map_or(0.0, |o| o.inclusive_ms);
    let decode_sync_overhead_ms = decode_profile
        .as_ref()
        .and_then(|p| p.ops.iter().find(|o| o.op == "thread_pool_sync"))
        .map_or(0.0, |o| o.inclusive_ms);
    let report = E2eReport {
        model_path: model_path.display().to_string(),
        cpu_mode: krep.execution_mode.as_str().into(),
        kernel_selection: KernelSelectionJson::from(&krep),
        profile_mode,
        sampling_mode,
        architecture_profile: format!("{:?}", model.profile()),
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
        decode_tok_per_s,
        decode_effective_weight_gb_s,
        transformed_weight_bytes: krep.transformed_weight_bytes,
        peak_temp_buffer_bytes: krep.peak_temp_buffer_bytes,
        peak_worker_scratch_bytes: krep.peak_worker_scratch_bytes,
        buffer_pool_peak_bytes: krep.buffer_pool_peak_bytes,
        worker_count: krep.worker_count,
        decode_threads: krep.decode_threads,
        prefill_threads: krep.prefill_threads,
        parallel_dispatches: krep.parallel_dispatches,
        serial_executions: krep.serial_executions,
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
        kv_seq_len: kv.seq_len,
        kv_capacity_tokens: kv.capacity_tokens,
        kv_utilized_bytes: kv.utilized_bytes,
        kv_allocated_bytes: kv.allocated_bytes,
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
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut r_scalar =
        RifReader::open_with_limits(&model_path, Limits::default(), snapshot_dir.as_deref())?;
    let tokenizer = Tokenizer::from_rif(&mut r_scalar)?;
    let (prompt_ids, _) = build_prompt_ids(&tokenizer, prompt_text.as_deref(), prompt_len)?;
    let scalar_model = DecoderModel::load_from_reader(r_scalar, CpuBackend::scalar())?;

    let r_opt_1t =
        RifReader::open_with_limits(&model_path, Limits::default(), snapshot_dir.as_deref())?;
    let opt_1t_model = DecoderModel::load_from_reader(r_opt_1t, CpuBackend::with_threads(1)?)?;

    let r_opt =
        RifReader::open_with_limits(&model_path, Limits::default(), snapshot_dir.as_deref())?;
    let opt_backend = CpuBackend::try_with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_thread_count(threads),
    )?;
    let actual_threads = opt_backend.worker_count();
    let opt_model = DecoderModel::load_from_reader(r_opt, opt_backend)?;
    let active_tier = opt_model.backend().active_tier().as_str().to_string();

    let eff_ctx = max_context
        .unwrap_or_else(|| opt_model.effective_max_context())
        .min(opt_model.effective_max_context());
    let total_needed = (prompt_ids.len() + gen_tokens).min(eff_ctx);
    let mut c_scalar = scalar_model.create_kv_cache(
        Some(eff_ctx),
        KvCacheConfig::default().with_initial_capacity(total_needed),
    )?;
    let mut c_1t = opt_1t_model.create_kv_cache(
        Some(eff_ctx),
        KvCacheConfig::default().with_initial_capacity(total_needed),
    )?;
    let mut c_opt = opt_model.create_kv_cache(
        Some(eff_ctx),
        KvCacheConfig::default().with_initial_capacity(total_needed),
    )?;

    let mut l_s = scalar_model.prefill(&prompt_ids, &mut c_scalar)?;
    let mut l_1t = opt_1t_model.prefill(&prompt_ids, &mut c_1t)?;
    let mut l_o = opt_model.prefill(&prompt_ids, &mut c_opt)?;
    let (pre_max, pre_mean, pre_cos, pre_top1, pre_top5) = logit_metrics(&l_o, &l_s);
    let bit_exact_pre = l_o
        .iter()
        .zip(l_1t.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    let (max_1t_pre, _, _, _, _) = logit_metrics(&l_o, &l_1t);

    let mut sampler = Sampler::new(SamplingConfig::greedy())?;
    let mut seq_s = prompt_ids.clone();
    let mut seq_1t = prompt_ids.clone();
    let mut seq_o = prompt_ids.clone();
    let mut toks_s = Vec::with_capacity(gen_tokens);
    let mut toks_1t = Vec::with_capacity(gen_tokens);
    let mut toks_o = Vec::with_capacity(gen_tokens);
    let mut dec1_max = 0.0f64;
    let mut dec1_cos = 1.0f64;
    let mut bit_exact_dec1 = true;
    let mut max_1t_dec1 = 0.0f64;

    if gen_tokens > 0 {
        let mut ts = sampler.sample(&l_s, &seq_s)?;
        let mut t1 = sampler.sample(&l_1t, &seq_1t)?;
        let mut to = sampler.sample(&l_o, &seq_o)?;
        toks_s.push(ts);
        toks_1t.push(t1);
        toks_o.push(to);
        seq_s.push(ts);
        seq_1t.push(t1);
        seq_o.push(to);

        for step in 1..gen_tokens {
            l_s = scalar_model.decode_token(ts, &mut c_scalar)?;
            l_1t = opt_1t_model.decode_token(t1, &mut c_1t)?;
            l_o = opt_model.decode_token(to, &mut c_opt)?;
            if step == 1 {
                let (m, _, c, _, _) = logit_metrics(&l_o, &l_s);
                dec1_max = m;
                dec1_cos = c;
                bit_exact_dec1 = l_o
                    .iter()
                    .zip(l_1t.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                let (m1, _, _, _, _) = logit_metrics(&l_o, &l_1t);
                max_1t_dec1 = m1;
            }
            ts = sampler.sample(&l_s, &seq_s)?;
            t1 = sampler.sample(&l_1t, &seq_1t)?;
            to = sampler.sample(&l_o, &seq_o)?;
            toks_s.push(ts);
            toks_1t.push(t1);
            toks_o.push(to);
            seq_s.push(ts);
            seq_1t.push(t1);
            seq_o.push(to);
        }
    }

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
        let (prompt_ids, _) = build_prompt_ids(&tokenizer, None, prompt_len)?;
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(subcmd) = args.first().map(String::as_str) else {
        return Err("expected subcommand: hardware | micro | e2e | overhead".into());
    };
    let mut json = false;
    let mut model_path: Option<PathBuf> = None;
    let mut snapshot_dir: Option<PathBuf> = None;
    let mut prompt_text: Option<String> = None;
    let mut prompt_len = 32usize;
    let mut gen_tokens = 16usize;
    let mut max_context: Option<usize> = None;
    let mut cpu_mode = CpuExecutionMode::Auto;
    let mut threads = ThreadCount::Auto;
    let mut prefill_threads: Option<usize> = None;
    let mut decode_threads: Option<usize> = None;
    let mut profile_mode = String::from("operator");
    let mut sampling_mode = String::from("greedy");
    let mut iters = 3usize;
    let mut warmup_runs = 0usize;
    let mut reps = 1usize;
    let mut load_only = false;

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
            other => return Err(format!("unexpected option {other:?}").into()),
        }
        i += 1;
    }

    match subcmd {
        "hardware" => run_hardware(json),
        "micro" => run_micro(cpu_mode, threads, json),
        "threading" => run_threading(json),
        "e2e" => run_e2e(
            model_path.ok_or("missing --model")?,
            snapshot_dir,
            prompt_text,
            prompt_len,
            gen_tokens,
            max_context,
            cpu_mode,
            threads,
            prefill_threads,
            decode_threads,
            profile_mode,
            sampling_mode,
            warmup_runs,
            reps,
            load_only,
            json,
        ),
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
        "verify" => run_verify(
            model_path.ok_or("missing --model")?,
            snapshot_dir,
            prompt_text,
            prompt_len,
            gen_tokens,
            max_context,
            threads,
            json,
        ),
        other => Err(format!("unknown subcommand {other:?}").into()),
    }
}
