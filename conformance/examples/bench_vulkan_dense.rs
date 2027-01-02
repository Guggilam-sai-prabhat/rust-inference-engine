//! Runtime Milestone 6B — Native Dense Vulkan Operator Qualification & Benchmark Harness.
//!
//! Executes physical GPU capability snapshots, foundation regressions, tensor ownership,
//! packed dense storage & exhaustive F16/BF16 decoding, operator parity suites against
//! independent `CpuReferenceBackend` and `ExactFp32Simd`, chained transformer operator
//! pipelines, execution-scope batching benchmarks (Execution A vs B vs C), memory &
//! UMA accounting, resource stability stress (100 chains + 1,000 dispatches), dense
//! operator & matvec/matmul benchmarks (NVIDIA vs Intel vs CPU ExactFp32Simd, portable
//! vs subgroup), and Khronos Validation + Synchronization + GPU-assisted validation
//! sweeps, writing raw reproducible JSON evidence under `validation/runtime-6b/results/`.
#![forbid(unsafe_code)]

use engine_backend::{Backend, BatchLinearOp, LinearProjection};
use engine_backend_cpu::{CpuBackend, CpuReferenceBackend, CpuTensor};
use engine_backend_vk::{
    DenseShader, VkBackend, VkBackendConfig, VkBackendError, VkBenchmarkOperator,
    VkComputePipelineDesc, VkDenseBenchmarkConfig, VkDeviceContext, VkDeviceSelector,
    VkInstanceContext, VkMemoryBudgetConfig, VkSelfTestConfig, VkValidationConfig,
};
use engine_tensor::{bf16_bits_to_f32, f16_bits_to_f32, DType};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

// ---- Shared deterministic math & statistics helpers ----

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..len)
        .map(|_| {
            let u = ((splitmix64(&mut s) >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn det_pos(len: usize, seed: u64) -> Vec<f32> {
    det_f32(len, seed, 0.25)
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

fn encode_dense(dtype: DType, vals: &[f32]) -> Vec<u8> {
    match dtype {
        DType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        DType::F16 => vals
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect(),
        DType::BF16 => vals
            .iter()
            .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        other => panic!("unsupported dense dtype {other}"),
    }
}

fn det_weight_bytes(dtype: DType, len: usize, seed: u64, scale: f32) -> Vec<u8> {
    encode_dense(dtype, &det_f32(len, seed, scale))
}

fn det_norm_bytes(dtype: DType, len: usize, seed: u64) -> Vec<u8> {
    encode_dense(dtype, &det_pos(len, seed))
}

struct Metrics {
    max_abs: f32,
    mean_abs: f64,
    max_rel: f32,
    rmse: f64,
    exact_match_count: usize,
    non_finite_count: usize,
    cosine: f64,
}

fn compare(reference: &[f32], actual: &[f32]) -> Metrics {
    assert_eq!(reference.len(), actual.len());
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut max_rel = 0.0f32;
    let mut exact = 0usize;
    let mut non_finite = 0usize;
    let mut dot = 0.0f64;
    let mut rn = 0.0f64;
    let mut an = 0.0f64;
    for (&r, &a) in reference.iter().zip(actual.iter()) {
        if !a.is_finite() {
            non_finite += 1;
            continue;
        }
        if r.to_bits() == a.to_bits() {
            exact += 1;
        }
        let ae = (a - r).abs();
        if ae > max_abs {
            max_abs = ae;
        }
        sum_abs += f64::from(ae);
        sum_sq += f64::from(ae) * f64::from(ae);
        let rel = ae / r.abs().max(1e-6);
        if rel > max_rel {
            max_rel = rel;
        }
        dot += f64::from(r) * f64::from(a);
        rn += f64::from(r) * f64::from(r);
        an += f64::from(a) * f64::from(a);
    }
    let n = reference.len().max(1) as f64;
    let cos = if rn > 0.0 && an > 0.0 {
        dot / (rn.sqrt() * an.sqrt())
    } else {
        1.0
    };
    Metrics {
        max_abs,
        mean_abs: sum_abs / n,
        max_rel,
        rmse: (sum_sq / n).sqrt(),
        exact_match_count: exact,
        non_finite_count: non_finite,
        cosine: cos,
    }
}

fn argmax(xs: &[f32]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn summarize_ns(samples_ns: &[u64]) -> Value {
    let mut ms: Vec<f64> = samples_ns.iter().map(|&n| n as f64 / 1e6).collect();
    ms.sort_by(|a, b| a.total_cmp(b));
    let mean = if ms.is_empty() {
        0.0
    } else {
        ms.iter().sum::<f64>() / ms.len() as f64
    };
    json!({
        "trials": ms.len(),
        "min_ms": ms.first().copied().unwrap_or(0.0),
        "median_ms": percentile(&ms, 0.50),
        "p95_ms": percentile(&ms, 0.95),
        "mean_ms": mean,
        "max_ms": ms.last().copied().unwrap_or(0.0),
    })
}

fn write_json(dir: &Path, name: &str, value: &Value) {
    let path = dir.join(name);
    let text = serde_json::to_string_pretty(value).expect("serialize json");
    fs::write(&path, format!("{text}\n")).expect("write json");
    println!("Wrote {}", path.display());
}

fn large_budget() -> VkMemoryBudgetConfig {
    VkMemoryBudgetConfig {
        max_device_local_bytes: 1024 * 1024 * 1024,
        max_host_visible_bytes: 256 * 1024 * 1024,
        max_staging_bytes: 128 * 1024 * 1024,
        max_in_flight_bytes: 512 * 1024 * 1024,
        max_allocation_count: 512,
        slab_size_bytes: 32 * 1024 * 1024,
        staging_chunk_bytes: 16 * 1024 * 1024,
    }
}

fn metrics_json(m: &Metrics, contract: &str, passed: bool) -> Value {
    json!({
        "max_abs_error": m.max_abs,
        "mean_abs_error": m.mean_abs,
        "max_rel_error": m.max_rel,
        "rmse": m.rmse,
        "exact_match_count": m.exact_match_count,
        "non_finite_count": m.non_finite_count,
        "cosine_similarity": m.cosine,
        "numerical_contract": contract,
        "passed": passed,
    })
}

fn main() {
    let out_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("validation/runtime-6b/results"));
    fs::create_dir_all(&out_dir).expect("create results dir");

    let cpu_ref = CpuReferenceBackend::new();
    let cpu_simd = CpuBackend::new();

    let instance =
        VkInstanceContext::new(&VkValidationConfig::default()).expect("Vulkan loader required");
    let devices = instance
        .enumerate_devices()
        .expect("enumerate physical devices");
    let phys_devs: Vec<_> = devices
        .iter()
        .filter(|d| d.kind.is_physical_gpu() && d.meets_compute_baseline())
        .collect();
    assert!(
        !phys_devs.is_empty(),
        "BLOCKED: physical Vulkan 1.2+ GPU required for Runtime 6B qualification harness"
    );

    println!(
        "Runtime 6B Qualification Harness — {} physical GPU(s):",
        phys_devs.len()
    );
    for d in &phys_devs {
        println!(
            "  [{}] {} ({}, Vulkan {})",
            d.index, d.name, d.kind, d.api_version
        );
    }

    // -------------------------------------------------------------------------
    // 1. hardware.json
    // -------------------------------------------------------------------------
    let mut hw_reports = Vec::new();
    for d in &phys_devs {
        let ctx = VkDeviceContext::from_instance(
            &instance,
            VkBackendConfig::default().with_device(VkDeviceSelector::Index(d.index)),
        )
        .expect("inspect physical GPU");
        let bk = VkBackend::try_new(
            VkBackendConfig::default().with_device(VkDeviceSelector::Index(d.index)),
        )
        .expect("vk backend");
        let caps = bk.capabilities();
        hw_reports.push(json!({
            "inspect_report": ctx.inspect_report(),
            "hardware_supported": ctx.capabilities().hardware_supported,
            "runtime_enabled_default": ctx.enabled_features(),
            "engine_implemented": ctx.capabilities().engine_implemented,
            "backend_execution_capabilities": {
                "supported_dense_dtypes_count": caps.supported_dense_dtypes.len(),
                "supported_linear_block_encodings_count": caps.supported_linear_block_encodings.len(),
                "max_context_len": caps.max_context_len,
                "max_kv_cache_bytes": caps.max_kv_cache_bytes,
                "supports_full_model_execution": caps.supports_full_model_execution(),
            }
        }));
    }
    write_json(
        &out_dir,
        "hardware.json",
        &json!({
            "schema_version": 1,
            "loader_api_version": instance.loader_api_version().to_string(),
            "validation_layer_available": VkInstanceContext::is_validation_layer_available(),
            "cpu_kernel_report": format!("{:?}", cpu_simd.kernel_report()),
            "physical_gpus": hw_reports,
        }),
    );

    // -------------------------------------------------------------------------
    // 2. foundation_regressions.json
    // -------------------------------------------------------------------------
    let mut found_rows = Vec::new();
    for d in &phys_devs {
        let mut cfg = VkBackendConfig::default().with_device(VkDeviceSelector::Index(d.index));
        if VkInstanceContext::is_validation_layer_available() {
            cfg.validation = VkValidationConfig::enabled_with_sync();
        }
        let ctx = VkDeviceContext::new(cfg).expect("foundation ctx");
        let rep = ctx
            .run_self_test(&VkSelfTestConfig {
                elements: 65_536,
                scale: 1.5,
                max_abs_tolerance: 1e-5,
            })
            .expect("foundation self-test");
        assert!(rep.passed);
        assert_eq!(ctx.validation_error_count(), 0);
        found_rows.push(json!({
            "device_index": d.index,
            "device_name": d.name,
            "passed": rep.passed,
            "elements": 65_536,
            "max_abs_error": rep.numerical.max_abs_error,
            "exact_match_count": rep.numerical.exact_match_count,
            "non_finite_count": rep.numerical.non_finite_count,
            "no_intermediate_readback_proven": rep.no_intermediate_readback_proven,
            "compute_gpu_ns": rep.compute_gpu_ns,
            "validation_errors": ctx.validation_error_count(),
            "validation_warnings": ctx.validation_warning_count(),
        }));
    }
    write_json(
        &out_dir,
        "foundation_regressions.json",
        &json!({ "schema_version": 1, "devices": found_rows }),
    );

    // -------------------------------------------------------------------------
    // 3..13. Operator Parity, Storage, Ownership & Chained Execution (ALL GPUs)
    // -------------------------------------------------------------------------
    let mut tensor_own_devs = Vec::new();
    let mut storage_devs = Vec::new();
    let mut emb_rows = Vec::new();
    let mut matvec_rows = Vec::new();
    let mut matvec_vocab_rows = Vec::new();
    let mut matmul_rows = Vec::new();
    let mut linear_rows = Vec::new();
    let mut rms_rows = Vec::new();
    let mut rope_rows = Vec::new();
    let mut elem_rows = Vec::new();
    let mut grouped_rows = Vec::new();
    let mut chain_rows = Vec::new();

    for d in &phys_devs {
        println!("Running parity suites on [{}] {}...", d.index, d.name);
        let vk = VkBackend::try_new(
            VkBackendConfig::default()
                .with_device(VkDeviceSelector::Index(d.index))
                .with_memory_budget(large_budget()),
        )
        .expect("vk backend");
        let vk_sub = VkBackend::try_new(
            VkBackendConfig::default()
                .with_device(VkDeviceSelector::Index(d.index))
                .with_memory_budget(large_budget())
                .with_subgroup_ops(true),
        )
        .expect("vk subgroup backend");
        let has_sub = vk_sub
            .context()
            .enabled_features()
            .subgroup_arithmetic_compute;

        // 3. tensor_ownership.json
        {
            let data = det_f32(2 * 3 * 4, 42, 2.0);
            let t = vk.upload_f32_tensor(vec![2, 3, 4], &data).unwrap();
            let mem0 = vk.context().memory_stats();
            let ex0 = vk.context().execution_stats();
            let r1 = vk.reshape(&t, vec![6, 4]).unwrap();
            let r2 = vk.reshape(&r1, vec![24]).unwrap();
            let mem1 = vk.context().memory_stats();
            let ex1 = vk.context().execution_stats();
            let reshape_zero_alloc = mem0.allocation_count == mem1.allocation_count
                && mem0.live_allocation_bytes == mem1.live_allocation_bytes
                && ex0.uploaded_bytes == ex1.uploaded_bytes
                && ex0.downloaded_bytes == ex1.downloaded_bytes
                && ex0.dispatch_count == ex1.dispatch_count
                && t.shares_buffer(&r2);

            let s_data = det_f32(5 * 127, 77, 1.0);
            let s_t = vk.upload_f32_tensor(vec![5, 127], &s_data).unwrap();
            let rb0 = vk.scope_stats().host_readback_count;
            let sliced = vk.slice_last_row(&s_t).unwrap();
            let rb1 = vk.scope_stats().host_readback_count;
            let slice_out = vk.tensor_to_f32_vec(&sliced).unwrap();
            let slice_exact = slice_out == s_data[4 * 127..5 * 127];

            let z = vk.zeros(vec![4, 17]).unwrap();
            let z_out = vk.tensor_to_f32_vec(&z).unwrap();
            let zeros_exact = z_out.iter().all(|v| v.to_bits() == 0);

            let vk_other = VkBackend::try_new(
                VkBackendConfig::default().with_device(VkDeviceSelector::Index(d.index)),
            )
            .unwrap();
            let foreign = vk_other.upload_f32_tensor(vec![1, 4], &[1.0; 4]).unwrap();
            let cross_rejected =
                vk.reshape(&foreign, vec![4]).is_err() && vk.tensor_to_f32_vec(&foreign).is_err();

            assert!(reshape_zero_alloc && slice_exact && zeros_exact && cross_rejected);
            tensor_own_devs.push(json!({
                "device_index": d.index,
                "device_name": d.name,
                "reshape_metadata_only_zero_alloc_zero_transfer": reshape_zero_alloc,
                "slice_last_row_unaligned_127_zero_cpu_readback": rb0 == rb1,
                "slice_last_row_bit_exact": slice_exact,
                "zeros_bit_exact": zeros_exact,
                "cross_device_rejected": cross_rejected,
            }));
        }

        // 4. dense_storage.json (logical bytes, padding, cloning, exhaustive 65536 F16 & BF16 decode)
        {
            let mut pad_checks = Vec::new();
            for &(dt, r, c) in &[
                (DType::F32, 127usize, 129usize),
                (DType::F16, 127, 129),
                (DType::F16, 256, 512),
                (DType::BF16, 127, 129),
                (DType::BF16, 256, 512),
            ] {
                let raw = det_weight_bytes(dt, r * c, (r * 13 + c) as u64, 0.5);
                let w = vk.upload_dense_weight(dt, vec![r, c], raw.clone()).unwrap();
                let mem_a = vk.context().memory_stats();
                let w_clone = w.clone();
                let mem_b = vk.context().memory_stats();
                let rt = vk.download_weight_logical_bytes(&w).unwrap();
                assert_eq!(rt, raw);
                assert!(w.ptr_eq(&w_clone));
                assert_eq!(mem_a.live_allocation_bytes, mem_b.live_allocation_bytes);
                pad_checks.push(json!({
                    "dtype": dt.to_string(),
                    "shape": [r, c],
                    "logical_byte_len": w.logical_byte_len(),
                    "physical_storage_byte_len": w.physical_storage_byte_len(),
                    "padding_bytes": w.padding_bytes(),
                    "aligned_allocation_bytes": w.aligned_allocation_bytes(),
                    "clone_shares_allocation": w.ptr_eq(&w_clone),
                    "clone_extra_vram_bytes": mem_b.live_allocation_bytes - mem_a.live_allocation_bytes,
                    "roundtrip_bit_exact": rt == raw,
                }));
            }

            let mut all_u16 = Vec::with_capacity(65_536 * 2);
            for b in 0u16..=u16::MAX {
                all_u16.extend_from_slice(&b.to_le_bytes());
            }
            let w_f16 = vk
                .upload_dense_weight(DType::F16, vec![65_536], all_u16.clone())
                .unwrap();
            let g_f16 = vk.decode_weight_on_gpu(&w_f16, 0, 65_536).unwrap();
            let g_f16_odd = vk.decode_weight_on_gpu(&w_f16, 1, 65_535).unwrap();
            let (mut f16_exact, mut f16_nan, mut f16_mismatch) = (0usize, 0usize, 0usize);
            for bits in 0u16..=u16::MAX {
                let exp = f16_bits_to_f32(bits);
                let act = g_f16[bits as usize];
                let ok_even = if exp.is_nan() {
                    if act.is_nan() {
                        f16_nan += 1;
                        true
                    } else {
                        false
                    }
                } else if act.to_bits() == exp.to_bits() {
                    f16_exact += 1;
                    true
                } else {
                    false
                };
                let ok_odd = if bits == 0 {
                    true
                } else {
                    let ao = g_f16_odd[(bits - 1) as usize];
                    if exp.is_nan() {
                        ao.is_nan()
                    } else {
                        ao.to_bits() == exp.to_bits()
                    }
                };
                if !ok_even || !ok_odd {
                    f16_mismatch += 1;
                }
            }
            assert_eq!(f16_mismatch, 0);

            let w_bf16 = vk
                .upload_dense_weight(DType::BF16, vec![65_536], all_u16)
                .unwrap();
            let g_bf16 = vk.decode_weight_on_gpu(&w_bf16, 0, 65_536).unwrap();
            let g_bf16_odd = vk.decode_weight_on_gpu(&w_bf16, 1, 65_535).unwrap();
            let (mut bf16_exact, mut bf16_nan, mut bf16_ftz, mut bf16_mismatch) =
                (0usize, 0usize, 0usize, 0usize);
            for bits in 0u16..=u16::MAX {
                let exp = bf16_bits_to_f32(bits);
                let act = g_bf16[bits as usize];
                let is_sub = ((bits >> 7) & 0xFF) == 0 && (bits & 0x7F) != 0;
                let ok_even = if exp.is_nan() {
                    if act.is_nan() {
                        bf16_nan += 1;
                        true
                    } else {
                        false
                    }
                } else if act.to_bits() == exp.to_bits() {
                    bf16_exact += 1;
                    true
                } else if is_sub && act.to_bits() == ((u32::from(bits) & 0x8000) << 16) {
                    bf16_ftz += 1;
                    true
                } else {
                    false
                };
                let ok_odd = if bits == 0 {
                    true
                } else {
                    let ao = g_bf16_odd[(bits - 1) as usize];
                    if exp.is_nan() {
                        ao.is_nan()
                    } else if is_sub {
                        true
                    } else {
                        ao.to_bits() == exp.to_bits()
                    }
                };
                if !ok_even || !ok_odd {
                    bf16_mismatch += 1;
                }
            }
            assert_eq!(bf16_mismatch, 0);

            storage_devs.push(json!({
                "device_index": d.index,
                "device_name": d.name,
                "storage_padding_and_cloning_checks": pad_checks,
                "exhaustive_f16_decode": {
                    "total_patterns": 65_536,
                    "bit_exact_non_nan": f16_exact,
                    "nan_preserved": f16_nan,
                    "mismatches": f16_mismatch,
                    "odd_offset_verified": true,
                },
                "exhaustive_bf16_decode": {
                    "total_patterns": 65_536,
                    "bit_exact_non_nan": bf16_exact,
                    "nan_preserved": bf16_nan,
                    "subnormal_ftz_count": bf16_ftz,
                    "mismatches": bf16_mismatch,
                    "odd_offset_verified": true,
                },
            }));
        }

        // 5. embedding_parity.json
        for &dt in &[DType::F32, DType::F16, DType::BF16] {
            for &(vocab, hidden) in &[(17usize, 1usize), (128, 127), (257, 129), (1024, 513)] {
                let raw = det_weight_bytes(dt, vocab * hidden, (vocab * 31 + hidden) as u64, 0.5);
                let tokens = vec![0u32, 1, (vocab - 1) as u32, 1, 0];
                let w_c = cpu_ref
                    .upload_dense_weight(dt, vec![vocab, hidden], raw.clone())
                    .unwrap();
                let w_v = vk
                    .upload_dense_weight(dt, vec![vocab, hidden], raw)
                    .unwrap();
                let y_c = cpu_ref
                    .tensor_to_f32_vec(&cpu_ref.embedding_lookup(&w_c, &tokens).unwrap())
                    .unwrap();
                let y_v = vk
                    .tensor_to_f32_vec(&vk.embedding_lookup(&w_v, &tokens).unwrap())
                    .unwrap();
                let m = compare(&y_c, &y_v);
                assert_eq!(m.max_abs, 0.0);
                emb_rows.push(json!({
                    "device": d.name,
                    "weight_dtype": dt.to_string(),
                    "weight_shape": [vocab, hidden],
                    "output_shape": [tokens.len(), hidden],
                    "metrics": metrics_json(&m, "bit-exact (max_abs == 0.0)", m.max_abs == 0.0),
                }));
            }
        }

        // 6. matvec_parity.json (portable + subgroup + large vocab heads)
        for &dt in &[DType::F32, DType::F16, DType::BF16] {
            for &(n, k) in &[
                (1usize, 1usize),
                (7, 13),
                (127, 127),
                (128, 128),
                (129, 129),
                (255, 257),
                (511, 512),
                (768, 1024),
                (1536, 1024),
                (2048, 2048),
            ] {
                let x_vals = det_f32(k, (n * 71 + k) as u64, 0.5);
                let w_b = det_weight_bytes(dt, n * k, (n * 73 + k) as u64, 0.25);
                let x_c = CpuTensor::from_vec(vec![1, k], x_vals.clone()).unwrap();
                let w_c = cpu_ref
                    .upload_dense_weight(dt, vec![n, k], w_b.clone())
                    .unwrap();
                let y_c = cpu_ref
                    .tensor_to_f32_vec(&cpu_ref.matvec(&x_c, &w_c).unwrap())
                    .unwrap();
                let w_s = cpu_simd
                    .upload_dense_weight(dt, vec![n, k], w_b.clone())
                    .unwrap();
                let y_s = cpu_simd
                    .tensor_to_f32_vec(&cpu_simd.matvec(&x_c, &w_s).unwrap())
                    .unwrap();

                let x_v = vk.upload_f32_tensor(vec![1, k], &x_vals).unwrap();
                let w_v = vk.upload_dense_weight(dt, vec![n, k], w_b.clone()).unwrap();
                let y_v = vk
                    .tensor_to_f32_vec(&vk.matvec(&x_v, &w_v).unwrap())
                    .unwrap();
                let tol = (5e-6f32 * (k as f32).sqrt()).max(1e-4);
                let mr = compare(&y_c, &y_v);
                let ms = compare(&y_s, &y_v);
                assert!(mr.max_abs <= tol && mr.non_finite_count == 0);

                let sub_max_abs = if has_sub && n <= 1536 {
                    let xs = vk_sub.upload_f32_tensor(vec![1, k], &x_vals).unwrap();
                    let ws = vk_sub.upload_dense_weight(dt, vec![n, k], w_b).unwrap();
                    let ys = vk_sub
                        .tensor_to_f32_vec(&vk_sub.matvec(&xs, &ws).unwrap())
                        .unwrap();
                    let msub = compare(&y_c, &ys);
                    assert!(msub.max_abs <= tol && msub.non_finite_count == 0);
                    Some(msub.max_abs)
                } else {
                    None
                };

                matvec_rows.push(json!({
                    "device": d.name,
                    "weight_dtype": dt.to_string(),
                    "input_shape": [1, k],
                    "weight_shape": [n, k],
                    "output_shape": [1, n],
                    "tolerance": tol,
                    "vs_scalar_reference": metrics_json(&mr, "max(1e-4, 5e-6*sqrt(K))", mr.max_abs <= tol),
                    "vs_exact_fp32_simd_max_abs": ms.max_abs,
                    "subgroup_vs_scalar_max_abs": sub_max_abs,
                }));
            }
        }
        // Large vocabulary output projections (32K, 49K, 152K)
        for &(vocab, hidden, dt, label) in &[
            (32_000usize, 1_024usize, DType::F16, "llama_32k_f16"),
            (32_000, 1_024, DType::BF16, "llama_32k_bf16"),
            (49_152, 1_024, DType::F16, "smollm2_49k_f16"),
            (151_936, 1_536, DType::F16, "qwen2_152k_f16"),
        ] {
            let logical_bytes = (vocab as u64) * (hidden as u64) * ((dt.bits() / 8) as u64);
            let x_vals = det_f32(hidden, 500 + vocab as u64, 0.25);
            let w_b = det_weight_bytes(dt, vocab * hidden, 600 + vocab as u64, 0.125);
            let w_v = vk
                .upload_dense_weight(dt, vec![vocab, hidden], w_b.clone())
                .unwrap();
            let x_v = vk.upload_f32_tensor(vec![1, hidden], &x_vals).unwrap();
            let y_v = vk
                .tensor_to_f32_vec(&vk.matvec(&x_v, &w_v).unwrap())
                .unwrap();
            let rows_chk: Vec<usize> = (0..64)
                .chain((vocab / 2 - 64)..(vocab / 2 + 64))
                .chain((vocab - 64)..vocab)
                .collect();
            let rb = hidden * (dt.bits() / 8);
            let mut sub_w = Vec::with_capacity(rows_chk.len() * rb);
            let mut sub_g = Vec::with_capacity(rows_chk.len());
            for &r in &rows_chk {
                sub_w.extend_from_slice(&w_b[r * rb..(r + 1) * rb]);
                sub_g.push(y_v[r]);
            }
            let wc = cpu_ref
                .upload_dense_weight(dt, vec![rows_chk.len(), hidden], sub_w)
                .unwrap();
            let xc = CpuTensor::from_vec(vec![1, hidden], x_vals).unwrap();
            let yc = cpu_ref
                .tensor_to_f32_vec(&cpu_ref.matvec(&xc, &wc).unwrap())
                .unwrap();
            let m = compare(&yc, &sub_g);
            assert!(m.max_abs <= 1e-4 && m.non_finite_count == 0);
            matvec_vocab_rows.push(json!({
                "device": d.name,
                "label": label,
                "weight_dtype": dt.to_string(),
                "weight_shape": [vocab, hidden],
                "logical_bytes": logical_bytes,
                "physical_storage_bytes": w_v.physical_storage_byte_len(),
                "no_f32_expansion": w_v.physical_storage_byte_len() == logical_bytes,
                "checked_rows": rows_chk.len(),
                "metrics": metrics_json(&m, "max_abs <= 1e-4 (256 boundary+mid rows)", m.max_abs <= 1e-4),
            }));
            drop((w_v, x_v));
            vk.reclaim_idle_memory();
        }

        // 7. matmul_parity.json
        for &dt in &[DType::F32, DType::F16, DType::BF16] {
            for &(m_dim, n, k) in &[
                (1usize, 127usize, 129usize),
                (2, 17, 19),
                (4, 129, 127),
                (7, 255, 257),
                (16, 256, 256),
                (24, 513, 255),
                (25, 511, 257),
                (32, 512, 512),
                (64, 768, 512),
                (128, 512, 768),
            ] {
                let x_vals = det_f32(m_dim * k, (m_dim * 97 + n * 13 + k) as u64, 0.5);
                let w_b = det_weight_bytes(dt, n * k, (m_dim * 101 + n * 17 + k) as u64, 0.25);
                let x_c = CpuTensor::from_vec(vec![m_dim, k], x_vals.clone()).unwrap();
                let w_c = cpu_ref
                    .upload_dense_weight(dt, vec![n, k], w_b.clone())
                    .unwrap();
                let y_c = cpu_ref
                    .tensor_to_f32_vec(&cpu_ref.matmul(&x_c, &w_c).unwrap())
                    .unwrap();
                let w_s = cpu_simd
                    .upload_dense_weight(dt, vec![n, k], w_b.clone())
                    .unwrap();
                let y_s = cpu_simd
                    .tensor_to_f32_vec(&cpu_simd.matmul(&x_c, &w_s).unwrap())
                    .unwrap();

                let x_v = vk.upload_f32_tensor(vec![m_dim, k], &x_vals).unwrap();
                let w_v = vk.upload_dense_weight(dt, vec![n, k], w_b).unwrap();
                let y_v = vk
                    .tensor_to_f32_vec(&vk.matmul(&x_v, &w_v).unwrap())
                    .unwrap();
                let tol = (5e-6f32 * (k as f32).sqrt()).max(1e-4);
                let mr = compare(&y_c, &y_v);
                let ms = compare(&y_s, &y_v);
                assert!(mr.max_abs <= tol && mr.non_finite_count == 0);
                matmul_rows.push(json!({
                    "device": d.name,
                    "weight_dtype": dt.to_string(),
                    "input_shape": [m_dim, k],
                    "weight_shape": [n, k],
                    "output_shape": [m_dim, n],
                    "kernel_tile": if m_dim == 1 { "matvec_64x4" } else if m_dim <= 24 { "matmul_16x64" } else { "matmul_64x64" },
                    "tolerance": tol,
                    "vs_scalar_reference": metrics_json(&mr, "max(1e-4, 5e-6*sqrt(K))", mr.max_abs <= tol),
                    "vs_exact_fp32_simd_max_abs": ms.max_abs,
                }));
            }
        }

        // 8. linear_parity.json (mixed weight + bias dtypes, linear vs linear_exact)
        for &w_dt in &[DType::F32, DType::F16, DType::BF16] {
            for &b_opt in &[None, Some(DType::F32), Some(DType::F16), Some(DType::BF16)] {
                for &(m_dim, n, k) in &[(1usize, 129usize, 127usize), (32, 257, 129)] {
                    let x_vals = det_f32(m_dim * k, (m_dim * 59 + n) as u64, 0.5);
                    let w_b = det_weight_bytes(w_dt, n * k, (m_dim * 61 + k) as u64, 0.25);
                    let x_c = CpuTensor::from_vec(vec![m_dim, k], x_vals.clone()).unwrap();
                    let w_c = cpu_ref
                        .upload_dense_weight(w_dt, vec![n, k], w_b.clone())
                        .unwrap();
                    let x_v = vk.upload_f32_tensor(vec![m_dim, k], &x_vals).unwrap();
                    let w_v = vk.upload_dense_weight(w_dt, vec![n, k], w_b).unwrap();
                    let (b_c, b_v) = match b_opt {
                        None => (None, None),
                        Some(b_dt) => {
                            let bb = det_weight_bytes(b_dt, n, 909, 1.0);
                            (
                                Some(
                                    cpu_ref
                                        .upload_dense_weight(b_dt, vec![n], bb.clone())
                                        .unwrap(),
                                ),
                                Some(vk.upload_dense_weight(b_dt, vec![n], bb).unwrap()),
                            )
                        }
                    };
                    let y_c = cpu_ref
                        .tensor_to_f32_vec(&cpu_ref.linear(&x_c, &w_c, b_c.as_ref()).unwrap())
                        .unwrap();
                    let y_v = vk
                        .tensor_to_f32_vec(&vk.linear(&x_v, &w_v, b_v.as_ref()).unwrap())
                        .unwrap();
                    let y_ex = vk
                        .tensor_to_f32_vec(&vk.linear_exact(&x_v, &w_v, b_v.as_ref()).unwrap())
                        .unwrap();
                    assert_eq!(y_v, y_ex);
                    let m = compare(&y_c, &y_v);
                    assert!(m.max_abs <= 1e-4 && m.non_finite_count == 0);
                    linear_rows.push(json!({
                        "device": d.name,
                        "weight_dtype": w_dt.to_string(),
                        "bias_dtype": b_opt.map_or_else(|| "none".to_string(), |b| b.to_string()),
                        "input_shape": [m_dim, k],
                        "weight_shape": [n, k],
                        "linear_exact_bit_exact": y_v == y_ex,
                        "metrics": metrics_json(&m, "max_abs <= 1e-4", m.max_abs <= 1e-4),
                    }));
                }
            }
        }

        // 9. rmsnorm_parity.json
        for &dt in &[DType::F32, DType::F16, DType::BF16] {
            for (idx, (label, shape, eps)) in [
                ("1d_single", vec![1usize], 1e-5f32),
                ("1d_odd", vec![127], 1e-5),
                ("2d_decode_odd", vec![1, 129], 1e-6),
                ("2d_prefill_255", vec![7, 255], 1e-5),
                ("2d_hidden_2048", vec![8, 2048], 1e-5),
                ("2d_hidden_4096", vec![4, 4096], 1e-5),
                ("3d_per_head_qk_norm", vec![16, 16, 128], 1e-6),
                ("2d_full_proj_qk_norm", vec![16, 2048], 1e-5),
            ]
            .iter()
            .enumerate()
            {
                let last = *shape.last().unwrap();
                let numel: usize = shape.iter().product();
                let x_vals = det_f32(numel, 200 + idx as u64, 1.0);
                let wb = det_norm_bytes(dt, last, 300 + idx as u64);
                let xc = CpuTensor::from_vec(shape.clone(), x_vals.clone()).unwrap();
                let wc = cpu_ref
                    .upload_dense_weight(dt, vec![last], wb.clone())
                    .unwrap();
                let yc = cpu_ref
                    .tensor_to_f32_vec(&cpu_ref.rms_norm(&xc, &wc, *eps).unwrap())
                    .unwrap();
                let xv = vk.upload_f32_tensor(shape.clone(), &x_vals).unwrap();
                let wv = vk.upload_dense_weight(dt, vec![last], wb).unwrap();
                let yv = vk
                    .tensor_to_f32_vec(&vk.rms_norm(&xv, &wv, *eps).unwrap())
                    .unwrap();
                let m = compare(&yc, &yv);
                assert!(m.max_abs <= 1e-5 && m.non_finite_count == 0);
                rms_rows.push(json!({
                    "device": d.name,
                    "label": label,
                    "weight_dtype": dt.to_string(),
                    "shape": shape,
                    "eps": eps,
                    "metrics": metrics_json(&m, "max_abs <= 1e-5", m.max_abs <= 1e-5),
                }));
            }
        }

        // 10. rope_parity.json
        for (idx, &(label, seq, heads, dim, theta, pos)) in [
            (
                "decode_pos0_d2",
                1usize,
                2usize,
                2usize,
                10_000.0f32,
                0usize,
            ),
            ("decode_pos1_d4", 1, 4, 4, 10_000.0, 1),
            ("decode_pos17_d64", 1, 8, 64, 10_000.0, 17),
            ("prefill_odd_d128", 7, 12, 128, 1_000_000.0, 5),
            ("prefill_pos1024_d128", 8, 8, 128, 10_000.0, 1024),
            ("decode_pos4096_d128", 1, 16, 128, 10_000.0, 4096),
            ("decode_pos32768_d128", 4, 8, 128, 1_000_000.0, 32_768),
            ("decode_pos131072_d128", 2, 8, 128, 1_000_000.0, 131_072),
        ]
        .iter()
        .enumerate()
        {
            let x_vals = det_f32(seq * heads * dim, 400 + idx as u64, 1.0);
            let xc = CpuTensor::from_vec(vec![seq, heads, dim], x_vals.clone()).unwrap();
            let yc = cpu_ref
                .tensor_to_f32_vec(&cpu_ref.rope_split_half(&xc, theta, pos).unwrap())
                .unwrap();
            let xv = vk
                .upload_f32_tensor(vec![seq, heads, dim], &x_vals)
                .unwrap();
            let yv = vk
                .tensor_to_f32_vec(&vk.rope_split_half(&xv, theta, pos).unwrap())
                .unwrap();
            let m = compare(&yc, &yv);
            assert!(m.max_abs <= 1e-5 && m.non_finite_count == 0);
            rope_rows.push(json!({
                "device": d.name,
                "label": label,
                "shape": [seq, heads, dim],
                "theta": theta,
                "start_pos": pos,
                "metrics": metrics_json(&m, "portable quadrant-reduced FP32 polynomial (<= 1e-5 up to 131K)", m.max_abs <= 1e-5),
            }));
        }

        // 11. elementwise_parity.json (SwiGLU + Add)
        {
            let special_g = vec![
                0.0f32, -0.0, 1e-6, -1e-6, 1.0, -1.0, 10.0, -10.0, 88.0, -88.0, 89.0, -89.0, 100.0,
                -100.0, 1000.0, -1000.0,
            ];
            let special_u = vec![
                1.0f32, -2.0, 3.0, -4.0, 2.5, -1.5, 0.25, -0.25, 0.5, 0.5, 1.0, 1.0, -2.0, 2.0,
                0.1, -0.1,
            ];
            let gc = CpuTensor::from_vec(vec![special_g.len()], special_g.clone()).unwrap();
            let uc = CpuTensor::from_vec(vec![special_u.len()], special_u.clone()).unwrap();
            let sy_c = cpu_ref
                .tensor_to_f32_vec(&cpu_ref.swiglu(&gc, &uc).unwrap())
                .unwrap();
            let gv = vk
                .upload_f32_tensor(vec![special_g.len()], &special_g)
                .unwrap();
            let uv = vk
                .upload_f32_tensor(vec![special_u.len()], &special_u)
                .unwrap();
            let sy_v = vk.tensor_to_f32_vec(&vk.swiglu(&gv, &uv).unwrap()).unwrap();
            let m_sp = compare(&sy_c, &sy_v);
            assert!(m_sp.max_rel <= 1e-5 && m_sp.non_finite_count == 0);
            elem_rows.push(json!({
                "device": d.name,
                "operator": "swiglu_special_extremes",
                "shape": [special_g.len()],
                "metrics": metrics_json(&m_sp, "max_rel <= 1e-5, zero non-finite on +-1000", m_sp.max_rel <= 1e-5),
            }));

            for &(label, n) in &[("odd_257", 257usize), ("long_16385", 16_385usize)] {
                let av = det_f32(n, 700 + n as u64, 4.0);
                let bv = det_f32(n, 800 + n as u64, 2.0);
                let ac = CpuTensor::from_vec(vec![n], av.clone()).unwrap();
                let bc = CpuTensor::from_vec(vec![n], bv.clone()).unwrap();
                let sw_c = cpu_ref
                    .tensor_to_f32_vec(&cpu_ref.swiglu(&ac, &bc).unwrap())
                    .unwrap();
                let ad_c = cpu_ref
                    .tensor_to_f32_vec(&cpu_ref.add(&ac, &bc).unwrap())
                    .unwrap();
                let at = vk.upload_f32_tensor(vec![n], &av).unwrap();
                let bt = vk.upload_f32_tensor(vec![n], &bv).unwrap();
                let sw_v = vk.tensor_to_f32_vec(&vk.swiglu(&at, &bt).unwrap()).unwrap();
                let ad_v = vk.tensor_to_f32_vec(&vk.add(&at, &bt).unwrap()).unwrap();
                let m_sw = compare(&sw_c, &sw_v);
                let m_ad = compare(&ad_c, &ad_v);
                assert!(m_sw.max_abs <= 1e-5 && m_ad.max_abs == 0.0);
                elem_rows.push(json!({
                    "device": d.name,
                    "operator": format!("swiglu_{label}"),
                    "shape": [n],
                    "metrics": metrics_json(&m_sw, "max_abs <= 1e-5", m_sw.max_abs <= 1e-5),
                }));
                elem_rows.push(json!({
                    "device": d.name,
                    "operator": format!("add_{label}"),
                    "shape": [n],
                    "metrics": metrics_json(&m_ad, "bit-exact (max_abs == 0.0)", m_ad.max_abs == 0.0),
                }));
            }
        }

        // 12. grouped_projection_parity.json (QKV grouped + heterogeneous linear_batch)
        {
            let (m_dim, k) = (17usize, 257usize);
            let x_vals = det_f32(m_dim * k, 1100, 0.5);
            let wq_b = det_weight_bytes(DType::F16, 512 * k, 1101, 0.25);
            let wk_b = det_weight_bytes(DType::BF16, 129 * k, 1102, 0.25);
            let wv_b = det_weight_bytes(DType::F32, 129 * k, 1103, 0.25);
            let bq_b = det_weight_bytes(DType::F32, 512, 1104, 0.5);

            let xc = CpuTensor::from_vec(vec![m_dim, k], x_vals.clone()).unwrap();
            let wqc = cpu_ref
                .upload_dense_weight(DType::F16, vec![512, k], wq_b.clone())
                .unwrap();
            let wkc = cpu_ref
                .upload_dense_weight(DType::BF16, vec![129, k], wk_b.clone())
                .unwrap();
            let wvc = cpu_ref
                .upload_dense_weight(DType::F32, vec![129, k], wv_b.clone())
                .unwrap();
            let bqc = cpu_ref
                .upload_dense_weight(DType::F32, vec![512], bq_b.clone())
                .unwrap();
            let g_c = cpu_ref
                .linear_grouped(
                    &xc,
                    &[
                        LinearProjection::new(&wqc, Some(&bqc)),
                        LinearProjection::new(&wkc, None),
                        LinearProjection::new(&wvc, None),
                    ],
                )
                .unwrap();

            let xv = vk.upload_f32_tensor(vec![m_dim, k], &x_vals).unwrap();
            let wqv = vk
                .upload_dense_weight(DType::F16, vec![512, k], wq_b)
                .unwrap();
            let wkv = vk
                .upload_dense_weight(DType::BF16, vec![129, k], wk_b)
                .unwrap();
            let wvv = vk
                .upload_dense_weight(DType::F32, vec![129, k], wv_b)
                .unwrap();
            let bqv = vk.upload_dense_weight(DType::F32, vec![512], bq_b).unwrap();

            let scope = vk.begin_execution_scope().unwrap();
            let g_v = vk
                .linear_grouped(
                    &xv,
                    &[
                        LinearProjection::new(&wqv, Some(&bqv)),
                        LinearProjection::new(&wkv, None),
                        LinearProjection::new(&wvv, None),
                    ],
                )
                .unwrap();
            let _ = scope.finish().unwrap();

            let q_single = vk
                .tensor_to_f32_vec(&vk.linear(&xv, &wqv, Some(&bqv)).unwrap())
                .unwrap();
            let q_grp = vk.tensor_to_f32_vec(&g_v[0]).unwrap();
            let k_grp = vk.tensor_to_f32_vec(&g_v[1]).unwrap();
            let v_grp = vk.tensor_to_f32_vec(&g_v[2]).unwrap();
            assert_eq!(q_grp, q_single);

            let mq = compare(&cpu_ref.tensor_to_f32_vec(&g_c[0]).unwrap(), &q_grp);
            let mk = compare(&cpu_ref.tensor_to_f32_vec(&g_c[1]).unwrap(), &k_grp);
            let mv = compare(&cpu_ref.tensor_to_f32_vec(&g_c[2]).unwrap(), &v_grp);
            assert!(mq.max_abs <= 1e-4 && mk.max_abs <= 1e-4 && mv.max_abs <= 1e-4);

            // Heterogeneous linear_batch
            let x1_vals = det_f32(k, 1200, 0.5);
            let x1c = CpuTensor::from_vec(vec![1, k], x1_vals.clone()).unwrap();
            let x1v = vk.upload_f32_tensor(vec![1, k], &x1_vals).unwrap();
            let bc = cpu_ref
                .linear_batch(&[
                    BatchLinearOp::new(&x1c, &wqc, Some(&bqc)),
                    BatchLinearOp::new(&xc, &wkc, None),
                ])
                .unwrap();
            let bv = vk
                .linear_batch(&[
                    BatchLinearOp::new(&x1v, &wqv, Some(&bqv)),
                    BatchLinearOp::new(&xv, &wkv, None),
                ])
                .unwrap();
            let mb0 = compare(
                &cpu_ref.tensor_to_f32_vec(&bc[0]).unwrap(),
                &vk.tensor_to_f32_vec(&bv[0]).unwrap(),
            );
            let mb1 = compare(
                &cpu_ref.tensor_to_f32_vec(&bc[1]).unwrap(),
                &vk.tensor_to_f32_vec(&bv[1]).unwrap(),
            );

            grouped_rows.push(json!({
                "device": d.name,
                "grouped_q_bit_exact_with_single_linear": q_grp == q_single,
                "grouped_q_metrics": metrics_json(&mq, "max_abs <= 1e-4", mq.max_abs <= 1e-4),
                "grouped_k_metrics": metrics_json(&mk, "max_abs <= 1e-4", mk.max_abs <= 1e-4),
                "grouped_v_metrics": metrics_json(&mv, "max_abs <= 1e-4", mv.max_abs <= 1e-4),
                "batch_item0_metrics": metrics_json(&mb0, "max_abs <= 1e-4", mb0.max_abs <= 1e-4),
                "batch_item1_metrics": metrics_json(&mb1, "max_abs <= 1e-4", mb1.max_abs <= 1e-4),
            }));
        }

        // 13. chained_execution.json (MLP+vocab + QKV+RoPE across F32/F16/BF16)
        for &dt in &[DType::F32, DType::F16, DType::BF16] {
            let vocab = 256usize;
            let hidden = 192usize;
            let inter = 384usize;
            let q_heads = 6usize;
            let kv_heads = 2usize;
            let head_dim = 32usize;
            let tokens: &[u32] = &[3, 17, 42, 255, 17, 0, 99, 128, 7, 64, 254];
            let eps = 1e-5f32;
            let theta = 10_000.0f32;

            let emb_b = det_weight_bytes(dt, vocab * hidden, 2001, 0.25);
            let n1_b = det_norm_bytes(dt, hidden, 2002);
            let n2_b = det_norm_bytes(dt, hidden, 2003);
            let g_b = det_weight_bytes(dt, inter * hidden, 2004, 0.25);
            let u_b = det_weight_bytes(dt, inter * hidden, 2005, 0.25);
            let d_b = det_weight_bytes(dt, hidden * inter, 2006, 0.25);
            let q_b = det_weight_bytes(dt, q_heads * head_dim * hidden, 2007, 0.25);
            let k_b = det_weight_bytes(dt, kv_heads * head_dim * hidden, 2008, 0.25);
            let v_b = det_weight_bytes(dt, kv_heads * head_dim * hidden, 2009, 0.25);
            let qb_b = det_weight_bytes(DType::F32, q_heads * head_dim, 2010, 0.25);

            let we_c = cpu_ref
                .upload_dense_weight(dt, vec![vocab, hidden], emb_b.clone())
                .unwrap();
            let wn1_c = cpu_ref
                .upload_dense_weight(dt, vec![hidden], n1_b.clone())
                .unwrap();
            let wn2_c = cpu_ref
                .upload_dense_weight(dt, vec![hidden], n2_b.clone())
                .unwrap();
            let wg_c = cpu_ref
                .upload_dense_weight(dt, vec![inter, hidden], g_b.clone())
                .unwrap();
            let wu_c = cpu_ref
                .upload_dense_weight(dt, vec![inter, hidden], u_b.clone())
                .unwrap();
            let wd_c = cpu_ref
                .upload_dense_weight(dt, vec![hidden, inter], d_b.clone())
                .unwrap();
            let wq_c = cpu_ref
                .upload_dense_weight(dt, vec![q_heads * head_dim, hidden], q_b.clone())
                .unwrap();
            let wk_c = cpu_ref
                .upload_dense_weight(dt, vec![kv_heads * head_dim, hidden], k_b.clone())
                .unwrap();
            let wv_c = cpu_ref
                .upload_dense_weight(dt, vec![kv_heads * head_dim, hidden], v_b.clone())
                .unwrap();
            let bq_c = cpu_ref
                .upload_dense_weight(DType::F32, vec![q_heads * head_dim], qb_b.clone())
                .unwrap();

            let we_v = vk
                .upload_dense_weight(dt, vec![vocab, hidden], emb_b)
                .unwrap();
            let wvoc_v = we_v.clone();
            let wn1_v = vk.upload_dense_weight(dt, vec![hidden], n1_b).unwrap();
            let wn2_v = vk.upload_dense_weight(dt, vec![hidden], n2_b).unwrap();
            let wg_v = vk
                .upload_dense_weight(dt, vec![inter, hidden], g_b)
                .unwrap();
            let wu_v = vk
                .upload_dense_weight(dt, vec![inter, hidden], u_b)
                .unwrap();
            let wd_v = vk
                .upload_dense_weight(dt, vec![hidden, inter], d_b)
                .unwrap();
            let wq_v = vk
                .upload_dense_weight(dt, vec![q_heads * head_dim, hidden], q_b)
                .unwrap();
            let wk_v = vk
                .upload_dense_weight(dt, vec![kv_heads * head_dim, hidden], k_b)
                .unwrap();
            let wv_v = vk
                .upload_dense_weight(dt, vec![kv_heads * head_dim, hidden], v_b)
                .unwrap();
            let bq_v = vk
                .upload_dense_weight(DType::F32, vec![q_heads * head_dim], qb_b)
                .unwrap();

            let pre_s = vk.scope_stats();
            let pre_e = vk.context().execution_stats();
            let t0 = Instant::now();
            let scope = vk.begin_execution_scope().unwrap();
            let emb_v = vk.embedding_lookup(&we_v, tokens).unwrap();
            let h_v = vk.rms_norm(&emb_v, &wn1_v, eps).unwrap();
            let gu_v = vk
                .linear_grouped(
                    &h_v,
                    &[
                        LinearProjection::new(&wg_v, None),
                        LinearProjection::new(&wu_v, None),
                    ],
                )
                .unwrap();
            let act_v = vk.swiglu(&gu_v[0], &gu_v[1]).unwrap();
            let dn_v = vk.linear(&act_v, &wd_v, None).unwrap();
            let res_v = vk.add(&emb_v, &dn_v).unwrap();
            let no_v = vk.rms_norm(&res_v, &wn2_v, eps).unwrap();
            let last_v = vk.slice_last_row(&no_v).unwrap();
            let logits_v = vk.linear_exact(&last_v, &wvoc_v, None).unwrap();
            let sub = scope.finish().unwrap();
            let mid_s = vk.scope_stats();
            let logits_gpu = vk.tensor_to_f32_vec(&logits_v).unwrap();
            let wall_ns = t0.elapsed().as_nanos() as u64;
            let post_s = vk.scope_stats();
            let post_e = vk.context().execution_stats();
            let _ = sub;

            // CPU chain
            let emb_c = cpu_ref.embedding_lookup(&we_c, tokens).unwrap();
            let h_c = cpu_ref.rms_norm(&emb_c, &wn1_c, eps).unwrap();
            let gu_c = cpu_ref
                .linear_grouped(
                    &h_c,
                    &[
                        LinearProjection::new(&wg_c, None),
                        LinearProjection::new(&wu_c, None),
                    ],
                )
                .unwrap();
            let act_c = cpu_ref.swiglu(&gu_c[0], &gu_c[1]).unwrap();
            let dn_c = cpu_ref.linear(&act_c, &wd_c, None).unwrap();
            let res_c = cpu_ref.add(&emb_c, &dn_c).unwrap();
            let no_c = cpu_ref.rms_norm(&res_c, &wn2_c, eps).unwrap();
            let last_c = cpu_ref.slice_last_row(&no_c).unwrap();
            let logits_cpu = cpu_ref
                .tensor_to_f32_vec(&cpu_ref.linear_exact(&last_c, &we_c, None).unwrap())
                .unwrap();

            // QKV + RoPE chain
            let scope2 = vk.begin_execution_scope().unwrap();
            let qkv_v = vk
                .linear_grouped(
                    &h_v,
                    &[
                        LinearProjection::new(&wq_v, Some(&bq_v)),
                        LinearProjection::new(&wk_v, None),
                        LinearProjection::new(&wv_v, None),
                    ],
                )
                .unwrap();
            let qr_v = vk
                .rope_split_half(
                    &vk.reshape(&qkv_v[0], vec![tokens.len(), q_heads, head_dim])
                        .unwrap(),
                    theta,
                    37,
                )
                .unwrap();
            let _ = scope2.finish().unwrap();
            let qr_gpu = vk.tensor_to_f32_vec(&qr_v).unwrap();
            let qkv_c = cpu_ref
                .linear_grouped(
                    &h_c,
                    &[
                        LinearProjection::new(&wq_c, Some(&bq_c)),
                        LinearProjection::new(&wk_c, None),
                        LinearProjection::new(&wv_c, None),
                    ],
                )
                .unwrap();
            let qr_cpu = cpu_ref
                .tensor_to_f32_vec(
                    &cpu_ref
                        .rope_split_half(
                            &cpu_ref
                                .reshape(&qkv_c[0], vec![tokens.len(), q_heads, head_dim])
                                .unwrap(),
                            theta,
                            37,
                        )
                        .unwrap(),
                )
                .unwrap();

            let m_mlp = compare(&logits_cpu, &logits_gpu);
            let m_qkv = compare(&qr_cpu, &qr_gpu);
            assert_eq!(mid_s.host_readback_count, pre_s.host_readback_count);
            assert_eq!(argmax(&logits_gpu), argmax(&logits_cpu));

            chain_rows.push(json!({
                "device": d.name,
                "weight_dtype": dt.to_string(),
                "seq_len": tokens.len(),
                "vocab": vocab,
                "hidden": hidden,
                "intermediate": inter,
                "no_intermediate_readbacks": mid_s.host_readback_count == pre_s.host_readback_count,
                "final_readback_count": post_s.host_readback_count - pre_s.host_readback_count,
                "final_readback_bytes": post_s.host_readback_bytes - pre_s.host_readback_bytes,
                "chain_submissions": post_s.batches_submitted - pre_s.batches_submitted,
                "chain_dispatches": post_e.dispatch_count - pre_e.dispatch_count,
                "chain_wall_ms": wall_ns as f64 / 1e6,
                "argmax_match": argmax(&logits_gpu) == argmax(&logits_cpu),
                "mlp_vocab_metrics": metrics_json(&m_mlp, "max_abs <= 1e-3, cos >= 0.99999, exact argmax", m_mlp.max_abs <= 1e-3),
                "qkv_rope_metrics": metrics_json(&m_qkv, "max_abs <= 1e-4", m_qkv.max_abs <= 1e-4),
            }));
        }

        vk.reclaim_idle_memory();
        vk_sub.reclaim_idle_memory();
    }

    write_json(
        &out_dir,
        "tensor_ownership.json",
        &json!({ "schema_version": 1, "devices": tensor_own_devs }),
    );
    write_json(
        &out_dir,
        "dense_storage.json",
        &json!({ "schema_version": 1, "devices": storage_devs }),
    );
    write_json(
        &out_dir,
        "embedding_parity.json",
        &json!({ "schema_version": 1, "cases": emb_rows }),
    );
    write_json(
        &out_dir,
        "matvec_parity.json",
        &json!({ "schema_version": 1, "cases": matvec_rows, "large_vocab_projections": matvec_vocab_rows }),
    );
    write_json(
        &out_dir,
        "matmul_parity.json",
        &json!({ "schema_version": 1, "cases": matmul_rows }),
    );
    write_json(
        &out_dir,
        "linear_parity.json",
        &json!({ "schema_version": 1, "cases": linear_rows }),
    );
    write_json(
        &out_dir,
        "rmsnorm_parity.json",
        &json!({ "schema_version": 1, "cases": rms_rows }),
    );
    write_json(
        &out_dir,
        "rope_parity.json",
        &json!({ "schema_version": 1, "cases": rope_rows }),
    );
    write_json(
        &out_dir,
        "elementwise_parity.json",
        &json!({ "schema_version": 1, "cases": elem_rows }),
    );
    write_json(
        &out_dir,
        "grouped_projection_parity.json",
        &json!({ "schema_version": 1, "cases": grouped_rows }),
    );
    write_json(
        &out_dir,
        "chained_execution.json",
        &json!({ "schema_version": 1, "cases": chain_rows }),
    );

    // -------------------------------------------------------------------------
    // 14. execution_scope.json — Scope Semantics + Batching Benchmark (A vs B vs C)
    // -------------------------------------------------------------------------
    let mut scope_devs = Vec::new();
    for d in &phys_devs {
        println!(
            "Running execution scope & batching benchmarks on [{}] {}...",
            d.index, d.name
        );
        let vk = VkBackend::try_new(
            VkBackendConfig::default()
                .with_device(VkDeviceSelector::Index(d.index))
                .with_memory_budget(large_budget()),
        )
        .unwrap();

        let (m_dim, hidden, inter) = (1usize, 1024usize, 2048usize);
        let x = vk
            .upload_f32_tensor(vec![m_dim, hidden], &det_f32(hidden, 3001, 0.5))
            .unwrap();
        let wn = vk
            .upload_dense_weight(
                DType::F32,
                vec![hidden],
                det_norm_bytes(DType::F32, hidden, 3002),
            )
            .unwrap();
        let wg = vk
            .upload_dense_weight(
                DType::F16,
                vec![inter, hidden],
                det_weight_bytes(DType::F16, inter * hidden, 3003, 0.1),
            )
            .unwrap();
        let wu = vk
            .upload_dense_weight(
                DType::F16,
                vec![inter, hidden],
                det_weight_bytes(DType::F16, inter * hidden, 3004, 0.1),
            )
            .unwrap();
        let wd = vk
            .upload_dense_weight(
                DType::F16,
                vec![hidden, inter],
                det_weight_bytes(DType::F16, hidden * inter, 3005, 0.1),
            )
            .unwrap();

        // Warm pipelines once.
        {
            let sc = vk.begin_execution_scope().unwrap();
            let h = vk.rms_norm(&x, &wn, 1e-5).unwrap();
            let g = vk.linear(&h, &wg, None).unwrap();
            let u = vk.linear(&h, &wu, None).unwrap();
            let s = vk.swiglu(&g, &u).unwrap();
            let dn = vk.linear(&s, &wd, None).unwrap();
            let r = vk.add(&x, &dn).unwrap();
            let _ = sc.finish().unwrap();
            let _ = vk.tensor_to_f32_vec(&r).unwrap();
        }

        let iters = 25usize;
        // Execution A: Submit and wait after EVERY individual operator (6 ops = 6 submissions + 6 waits).
        let mut wall_a = Vec::with_capacity(iters);
        let mut gpu_a = Vec::with_capacity(iters);
        let pre_ea = vk.context().execution_stats();
        let pre_sa = vk.scope_stats();
        for _ in 0..iters {
            let g0 = vk
                .context()
                .execution_stats()
                .total_gpu_execution_ns
                .unwrap_or(0);
            let t0 = Instant::now();
            let h = vk.rms_norm(&x, &wn, 1e-5).unwrap();
            vk.synchronize().unwrap();
            let g = vk.linear(&h, &wg, None).unwrap();
            vk.synchronize().unwrap();
            let u = vk.linear(&h, &wu, None).unwrap();
            vk.synchronize().unwrap();
            let s = vk.swiglu(&g, &u).unwrap();
            vk.synchronize().unwrap();
            let dn = vk.linear(&s, &wd, None).unwrap();
            vk.synchronize().unwrap();
            let r = vk.add(&x, &dn).unwrap();
            vk.synchronize().unwrap();
            wall_a.push(t0.elapsed().as_nanos() as u64);
            let g1 = vk
                .context()
                .execution_stats()
                .total_gpu_execution_ns
                .unwrap_or(0);
            gpu_a.push(g1.saturating_sub(g0));
            drop(r);
        }
        let post_ea = vk.context().execution_stats();
        let post_sa = vk.scope_stats();

        // Execution B: Bounded command batch inside 1 execution scope (independent linear calls).
        let mut wall_b = Vec::with_capacity(iters);
        let mut gpu_b = Vec::with_capacity(iters);
        let pre_eb = vk.context().execution_stats();
        let pre_sb = vk.scope_stats();
        for _ in 0..iters {
            let g0 = vk
                .context()
                .execution_stats()
                .total_gpu_execution_ns
                .unwrap_or(0);
            let t0 = Instant::now();
            let sc = vk.begin_execution_scope().unwrap();
            let h = vk.rms_norm(&x, &wn, 1e-5).unwrap();
            let g = vk.linear(&h, &wg, None).unwrap();
            let u = vk.linear(&h, &wu, None).unwrap();
            let s = vk.swiglu(&g, &u).unwrap();
            let dn = vk.linear(&s, &wd, None).unwrap();
            let r = vk.add(&x, &dn).unwrap();
            if let Some(sub) = sc.finish().unwrap() {
                let _ = sub.wait().unwrap();
            }
            wall_b.push(t0.elapsed().as_nanos() as u64);
            let g1 = vk
                .context()
                .execution_stats()
                .total_gpu_execution_ns
                .unwrap_or(0);
            gpu_b.push(g1.saturating_sub(g0));
            drop(r);
        }
        let post_eb = vk.context().execution_stats();
        let post_sb = vk.scope_stats();

        // Execution C: Grouped sibling projections (Gate+Up via linear_grouped) in 1 command batch!
        let mut wall_c = Vec::with_capacity(iters);
        let mut gpu_c = Vec::with_capacity(iters);
        let pre_ec = vk.context().execution_stats();
        let pre_sc = vk.scope_stats();
        for _ in 0..iters {
            let g0 = vk
                .context()
                .execution_stats()
                .total_gpu_execution_ns
                .unwrap_or(0);
            let t0 = Instant::now();
            let sc = vk.begin_execution_scope().unwrap();
            let h = vk.rms_norm(&x, &wn, 1e-5).unwrap();
            let gu = vk
                .linear_grouped(
                    &h,
                    &[
                        LinearProjection::new(&wg, None),
                        LinearProjection::new(&wu, None),
                    ],
                )
                .unwrap();
            let s = vk.swiglu(&gu[0], &gu[1]).unwrap();
            let dn = vk.linear(&s, &wd, None).unwrap();
            let r = vk.add(&x, &dn).unwrap();
            if let Some(sub) = sc.finish().unwrap() {
                let _ = sub.wait().unwrap();
            }
            wall_c.push(t0.elapsed().as_nanos() as u64);
            let g1 = vk
                .context()
                .execution_stats()
                .total_gpu_execution_ns
                .unwrap_or(0);
            gpu_c.push(g1.saturating_sub(g0));
            drop(r);
        }
        let post_ec = vk.context().execution_stats();
        let post_sc = vk.scope_stats();

        // Verify scope conflict + cancellation semantics.
        let s1 = vk.begin_execution_scope().unwrap();
        let conflict_rejected = matches!(
            vk.begin_execution_scope(),
            Err(VkBackendError::ExecutionScopeConflict(_))
        );
        let cancelled_t = vk.add(&x, &x).unwrap();
        s1.cancel();
        let invalidated_rejected =
            cancelled_t.is_invalidated() && vk.tensor_to_f32_vec(&cancelled_t).is_err();

        let sum_a = summarize_ns(&wall_a);
        let sum_b = summarize_ns(&wall_b);
        let sum_c = summarize_ns(&wall_c);
        let speedup_b =
            sum_a["median_ms"].as_f64().unwrap() / sum_b["median_ms"].as_f64().unwrap().max(1e-6);
        let speedup_c =
            sum_a["median_ms"].as_f64().unwrap() / sum_c["median_ms"].as_f64().unwrap().max(1e-6);

        scope_devs.push(json!({
            "device_index": d.index,
            "device_name": d.name,
            "workload": "FFN block (rms_norm + gate + up + swiglu + down + residual add), [1, 1024] -> 2048 -> 1024, F16 weights",
            "iterations": iters,
            "execution_a_per_op_sync": {
                "wall": sum_a,
                "gpu_ts": summarize_ns(&gpu_a),
                "submissions_total": post_ea.submission_count - pre_ea.submission_count,
                "barriers_total": post_ea.barrier_count - pre_ea.barrier_count,
                "host_readbacks": post_sa.host_readback_count - pre_sa.host_readback_count,
            },
            "execution_b_bounded_batch": {
                "wall": sum_b,
                "gpu_ts": summarize_ns(&gpu_b),
                "submissions_total": post_eb.submission_count - pre_eb.submission_count,
                "barriers_total": post_eb.barrier_count - pre_eb.barrier_count,
                "host_readbacks": post_sb.host_readback_count - pre_sb.host_readback_count,
                "wall_speedup_vs_a": speedup_b,
            },
            "execution_c_grouped_batch": {
                "wall": sum_c,
                "gpu_ts": summarize_ns(&gpu_c),
                "submissions_total": post_ec.submission_count - pre_ec.submission_count,
                "barriers_total": post_ec.barrier_count - pre_ec.barrier_count,
                "redundant_barriers_avoided": post_sc.redundant_barriers_avoided - pre_sc.redundant_barriers_avoided,
                "host_readbacks": post_sc.host_readback_count - pre_sc.host_readback_count,
                "wall_speedup_vs_a": speedup_c,
            },
            "scope_ownership_checks": {
                "overlapping_scope_rejected": conflict_rejected,
                "cancelled_tensor_invalidated_and_rejected": invalidated_rejected,
            },
            "activation_pool_stats": vk.activation_pool_stats(),
        }));
        drop((x, wn, wg, wu, wd, cancelled_t));
        vk.reclaim_idle_memory();
    }
    write_json(
        &out_dir,
        "execution_scope.json",
        &json!({ "schema_version": 1, "devices": scope_devs }),
    );

    // -------------------------------------------------------------------------
    // 15. memory.json — Discrete & UMA Accounting, Dedup, Scratch & Isolated Weight
    // -------------------------------------------------------------------------
    let mut mem_devs = Vec::new();
    for d in &phys_devs {
        let bk = VkBackend::try_new(
            VkBackendConfig::default()
                .with_device(VkDeviceSelector::Index(d.index))
                .with_memory_budget(VkMemoryBudgetConfig {
                    max_device_local_bytes: 32 * 1024 * 1024,
                    max_host_visible_bytes: 16 * 1024 * 1024,
                    max_staging_bytes: 8 * 1024 * 1024,
                    max_in_flight_bytes: 512 * 1024,
                    max_allocation_count: 128,
                    slab_size_bytes: 4 * 1024 * 1024,
                    staging_chunk_bytes: 256 * 1024,
                })
                .with_max_scratch_bytes(256),
        )
        .unwrap();

        let w = bk
            .upload_dense_weight(DType::F16, vec![64, 64], vec![0u8; 8192])
            .unwrap();
        let x = bk.upload_f32_tensor(vec![1, 64], &[0.5f32; 64]).unwrap();
        let sc = bk.begin_execution_scope().unwrap();
        let mut cur = x.clone();
        for _ in 0..8 {
            cur = bk.matvec(&cur, &w).unwrap();
        }
        let during_record = bk.context().memory_stats();
        let _ = sc.finish().unwrap();
        let _ = bk.tensor_to_f32_vec(&cur).unwrap();

        let w_big = bk
            .upload_dense_weight(DType::F16, vec![2048, 512], vec![0u8; 2 * 1024 * 1024])
            .unwrap();
        let x_big = bk.upload_f32_tensor(vec![1, 512], &[0.01f32; 512]).unwrap();
        let y_big = bk.matvec(&x_big, &w_big).unwrap();
        let _ = bk.tensor_to_f32_vec(&y_big).unwrap();
        let after_isolated = bk.context().memory_stats();

        let scratch_rejected = bk.embedding_lookup(&w, &vec![0u32; 128]).is_err();
        let budget_rejected = bk
            .upload_dense_weight(DType::F32, vec![4096, 4096], vec![0u8; 64 * 1024 * 1024])
            .is_err();

        drop((w, x, cur, w_big, x_big, y_big));
        bk.reclaim_idle_memory();
        let post_reclaim = bk.context().memory_stats();

        mem_devs.push(json!({
            "device_index": d.index,
            "device_name": d.name,
            "device_kind": d.kind,
            "unified_memory_architecture": d.capabilities.unified_memory_architecture,
            "during_8x_matvec_recording": during_record,
            "after_oversized_2mib_weight_isolated_admission": after_isolated,
            "scratch_budget_exhaustion_rejected": scratch_rejected,
            "device_local_budget_exhaustion_rejected": budget_rejected,
            "post_reclaim": post_reclaim,
        }));
    }
    write_json(
        &out_dir,
        "memory.json",
        &json!({ "schema_version": 1, "devices": mem_devs }),
    );

    // -------------------------------------------------------------------------
    // 16. resource_stability.json — 100 Chains + 1,000 Dispatches + Tight Budget
    // -------------------------------------------------------------------------
    let mut stab_devs = Vec::new();
    for d in &phys_devs {
        println!(
            "Running stability stress (100 chains + 1,000 dispatches) on [{}] {}...",
            d.index, d.name
        );
        let bk = VkBackend::try_new(
            VkBackendConfig::default()
                .with_device(VkDeviceSelector::Index(d.index))
                .with_memory_budget(VkMemoryBudgetConfig {
                    max_device_local_bytes: 32 * 1024 * 1024,
                    max_host_visible_bytes: 16 * 1024 * 1024,
                    max_staging_bytes: 8 * 1024 * 1024,
                    max_in_flight_bytes: 16 * 1024 * 1024,
                    max_allocation_count: 256,
                    slab_size_bytes: 4 * 1024 * 1024,
                    staging_chunk_bytes: 2 * 1024 * 1024,
                })
                .with_max_activation_pool_bytes(4 * 1024 * 1024),
        )
        .unwrap();

        let (vocab, hidden, inter) = (128usize, 128usize, 256usize);
        let w_emb = bk
            .upload_dense_weight(
                DType::F16,
                vec![vocab, hidden],
                det_weight_bytes(DType::F16, vocab * hidden, 4001, 0.2),
            )
            .unwrap();
        let w_norm = bk
            .upload_dense_weight(
                DType::F16,
                vec![hidden],
                det_norm_bytes(DType::F16, hidden, 4002),
            )
            .unwrap();
        let w_gate = bk
            .upload_dense_weight(
                DType::F16,
                vec![inter, hidden],
                det_weight_bytes(DType::F16, inter * hidden, 4003, 0.2),
            )
            .unwrap();
        let w_up = bk
            .upload_dense_weight(
                DType::F16,
                vec![inter, hidden],
                det_weight_bytes(DType::F16, inter * hidden, 4004, 0.2),
            )
            .unwrap();
        let w_down = bk
            .upload_dense_weight(
                DType::F16,
                vec![hidden, inter],
                det_weight_bytes(DType::F16, hidden * inter, 4005, 0.2),
            )
            .unwrap();

        // 100 synthetic chains + 100 weight clones + 100 reshapes & slices + 100 grouped projections!
        for i in 0..100usize {
            let w_vocab = w_emb.clone();
            assert!(w_emb.ptr_eq(&w_vocab));
            let sc = bk.begin_execution_scope().unwrap();
            let emb = bk
                .embedding_lookup(&w_emb, &[(i % vocab) as u32, ((i + 1) % vocab) as u32])
                .unwrap();
            let r_view = bk.reshape(&emb, vec![2, 4, 32]).unwrap();
            let back_2d = bk.reshape(&r_view, vec![2, hidden]).unwrap();
            let h = bk.rms_norm(&back_2d, &w_norm, 1e-5).unwrap();
            let gu = bk
                .linear_grouped(
                    &h,
                    &[
                        LinearProjection::new(&w_gate, None),
                        LinearProjection::new(&w_up, None),
                    ],
                )
                .unwrap();
            let act = bk.swiglu(&gu[0], &gu[1]).unwrap();
            let dn = bk.linear(&act, &w_down, None).unwrap();
            let res = bk.add(&back_2d, &dn).unwrap();
            let last = bk.slice_last_row(&res).unwrap();
            let logits = bk.linear(&last, &w_vocab, None).unwrap();
            let _ = sc.finish().unwrap();
            let out = bk.tensor_to_f32_vec(&logits).unwrap();
            assert_eq!(out.len(), vocab);
        }
        let after_100_chains = bk.context().memory_stats();

        // 1,000 repeated representative tensor dispatches (in bounded 20-dispatch scopes = 50 scopes).
        let x1 = bk
            .upload_f32_tensor(vec![1, hidden], &det_f32(hidden, 4010, 0.5))
            .unwrap();
        let x2 = bk
            .upload_f32_tensor(vec![1, hidden], &det_f32(hidden, 4011, 0.5))
            .unwrap();
        for _ in 0..50 {
            let sc = bk.begin_execution_scope().unwrap();
            let mut cur = x1.clone();
            for _ in 0..20 {
                cur = bk.add(&cur, &x2).unwrap();
            }
            if let Some(sub) = sc.finish().unwrap() {
                let _ = sub.wait().unwrap();
            }
        }
        let after_1000_dispatches = bk.context().memory_stats();
        let desc_stats = bk.context().descriptor_stats();
        let pipe_stats = bk.context().pipeline_stats();
        let cmd_stats = bk.context().command_stats();
        let pool_stats = bk.activation_pool_stats();

        drop((w_emb, w_norm, w_gate, w_up, w_down, x1, x2));
        bk.reclaim_idle_memory();
        let final_mem = bk.context().memory_stats();
        assert_eq!(final_mem.allocation_count, 0);
        assert_eq!(final_mem.live_allocation_bytes, 0);

        stab_devs.push(json!({
            "device_index": d.index,
            "device_name": d.name,
            "synthetic_chains_executed": 100,
            "repeated_dispatches_executed": 1000,
            "after_100_chains_memory": after_100_chains,
            "after_1000_dispatches_memory": after_1000_dispatches,
            "descriptor_stats": desc_stats,
            "pipeline_stats": pipe_stats,
            "command_stats": cmd_stats,
            "activation_pool_stats": pool_stats,
            "final_memory_after_teardown": final_mem,
        }));
    }
    write_json(
        &out_dir,
        "resource_stability.json",
        &json!({ "schema_version": 1, "devices": stab_devs }),
    );

    // -------------------------------------------------------------------------
    // 17. device_benchmarks.json — Dense Operators, Matvec, Matmul, Subgroup & CPU Comparison
    // -------------------------------------------------------------------------
    let mut cpu_matvec_benches = Vec::new();
    let mut cpu_matmul_benches = Vec::new();

    println!("Running CPU ExactFp32Simd baseline benchmarks...");
    let matvec_shapes: &[(usize, usize, &str)] = &[
        (512, 512, "square_512"),
        (1024, 1024, "square_1024"),
        (1536, 1536, "square_1536"),
        (2048, 2048, "square_2048"),
        (4096, 1536, "ffn_up_4096x1536"),
        (32_000, 1024, "vocab_32k_x1024"),
    ];
    for &dt in &[DType::F32, DType::F16, DType::BF16] {
        for &(n, k, label) in matvec_shapes {
            let x_c = CpuTensor::from_vec(vec![1, k], det_f32(k, 5001, 0.5)).unwrap();
            let w_c = cpu_simd
                .upload_dense_weight(dt, vec![n, k], det_weight_bytes(dt, n * k, 5002, 0.25))
                .unwrap();
            let _ = cpu_simd.matvec(&x_c, &w_c).unwrap();
            let trials = if n >= 32_000 { 5 } else { 9 };
            let mut ns = Vec::with_capacity(trials);
            for _ in 0..trials {
                let t0 = Instant::now();
                let _ = cpu_simd.matvec(&x_c, &w_c).unwrap();
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let sum = summarize_ns(&ns);
            let med_s = sum["median_ms"].as_f64().unwrap() / 1000.0;
            let bytes = (n as f64) * (k as f64) * ((dt.bits() / 8) as f64);
            let flops = 2.0 * (n as f64) * (k as f64);
            cpu_matvec_benches.push(json!({
                "label": label,
                "weight_dtype": dt.to_string(),
                "n": n,
                "k": k,
                "wall": sum,
                "effective_weight_bw_gb_s": if med_s > 0.0 { (bytes / 1e9) / med_s } else { 0.0 },
                "effective_gflops": if med_s > 0.0 { (flops / 1e9) / med_s } else { 0.0 },
            }));
        }
    }

    let matmul_seq_lens: &[usize] = &[1, 4, 16, 32, 64, 128];
    let matmul_geoms: &[(usize, usize, &str)] = &[
        (1024, 1024, "attn_1024x1024"),
        (2048, 2048, "attn_2048x2048"),
        (4096, 1536, "ffn_4096x1536"),
    ];
    for &dt in &[DType::F32, DType::F16, DType::BF16] {
        for &(n, k, label) in matmul_geoms {
            for &seq in matmul_seq_lens {
                if dt == DType::F32 && n == 4096 && seq == 128 {
                    continue;
                }
                let x_c = CpuTensor::from_vec(vec![seq, k], det_f32(seq * k, 6001, 0.5)).unwrap();
                let w_c = cpu_simd
                    .upload_dense_weight(dt, vec![n, k], det_weight_bytes(dt, n * k, 6002, 0.25))
                    .unwrap();
                let _ = cpu_simd.matmul(&x_c, &w_c).unwrap();
                let trials = if seq >= 64 { 3 } else { 5 };
                let mut ns = Vec::with_capacity(trials);
                for _ in 0..trials {
                    let t0 = Instant::now();
                    let _ = cpu_simd.matmul(&x_c, &w_c).unwrap();
                    ns.push(t0.elapsed().as_nanos() as u64);
                }
                let sum = summarize_ns(&ns);
                let med_s = sum["median_ms"].as_f64().unwrap() / 1000.0;
                let flops = 2.0 * (seq as f64) * (n as f64) * (k as f64);
                cpu_matmul_benches.push(json!({
                    "label": label,
                    "weight_dtype": dt.to_string(),
                    "m": seq,
                    "n": n,
                    "k": k,
                    "wall": sum,
                    "effective_gflops": if med_s > 0.0 { (flops / 1e9) / med_s } else { 0.0 },
                }));
            }
        }
    }

    let mut gpu_bench_devs = Vec::new();
    for d in &phys_devs {
        println!(
            "Running GPU operator, matvec, matmul & subgroup benchmarks on [{}] {}...",
            d.index, d.name
        );
        let bk = VkBackend::try_new(
            VkBackendConfig::default()
                .with_device(VkDeviceSelector::Index(d.index))
                .with_memory_budget(large_budget()),
        )
        .unwrap();
        let bk_sub = VkBackend::try_new(
            VkBackendConfig::default()
                .with_device(VkDeviceSelector::Index(d.index))
                .with_memory_budget(large_budget())
                .with_subgroup_ops(true),
        )
        .unwrap();
        let has_sub = bk_sub
            .context()
            .enabled_features()
            .subgroup_arithmetic_compute;

        // Cold pipeline creation time for representative dense shaders.
        let mut cold_pipes = Vec::new();
        for shader in [
            DenseShader::MatvecF16,
            DenseShader::Matmul64x64F16,
            DenseShader::RmsNormF16,
            DenseShader::RopeSplitHalf,
            DenseShader::Swiglu,
        ] {
            let desc = VkComputePipelineDesc {
                name: format!("cold_{}", shader.name()),
                entry_point: "main".into(),
                storage_buffer_count: shader.storage_buffer_count(),
                push_constant_bytes: shader.push_constant_bytes(),
                workgroup_size: shader.workgroup_size(),
            };
            let p = bk
                .context()
                .pipeline_registry()
                .create_uncached(&desc, shader.spv_bytes())
                .unwrap();
            cold_pipes.push(json!({
                "shader": shader.name(),
                "creation_ms": p.creation_duration_ns() as f64 / 1e6,
            }));
        }

        // General operator suite via VkBackend::run_dense_benchmark.
        let mut op_reports = Vec::new();
        for &(op, dt) in &[
            (VkBenchmarkOperator::Embedding, DType::F16),
            (VkBenchmarkOperator::RmsNorm, DType::F16),
            (VkBenchmarkOperator::RmsNorm, DType::F32),
            (VkBenchmarkOperator::Rope, DType::F32),
            (VkBenchmarkOperator::Swiglu, DType::F32),
            (VkBenchmarkOperator::Add, DType::F32),
            (VkBenchmarkOperator::Grouped, DType::F16),
            (VkBenchmarkOperator::Chain, DType::F16),
            (VkBenchmarkOperator::Chain, DType::BF16),
            (VkBenchmarkOperator::Chain, DType::F32),
        ] {
            let cfg = VkDenseBenchmarkConfig::default_for(op, dt);
            op_reports.push(bk.run_dense_benchmark(&cfg).unwrap());
        }

        // Matvec matrix (portable + optional subgroup).
        let mut mv_reports = Vec::new();
        for &dt in &[DType::F32, DType::F16, DType::BF16] {
            for &(n, k, label) in matvec_shapes {
                let cfg = VkDenseBenchmarkConfig {
                    operator: VkBenchmarkOperator::Matvec,
                    weight_dtype: dt,
                    m: 1,
                    n,
                    k,
                    warmup_iters: 3,
                    measure_iters: if n >= 32_000 { 7 } else { 11 },
                };
                let port = bk.run_dense_benchmark(&cfg).unwrap();
                let sub = if has_sub {
                    Some(bk_sub.run_dense_benchmark(&cfg).unwrap())
                } else {
                    None
                };
                mv_reports.push(json!({
                    "label": label,
                    "portable": port,
                    "subgroup": sub,
                }));
            }
        }

        // Matmul matrix (seq = 1, 4, 16, 32, 64, 128).
        let mut mm_reports = Vec::new();
        for &dt in &[DType::F32, DType::F16, DType::BF16] {
            for &(n, k, label) in matmul_geoms {
                for &seq in matmul_seq_lens {
                    let op = if seq == 1 {
                        VkBenchmarkOperator::Matvec
                    } else {
                        VkBenchmarkOperator::Matmul
                    };
                    let cfg = VkDenseBenchmarkConfig {
                        operator: op,
                        weight_dtype: dt,
                        m: seq,
                        n,
                        k,
                        warmup_iters: 2,
                        measure_iters: if seq >= 64 { 5 } else { 9 },
                    };
                    mm_reports.push(json!({
                        "label": label,
                        "m": seq,
                        "n": n,
                        "k": k,
                        "report": bk.run_dense_benchmark(&cfg).unwrap(),
                    }));
                }
            }
        }

        gpu_bench_devs.push(json!({
            "device_index": d.index,
            "device_name": d.name,
            "device_kind": d.kind,
            "subgroup_supported_and_enabled": has_sub,
            "cold_pipeline_creation": cold_pipes,
            "operator_benchmarks": op_reports,
            "matvec_benchmarks": mv_reports,
            "matmul_benchmarks": mm_reports,
        }));
        bk.reclaim_idle_memory();
        bk_sub.reclaim_idle_memory();
    }

    write_json(
        &out_dir,
        "device_benchmarks.json",
        &json!({
            "schema_version": 1,
            "cpu_exact_fp32_simd": {
                "kernel_report": format!("{:?}", cpu_simd.kernel_report()),
                "matvec_benchmarks": cpu_matvec_benches,
                "matmul_benchmarks": cpu_matmul_benches,
            },
            "vulkan_gpus": gpu_bench_devs,
        }),
    );

    // -------------------------------------------------------------------------
    // 18. validation_messages.json — Khronos Validation + Sync Validation + GPU-AV Probe
    // -------------------------------------------------------------------------
    let mut val_devs = Vec::new();
    for d in &phys_devs {
        println!(
            "Running Khronos Validation + Sync Validation sweep on [{}] {}...",
            d.index, d.name
        );
        let mut cfg = VkBackendConfig::default().with_device(VkDeviceSelector::Index(d.index));
        cfg.validation = VkValidationConfig::enabled_with_sync();
        let bk = VkBackend::try_new(cfg).unwrap();
        let st = bk.run_dense_ops_self_test().unwrap();
        assert!(st.passed);
        assert_eq!(st.validation_errors, 0);
        let msgs = bk.context().validation_messages();

        // Also run optional subgroup self-test under validation if supported.
        let subgroup_val = if d.capabilities.hardware_supported.subgroup_compute_supported
            && d.capabilities.hardware_supported.subgroup_arithmetic
            && d.capabilities.hardware_supported.subgroup_size == 32
        {
            let mut scfg = VkBackendConfig::default()
                .with_device(VkDeviceSelector::Index(d.index))
                .with_subgroup_ops(true);
            scfg.validation = VkValidationConfig::enabled_with_sync();
            let sbk = VkBackend::try_new(scfg).unwrap();
            let sst = sbk.run_dense_ops_self_test().unwrap();
            assert!(sst.passed && sst.validation_errors == 0);
            Some(json!({
                "passed": sst.passed,
                "validation_errors": sst.validation_errors,
                "validation_warnings": sst.validation_warnings,
            }))
        } else {
            None
        };

        // Probe GPU-Assisted Validation (VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT).
        let gpu_av_probe = {
            let mut gcfg = VkBackendConfig::default().with_device(VkDeviceSelector::Index(d.index));
            gcfg.validation = VkValidationConfig {
                enabled: true,
                enable_synchronization_validation: false,
                enable_gpu_assisted: true,
                fail_on_validation_error: false,
            };
            match VkBackend::try_new(gcfg) {
                Ok(gbk) => match gbk.run_dense_ops_self_test() {
                    Ok(gst) => json!({
                        "status": if gst.passed && gst.validation_errors == 0 { "PASS" } else { "FAIL" },
                        "gpu_assisted_enabled": gbk.context().enabled_features().gpu_assisted_validation,
                        "passed": gst.passed,
                        "validation_errors": gst.validation_errors,
                        "validation_warnings": gst.validation_warnings,
                        "message_count": gbk.context().validation_messages().len(),
                    }),
                    Err(e) => json!({
                        "status": "UNAVAILABLE_OR_ERROR",
                        "detail": e.to_string(),
                    }),
                },
                Err(e) => json!({
                    "status": "UNAVAILABLE_OR_ERROR",
                    "detail": e.to_string(),
                }),
            }
        };

        val_devs.push(json!({
            "device_index": d.index,
            "device_name": d.name,
            "device_kind": d.kind,
            "validation_enabled": bk.context().enabled_features().validation_layers,
            "sync_validation_enabled": bk.context().enabled_features().synchronization_validation,
            "dense_ops_self_test_passed": st.passed,
            "error_count": st.validation_errors,
            "warning_count": st.validation_warnings,
            "total_captured_messages": msgs.len(),
            "messages": msgs,
            "subgroup_self_test_validation": subgroup_val,
            "gpu_assisted_validation_probe": gpu_av_probe,
        }));
    }
    write_json(
        &out_dir,
        "validation_messages.json",
        &json!({ "schema_version": 1, "devices": val_devs }),
    );

    println!("Runtime 6B qualification harness completed cleanly (18 JSON files written).");
}
