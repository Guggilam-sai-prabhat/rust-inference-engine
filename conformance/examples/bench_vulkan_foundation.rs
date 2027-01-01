//! Runtime Milestone 6A — Native Vulkan Foundation Qualification & Benchmark Harness.
//!
//! Executes physical GPU capability inspection, feature admission checks, memory
//! budget & suballocation verification, transfer benchmarks (4 KiB..256 MiB),
//! compute differential parity & microbenchmarks, synchronization & resource-lifetime
//! verification, stability stress tests (100 cycles + 1,000 dispatches), and Khronos
//! Validation + Synchronization Validation sweeps, writing raw JSON evidence under
//! `validation/runtime-6a/results/`.
#![forbid(unsafe_code)]

use engine_backend::Backend;
use engine_backend_vk::{
    align_non_coherent_range, generate_deterministic_self_test_inputs, select_physical_device,
    verify_chained_add_scale_reference, FoundationShader, VkBackend, VkBackendConfig,
    VkBackendError, VkBarrierKind, VkComputePipelineDesc, VkDeviceContext, VkDeviceSelector,
    VkInstanceContext, VkMemoryBudgetConfig, VkSelfTestConfig, VkStagingKind, VkValidationConfig,
};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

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

fn main() {
    let out_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("validation/runtime-6a/results"));
    fs::create_dir_all(&out_dir).expect("create results dir");

    let instance =
        VkInstanceContext::new(&VkValidationConfig::default()).expect("Vulkan loader required");
    let devices = instance
        .enumerate_devices()
        .expect("enumerate physical devices");
    let primary_idx = select_physical_device(&devices, &VkDeviceSelector::Auto, false)
        .expect("primary physical Vulkan 1.2+ GPU required");
    println!(
        "Primary GPU [{}]: {} ({}, Vulkan {})",
        primary_idx,
        devices[primary_idx].name,
        devices[primary_idx].kind,
        devices[primary_idx].api_version
    );

    // 1. device_capabilities.json (inspect ALL eligible physical GPUs)
    let mut inspection_reports = Vec::new();
    for dev in &devices {
        if dev.kind.is_physical_gpu() && dev.meets_compute_baseline() {
            let ctx = VkDeviceContext::from_instance(
                &instance,
                VkBackendConfig::default().with_device(VkDeviceSelector::Index(dev.index)),
            )
            .expect("inspect physical GPU");
            inspection_reports.push(ctx.inspect_report());
        }
    }
    write_json(
        &out_dir,
        "device_capabilities.json",
        &json!({
            "schema_version": 1,
            "loader_api_version": instance.loader_api_version().to_string(),
            "validation_layer_available": VkInstanceContext::is_validation_layer_available(),
            "enumerated_device_count": devices.len(),
            "primary_auto_selected_index": primary_idx,
            "inspected_physical_gpus": inspection_reports,
        }),
    );

    // 2. feature_admission.json
    let primary_ctx = VkDeviceContext::new(
        VkBackendConfig::default().with_device(VkDeviceSelector::Index(primary_idx)),
    )
    .expect("primary ctx");
    let invalid_index_err = select_physical_device(&devices, &VkDeviceSelector::Index(999), false)
        .err()
        .map(|e| e.to_string());
    let vk_backend = VkBackend::try_new(
        VkBackendConfig::default().with_device(VkDeviceSelector::Index(primary_idx)),
    )
    .expect("vk backend");
    let caps = vk_backend.capabilities();
    let fail_closed_upload = vk_backend
        .upload_dense_weight(engine_tensor::DType::F32, vec![4, 4], vec![0u8; 64])
        .err()
        .map(|e| e.to_string());
    write_json(
        &out_dir,
        "feature_admission.json",
        &json!({
            "schema_version": 1,
            "primary_device": primary_ctx.device_info().name,
            "primary_device_kind": primary_ctx.device_info().kind,
            "hardware_supported": primary_ctx.capabilities().hardware_supported,
            "runtime_enabled": primary_ctx.enabled_features(),
            "engine_implemented": primary_ctx.capabilities().engine_implemented,
            "hardware_neutral_execution_capabilities": {
                "supported_dense_dtypes_count": caps.supported_dense_dtypes.len(),
                "supported_linear_block_encodings_count": caps.supported_linear_block_encodings.len(),
                "supported_embedding_block_encodings_count": caps.supported_embedding_block_encodings.len(),
                "supported_norm_block_encodings_count": caps.supported_norm_block_encodings.len(),
                "max_context_len": caps.max_context_len,
                "max_kv_cache_bytes": caps.max_kv_cache_bytes,
            },
            "negative_admission_checks": {
                "invalid_index_999_rejected": invalid_index_err,
                "fail_closed_dense_upload_rejected": fail_closed_upload,
                "full_llm_inference_advertised": false,
            }
        }),
    );
    drop(vk_backend);

    // 3. memory.json
    let tight_cfg = VkBackendConfig::default()
        .with_device(VkDeviceSelector::Index(primary_idx))
        .with_memory_budget(VkMemoryBudgetConfig {
            max_device_local_bytes: 8 * 1024 * 1024,
            max_host_visible_bytes: 8 * 1024 * 1024,
            max_staging_bytes: 4 * 1024 * 1024,
            max_in_flight_bytes: 16 * 1024 * 1024,
            max_allocation_count: 64,
            slab_size_bytes: 4 * 1024 * 1024,
            staging_chunk_bytes: 1024 * 1024,
        });
    let mem_ctx = VkDeviceContext::new(tight_cfg).expect("mem ctx");
    let mut suballocs = Vec::new();
    for _ in 0..16 {
        suballocs.push(mem_ctx.create_device_local_buffer(65_536).unwrap());
    }
    let suballoc_stats = mem_ctx.memory_stats();
    let budget_exceeded_err = mem_ctx
        .create_device_local_buffer(8 * 1024 * 1024)
        .err()
        .map(|e| e.to_string());
    let stats_after_rejected = mem_ctx.memory_stats();
    let empty_buf = mem_ctx.create_device_local_buffer(0).unwrap();
    let empty_bind_err = empty_buf
        .validate_storage_binding("bench", 0, 0)
        .err()
        .map(|e| e.to_string());
    drop(suballocs);
    drop(empty_buf);
    mem_ctx.reclaim_idle_memory();
    let post_reclaim_stats = mem_ctx.memory_stats();

    // Non-coherent pure helper verification (host GPUs expose coherent-only host-visible memory).
    let non_coh_range = align_non_coherent_range(65, 30, 64, 100).unwrap().unwrap();
    write_json(
        &out_dir,
        "memory.json",
        &json!({
            "schema_version": 1,
            "device": mem_ctx.device_info().name,
            "exposes_physical_non_coherent_host_visible_memory": mem_ctx.capabilities().has_non_coherent_host_visible_memory,
            "non_coherent_physical_coverage": if mem_ctx.capabilities().has_non_coherent_host_visible_memory { "TESTED" } else { "UNSUPPORTED_ON_HOST_GPU (pure range logic unit-tested only)" },
            "non_coherent_pure_range_check": {
                "input": { "offset": 65, "size": 30, "atom": 64, "alloc_size": 100 },
                "aligned_offset": non_coh_range.offset,
                "aligned_size": non_coh_range.size
            },
            "slab_suballocation_16x64k": suballoc_stats,
            "budget_exceeded_rejection": budget_exceeded_err,
            "rollback_preserved_counts": stats_after_rejected.allocation_count == suballoc_stats.allocation_count
                && stats_after_rejected.live_allocation_bytes == suballoc_stats.live_allocation_bytes,
            "zero_length_storage_bind_rejection": empty_bind_err,
            "post_reclaim_stats": post_reclaim_stats,
        }),
    );
    drop(mem_ctx);

    // 4. transfers.json — Benchmark H2D, D2H (reused + cold), chunked, D2D across representative sizes
    //    on primary discrete GPU (GTX 1650 Ti) and secondary iGPU (Intel UHD Graphics) where present!
    let mut transfer_device_reports = Vec::new();
    for dev in &devices {
        if !dev.kind.is_physical_gpu() || !dev.meets_compute_baseline() {
            continue;
        }
        println!(
            "Running transfer benchmarks on [{}] {}...",
            dev.index, dev.name
        );
        let budget = VkMemoryBudgetConfig {
            max_device_local_bytes: 1024 * 1024 * 1024,
            max_host_visible_bytes: 512 * 1024 * 1024,
            max_staging_bytes: 300 * 1024 * 1024,
            max_in_flight_bytes: 768 * 1024 * 1024,
            max_allocation_count: 512,
            slab_size_bytes: 16 * 1024 * 1024,
            // Allow single-transfer staging up to 256 MiB for single-shot benchmarks;
            // we separately test chunked transfers with a 4 MiB chunk context!
            staging_chunk_bytes: 256 * 1024 * 1024,
        };
        let tctx = VkDeviceContext::new(
            VkBackendConfig::default()
                .with_device(VkDeviceSelector::Index(dev.index))
                .with_memory_budget(budget),
        )
        .expect("transfer bench ctx");

        let sizes_bytes: &[u64] = &[
            4 * 1024,
            64 * 1024,
            1024 * 1024,
            16 * 1024 * 1024,
            64 * 1024 * 1024,
            256 * 1024 * 1024,
        ];
        let mut size_rows = Vec::new();

        for &sz in sizes_bytes {
            // Keep 256 MiB trials bounded so host 8 GiB RAM stays comfortable.
            let trials = if sz >= 256 * 1024 * 1024 {
                3usize
            } else if sz >= 64 * 1024 * 1024 {
                5usize
            } else {
                9usize
            };

            let host_src = vec![0x3Cu8; sz as usize];
            let mut host_dst = vec![0u8; sz as usize];
            let dev_a = tctx.create_device_local_buffer(sz).expect("dev_a");
            let dev_b = tctx.create_device_local_buffer(sz).expect("dev_b");

            // Cold (fresh) staging upload & download (1 sample each before warming pool)
            let cold_up = tctx
                .transfer_engine()
                .upload_bytes_fresh_staging(&dev_a, 0, &host_src)
                .unwrap();
            let cold_dl = tctx
                .transfer_engine()
                .download_bytes_fresh_staging(&dev_a, 0, &mut host_dst)
                .unwrap();
            assert_eq!(host_dst[0], 0x3C);
            assert_eq!(host_dst[sz as usize - 1], 0x3C);

            // Warmup reused staging
            let _ = tctx.upload_bytes(&dev_a, 0, &host_src).unwrap();
            let _ = tctx.download_bytes(&dev_a, 0, &mut host_dst).unwrap();
            let _ = tctx.copy_buffer(&dev_a, &dev_b, 0, 0, sz).unwrap();

            let mut h2d_wall = Vec::with_capacity(trials);
            let mut h2d_gpu = Vec::new();
            let mut h2d_wait = Vec::with_capacity(trials);
            let mut d2h_wall = Vec::with_capacity(trials);
            let mut d2h_gpu = Vec::new();
            let mut d2h_wait = Vec::with_capacity(trials);
            let mut d2d_wall = Vec::with_capacity(trials);
            let mut d2d_gpu = Vec::new();

            for _ in 0..trials {
                let r_up = tctx.upload_bytes(&dev_a, 0, &host_src).unwrap();
                h2d_wall.push(r_up.wall_duration_ns);
                h2d_wait.push(r_up.staging_wait_ns);
                if let Some(g) = r_up.gpu_duration_ns {
                    h2d_gpu.push(g);
                }

                let r_cp = tctx.copy_buffer(&dev_a, &dev_b, 0, 0, sz).unwrap();
                d2d_wall.push(r_cp.wall_duration_ns);
                if let Some(g) = r_cp.gpu_duration_ns {
                    d2d_gpu.push(g);
                }

                let r_dl = tctx.download_bytes(&dev_b, 0, &mut host_dst).unwrap();
                d2h_wall.push(r_dl.wall_duration_ns);
                d2h_wait.push(r_dl.staging_wait_ns);
                if let Some(g) = r_dl.gpu_duration_ns {
                    d2h_gpu.push(g);
                }
            }

            let h2d_sum = summarize_ns(&h2d_wall);
            let d2h_sum = summarize_ns(&d2h_wall);
            let d2d_sum = summarize_ns(&d2d_wall);
            let h2d_med_s = h2d_sum["median_ms"].as_f64().unwrap() / 1000.0;
            let d2h_med_s = d2h_sum["median_ms"].as_f64().unwrap() / 1000.0;
            let d2d_med_s = d2d_sum["median_ms"].as_f64().unwrap() / 1000.0;
            let h2d_gbps = if h2d_med_s > 0.0 {
                (sz as f64 / 1e9) / h2d_med_s
            } else {
                0.0
            };
            let d2h_gbps = if d2h_med_s > 0.0 {
                (sz as f64 / 1e9) / d2h_med_s
            } else {
                0.0
            };
            // D2D reads `sz` + writes `sz` = 2*sz bytes moved on VRAM bus; report effective payload GB/s & 2x bus GB/s cleanly.
            let d2d_payload_gbps = if d2d_med_s > 0.0 {
                (sz as f64 / 1e9) / d2d_med_s
            } else {
                0.0
            };

            size_rows.push(json!({
                "size_bytes": sz,
                "trials": trials,
                "cold_h2d_wall_ms": cold_up.wall_duration_ns as f64 / 1e6,
                "cold_d2h_wall_ms": cold_dl.wall_duration_ns as f64 / 1e6,
                "reused_h2d": h2d_sum,
                "reused_h2d_wait": summarize_ns(&h2d_wait),
                "reused_h2d_gpu_ts": summarize_ns(&h2d_gpu),
                "reused_h2d_effective_gb_per_s": h2d_gbps,
                "reused_d2h": d2h_sum,
                "reused_d2h_wait": summarize_ns(&d2h_wait),
                "reused_d2h_gpu_ts": summarize_ns(&d2h_gpu),
                "reused_d2h_effective_gb_per_s": d2h_gbps,
                "d2d_copy": d2d_sum,
                "d2d_copy_gpu_ts": summarize_ns(&d2d_gpu),
                "d2d_payload_gb_per_s": d2d_payload_gbps,
                "d2d_rw_effective_gb_per_s": d2d_payload_gbps * 2.0,
            }));

            drop(dev_a);
            drop(dev_b);
            tctx.reclaim_idle_memory();
        }

        // Chunked 64 MiB transfer using 4 MiB bounded staging chunks (16 chunks).
        let chunk_ctx = VkDeviceContext::new(
            VkBackendConfig::default()
                .with_device(VkDeviceSelector::Index(dev.index))
                .with_memory_budget(VkMemoryBudgetConfig {
                    max_device_local_bytes: 256 * 1024 * 1024,
                    max_host_visible_bytes: 32 * 1024 * 1024,
                    max_staging_bytes: 16 * 1024 * 1024,
                    max_in_flight_bytes: 128 * 1024 * 1024,
                    max_allocation_count: 128,
                    slab_size_bytes: 16 * 1024 * 1024,
                    staging_chunk_bytes: 4 * 1024 * 1024,
                }),
        )
        .expect("chunked ctx");
        let chunk_sz = 64u64 * 1024 * 1024;
        let host_c = vec![0x7Au8; chunk_sz as usize];
        let mut host_c_out = vec![0u8; chunk_sz as usize];
        let dev_c = chunk_ctx.create_device_local_buffer(chunk_sz).unwrap();
        let ch_up = chunk_ctx.upload_bytes(&dev_c, 0, &host_c).unwrap();
        let ch_dl = chunk_ctx
            .download_bytes(&dev_c, 0, &mut host_c_out)
            .unwrap();
        assert_eq!(host_c_out[0], 0x7A);
        assert_eq!(host_c_out[chunk_sz as usize - 1], 0x7A);
        let chunk_staging_stats = chunk_ctx.staging_stats();
        let chunk_mem_peak = chunk_ctx.memory_stats().peak_live_allocation_bytes;

        let t_mem_peak = tctx.memory_stats().peak_live_allocation_bytes;
        let t_exec = tctx.execution_stats();
        transfer_device_reports.push(json!({
            "device_index": dev.index,
            "device_name": dev.name,
            "device_kind": dev.kind,
            "unified_memory_architecture": dev.capabilities.unified_memory_architecture,
            "topology_note": if dev.capabilities.unified_memory_architecture {
                "Integrated UMA GPU shares system DDR4 RAM; transfers copy within shared memory rather than across discrete PCIe VRAM."
            } else {
                "Discrete GPU with dedicated VRAM heap; H2D/D2H transfers traverse PCIe via bounded host-visible staging."
            },
            "peak_live_allocation_bytes": t_mem_peak,
            "execution_stats": t_exec,
            "single_transfer_benchmarks": size_rows,
            "chunked_64mib_4mib_chunks": {
                "size_bytes": chunk_sz,
                "chunk_bytes": 4 * 1024 * 1024,
                "h2d_chunks": ch_up.chunks,
                "h2d_wall_ms": ch_up.wall_duration_ns as f64 / 1e6,
                "h2d_effective_gb_per_s": (chunk_sz as f64 / 1e9) / (ch_up.wall_duration_ns as f64 / 1e9),
                "d2h_chunks": ch_dl.chunks,
                "d2h_wall_ms": ch_dl.wall_duration_ns as f64 / 1e6,
                "d2h_effective_gb_per_s": (chunk_sz as f64 / 1e9) / (ch_dl.wall_duration_ns as f64 / 1e9),
                "staging_stats": chunk_staging_stats,
                "peak_live_allocation_bytes": chunk_mem_peak,
            }
        }));
    }
    write_json(
        &out_dir,
        "transfers.json",
        &json!({
            "schema_version": 1,
            "devices": transfer_device_reports,
        }),
    );

    // 5. compute_parity.json — Parity + Compute Benchmarks on primary GPU (GTX 1650 Ti)
    println!("Running compute parity & benchmarks on primary GPU...");
    let cctx = VkDeviceContext::new(
        VkBackendConfig::default()
            .with_device(VkDeviceSelector::Index(primary_idx))
            .with_memory_budget(VkMemoryBudgetConfig {
                max_device_local_bytes: 512 * 1024 * 1024,
                max_host_visible_bytes: 128 * 1024 * 1024,
                max_staging_bytes: 64 * 1024 * 1024,
                max_in_flight_bytes: 256 * 1024 * 1024,
                max_allocation_count: 256,
                slab_size_bytes: 16 * 1024 * 1024,
                staging_chunk_bytes: 32 * 1024 * 1024,
            }),
    )
    .expect("compute ctx");

    let parity_sizes: &[u32] = &[1, 7, 255, 256, 257, 1025, 65_536, 1_048_576];
    let mut parity_rows = Vec::new();
    for &n in parity_sizes {
        let rep = cctx
            .run_self_test(&VkSelfTestConfig {
                elements: n,
                scale: 1.5,
                max_abs_tolerance: 1e-5,
            })
            .expect("self test parity");
        parity_rows.push(json!({
            "elements": n,
            "passed": rep.passed,
            "uploaded_bytes": rep.uploaded_bytes,
            "downloaded_bytes": rep.downloaded_bytes,
            "no_intermediate_readback_proven": rep.no_intermediate_readback_proven,
            "exact_match_count": rep.numerical.exact_match_count,
            "max_abs_error": rep.numerical.max_abs_error,
            "max_rel_error": rep.numerical.max_rel_error,
            "non_finite_count": rep.numerical.non_finite_count,
            "compute_gpu_ns": rep.compute_gpu_ns,
        }));
    }

    // Separate vs Batched vs Reused vs Recreated Pipeline Compute Benchmarks
    let bench_sizes: &[u32] = &[4_096, 65_536, 262_144, 1_048_576, 4_194_304];
    let mut compute_bench_rows = Vec::new();
    let trials = 11usize;

    // Measure cold pipeline creation time across 5 uncached builds.
    let mut pipe_create_ns = Vec::new();
    let add_desc = VkComputePipelineDesc {
        name: "bench_add_uncached".into(),
        entry_point: "main".into(),
        storage_buffer_count: FoundationShader::VectorAddF32.storage_buffer_count(),
        push_constant_bytes: FoundationShader::VectorAddF32.push_constant_bytes(),
        workgroup_size: FoundationShader::VectorAddF32.workgroup_size(),
    };
    for _ in 0..5 {
        let p = cctx
            .pipeline_registry()
            .create_uncached(&add_desc, FoundationShader::VectorAddF32.spv_bytes())
            .unwrap();
        pipe_create_ns.push(p.creation_duration_ns());
    }

    for &n in bench_sizes {
        let byte_len = u64::from(n) * 4;
        let (a_host, b_host) = generate_deterministic_self_test_inputs(n as usize);
        let a_bytes: Vec<u8> = a_host.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b_host.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out_bytes = vec![0u8; byte_len as usize];

        let dev_a = cctx.create_device_local_buffer(byte_len).unwrap();
        let dev_b = cctx.create_device_local_buffer(byte_len).unwrap();
        let dev_mid = cctx.create_device_local_buffer(byte_len).unwrap();
        let dev_out = cctx.create_device_local_buffer(byte_len).unwrap();

        // Warm caches & upload once for steady-state device-only chained compute benchmark.
        cctx.upload_bytes(&dev_a, 0, &a_bytes).unwrap();
        cctx.upload_bytes(&dev_b, 0, &b_bytes).unwrap();
        {
            let mut b = cctx.begin_batch().unwrap();
            cctx.record_vector_add(&mut b, &dev_a, &dev_b, &dev_mid, n)
                .unwrap();
            b.buffer_barrier(&dev_mid, 0, byte_len, VkBarrierKind::ComputeToCompute)
                .unwrap();
            cctx.record_vector_scale(&mut b, &dev_mid, &dev_out, n, 1.5)
                .unwrap();
            b.submit().unwrap().wait().unwrap();
        }

        // Mode 1: Device-resident steady-state chained compute (reused pipelines).
        let mut dev_rec = Vec::with_capacity(trials);
        let mut dev_sub = Vec::with_capacity(trials);
        let mut dev_wait = Vec::with_capacity(trials);
        let mut dev_gpu = Vec::new();
        let mut dev_wall = Vec::with_capacity(trials);

        for _ in 0..trials {
            let t0 = Instant::now();
            let mut b = cctx.begin_batch().unwrap();
            cctx.record_vector_add(&mut b, &dev_a, &dev_b, &dev_mid, n)
                .unwrap();
            b.buffer_barrier(&dev_mid, 0, byte_len, VkBarrierKind::ComputeToCompute)
                .unwrap();
            cctx.record_vector_scale(&mut b, &dev_mid, &dev_out, n, 1.5)
                .unwrap();
            let timing = b.submit().unwrap().wait().unwrap();
            dev_wall.push(t0.elapsed().as_nanos() as u64);
            dev_rec.push(timing.command_recording_ns);
            dev_sub.push(timing.queue_submission_ns);
            dev_wait.push(timing.completion_wait_ns);
            if let Some(g) = timing.gpu_execution_ns {
                dev_gpu.push(g);
            }
        }

        // Mode 2: Separate upload(a), upload(b), compute(add+scale), download(out) submissions (reused staging).
        let mut sep_wall = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = Instant::now();
            cctx.upload_bytes(&dev_a, 0, &a_bytes).unwrap();
            cctx.upload_bytes(&dev_b, 0, &b_bytes).unwrap();
            let mut b = cctx.begin_batch().unwrap();
            cctx.record_vector_add(&mut b, &dev_a, &dev_b, &dev_mid, n)
                .unwrap();
            b.buffer_barrier(&dev_mid, 0, byte_len, VkBarrierKind::ComputeToCompute)
                .unwrap();
            cctx.record_vector_scale(&mut b, &dev_mid, &dev_out, n, 1.5)
                .unwrap();
            b.buffer_barrier(&dev_out, 0, byte_len, VkBarrierKind::ComputeToReadback)
                .unwrap();
            b.submit().unwrap().wait().unwrap();
            cctx.download_bytes(&dev_out, 0, &mut out_bytes).unwrap();
            sep_wall.push(t0.elapsed().as_nanos() as u64);
        }

        // Mode 3: Single batched upload -> add -> barrier -> scale -> readback in ONE Vulkan submission!
        let mut batched_wall = Vec::with_capacity(trials);
        let mut batched_gpu = Vec::new();
        for _ in 0..trials {
            let t0 = Instant::now();
            let stg_a = cctx
                .staging_pool()
                .acquire(VkStagingKind::Upload, byte_len)
                .unwrap();
            let stg_b = cctx
                .staging_pool()
                .acquire(VkStagingKind::Upload, byte_len)
                .unwrap();
            let stg_out = cctx
                .staging_pool()
                .acquire(VkStagingKind::Readback, byte_len)
                .unwrap();
            stg_a.write_bytes(0, &a_bytes).unwrap();
            stg_b.write_bytes(0, &b_bytes).unwrap();

            let mut b = cctx.begin_batch().unwrap();
            b.copy_buffer(stg_a.buffer(), &dev_a, 0, 0, byte_len)
                .unwrap();
            b.copy_buffer(stg_b.buffer(), &dev_b, 0, 0, byte_len)
                .unwrap();
            b.memory_barrier(VkBarrierKind::UploadToCompute).unwrap();
            cctx.record_vector_add(&mut b, &dev_a, &dev_b, &dev_mid, n)
                .unwrap();
            b.buffer_barrier(&dev_mid, 0, byte_len, VkBarrierKind::ComputeToCompute)
                .unwrap();
            cctx.record_vector_scale(&mut b, &dev_mid, &dev_out, n, 1.5)
                .unwrap();
            b.buffer_barrier(&dev_out, 0, byte_len, VkBarrierKind::ComputeToReadback)
                .unwrap();
            b.copy_buffer(&dev_out, stg_out.buffer(), 0, 0, byte_len)
                .unwrap();
            b.memory_barrier(VkBarrierKind::TransferToHost).unwrap();
            b.retain_staging(stg_a).unwrap();
            b.retain_staging(stg_b).unwrap();
            let timing = b.submit().unwrap().wait().unwrap();
            stg_out.read_bytes(0, &mut out_bytes).unwrap();
            batched_wall.push(t0.elapsed().as_nanos() as u64);
            if let Some(g) = timing.gpu_execution_ns {
                batched_gpu.push(g);
            }
        }
        // Verify batched output matches independent CPU reference!
        let out_f32: Vec<f32> = out_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let cmp = verify_chained_add_scale_reference(&a_host, &b_host, 1.5, &out_f32);
        assert_eq!(cmp.non_finite_count, 0);
        assert!(cmp.max_abs_error <= 1e-5);

        let gpu_sum = summarize_ns(&dev_gpu);
        let gpu_med_s = gpu_sum["median_ms"].as_f64().unwrap() / 1000.0;
        // Chained add (2R+1W = 3*byte_len) + scale (1R+1W = 2*byte_len) = 5 * byte_len buffer traffic, 2*N FLOPs.
        let eff_buf_bw_gbps = if gpu_med_s > 0.0 {
            ((5 * byte_len) as f64 / 1e9) / gpu_med_s
        } else {
            0.0
        };
        let eff_gflops = if gpu_med_s > 0.0 {
            ((2 * u64::from(n)) as f64 / 1e9) / gpu_med_s
        } else {
            0.0
        };

        compute_bench_rows.push(json!({
            "elements": n,
            "buffer_bytes_per_vector": byte_len,
            "trials": trials,
            "device_resident_chained": {
                "recording": summarize_ns(&dev_rec),
                "submission": summarize_ns(&dev_sub),
                "wait": summarize_ns(&dev_wait),
                "gpu_timestamp": gpu_sum,
                "wall": summarize_ns(&dev_wall),
                "effective_buffer_bandwidth_gb_per_s": eff_buf_bw_gbps,
                "effective_compute_gflops": eff_gflops,
            },
            "separate_upload_compute_readback_wall": summarize_ns(&sep_wall),
            "single_batched_upload_compute_readback_wall": summarize_ns(&batched_wall),
            "single_batched_gpu_timestamp": summarize_ns(&batched_gpu),
        }));
    }

    write_json(
        &out_dir,
        "compute_parity.json",
        &json!({
            "schema_version": 1,
            "device_name": cctx.device_info().name,
            "device_kind": cctx.device_info().kind,
            "shaders": FoundationShader::ALL.iter().map(|s| s.artifact_info()).collect::<Vec<_>>(),
            "uncached_pipeline_creation": summarize_ns(&pipe_create_ns),
            "parity_checks": parity_rows,
            "compute_benchmarks": compute_bench_rows,
            "pipeline_stats": cctx.pipeline_stats(),
            "execution_stats": cctx.execution_stats(),
        }),
    );
    drop(cctx);

    // 6. synchronization.json
    let sctx = VkDeviceContext::new(
        VkBackendConfig::default().with_device(VkDeviceSelector::Index(primary_idx)),
    )
    .expect("sync ctx");
    let n_sync = 8192u32;
    let b_sync = u64::from(n_sync) * 4;
    let sa = sctx.create_device_local_buffer(b_sync).unwrap();
    let sb = sctx.create_device_local_buffer(b_sync).unwrap();
    let sc = sctx.create_device_local_buffer(b_sync).unwrap();
    sctx.upload_f32_slice(&sa, 0, &vec![1.0f32; n_sync as usize])
        .unwrap();
    sctx.upload_f32_slice(&sb, 0, &vec![1.0f32; n_sync as usize])
        .unwrap();
    for step in 0..32u32 {
        let mut batch = sctx.begin_batch().unwrap();
        if step == 0 {
            sctx.record_vector_add(&mut batch, &sa, &sb, &sc, n_sync)
                .unwrap();
        } else {
            sctx.record_vector_add(&mut batch, &sc, &sa, &sb, n_sync)
                .unwrap();
            batch
                .buffer_barrier(&sb, 0, b_sync, VkBarrierKind::ComputeToCompute)
                .unwrap();
            sctx.record_vector_scale(&mut batch, &sb, &sc, n_sync, 1.0)
                .unwrap();
        }
        batch.submit().unwrap().wait().unwrap();
    }
    let (sync_out, _) = sctx.download_f32_vec(&sc, 0, n_sync as usize).unwrap();
    let sync_exact = sync_out.iter().all(|&v| v == 33.0);
    let sync_cmd_stats = sctx.command_stats();
    let sync_desc_stats = sctx.descriptor_stats();

    // Timeout check & controlled simulated device-lost check
    let mut b_to = sctx.begin_batch().unwrap();
    sctx.record_vector_add(&mut b_to, &sa, &sb, &sc, n_sync)
        .unwrap();
    let sub_to = b_to.submit().unwrap();
    let timeout_observed = matches!(
        sub_to.wait_timeout(Duration::from_nanos(1)),
        Err(VkBackendError::Timeout { .. })
    );
    let wait_after_timeout_ok = sub_to.wait().is_ok();
    sctx.inject_simulated_device_lost_for_test();
    let post_loss_rejected = matches!(sctx.begin_batch(), Err(VkBackendError::DeviceLost { .. }));
    write_json(
        &out_dir,
        "synchronization.json",
        &json!({
            "schema_version": 1,
            "device": sctx.device_info().name,
            "chained_32_step_exact_match": sync_exact,
            "command_stats": sync_cmd_stats,
            "descriptor_stats": sync_desc_stats,
            "zero_ns_timeout_observed": timeout_observed,
            "wait_after_timeout_succeeded": wait_after_timeout_ok,
            "simulated_device_lost_rejected_subsequent_submit": post_loss_rejected,
            "simulated_device_lost_note": "Controlled host-side state injection only; real WDDM driver crash was not induced.",
        }),
    );
    drop(sa);
    drop(sb);
    drop(sc);
    drop(sctx);

    // 7. resource_lifetime.json & 8. validation_messages.json (with Khronos Validation + Sync Validation)
    let mut validation_reports = Vec::new();
    let mut lifetime_summary = Value::Null;
    for dev in &devices {
        if !dev.kind.is_physical_gpu() || !dev.meets_compute_baseline() {
            continue;
        }
        let val_cfg = VkBackendConfig {
            device_selector: VkDeviceSelector::Index(dev.index),
            validation: VkValidationConfig::enabled_with_sync(),
            ..VkBackendConfig::default()
        };
        let vctx = VkDeviceContext::new(val_cfg).expect("validation ctx");
        let st_rep = vctx
            .run_self_test(&VkSelfTestConfig {
                elements: 65_536,
                scale: 1.5,
                max_abs_tolerance: 1e-5,
            })
            .expect("validated self-test");

        // Early drop of all buffers, pipeline, AND submission handle while in flight!
        let n_lt = 65_536u32;
        let b_lt = u64::from(n_lt) * 4;
        let ba = vctx.create_device_local_buffer(b_lt).unwrap();
        let bb = vctx.create_device_local_buffer(b_lt).unwrap();
        let bo = vctx.create_device_local_buffer(b_lt).unwrap();
        let pipe = vctx
            .foundation_pipeline(FoundationShader::VectorAddF32)
            .unwrap();
        vctx.pipeline_registry().clear_cache();
        let mut batch = vctx.begin_batch().unwrap();
        vctx.record_vector_add(&mut batch, &ba, &bb, &bo, n_lt)
            .unwrap();
        let sub = batch.submit().unwrap();
        drop(ba);
        drop(bb);
        drop(bo);
        drop(pipe);
        drop(sub);
        let during_or_before_wait_stats = vctx.memory_stats();
        vctx.wait_all_idle().unwrap();
        let _ = vctx.reclaim_completed().unwrap();
        vctx.reclaim_idle_memory();
        let post_wait_stats = vctx.memory_stats();
        let msgs = vctx.validation_messages();

        if dev.index == primary_idx {
            lifetime_summary = json!({
                "schema_version": 1,
                "device": dev.name,
                "early_drop_in_flight_peak_bytes": during_or_before_wait_stats.peak_in_flight_bytes,
                "early_drop_deferred_peak_bytes": during_or_before_wait_stats.peak_deferred_release_bytes,
                "post_wait_live_bytes": post_wait_stats.live_allocation_bytes,
                "post_wait_backing_bytes": post_wait_stats.backing_allocation_bytes,
                "post_wait_in_flight_bytes": post_wait_stats.in_flight_bytes,
                "post_wait_deferred_release_bytes": post_wait_stats.deferred_release_bytes,
                "post_wait_active_submissions": vctx.command_stats().active_in_flight_submissions,
                "validation_errors": vctx.validation_error_count(),
                "validation_warnings": vctx.validation_warning_count(),
            });
        }

        validation_reports.push(json!({
            "device_index": dev.index,
            "device_name": dev.name,
            "device_kind": dev.kind,
            "validation_enabled": vctx.enabled_features().validation_layers,
            "sync_validation_enabled": vctx.enabled_features().synchronization_validation,
            "self_test_passed": st_rep.passed,
            "error_count": vctx.validation_error_count(),
            "warning_count": vctx.validation_warning_count(),
            "total_captured_messages": msgs.len(),
            "messages": msgs,
        }));
    }
    write_json(&out_dir, "resource_lifetime.json", &lifetime_summary);
    write_json(
        &out_dir,
        "validation_messages.json",
        &json!({
            "schema_version": 1,
            "khronos_validation_layer_available": VkInstanceContext::is_validation_layer_available(),
            "devices": validation_reports,
        }),
    );

    // 9. resource_stability.json (100 cycles + 1,000 reusable dispatches + 5 context teardowns)
    println!("Running resource stability stress workload on primary GPU...");
    let st_ctx = VkDeviceContext::new(
        VkBackendConfig::default().with_device(VkDeviceSelector::Index(primary_idx)),
    )
    .expect("stability ctx");
    let n_st = 4096u32;
    let b_st = u64::from(n_st) * 4;
    let host_a = vec![1.25f32; n_st as usize];
    let host_b = vec![2.75f32; n_st as usize];
    for _ in 0..100 {
        let ba = st_ctx.create_device_local_buffer(b_st).unwrap();
        let bb = st_ctx.create_device_local_buffer(b_st).unwrap();
        let bo = st_ctx.create_device_local_buffer(b_st).unwrap();
        st_ctx.upload_f32_slice(&ba, 0, &host_a).unwrap();
        st_ctx.upload_f32_slice(&bb, 0, &host_b).unwrap();
        let mut batch = st_ctx.begin_batch().unwrap();
        st_ctx
            .record_vector_add(&mut batch, &ba, &bb, &bo, n_st)
            .unwrap();
        batch
            .buffer_barrier(&bo, 0, b_st, VkBarrierKind::ComputeToReadback)
            .unwrap();
        batch.submit().unwrap().wait().unwrap();
        let (out, _) = st_ctx.download_f32_vec(&bo, 0, n_st as usize).unwrap();
        assert_eq!(out[0], 4.0);
        assert_eq!(out[n_st as usize - 1], 4.0);
    }
    let after_100_cycles = st_ctx.memory_stats();
    let staging_after_100 = st_ctx.staging_stats();

    let ba = st_ctx.create_device_local_buffer(1024).unwrap();
    let bb = st_ctx.create_device_local_buffer(1024).unwrap();
    let bo = st_ctx.create_device_local_buffer(1024).unwrap();
    let d1000_start = Instant::now();
    for _ in 0..1000 {
        let mut batch = st_ctx.begin_batch().unwrap();
        st_ctx
            .record_vector_add(&mut batch, &ba, &bb, &bo, 256)
            .unwrap();
        batch.submit().unwrap().wait().unwrap();
    }
    let d1000_ms = d1000_start.elapsed().as_secs_f64() * 1000.0;
    drop(ba);
    drop(bb);
    drop(bo);
    st_ctx.wait_all_idle().unwrap();

    let before_reclaim = st_ctx.memory_stats();
    let cmd_final = st_ctx.command_stats();
    let desc_final = st_ctx.descriptor_stats();
    let pipe_final = st_ctx.pipeline_stats();
    st_ctx.reclaim_idle_memory();
    let after_reclaim = st_ctx.memory_stats();
    drop(st_ctx);

    // 5 independent sequential context create -> self-test -> teardown cycles
    let mut seq_contexts_passed = 0usize;
    for _ in 0..5 {
        let fresh = VkDeviceContext::new(
            VkBackendConfig::default().with_device(VkDeviceSelector::Index(primary_idx)),
        )
        .unwrap();
        let rep = fresh
            .run_self_test(&VkSelfTestConfig {
                elements: 16_384,
                scale: 2.0,
                max_abs_tolerance: 1e-5,
            })
            .unwrap();
        if rep.passed {
            seq_contexts_passed += 1;
        }
    }

    write_json(
        &out_dir,
        "resource_stability.json",
        &json!({
            "schema_version": 1,
            "device": devices[primary_idx].name,
            "cycles_100": {
                "completed_cycles": 100,
                "post_device_local_bytes": after_100_cycles.device_local_bytes,
                "post_reusable_staging_bytes": staging_after_100.pooled_bytes,
                "post_in_flight_bytes": after_100_cycles.in_flight_bytes,
                "post_deferred_release_bytes": after_100_cycles.deferred_release_bytes,
                "peak_live_allocation_bytes": after_100_cycles.peak_live_allocation_bytes,
                "peak_backing_allocation_bytes": after_100_cycles.peak_backing_allocation_bytes,
            },
            "dispatches_1000": {
                "completed_dispatches": 1000,
                "total_wall_ms": d1000_ms,
                "avg_us_per_dispatch_sync": (d1000_ms * 1000.0) / 1000.0,
                "pipeline_stats": pipe_final,
                "command_stats": cmd_final,
                "descriptor_stats": desc_final,
                "before_reclaim_stats": before_reclaim,
                "after_reclaim_stats": after_reclaim,
            },
            "sequential_context_recreate_cycles": {
                "attempted": 5,
                "passed": seq_contexts_passed,
            }
        }),
    );

    println!("Runtime 6A hardware qualification & benchmark suite COMPLETE.");
}
