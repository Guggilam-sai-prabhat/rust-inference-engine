//! Runtime 6B conformance suite: native GPU dense matvec (F32/F16/BF16),
//! odd/non-power-of-two shapes, optional subgroup matvec parity, and large
//! vocabulary output projection qualification (32K / 49K / 150K).
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, compare_f32, create_validated_vk_backend, det_dense_weight_bytes,
    det_f32_vec, physical_gpu_indices,
};
use engine_backend::Backend;
use engine_backend_cpu::{CpuBackend, CpuReferenceBackend, CpuTensor};
use engine_backend_vk::{
    VkBackend, VkBackendConfig, VkDeviceSelector, VkInstanceContext, VkMemoryBudgetConfig,
    VkValidationConfig,
};
use engine_tensor::DType;

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_matvec_parity_portable_and_subgroup() {
    let cpu_ref = CpuReferenceBackend::new();
    let cpu_simd = CpuBackend::new();

    // Covers single element, odd widths (odd row halfword starts!), non-divisible workgroups,
    // and representative transformer hidden dimensions.
    let shapes: &[(usize, usize)] = &[
        (1, 1),
        (1, 7),
        (7, 1),
        (7, 13),
        (127, 127),
        (128, 128),
        (129, 129),
        (255, 257),
        (256, 511),
        (513, 512),
        (768, 1024),
        (1536, 1024),
        (2048, 2048),
    ];

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk_port = create_validated_vk_backend(dev_idx, false);
        let vk_sub = create_validated_vk_backend(dev_idx, true);
        let has_subgroup = vk_sub
            .context()
            .enabled_features()
            .subgroup_arithmetic_compute;

        for &dtype in &[DType::F32, DType::F16, DType::BF16] {
            for &(n, k) in shapes {
                let seed = (n * 1009 + k * 37) as u64;
                let x_vals = det_f32_vec(k, seed + 1, 0.5);
                let w_bytes = det_dense_weight_bytes(dtype, n * k, seed + 2, 0.25);

                let x_cpu = CpuTensor::from_vec(vec![1, k], x_vals.clone()).unwrap();
                let w_cpu = cpu_ref
                    .upload_dense_weight(dtype, vec![n, k], w_bytes.clone())
                    .unwrap();
                let y_ref = cpu_ref
                    .tensor_to_f32_vec(&cpu_ref.matvec(&x_cpu, &w_cpu).unwrap())
                    .unwrap();
                let w_simd = cpu_simd
                    .upload_dense_weight(dtype, vec![n, k], w_bytes.clone())
                    .unwrap();
                let y_simd = cpu_simd
                    .tensor_to_f32_vec(&cpu_simd.matvec(&x_cpu, &w_simd).unwrap())
                    .unwrap();

                let x_vk = vk_port.upload_f32_tensor(vec![1, k], &x_vals).unwrap();
                let w_vk = vk_port
                    .upload_dense_weight(dtype, vec![n, k], w_bytes.clone())
                    .unwrap();
                let y_vk = vk_port
                    .tensor_to_f32_vec(&vk_port.matvec(&x_vk, &w_vk).unwrap())
                    .unwrap();

                // Tolerance grounded in FP32 accumulation order differences: max(1e-4, 5e-6 * sqrt(K)).
                let tol = (5e-6f32 * (k as f32).sqrt()).max(1e-4);
                let cmp_ref = compare_f32(&y_ref, &y_vk);
                let cmp_simd = compare_f32(&y_simd, &y_vk);
                assert_eq!(cmp_ref.non_finite_count, 0);
                assert!(
                    cmp_ref.max_abs <= tol,
                    "portable matvec {dtype} [{n},{k}] on {dev_name}: max_abs={} > tol={tol}, rmse={}",
                    cmp_ref.max_abs,
                    cmp_ref.rmse
                );
                assert!(
                    cmp_simd.max_abs <= tol,
                    "portable matvec vs ExactFp32Simd {dtype} [{n},{k}] on {dev_name}: max_abs={}",
                    cmp_simd.max_abs
                );

                // Verify optional subgroup matvec when supported on this GPU.
                if has_subgroup && n <= 1536 {
                    let x_s = vk_sub.upload_f32_tensor(vec![1, k], &x_vals).unwrap();
                    let w_s = vk_sub
                        .upload_dense_weight(dtype, vec![n, k], w_bytes)
                        .unwrap();
                    let y_s = vk_sub
                        .tensor_to_f32_vec(&vk_sub.matvec(&x_s, &w_s).unwrap())
                        .unwrap();
                    let cmp_sub_ref = compare_f32(&y_ref, &y_s);
                    let cmp_sub_port = compare_f32(&y_vk, &y_s);
                    assert_eq!(cmp_sub_ref.non_finite_count, 0);
                    assert!(
                        cmp_sub_ref.max_abs <= tol,
                        "subgroup matvec {dtype} [{n},{k}] on {dev_name}: max_abs={} > tol={tol}",
                        cmp_sub_ref.max_abs
                    );
                    assert!(
                        cmp_sub_port.max_abs <= tol,
                        "subgroup vs portable matvec {dtype} [{n},{k}] on {dev_name}: max_abs={}",
                        cmp_sub_port.max_abs
                    );
                }
            }
        }

        assert_clean_teardown(&vk_port);
        assert_clean_teardown(&vk_sub);
    }
}

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_large_vocab_output_projection_qualification() {
    let cpu_ref = CpuReferenceBackend::new();

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let mut cfg = VkBackendConfig::default()
            .with_device(VkDeviceSelector::Index(dev_idx))
            .with_memory_budget(VkMemoryBudgetConfig {
                max_device_local_bytes: 1024 * 1024 * 1024, // 1 GiB
                max_host_visible_bytes: 256 * 1024 * 1024,
                max_staging_bytes: 128 * 1024 * 1024,
                max_in_flight_bytes: 512 * 1024 * 1024,
                max_allocation_count: 256,
                slab_size_bytes: 32 * 1024 * 1024,
                staging_chunk_bytes: 16 * 1024 * 1024,
            });
        if VkInstanceContext::is_validation_layer_available() {
            cfg.validation = VkValidationConfig::enabled_with_sync();
        }
        let vk = VkBackend::try_new(cfg).expect("create large-vocab VkBackend");
        let max_ssbo = u64::from(vk.context().capabilities().limits.max_storage_buffer_range);

        // Representative vocabulary heads:
        //  1) Small synthetic (4,096 x 512)
        //  2) ~32K Llama-like (32,000 x 1,024, F16/BF16 = 64 MiB)
        //  3) ~49K SmolLM2-like (49,152 x 1,024, F16 = 96 MiB)
        //  4) ~152K Qwen2-like (151,936 x 1,536, F16 = 445 MiB — qualified where VRAM/SSBO permits)
        let cases: &[(usize, usize, DType, &str)] = &[
            (4_096, 512, DType::F32, "synthetic_4k_f32"),
            (32_000, 1_024, DType::F16, "llama_32k_f16"),
            (32_000, 1_024, DType::BF16, "llama_32k_bf16"),
            (49_152, 1_024, DType::F16, "smollm2_49k_f16"),
            (151_936, 1_536, DType::F16, "qwen2_152k_f16"),
        ];

        for &(vocab, hidden, dtype, label) in cases {
            let logical_bytes = (vocab as u64) * (hidden as u64) * ((dtype.bits() / 8) as u64);
            if logical_bytes > max_ssbo || logical_bytes > 600 * 1024 * 1024 {
                eprintln!(
                    "[{dev_name}] {label} ({vocab}x{hidden} {dtype}, {} MiB): RESOURCE_BLOCKED (maxStorageBufferRange={} MiB)",
                    logical_bytes / (1024 * 1024),
                    max_ssbo / (1024 * 1024)
                );
                continue;
            }

            let x_vals = det_f32_vec(hidden, 500 + vocab as u64, 0.25);
            let w_bytes = det_dense_weight_bytes(dtype, vocab * hidden, 600 + vocab as u64, 0.125);
            let w_vk = vk
                .upload_dense_weight(dtype, vec![vocab, hidden], w_bytes.clone())
                .expect("upload large vocab weight");
            assert_eq!(w_vk.logical_byte_len(), logical_bytes);
            assert_eq!(
                w_vk.physical_storage_byte_len(),
                logical_bytes,
                "no persistent FP32 expansion allowed for {label}"
            );

            let x_vk = vk.upload_f32_tensor(vec![1, hidden], &x_vals).unwrap();
            let y_vk = vk
                .tensor_to_f32_vec(&vk.matvec(&x_vk, &w_vk).unwrap())
                .unwrap();
            assert_eq!(y_vk.len(), vocab);

            // Spot-check 256 deterministic output rows against CPU reference (first 64, middle 128, last 64)
            // so 152K x 1536 verification finishes rapidly while checking exact boundary rows!
            let check_rows: Vec<usize> = (0..64)
                .chain((vocab / 2 - 64)..(vocab / 2 + 64))
                .chain((vocab - 64)..vocab)
                .collect();
            let row_bytes = hidden * (dtype.bits() / 8);
            let mut sub_w = Vec::with_capacity(check_rows.len() * row_bytes);
            let mut gpu_sub = Vec::with_capacity(check_rows.len());
            for &r in &check_rows {
                sub_w.extend_from_slice(&w_bytes[r * row_bytes..(r + 1) * row_bytes]);
                gpu_sub.push(y_vk[r]);
            }
            let w_cpu = cpu_ref
                .upload_dense_weight(dtype, vec![check_rows.len(), hidden], sub_w)
                .unwrap();
            let x_cpu = CpuTensor::from_vec(vec![1, hidden], x_vals).unwrap();
            let y_ref = cpu_ref
                .tensor_to_f32_vec(&cpu_ref.matvec(&x_cpu, &w_cpu).unwrap())
                .unwrap();
            let cmp = compare_f32(&y_ref, &gpu_sub);
            assert_eq!(cmp.non_finite_count, 0);
            assert!(
                cmp.max_abs <= 1e-4,
                "large vocab {label} on {dev_name}: max_abs={}",
                cmp.max_abs
            );
            eprintln!(
                "[{dev_name}] {label} ({vocab}x{hidden} {dtype}, {} MiB): PASS max_abs={:.3e}",
                logical_bytes / (1024 * 1024),
                cmp.max_abs
            );
            drop((w_vk, x_vk));
            vk.reclaim_idle_memory();
        }

        assert_clean_teardown(&vk);
    }
}
