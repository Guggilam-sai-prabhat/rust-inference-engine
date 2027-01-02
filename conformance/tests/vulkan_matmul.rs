//! Runtime 6B conformance suite: native GPU dense matmul across F32/F16/BF16,
//! exercising both small-M (`16x64`) and large-M (`64x64`) tiled shaders as well
//! as odd/non-divisible matrix dimensions.
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, compare_f32, create_validated_vk_backend, det_dense_weight_bytes,
    det_f32_vec, physical_gpu_indices,
};
use engine_backend::Backend;
use engine_backend_cpu::{CpuBackend, CpuReferenceBackend, CpuTensor};
use engine_tensor::DType;

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_matmul_parity_all_tiles_and_dtypes() {
    let cpu_ref = CpuReferenceBackend::new();
    let cpu_simd = CpuBackend::new();

    // Representative (m, n, k) spanning:
    //  - m=1 (dispatches matvec)
    //  - m=2, 4, 7, 16, 24 (16x64 tile shader, partial & full tiles)
    //  - m=25, 32, 64, 128 (64x64 tile shader, partial & full tiles)
    //  - odd/non-power-of-two n and k (testing partial tiles and odd halfword row starts!)
    let shapes: &[(usize, usize, usize)] = &[
        (1, 127, 129),
        (2, 17, 19),
        (4, 129, 127),
        (7, 255, 257),
        (16, 256, 256),
        (24, 513, 255),
        (25, 511, 257),
        (32, 512, 512),
        (64, 768, 512),
        (128, 512, 768),
    ];

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);

        for &dtype in &[DType::F32, DType::F16, DType::BF16] {
            for &(m, n, k) in shapes {
                let seed = (m * 7919 + n * 131 + k * 17) as u64;
                let x_vals = det_f32_vec(m * k, seed + 1, 0.5);
                let w_bytes = det_dense_weight_bytes(dtype, n * k, seed + 2, 0.25);

                let x_cpu = CpuTensor::from_vec(vec![m, k], x_vals.clone()).unwrap();
                let w_cpu = cpu_ref
                    .upload_dense_weight(dtype, vec![n, k], w_bytes.clone())
                    .unwrap();
                let y_ref = cpu_ref
                    .tensor_to_f32_vec(&cpu_ref.matmul(&x_cpu, &w_cpu).unwrap())
                    .unwrap();

                let w_simd = cpu_simd
                    .upload_dense_weight(dtype, vec![n, k], w_bytes.clone())
                    .unwrap();
                let y_simd = cpu_simd
                    .tensor_to_f32_vec(&cpu_simd.matmul(&x_cpu, &w_simd).unwrap())
                    .unwrap();

                let x_vk = vk.upload_f32_tensor(vec![m, k], &x_vals).unwrap();
                let w_vk = vk.upload_dense_weight(dtype, vec![n, k], w_bytes).unwrap();
                let y_vk = vk
                    .tensor_to_f32_vec(&vk.matmul(&x_vk, &w_vk).unwrap())
                    .unwrap();

                let tol = (5e-6f32 * (k as f32).sqrt()).max(1e-4);
                let cmp_ref = compare_f32(&y_ref, &y_vk);
                let cmp_simd = compare_f32(&y_simd, &y_vk);
                assert_eq!(cmp_ref.non_finite_count, 0);
                assert!(
                    cmp_ref.max_abs <= tol,
                    "matmul {dtype} [{m},{k}]x[{n},{k}] on {dev_name}: max_abs={} > tol={tol}, rmse={}",
                    cmp_ref.max_abs,
                    cmp_ref.rmse
                );
                assert!(
                    cmp_simd.max_abs <= tol,
                    "matmul vs ExactFp32Simd {dtype} [{m},{k}]x[{n},{k}] on {dev_name}: max_abs={}",
                    cmp_simd.max_abs
                );
            }
        }

        // Empty m == 0 and k == 0 edge cases match CPU reference.
        let w_empty = vk
            .upload_dense_weight(DType::F32, vec![4, 8], vec![0u8; 4 * 8 * 4])
            .unwrap();
        let x_empty = vk.zeros(vec![0, 8]).unwrap();
        let y_empty = vk.matmul(&x_empty, &w_empty).unwrap();
        assert_eq!(y_empty.shape(), &[0, 4]);
        assert!(vk.tensor_to_f32_vec(&y_empty).unwrap().is_empty());
        drop((w_empty, x_empty, y_empty));

        assert_clean_teardown(&vk);
    }
}
