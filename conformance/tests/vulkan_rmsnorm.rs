//! Runtime 6B conformance suite: native GPU RMSNorm across F32/F16/BF16 weights,
//! 1D/2D/3D (per-head QK-norm & full-projection QK-norm) geometries, odd reduction
//! dimensions, sliced views, and validation errors.
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, compare_f32, create_validated_vk_backend, det_dense_norm_bytes,
    det_f32_vec, physical_gpu_indices,
};
use engine_backend::Backend;
use engine_backend_cpu::{CpuReferenceBackend, CpuTensor};
use engine_tensor::DType;

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_rmsnorm_parity_all_geometries_and_dtypes() {
    let cpu = CpuReferenceBackend::new();

    let geometries: &[(&str, Vec<usize>, f32)] = &[
        ("1d_single", vec![1], 1e-5),
        ("1d_odd", vec![127], 1e-5),
        ("2d_decode_odd", vec![1, 129], 1e-6),
        ("2d_prefill_255", vec![7, 255], 1e-5),
        ("2d_prefill_256", vec![4, 256], 1e-5),
        ("2d_prefill_257", vec![9, 257], 1e-5),
        ("2d_prefill_513", vec![16, 513], 1e-6),
        ("2d_hidden_2048", vec![8, 2048], 1e-5),
        ("2d_hidden_4096", vec![4, 4096], 1e-5),
        // Dhir / DhirMoe per-head QK-norm: [seq, num_heads, head_dim]
        ("3d_per_head_qk_norm", vec![16, 16, 128], 1e-6),
        ("3d_per_head_odd_seq", vec![7, 12, 64], 1e-5),
        // OLMoE full-projection QK-norm: [seq, q_width]
        ("2d_full_proj_qk_norm", vec![16, 2048], 1e-5),
    ];

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);

        for &dtype in &[DType::F32, DType::F16, DType::BF16] {
            for (idx, (label, shape, eps)) in geometries.iter().enumerate() {
                let last_dim = *shape.last().unwrap();
                let numel: usize = shape.iter().product();
                let x_vals = det_f32_vec(numel, 100 + idx as u64, 1.0);
                let w_bytes = det_dense_norm_bytes(dtype, last_dim, 200 + idx as u64);

                let x_cpu = CpuTensor::from_vec(shape.clone(), x_vals.clone()).unwrap();
                let w_cpu = cpu
                    .upload_dense_weight(dtype, vec![last_dim], w_bytes.clone())
                    .unwrap();
                let y_ref = cpu
                    .tensor_to_f32_vec(&cpu.rms_norm(&x_cpu, &w_cpu, *eps).unwrap())
                    .unwrap();

                let x_vk = vk.upload_f32_tensor(shape.clone(), &x_vals).unwrap();
                let w_vk = vk
                    .upload_dense_weight(dtype, vec![last_dim], w_bytes)
                    .unwrap();
                let y_vk = vk
                    .tensor_to_f32_vec(&vk.rms_norm(&x_vk, &w_vk, *eps).unwrap())
                    .unwrap();

                let cmp = compare_f32(&y_ref, &y_vk);
                assert_eq!(cmp.non_finite_count, 0);
                assert!(
                    cmp.max_abs <= 1e-5,
                    "rms_norm {label} ({shape:?}) {dtype} on {dev_name}: max_abs={}, rmse={}",
                    cmp.max_abs,
                    cmp.rmse
                );
            }
        }

        // Consuming an unaligned sliced view inside rms_norm.
        let x_vals = det_f32_vec(5 * 127, 909, 1.0);
        let w_bytes = det_dense_norm_bytes(DType::F16, 127, 910);
        let x_vk = vk.upload_f32_tensor(vec![5, 127], &x_vals).unwrap();
        let last_vk = vk.slice_last_row(&x_vk).unwrap();
        let w_vk = vk
            .upload_dense_weight(DType::F16, vec![127], w_bytes.clone())
            .unwrap();
        let y_vk = vk
            .tensor_to_f32_vec(&vk.rms_norm(&last_vk, &w_vk, 1e-5).unwrap())
            .unwrap();

        let x_cpu = CpuTensor::from_vec(vec![5, 127], x_vals).unwrap();
        let last_cpu = cpu.slice_last_row(&x_cpu).unwrap();
        let w_cpu = cpu
            .upload_dense_weight(DType::F16, vec![127], w_bytes)
            .unwrap();
        let y_ref = cpu
            .tensor_to_f32_vec(&cpu.rms_norm(&last_cpu, &w_cpu, 1e-5).unwrap())
            .unwrap();
        let cmp = compare_f32(&y_ref, &y_vk);
        assert!(cmp.max_abs <= 1e-5);

        // Negative checks: invalid eps (0, negative, NaN, Inf) & weight shape mismatch.
        assert!(vk.rms_norm(&last_vk, &w_vk, 0.0).is_err());
        assert!(vk.rms_norm(&last_vk, &w_vk, -1e-5).is_err());
        assert!(vk.rms_norm(&last_vk, &w_vk, f32::NAN).is_err());
        assert!(vk.rms_norm(&last_vk, &w_vk, f32::INFINITY).is_err());
        let bad_w = vk
            .upload_dense_weight(DType::F32, vec![128], vec![0u8; 128 * 4])
            .unwrap();
        assert!(vk.rms_norm(&last_vk, &bad_w, 1e-5).is_err());
        drop((x_vk, last_vk, w_vk, bad_w));

        assert_clean_teardown(&vk);
    }
}
