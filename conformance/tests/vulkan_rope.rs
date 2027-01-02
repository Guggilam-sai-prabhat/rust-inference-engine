//! Runtime 6B conformance suite: native GPU split-half RoPE across single-token
//! decode, multi-token prefill, varied head counts/dims, RoPE bases (10K & 1M),
//! small & large absolute positions (up to 131,072), and validation errors.
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, compare_f32, create_validated_vk_backend, det_f32_vec,
    physical_gpu_indices,
};
use engine_backend::Backend;
use engine_backend_cpu::{CpuReferenceBackend, CpuTensor};

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_rope_split_half_parity_positions_and_validation() {
    let cpu = CpuReferenceBackend::new();

    // (label, seq_len, num_heads, head_dim, theta, start_pos, max_abs_tol)
    let cases: &[(&str, usize, usize, usize, f32, usize, f32)] = &[
        ("decode_pos0_d2", 1, 2, 2, 10_000.0, 0, 1e-5),
        ("decode_pos1_d4", 1, 4, 4, 10_000.0, 1, 1e-5),
        ("decode_pos17_d64", 1, 8, 64, 10_000.0, 17, 1e-5),
        ("prefill_pos0_d64", 16, 16, 64, 10_000.0, 0, 1e-5),
        ("prefill_odd_d128", 7, 12, 128, 1_000_000.0, 5, 1e-5),
        ("prefill_pos1024_d128", 8, 8, 128, 10_000.0, 1024, 2e-5),
        ("decode_pos4096_d128", 1, 16, 128, 10_000.0, 4096, 5e-5),
        ("decode_pos32768_d128", 4, 8, 128, 1_000_000.0, 32_768, 2e-4),
        (
            "decode_pos131072_d128",
            2,
            8,
            128,
            1_000_000.0,
            131_072,
            2e-4,
        ),
    ];

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);

        for (idx, &(label, seq, heads, dim, theta, start_pos, tol)) in cases.iter().enumerate() {
            let x_vals = det_f32_vec(seq * heads * dim, 300 + idx as u64, 1.0);
            let x_cpu = CpuTensor::from_vec(vec![seq, heads, dim], x_vals.clone()).unwrap();
            let y_ref = cpu
                .tensor_to_f32_vec(&cpu.rope_split_half(&x_cpu, theta, start_pos).unwrap())
                .unwrap();

            let x_vk = vk
                .upload_f32_tensor(vec![seq, heads, dim], &x_vals)
                .unwrap();
            let y_vk = vk
                .tensor_to_f32_vec(&vk.rope_split_half(&x_vk, theta, start_pos).unwrap())
                .unwrap();

            let cmp = compare_f32(&y_ref, &y_vk);
            eprintln!(
                "[{dev_name}] rope {label} [{seq},{heads},{dim}] theta={theta} pos={start_pos}: max_abs={:.3e} rmse={:.3e} (tol={:.1e})",
                cmp.max_abs, cmp.rmse, tol
            );
            assert_eq!(cmp.non_finite_count, 0);
            assert!(
                cmp.max_abs <= tol,
                "rope {label} on {dev_name}: max_abs={:.3e} exceeded tol={tol:.1e}",
                cmp.max_abs
            );
        }

        // Verify RoPE preserves vector L2 norm per head (orthogonal rotation property).
        let x_vals = det_f32_vec(4 * 4 * 64, 999, 1.0);
        let x_vk = vk.upload_f32_tensor(vec![4, 4, 64], &x_vals).unwrap();
        let y_vk = vk
            .tensor_to_f32_vec(&vk.rope_split_half(&x_vk, 10_000.0, 256).unwrap())
            .unwrap();
        for h in 0..(4 * 4) {
            let norm_in: f32 = x_vals[h * 64..(h + 1) * 64]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt();
            let norm_out: f32 = y_vk[h * 64..(h + 1) * 64]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt();
            assert!(
                (norm_in - norm_out).abs() <= 1e-4,
                "RoPE must preserve per-head norm on {dev_name}: {norm_in} vs {norm_out}"
            );
        }

        // Validation error checks.
        let odd_dim = vk.zeros(vec![1, 2, 3]).unwrap();
        assert!(vk.rope_split_half(&odd_dim, 10_000.0, 0).is_err());
        let bad_rank = vk.zeros(vec![4, 64]).unwrap();
        assert!(vk.rope_split_half(&bad_rank, 10_000.0, 0).is_err());
        assert!(vk.rope_split_half(&x_vk, 0.0, 0).is_err());
        assert!(vk.rope_split_half(&x_vk, -10.0, 0).is_err());
        assert!(vk.rope_split_half(&x_vk, f32::NAN, 0).is_err());
        assert!(vk.rope_split_half(&x_vk, 10_000.0, usize::MAX).is_err());

        // Empty sequence returns empty tensor cleanly.
        let empty_seq = vk.zeros(vec![0, 4, 64]).unwrap();
        let out_empty = vk.rope_split_half(&empty_seq, 10_000.0, 0).unwrap();
        assert_eq!(out_empty.shape(), &[0, 4, 64]);
        assert!(vk.tensor_to_f32_vec(&out_empty).unwrap().is_empty());

        drop((x_vk, odd_dim, bad_rank, empty_seq, out_empty));
        assert_clean_teardown(&vk);
    }
}
