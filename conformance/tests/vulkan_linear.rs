//! Runtime 6B conformance suite: Backend::linear & Backend::linear_exact with
//! optional F32/F16/BF16 biases, mixed weight/bias dtypes, single-token & multi-row
//! broadcast semantics, and Qwen2-style QKV bias profiles.
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, compare_f32, create_validated_vk_backend, det_dense_weight_bytes,
    det_f32_vec, physical_gpu_indices,
};
use engine_backend::Backend;
use engine_backend_cpu::{CpuReferenceBackend, CpuTensor};
use engine_tensor::DType;

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_linear_and_linear_exact_bias_semantics() {
    let cpu = CpuReferenceBackend::new();

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);

        // Exercise ALL 9 (weight_dtype, bias_dtype) combinations + None across m=1, m=7, m=32!
        let weight_dtypes = [DType::F32, DType::F16, DType::BF16];
        let bias_opts = [None, Some(DType::F32), Some(DType::F16), Some(DType::BF16)];
        let shapes: &[(usize, usize, usize)] = &[(1, 129, 127), (7, 131, 255), (32, 257, 129)];

        for &w_dt in &weight_dtypes {
            for &b_opt in &bias_opts {
                for &(m, n, k) in shapes {
                    let seed = (m * 997 + n * 53 + k * 7) as u64;
                    let x_vals = det_f32_vec(m * k, seed + 1, 0.5);
                    let w_bytes = det_dense_weight_bytes(w_dt, n * k, seed + 2, 0.25);

                    let x_cpu = CpuTensor::from_vec(vec![m, k], x_vals.clone()).unwrap();
                    let w_cpu = cpu
                        .upload_dense_weight(w_dt, vec![n, k], w_bytes.clone())
                        .unwrap();
                    let x_vk = vk.upload_f32_tensor(vec![m, k], &x_vals).unwrap();
                    let w_vk = vk.upload_dense_weight(w_dt, vec![n, k], w_bytes).unwrap();

                    let (b_cpu, b_vk) = match b_opt {
                        None => (None, None),
                        Some(b_dt) => {
                            let b_bytes = det_dense_weight_bytes(b_dt, n, seed + 3, 1.0);
                            (
                                Some(
                                    cpu.upload_dense_weight(b_dt, vec![n], b_bytes.clone())
                                        .unwrap(),
                                ),
                                Some(vk.upload_dense_weight(b_dt, vec![n], b_bytes).unwrap()),
                            )
                        }
                    };

                    let y_ref = cpu
                        .tensor_to_f32_vec(&cpu.linear(&x_cpu, &w_cpu, b_cpu.as_ref()).unwrap())
                        .unwrap();
                    let y_vk = vk
                        .tensor_to_f32_vec(&vk.linear(&x_vk, &w_vk, b_vk.as_ref()).unwrap())
                        .unwrap();
                    let y_vk_exact = vk
                        .tensor_to_f32_vec(&vk.linear_exact(&x_vk, &w_vk, b_vk.as_ref()).unwrap())
                        .unwrap();

                    // linear_exact uses the exact same qualified FP32 baseline path -> bit-exact!
                    assert_eq!(
                        y_vk, y_vk_exact,
                        "linear vs linear_exact must be bit-exact on {dev_name}"
                    );

                    let tol = (5e-6f32 * (k as f32).sqrt()).max(1e-4);
                    let cmp = compare_f32(&y_ref, &y_vk);
                    assert_eq!(cmp.non_finite_count, 0);
                    assert!(
                        cmp.max_abs <= tol,
                        "linear w={w_dt} b={b_opt:?} [{m},{k}]x[{n},{k}] on {dev_name}: max_abs={} > {tol}",
                        cmp.max_abs
                    );
                }
            }
        }

        // Verify bias is applied EXACTLY ONCE per output row (zero weights + nonzero bias -> y[r, j] == bias[j]).
        for &m in &[1usize, 5, 32] {
            let n = 67usize;
            let k = 33usize;
            let x_vk = vk
                .upload_f32_tensor(vec![m, k], &det_f32_vec(m * k, 12, 1.0))
                .unwrap();
            let w_zero = vk
                .upload_dense_weight(DType::F16, vec![n, k], vec![0u8; n * k * 2])
                .unwrap();
            let b_vals = det_f32_vec(n, 13, 3.0);
            let b_bytes: Vec<u8> = b_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_vk = vk
                .upload_dense_weight(DType::F32, vec![n], b_bytes)
                .unwrap();
            let y_vk = vk
                .tensor_to_f32_vec(&vk.linear(&x_vk, &w_zero, Some(&b_vk)).unwrap())
                .unwrap();
            for r in 0..m {
                assert_eq!(
                    &y_vk[r * n..(r + 1) * n],
                    &b_vals[..],
                    "row {r} bias must equal exact bias vector (added once) for m={m}"
                );
            }
        }

        assert_clean_teardown(&vk);
    }
}
