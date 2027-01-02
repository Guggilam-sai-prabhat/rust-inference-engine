//! Runtime 6B conformance suite: grouped linear projections (`linear_grouped`)
//! and batched independent linear ops (`linear_batch`), verifying shared-input
//! single-barrier efficiency, mixed dtypes/biases, exact parity vs single GPU
//! calls, and atomic validation errors.
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, compare_f32, create_validated_vk_backend, det_dense_norm_bytes,
    det_dense_weight_bytes, det_f32_vec, physical_gpu_indices,
};
use engine_backend::{Backend, BatchLinearOp, LinearProjection};
use engine_backend_cpu::{CpuReferenceBackend, CpuTensor};
use engine_tensor::DType;

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_grouped_and_batched_linear_parity() {
    let cpu = CpuReferenceBackend::new();

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);

        // 1. Grouped QKV projections with mixed weight dtypes, mixed bias dtypes, and varied output widths.
        for &m in &[1usize, 17] {
            let k = 257usize;
            let x_vals = det_f32_vec(m * k, 10 + m as u64, 0.5);
            let norm_bytes = det_dense_norm_bytes(DType::F32, k, 11);

            let wq_bytes = det_dense_weight_bytes(DType::F16, 512 * k, 20, 0.25);
            let wk_bytes = det_dense_weight_bytes(DType::BF16, 129 * k, 21, 0.25);
            let wv_bytes = det_dense_weight_bytes(DType::F32, 129 * k, 22, 0.25);
            let bq_bytes = det_dense_weight_bytes(DType::F32, 512, 23, 0.5);
            let bk_bytes = det_dense_weight_bytes(DType::F16, 129, 24, 0.5);

            // Upload to CPU & GPU.
            let x_cpu = CpuTensor::from_vec(vec![m, k], x_vals.clone()).unwrap();
            let wn_cpu = cpu
                .upload_dense_weight(DType::F32, vec![k], norm_bytes.clone())
                .unwrap();
            let wq_cpu = cpu
                .upload_dense_weight(DType::F16, vec![512, k], wq_bytes.clone())
                .unwrap();
            let wk_cpu = cpu
                .upload_dense_weight(DType::BF16, vec![129, k], wk_bytes.clone())
                .unwrap();
            let wv_cpu = cpu
                .upload_dense_weight(DType::F32, vec![129, k], wv_bytes.clone())
                .unwrap();
            let bq_cpu = cpu
                .upload_dense_weight(DType::F32, vec![512], bq_bytes.clone())
                .unwrap();
            let bk_cpu = cpu
                .upload_dense_weight(DType::F16, vec![129], bk_bytes.clone())
                .unwrap();

            let x_vk = vk.upload_f32_tensor(vec![m, k], &x_vals).unwrap();
            let wn_vk = vk
                .upload_dense_weight(DType::F32, vec![k], norm_bytes)
                .unwrap();
            let wq_vk = vk
                .upload_dense_weight(DType::F16, vec![512, k], wq_bytes)
                .unwrap();
            let wk_vk = vk
                .upload_dense_weight(DType::BF16, vec![129, k], wk_bytes)
                .unwrap();
            let wv_vk = vk
                .upload_dense_weight(DType::F32, vec![129, k], wv_bytes)
                .unwrap();
            let bq_vk = vk
                .upload_dense_weight(DType::F32, vec![512], bq_bytes)
                .unwrap();
            let bk_vk = vk
                .upload_dense_weight(DType::F16, vec![129], bk_bytes)
                .unwrap();

            // Execute RMSNorm -> linear_grouped(Q, K, V) inside ONE explicit scope and verify
            // only ONE dependency barrier is emitted on the shared normalized input!
            let pre_scope = vk.scope_stats();
            let (q_vk, k_vk, v_vk, mid_scope) = {
                let scope = vk.begin_execution_scope().unwrap();
                let h = vk.rms_norm(&x_vk, &wn_vk, 1e-5).unwrap();
                let outs = vk
                    .linear_grouped(
                        &h,
                        &[
                            LinearProjection::new(&wq_vk, Some(&bq_vk)),
                            LinearProjection::new(&wk_vk, Some(&bk_vk)),
                            LinearProjection::new(&wv_vk, None),
                        ],
                    )
                    .unwrap();
                assert_eq!(outs.len(), 3);
                // Measure BEFORE scope.finish() (which emits 1 final submission-boundary barrier).
                let mid_scope = vk.scope_stats();
                let _ = scope.finish().unwrap();
                (outs[0].clone(), outs[1].clone(), outs[2].clone(), mid_scope)
            };
            let post_scope = vk.scope_stats();
            assert_eq!(
                mid_scope.dependency_barriers_inserted - pre_scope.dependency_barriers_inserted,
                1,
                "expected exactly 1 dependency barrier between rms_norm and 3 sibling QKV projections on {dev_name}"
            );
            assert_eq!(
                post_scope.dependency_barriers_inserted - mid_scope.dependency_barriers_inserted,
                1,
                "expected 1 submission-boundary visibility barrier on scope finish on {dev_name}"
            );
            assert!(
                mid_scope.redundant_barriers_avoided - pre_scope.redundant_barriers_avoided >= 2,
                "expected >= 2 redundant sibling barriers avoided on {dev_name}"
            );

            // Compare grouped outputs vs independent GPU `linear` (must be bit-exact!).
            let h_vk_ind = vk.rms_norm(&x_vk, &wn_vk, 1e-5).unwrap();
            let q_ind = vk
                .tensor_to_f32_vec(&vk.linear(&h_vk_ind, &wq_vk, Some(&bq_vk)).unwrap())
                .unwrap();
            let k_ind = vk
                .tensor_to_f32_vec(&vk.linear(&h_vk_ind, &wk_vk, Some(&bk_vk)).unwrap())
                .unwrap();
            let v_ind = vk
                .tensor_to_f32_vec(&vk.linear(&h_vk_ind, &wv_vk, None).unwrap())
                .unwrap();

            let q_got = vk.tensor_to_f32_vec(&q_vk).unwrap();
            let k_got = vk.tensor_to_f32_vec(&k_vk).unwrap();
            let v_got = vk.tensor_to_f32_vec(&v_vk).unwrap();
            assert_eq!(
                q_got, q_ind,
                "grouped Q must be bit-exact with single GPU linear"
            );
            assert_eq!(
                k_got, k_ind,
                "grouped K must be bit-exact with single GPU linear"
            );
            assert_eq!(
                v_got, v_ind,
                "grouped V must be bit-exact with single GPU linear"
            );

            // Compare grouped outputs against independent CPU reference.
            let h_cpu = cpu.rms_norm(&x_cpu, &wn_cpu, 1e-5).unwrap();
            let outs_cpu = cpu
                .linear_grouped(
                    &h_cpu,
                    &[
                        LinearProjection::new(&wq_cpu, Some(&bq_cpu)),
                        LinearProjection::new(&wk_cpu, Some(&bk_cpu)),
                        LinearProjection::new(&wv_cpu, None),
                    ],
                )
                .unwrap();
            for (tag, got, expected) in [
                ("Q", &q_got, &cpu.tensor_to_f32_vec(&outs_cpu[0]).unwrap()),
                ("K", &k_got, &cpu.tensor_to_f32_vec(&outs_cpu[1]).unwrap()),
                ("V", &v_got, &cpu.tensor_to_f32_vec(&outs_cpu[2]).unwrap()),
            ] {
                let cmp = compare_f32(expected, got);
                assert_eq!(cmp.non_finite_count, 0);
                assert!(
                    cmp.max_abs <= 1e-4,
                    "grouped {tag} (m={m}) on {dev_name}: max_abs={}",
                    cmp.max_abs
                );
            }

            // Empty projections slice returns empty vec; mismatched projection fails atomically.
            assert!(vk.linear_grouped(&x_vk, &[]).unwrap().is_empty());
            let bad_w = vk
                .upload_dense_weight(DType::F32, vec![16, k + 1], vec![0u8; 16 * (k + 1) * 4])
                .unwrap();
            assert!(vk
                .linear_grouped(
                    &x_vk,
                    &[
                        LinearProjection::new(&wq_vk, None),
                        LinearProjection::new(&bad_w, None),
                    ]
                )
                .is_err());
        }

        // 2. Heterogeneous `linear_batch` (different m, n, k, dtypes, and biases in one batch).
        let x0_v = det_f32_vec(65, 101, 0.5);
        let x1_v = det_f32_vec(5 * 129, 102, 0.5);
        let x2_v = det_f32_vec(28 * 63, 103, 0.5);
        let w0_b = det_dense_weight_bytes(DType::F32, 33 * 65, 201, 0.25);
        let w1_b = det_dense_weight_bytes(DType::F16, 127 * 129, 202, 0.25);
        let w2_b = det_dense_weight_bytes(DType::BF16, 71 * 63, 203, 0.25);
        let b1_b = det_dense_weight_bytes(DType::BF16, 127, 204, 0.5);

        let x0_vk = vk.upload_f32_tensor(vec![1, 65], &x0_v).unwrap();
        let x1_vk = vk.upload_f32_tensor(vec![5, 129], &x1_v).unwrap();
        let x2_vk = vk.upload_f32_tensor(vec![28, 63], &x2_v).unwrap();
        let w0_vk = vk
            .upload_dense_weight(DType::F32, vec![33, 65], w0_b.clone())
            .unwrap();
        let w1_vk = vk
            .upload_dense_weight(DType::F16, vec![127, 129], w1_b.clone())
            .unwrap();
        let w2_vk = vk
            .upload_dense_weight(DType::BF16, vec![71, 63], w2_b.clone())
            .unwrap();
        let b1_vk = vk
            .upload_dense_weight(DType::BF16, vec![127], b1_b.clone())
            .unwrap();

        let x0_cpu = CpuTensor::from_vec(vec![1, 65], x0_v).unwrap();
        let x1_cpu = CpuTensor::from_vec(vec![5, 129], x1_v).unwrap();
        let x2_cpu = CpuTensor::from_vec(vec![28, 63], x2_v).unwrap();
        let w0_cpu = cpu
            .upload_dense_weight(DType::F32, vec![33, 65], w0_b)
            .unwrap();
        let w1_cpu = cpu
            .upload_dense_weight(DType::F16, vec![127, 129], w1_b)
            .unwrap();
        let w2_cpu = cpu
            .upload_dense_weight(DType::BF16, vec![71, 63], w2_b)
            .unwrap();
        let b1_cpu = cpu
            .upload_dense_weight(DType::BF16, vec![127], b1_b)
            .unwrap();

        assert!(vk.linear_batch(&[]).unwrap().is_empty());

        let scope = vk.begin_execution_scope().unwrap();
        let batch_vk = vk
            .linear_batch(&[
                BatchLinearOp::new(&x0_vk, &w0_vk, None),
                BatchLinearOp::new(&x1_vk, &w1_vk, Some(&b1_vk)),
                BatchLinearOp::new(&x2_vk, &w2_vk, None),
            ])
            .unwrap();
        let _ = scope.finish().unwrap();

        let batch_cpu = cpu
            .linear_batch(&[
                BatchLinearOp::new(&x0_cpu, &w0_cpu, None),
                BatchLinearOp::new(&x1_cpu, &w1_cpu, Some(&b1_cpu)),
                BatchLinearOp::new(&x2_cpu, &w2_cpu, None),
            ])
            .unwrap();
        assert_eq!(batch_vk.len(), 3);
        for i in 0..3 {
            assert_eq!(
                vk.tensor_shape(&batch_vk[i]),
                cpu.tensor_shape(&batch_cpu[i])
            );
            let cmp = compare_f32(
                &cpu.tensor_to_f32_vec(&batch_cpu[i]).unwrap(),
                &vk.tensor_to_f32_vec(&batch_vk[i]).unwrap(),
            );
            assert_eq!(cmp.non_finite_count, 0);
            assert!(
                cmp.max_abs <= 1e-4,
                "linear_batch item {i} on {dev_name}: max_abs={}",
                cmp.max_abs
            );
        }

        // Atomic validation rejection on bad item inside batch.
        assert!(vk
            .linear_batch(&[
                BatchLinearOp::new(&x0_vk, &w0_vk, None),
                BatchLinearOp::new(&x1_vk, &w0_vk, None), // k mismatch
            ])
            .is_err());

        drop((x0_vk, x1_vk, x2_vk, w0_vk, w1_vk, w2_vk, b1_vk, batch_vk));
        assert_clean_teardown(&vk);
    }
}
