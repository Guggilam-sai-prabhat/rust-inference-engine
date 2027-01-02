//! Runtime 6B conformance suite: native GPU dense embedding lookup across
//! F32/F16/BF16, odd dimensions, repeated tokens, tied weight handles, and bounds errors.
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, compare_f32, create_validated_vk_backend, det_dense_weight_bytes,
    physical_gpu_indices,
};
use engine_backend::{Backend, BackendError};
use engine_backend_cpu::CpuReferenceBackend;
use engine_tensor::DType;

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_embedding_parity_all_dense_dtypes_and_tied_sharing() {
    let cpu = CpuReferenceBackend::new();

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);

        for &dtype in &[DType::F32, DType::F16, DType::BF16] {
            for &(vocab, hidden, seed) in &[
                (17usize, 1usize, 10u64),
                (19, 7, 20),
                (128, 127, 30),
                (257, 129, 40),
                (512, 255, 50),
                (1024, 513, 60),
            ] {
                let raw = det_dense_weight_bytes(dtype, vocab * hidden, seed, 0.5);
                let w_vk = vk
                    .upload_dense_weight(dtype, vec![vocab, hidden], raw.clone())
                    .unwrap();
                let w_cpu = cpu
                    .upload_dense_weight(dtype, vec![vocab, hidden], raw)
                    .unwrap();

                // Single token, multi-token with repeats & boundary IDs, empty tokens.
                let token_cases: &[Vec<u32>] = &[
                    vec![0],
                    vec![(vocab - 1) as u32],
                    vec![0, 1, 5, 5, (vocab - 1) as u32, 3, 0, 5],
                    vec![],
                ];
                for tokens in token_cases {
                    let out_vk = vk.embedding_lookup(&w_vk, tokens).unwrap();
                    let out_cpu = cpu.embedding_lookup(&w_cpu, tokens).unwrap();
                    assert_eq!(vk.tensor_shape(&out_vk), &[tokens.len(), hidden]);

                    let got = vk.tensor_to_f32_vec(&out_vk).unwrap();
                    let expected = cpu.tensor_to_f32_vec(&out_cpu).unwrap();
                    assert_eq!(
                        got, expected,
                        "embedding_lookup {dtype} [{vocab},{hidden}] tokens={tokens:?} must be bit-exact on {dev_name}"
                    );
                }

                // Out-of-bounds token IDs must fail closed before GPU dispatch.
                assert!(matches!(
                    vk.embedding_lookup(&w_vk, &[vocab as u32]),
                    Err(BackendError::TokenOutOfBounds { .. })
                ));
                assert!(matches!(
                    vk.embedding_lookup(&w_vk, &[0, u32::MAX]),
                    Err(BackendError::TokenOutOfBounds { .. })
                ));
            }

            // Tied embedding + output head sharing check (zero VRAM duplication).
            let raw_tied = det_dense_weight_bytes(dtype, 64 * 129, 700, 0.25);
            let w_emb = vk
                .upload_dense_weight(dtype, vec![64, 129], raw_tied.clone())
                .unwrap();
            let w_out = w_emb.clone();
            assert!(w_emb.ptr_eq(&w_out));
            let w_cpu = cpu
                .upload_dense_weight(dtype, vec![64, 129], raw_tied)
                .unwrap();

            let x_vk = vk.embedding_lookup(&w_emb, &[11]).unwrap();
            let logits_vk = vk.matvec(&x_vk, &w_out).unwrap();
            let x_cpu = cpu.embedding_lookup(&w_cpu, &[11]).unwrap();
            let logits_cpu = cpu.matvec(&x_cpu, &w_cpu).unwrap();
            let cmp = compare_f32(
                &cpu.tensor_to_f32_vec(&logits_cpu).unwrap(),
                &vk.tensor_to_f32_vec(&logits_vk).unwrap(),
            );
            assert_eq!(cmp.non_finite_count, 0);
            assert!(
                cmp.max_abs <= 1e-4,
                "tied embedding->matvec {dtype} failed on {dev_name}: max_abs={}",
                cmp.max_abs
            );
        }

        assert_clean_teardown(&vk);
    }
}
