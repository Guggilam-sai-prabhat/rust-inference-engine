//! Runtime 6B conformance suite: synthetic transformer-style dense operator chains
//! (MLP + vocab head chain AND QKV + per-head QK-norm + split-half RoPE chain)
//! executed completely device-resident across F32/F16/BF16 on ALL physical GPUs,
//! verifying numerical parity against CpuReferenceBackend and ZERO intermediate host readbacks.
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, compare_f32, create_validated_vk_backend, det_dense_norm_bytes,
    det_dense_weight_bytes, physical_gpu_indices,
};
use engine_backend::{Backend, LinearProjection};
use engine_backend_cpu::CpuReferenceBackend;
use engine_tensor::DType;

fn argmax(xs: &[f32]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_synthetic_transformer_dense_chains_zero_intermediate_readback() {
    let cpu = CpuReferenceBackend::new();

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);

        for &dtype in &[DType::F32, DType::F16, DType::BF16] {
            for &(seq_label, tokens) in &[
                ("decode_1tok", &[17u32][..]),
                (
                    "prefill_11tok",
                    &[3u32, 17, 42, 255, 17, 0, 99, 128, 7, 64, 254][..],
                ),
            ] {
                let vocab = 256usize;
                let hidden = 192usize;
                let inter = 384usize;
                let q_heads = 6usize;
                let kv_heads = 2usize;
                let head_dim = 32usize;
                let eps = 1e-5f32;
                let theta = 10_000.0f32;

                let emb_b = det_dense_weight_bytes(dtype, vocab * hidden, 1001, 0.25);
                let norm1_b = det_dense_norm_bytes(dtype, hidden, 1002);
                let norm2_b = det_dense_norm_bytes(dtype, hidden, 1003);
                let gate_b = det_dense_weight_bytes(dtype, inter * hidden, 1004, 0.25);
                let up_b = det_dense_weight_bytes(dtype, inter * hidden, 1005, 0.25);
                let down_b = det_dense_weight_bytes(dtype, hidden * inter, 1006, 0.25);
                let q_b = det_dense_weight_bytes(dtype, q_heads * head_dim * hidden, 1007, 0.25);
                let k_b = det_dense_weight_bytes(dtype, kv_heads * head_dim * hidden, 1008, 0.25);
                let v_b = det_dense_weight_bytes(dtype, kv_heads * head_dim * hidden, 1009, 0.25);
                let qb_b = det_dense_weight_bytes(DType::F32, q_heads * head_dim, 1010, 0.25);
                let qk_norm_b = det_dense_norm_bytes(dtype, head_dim, 1011);

                // Upload identical weights to CPU reference and Vulkan backend.
                let w_emb_c = cpu
                    .upload_dense_weight(dtype, vec![vocab, hidden], emb_b.clone())
                    .unwrap();
                let w_n1_c = cpu
                    .upload_dense_weight(dtype, vec![hidden], norm1_b.clone())
                    .unwrap();
                let w_n2_c = cpu
                    .upload_dense_weight(dtype, vec![hidden], norm2_b.clone())
                    .unwrap();
                let w_g_c = cpu
                    .upload_dense_weight(dtype, vec![inter, hidden], gate_b.clone())
                    .unwrap();
                let w_u_c = cpu
                    .upload_dense_weight(dtype, vec![inter, hidden], up_b.clone())
                    .unwrap();
                let w_d_c = cpu
                    .upload_dense_weight(dtype, vec![hidden, inter], down_b.clone())
                    .unwrap();
                let w_q_c = cpu
                    .upload_dense_weight(dtype, vec![q_heads * head_dim, hidden], q_b.clone())
                    .unwrap();
                let w_k_c = cpu
                    .upload_dense_weight(dtype, vec![kv_heads * head_dim, hidden], k_b.clone())
                    .unwrap();
                let w_v_c = cpu
                    .upload_dense_weight(dtype, vec![kv_heads * head_dim, hidden], v_b.clone())
                    .unwrap();
                let b_q_c = cpu
                    .upload_dense_weight(DType::F32, vec![q_heads * head_dim], qb_b.clone())
                    .unwrap();
                let w_qkn_c = cpu
                    .upload_dense_weight(dtype, vec![head_dim], qk_norm_b.clone())
                    .unwrap();

                let w_emb_v = vk
                    .upload_dense_weight(dtype, vec![vocab, hidden], emb_b)
                    .unwrap();
                let w_vocab_v = w_emb_v.clone(); // Tied embedding & output head!
                assert!(w_emb_v.ptr_eq(&w_vocab_v));
                let w_n1_v = vk
                    .upload_dense_weight(dtype, vec![hidden], norm1_b)
                    .unwrap();
                let w_n2_v = vk
                    .upload_dense_weight(dtype, vec![hidden], norm2_b)
                    .unwrap();
                let w_g_v = vk
                    .upload_dense_weight(dtype, vec![inter, hidden], gate_b)
                    .unwrap();
                let w_u_v = vk
                    .upload_dense_weight(dtype, vec![inter, hidden], up_b)
                    .unwrap();
                let w_d_v = vk
                    .upload_dense_weight(dtype, vec![hidden, inter], down_b)
                    .unwrap();
                let w_q_v = vk
                    .upload_dense_weight(dtype, vec![q_heads * head_dim, hidden], q_b)
                    .unwrap();
                let w_k_v = vk
                    .upload_dense_weight(dtype, vec![kv_heads * head_dim, hidden], k_b)
                    .unwrap();
                let w_v_v = vk
                    .upload_dense_weight(dtype, vec![kv_heads * head_dim, hidden], v_b)
                    .unwrap();
                let b_q_v = vk
                    .upload_dense_weight(DType::F32, vec![q_heads * head_dim], qb_b)
                    .unwrap();
                let w_qkn_v = vk
                    .upload_dense_weight(dtype, vec![head_dim], qk_norm_b)
                    .unwrap();

                // ---- Chain 1: Embedding -> RMSNorm -> Grouped(Gate, Up) -> SwiGLU -> Down -> Residual -> SliceLastRow -> Tied Vocab ----
                let pre_rb = vk.scope_stats();
                let scope1 = vk.begin_execution_scope().unwrap();
                let emb_v = vk.embedding_lookup(&w_emb_v, tokens).unwrap();
                let h_v = vk.rms_norm(&emb_v, &w_n1_v, eps).unwrap();
                let gu_v = vk
                    .linear_grouped(
                        &h_v,
                        &[
                            LinearProjection::new(&w_g_v, None),
                            LinearProjection::new(&w_u_v, None),
                        ],
                    )
                    .unwrap();
                let act_v = vk.swiglu(&gu_v[0], &gu_v[1]).unwrap();
                let down_v = vk.linear(&act_v, &w_d_v, None).unwrap();
                let resid_v = vk.add(&emb_v, &down_v).unwrap();
                let norm_out_v = vk.rms_norm(&resid_v, &w_n2_v, eps).unwrap();
                let last_v = vk.slice_last_row(&norm_out_v).unwrap();
                let logits_v = vk.linear_exact(&last_v, &w_vocab_v, None).unwrap();
                let _ = scope1.finish().unwrap();

                // Before calling tensor_to_f32_vec, ZERO host readbacks must have happened!
                let mid_rb = vk.scope_stats();
                assert_eq!(
                    mid_rb.host_readback_count, pre_rb.host_readback_count,
                    "ZERO intermediate host readbacks allowed during chained GPU execution on {dev_name}"
                );
                let logits_gpu = vk.tensor_to_f32_vec(&logits_v).unwrap();
                let post_rb = vk.scope_stats();
                assert_eq!(post_rb.host_readback_count - pre_rb.host_readback_count, 1);
                assert_eq!(
                    post_rb.host_readback_bytes - pre_rb.host_readback_bytes,
                    (vocab as u64) * 4
                );

                // CPU reference chain.
                let emb_c = cpu.embedding_lookup(&w_emb_c, tokens).unwrap();
                let h_c = cpu.rms_norm(&emb_c, &w_n1_c, eps).unwrap();
                let gu_c = cpu
                    .linear_grouped(
                        &h_c,
                        &[
                            LinearProjection::new(&w_g_c, None),
                            LinearProjection::new(&w_u_c, None),
                        ],
                    )
                    .unwrap();
                let act_c = cpu.swiglu(&gu_c[0], &gu_c[1]).unwrap();
                let down_c = cpu.linear(&act_c, &w_d_c, None).unwrap();
                let resid_c = cpu.add(&emb_c, &down_c).unwrap();
                let norm_out_c = cpu.rms_norm(&resid_c, &w_n2_c, eps).unwrap();
                let last_c = cpu.slice_last_row(&norm_out_c).unwrap();
                let logits_c = cpu
                    .tensor_to_f32_vec(&cpu.linear_exact(&last_c, &w_emb_c, None).unwrap())
                    .unwrap();

                let cmp1 = compare_f32(&logits_c, &logits_gpu);
                assert_eq!(cmp1.non_finite_count, 0);
                assert!(
                    cmp1.max_abs <= 1e-3 && cmp1.cosine_similarity >= 0.99999,
                    "MLP+vocab chain {dtype} {seq_label} on {dev_name}: max_abs={:.3e}, cos={:.8}",
                    cmp1.max_abs,
                    cmp1.cosine_similarity
                );
                assert_eq!(
                    argmax(&logits_gpu),
                    argmax(&logits_c),
                    "top-1 argmax mismatch in {dtype} {seq_label} chain on {dev_name}"
                );

                // ---- Chain 2: Grouped QKV -> Reshape -> Per-head QK-norm -> Split-half RoPE ----
                let pre_rb2 = vk.scope_stats();
                let scope2 = vk.begin_execution_scope().unwrap();
                let qkv_v = vk
                    .linear_grouped(
                        &h_v,
                        &[
                            LinearProjection::new(&w_q_v, Some(&b_q_v)),
                            LinearProjection::new(&w_k_v, None),
                            LinearProjection::new(&w_v_v, None),
                        ],
                    )
                    .unwrap();
                let q3_v = vk
                    .reshape(&qkv_v[0], vec![tokens.len(), q_heads, head_dim])
                    .unwrap();
                let k3_v = vk
                    .reshape(&qkv_v[1], vec![tokens.len(), kv_heads, head_dim])
                    .unwrap();
                let qn_v = vk.rms_norm(&q3_v, &w_qkn_v, eps).unwrap();
                let kn_v = vk.rms_norm(&k3_v, &w_qkn_v, eps).unwrap();
                let qr_v = vk.rope_split_half(&qn_v, theta, 37).unwrap();
                let kr_v = vk.rope_split_half(&kn_v, theta, 37).unwrap();
                let _ = scope2.finish().unwrap();
                assert_eq!(
                    vk.scope_stats().host_readback_count,
                    pre_rb2.host_readback_count
                );
                let qr_gpu = vk.tensor_to_f32_vec(&qr_v).unwrap();
                let kr_gpu = vk.tensor_to_f32_vec(&kr_v).unwrap();

                let qkv_c = cpu
                    .linear_grouped(
                        &h_c,
                        &[
                            LinearProjection::new(&w_q_c, Some(&b_q_c)),
                            LinearProjection::new(&w_k_c, None),
                            LinearProjection::new(&w_v_c, None),
                        ],
                    )
                    .unwrap();
                let q3_c = cpu
                    .reshape(&qkv_c[0], vec![tokens.len(), q_heads, head_dim])
                    .unwrap();
                let k3_c = cpu
                    .reshape(&qkv_c[1], vec![tokens.len(), kv_heads, head_dim])
                    .unwrap();
                let qn_c = cpu.rms_norm(&q3_c, &w_qkn_c, eps).unwrap();
                let kn_c = cpu.rms_norm(&k3_c, &w_qkn_c, eps).unwrap();
                let qr_c = cpu
                    .tensor_to_f32_vec(&cpu.rope_split_half(&qn_c, theta, 37).unwrap())
                    .unwrap();
                let kr_c = cpu
                    .tensor_to_f32_vec(&cpu.rope_split_half(&kn_c, theta, 37).unwrap())
                    .unwrap();

                let cmp_q = compare_f32(&qr_c, &qr_gpu);
                let cmp_k = compare_f32(&kr_c, &kr_gpu);
                assert_eq!(cmp_q.non_finite_count, 0);
                assert_eq!(cmp_k.non_finite_count, 0);
                assert!(
                    cmp_q.max_abs <= 1e-4 && cmp_k.max_abs <= 1e-4,
                    "QKV+QK-norm+RoPE chain {dtype} {seq_label} on {dev_name}: q={:.3e}, k={:.3e}",
                    cmp_q.max_abs,
                    cmp_k.max_abs
                );
            }
        }

        assert_clean_teardown(&vk);
    }
}
