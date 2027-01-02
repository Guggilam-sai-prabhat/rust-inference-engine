//! Runtime 6C conformance suite: native Vulkan causal grouped-query attention (`causal_gqa`)
//! compared against three independent references:
//!   1. `CpuReferenceBackend` (scalar FP32 reference)
//!   2. `CpuBackend` (`ExactFp32Simd`)
//!   3. Independent materialized-score stable attention reference (direct `QK^T -> softmax -> PV`)
//!
//! Covers MHA, GQA, MQA across all 8 required head geometries, single-token & multi-token
//! non-divisible tile lengths, head dimensions 1..=256, strict causal leakage immunity
//! (including future `NaN`/`Inf`), and invalid-input validation parity.
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, compare_f32, create_validated_vk_backend, det_f32_vec,
    physical_gpu_indices,
};
use engine_backend::{Backend, BackendError};
use engine_backend_cpu::{CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuReferenceBackend};
use engine_backend_vk::{
    VkBackend, VkBackendConfig, VkDeviceSelector, VkInstanceContext, MAX_ATTN_HEAD_DIM,
};

/// Completely independent materialized-score causal attention reference.
///
/// Materializes the full `[q_seq, k_seq]` score matrix in FP64/FP32 and applies standard
/// two-pass stable softmax (`max`, `exp(s - max)`, `sum`, weighted `V`), deliberately using
/// a different algorithm from the GPU's online softmax.
#[allow(clippy::too_many_arguments)]
fn independent_materialized_causal_gqa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_seq: usize,
    k_seq: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    start_pos: usize,
    scale: f32,
) -> Vec<f32> {
    assert_eq!(q.len(), q_seq * q_heads * head_dim);
    assert_eq!(k.len(), k_seq * kv_heads * head_dim);
    assert_eq!(v.len(), k_seq * kv_heads * head_dim);
    assert_eq!(q_heads % kv_heads, 0);
    let heads_per_group = q_heads / kv_heads;
    let mut out = vec![0.0f32; q_seq * q_heads * head_dim];
    let mut scores = vec![0.0f64; k_seq];

    for t in 0..q_seq {
        let valid_len = (start_pos + t + 1).min(k_seq);
        for qh in 0..q_heads {
            let kvh = qh / heads_per_group;
            let q_off = (t * q_heads + qh) * head_dim;
            let q_vec = &q[q_off..q_off + head_dim];

            let mut max_s = f64::NEG_INFINITY;
            for (j, slot) in scores.iter_mut().enumerate().take(valid_len) {
                let k_off = (j * kv_heads + kvh) * head_dim;
                let k_vec = &k[k_off..k_off + head_dim];
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(q_vec[d]) * f64::from(k_vec[d]);
                }
                let s = dot * f64::from(scale);
                *slot = s;
                if s > max_s {
                    max_s = s;
                }
            }

            let mut sum_exp = 0.0f64;
            let mut weights = vec![0.0f64; valid_len];
            for (w_slot, &sc) in weights.iter_mut().zip(scores.iter()).take(valid_len) {
                let w = (sc - max_s).exp();
                *w_slot = w;
                sum_exp += w;
            }

            let o_off = (t * q_heads + qh) * head_dim;
            for d in 0..head_dim {
                let mut acc = 0.0f64;
                for (j, &wj) in weights.iter().enumerate().take(valid_len) {
                    let v_off = (j * kv_heads + kvh) * head_dim;
                    acc += wj * f64::from(v[v_off + d]);
                }
                out[o_off + d] = (acc / sum_exp) as f32;
            }
        }
    }
    out
}

// ---- Pure CPU-independent verification of our independent materialized reference ----

#[test]
fn independent_materialized_attention_reference_matches_cpu_backends_without_gpu() {
    let cpu_ref = CpuReferenceBackend::new();
    let cpu_simd = CpuBackend::try_with_config(CpuBackendConfig {
        execution_mode: CpuExecutionMode::Optimized,
        ..CpuBackendConfig::default()
    })
    .unwrap();

    for &(seq, qh, kvh, dim) in &[(1, 4, 4, 16), (7, 9, 3, 32), (11, 14, 2, 64)] {
        let q = det_f32_vec(seq * qh * dim, 101, 0.5);
        let k = det_f32_vec(seq * kvh * dim, 102, 0.5);
        let v = det_f32_vec(seq * kvh * dim, 103, 0.5);
        let scale = 1.0f32 / (dim as f32).sqrt();

        let ref_mat =
            independent_materialized_causal_gqa(&q, &k, &v, seq, seq, qh, kvh, dim, 0, scale);
        let tq = engine_backend_cpu::CpuTensor::from_vec(vec![seq, qh, dim], q.clone()).unwrap();
        let tk = engine_backend_cpu::CpuTensor::from_vec(vec![seq, kvh, dim], k.clone()).unwrap();
        let tv = engine_backend_cpu::CpuTensor::from_vec(vec![seq, kvh, dim], v.clone()).unwrap();

        let out_ref = cpu_ref
            .tensor_to_f32_vec(&cpu_ref.causal_gqa(&tq, &tk, &tv, scale).unwrap())
            .unwrap();
        let out_simd = cpu_simd
            .tensor_to_f32_vec(&cpu_simd.causal_gqa(&tq, &tk, &tv, scale).unwrap())
            .unwrap();

        let m1 = compare_f32(&ref_mat, &out_ref);
        let m2 = compare_f32(&ref_mat, &out_simd);
        assert!(m1.max_abs <= 1e-5, "ref vs CpuReference: {m1:?}");
        assert!(m2.max_abs <= 1e-5, "ref vs ExactFp32Simd: {m2:?}");
    }
}

// ---- Physical GPU qualification tests ----

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_causal_gqa_geometries_and_three_way_reference_parity() {
    let cpu_ref = CpuReferenceBackend::new();
    let cpu_simd = CpuBackend::try_with_config(CpuBackendConfig {
        execution_mode: CpuExecutionMode::Optimized,
        ..CpuBackendConfig::default()
    })
    .unwrap();

    // All 8 required head geometries (MHA, GQA, MQA) + single-token & non-divisible tile lengths.
    let head_geoms: &[(usize, usize, usize, usize)] = &[
        (1, 1, 1, 32),
        (5, 1, 1, 64),
        (1, 4, 4, 64),
        (9, 4, 4, 64),
        (1, 4, 1, 64),
        (15, 4, 1, 64),
        (7, 9, 3, 64),
        (17, 12, 2, 64),
        (13, 14, 2, 64),
        (19, 16, 8, 64),
        (11, 32, 4, 64),
        // Non-divisible tile lengths across BQ=4 and BC=8 + varied head_dims up to MAX_ATTN_HEAD_DIM=256.
        (2, 4, 2, 1),
        (3, 4, 2, 2),
        (4, 4, 2, 4),
        (8, 4, 2, 16),
        (33, 4, 2, 80),
        (65, 4, 2, 128),
        (7, 4, 2, 256),
        (1, 8, 2, 256),
    ];

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);
        vk.clear_uncached_attention_status().unwrap();

        for &(seq, qh, kvh, dim) in head_geoms {
            let seed =
                ((seq as u64) << 24) ^ ((qh as u64) << 16) ^ ((kvh as u64) << 8) ^ (dim as u64);
            let q = det_f32_vec(seq * qh * dim, seed + 1, 0.75);
            let k = det_f32_vec(seq * kvh * dim, seed + 2, 0.75);
            let v = det_f32_vec(seq * kvh * dim, seed + 3, 0.75);
            let scale = 1.0f32 / (dim as f32).sqrt();

            let ref_mat =
                independent_materialized_causal_gqa(&q, &k, &v, seq, seq, qh, kvh, dim, 0, scale);
            let tq_c =
                engine_backend_cpu::CpuTensor::from_vec(vec![seq, qh, dim], q.clone()).unwrap();
            let tk_c =
                engine_backend_cpu::CpuTensor::from_vec(vec![seq, kvh, dim], k.clone()).unwrap();
            let tv_c =
                engine_backend_cpu::CpuTensor::from_vec(vec![seq, kvh, dim], v.clone()).unwrap();
            let out_cpu_ref = cpu_ref
                .tensor_to_f32_vec(&cpu_ref.causal_gqa(&tq_c, &tk_c, &tv_c, scale).unwrap())
                .unwrap();
            let out_cpu_simd = cpu_simd
                .tensor_to_f32_vec(&cpu_simd.causal_gqa(&tq_c, &tk_c, &tv_c, scale).unwrap())
                .unwrap();

            let q_vk = vk.upload_f32_tensor(vec![seq, qh, dim], &q).unwrap();
            let k_vk = vk.upload_f32_tensor(vec![seq, kvh, dim], &k).unwrap();
            let v_vk = vk.upload_f32_tensor(vec![seq, kvh, dim], &v).unwrap();

            let pre_rb = vk.scope_stats().host_readback_count;
            let scope = vk.begin_execution_scope().unwrap();
            let out_vk_t = vk.causal_gqa(&q_vk, &k_vk, &v_vk, scale).unwrap();
            let _ = scope.finish().unwrap();
            // Zero intermediate host readbacks during GPU attention execution.
            assert_eq!(vk.scope_stats().host_readback_count, pre_rb);

            let out_vk = vk.tensor_to_f32_vec(&out_vk_t).unwrap();
            assert_eq!(vk.scope_stats().host_readback_count, pre_rb + 1);
            assert_eq!(
                vk.last_uncached_attention_status_flags().unwrap(),
                0,
                "expected clean GPU attention status on {dev_name} for ({seq},{qh},{kvh},{dim})"
            );

            for (label, reference) in [
                ("MaterializedFP64Ref", &ref_mat),
                ("CpuReferenceBackend", &out_cpu_ref),
                ("ExactFp32Simd", &out_cpu_simd),
            ] {
                let m = compare_f32(reference, &out_vk);
                assert_eq!(
                    m.non_finite_count, 0,
                    "{dev_name} ({seq},{qh},{kvh},{dim}) vs {label}: non-finite output"
                );
                assert!(
                    m.max_abs <= 1e-4 && m.cosine_similarity >= 0.999999,
                    "{dev_name} ({seq},{qh},{kvh},{dim}) vs {label}: max_abs={} rmse={} cos={}",
                    m.max_abs,
                    m.rmse,
                    m.cosine_similarity
                );
            }
        }

        assert_clean_teardown(&vk);
    }
}

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_causal_gqa_leakage_and_invalid_input_parity() {
    let cpu_ref = CpuReferenceBackend::new();

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);
        vk.clear_uncached_attention_status().unwrap();

        // 1. Causal leakage test across partial BQ=4 / BC=8 tiles:
        //    Mutate future K/V positions t >= 9 (including huge values AND NaN/Inf!)
        //    and assert every output row t < 9 is BIT-IDENTICAL and finite.
        let (seq, qh, kvh, dim) = (19usize, 9usize, 3usize, 64usize);
        let pivot = 9usize;
        let scale = 1.0f32 / (dim as f32).sqrt();
        let q = det_f32_vec(seq * qh * dim, 501, 0.5);
        let k_a = det_f32_vec(seq * kvh * dim, 502, 0.5);
        let v_a = det_f32_vec(seq * kvh * dim, 503, 0.5);

        let mut k_b = k_a.clone();
        let mut v_b = v_a.clone();
        for t in pivot..seq {
            let base = t * kvh * dim;
            for i in 0..(kvh * dim) {
                k_b[base + i] = if (t + i) % 3 == 0 {
                    f32::NAN
                } else if (t + i) % 3 == 1 {
                    1.0e20
                } else {
                    -1.0e20
                };
                v_b[base + i] = if (t + i) % 2 == 0 { f32::NAN } else { 1.0e20 };
            }
        }

        let q_vk = vk.upload_f32_tensor(vec![seq, qh, dim], &q).unwrap();
        let ka_vk = vk.upload_f32_tensor(vec![seq, kvh, dim], &k_a).unwrap();
        let va_vk = vk.upload_f32_tensor(vec![seq, kvh, dim], &v_a).unwrap();
        let kb_vk = vk.upload_f32_tensor(vec![seq, kvh, dim], &k_b).unwrap();
        let vb_vk = vk.upload_f32_tensor(vec![seq, kvh, dim], &v_b).unwrap();

        let out_a = vk
            .tensor_to_f32_vec(&vk.causal_gqa(&q_vk, &ka_vk, &va_vk, scale).unwrap())
            .unwrap();
        let out_b = vk
            .tensor_to_f32_vec(&vk.causal_gqa(&q_vk, &kb_vk, &vb_vk, scale).unwrap())
            .unwrap();
        // Reset status after intentional future-token NaN run.
        let _ = vk.last_uncached_attention_status_flags().unwrap();

        let prefix_elems = pivot * qh * dim;
        for idx in 0..prefix_elems {
            assert!(
                out_a[idx].is_finite() && out_b[idx].is_finite(),
                "{dev_name}: non-finite in causal prefix at elem {idx}"
            );
            assert_eq!(
                out_a[idx].to_bits(),
                out_b[idx].to_bits(),
                "{dev_name}: causal leakage detected at prefix elem {idx}: a={} vs b={}",
                out_a[idx],
                out_b[idx]
            );
        }

        // 2. Invalid input parity vs CpuReferenceBackend.
        let valid_q = vk.zeros(vec![4, 4, 8]).unwrap();
        let valid_k = vk.zeros(vec![4, 2, 8]).unwrap();
        let valid_v = vk.zeros(vec![4, 2, 8]).unwrap();
        let c_q = engine_backend_cpu::CpuTensor::from_vec(vec![4, 4, 8], vec![0.0; 128]).unwrap();
        let c_k = engine_backend_cpu::CpuTensor::from_vec(vec![4, 2, 8], vec![0.0; 64]).unwrap();
        let c_v = engine_backend_cpu::CpuTensor::from_vec(vec![4, 2, 8], vec![0.0; 64]).unwrap();

        for bad_scale in [0.0f32, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(cpu_ref.causal_gqa(&c_q, &c_k, &c_v, bad_scale).is_err());
            assert!(
                matches!(
                    vk.causal_gqa(&valid_q, &valid_k, &valid_v, bad_scale),
                    Err(BackendError::InvalidArgument { .. })
                ),
                "{dev_name}: expected InvalidArgument for scale={bad_scale}"
            );
        }

        // Non-divisible q_heads / kv_heads
        let bad_q = vk.zeros(vec![4, 5, 8]).unwrap();
        assert!(matches!(
            vk.causal_gqa(&bad_q, &valid_k, &valid_v, 0.25),
            Err(BackendError::ShapeMismatch { .. })
        ));
        // Mismatched K/V sequence length
        let short_k = vk.zeros(vec![3, 2, 8]).unwrap();
        assert!(matches!(
            vk.causal_gqa(&valid_q, &short_k, &valid_v, 0.25),
            Err(BackendError::ShapeMismatch { .. })
        ));
        // Rank mismatch
        let rank2 = vk.zeros(vec![4, 32]).unwrap();
        assert!(matches!(
            vk.causal_gqa(&rank2, &valid_k, &valid_v, 0.25),
            Err(BackendError::ShapeMismatch { .. })
        ));
        // Zero dimension
        let zero_q = vk.zeros(vec![0, 4, 8]).unwrap();
        let zero_k = vk.zeros(vec![0, 2, 8]).unwrap();
        assert!(matches!(
            vk.causal_gqa(&zero_q, &zero_k, &zero_k, 0.25),
            Err(BackendError::ShapeMismatch { .. })
        ));
        // Head dim > MAX_ATTN_HEAD_DIM (256)
        let huge_q = vk.zeros(vec![1, 1, MAX_ATTN_HEAD_DIM + 1]).unwrap();
        let huge_k = vk.zeros(vec![1, 1, MAX_ATTN_HEAD_DIM + 1]).unwrap();
        assert!(matches!(
            vk.causal_gqa(&huge_q, &huge_k, &huge_k, 0.05),
            Err(BackendError::InvalidArgument { .. })
        ));

        // Cross-device tensor rejection (if a second backend context is created).
        let vk_other = VkBackend::try_new(
            VkBackendConfig::default().with_device(VkDeviceSelector::Index(dev_idx)),
        )
        .unwrap();
        let other_q = vk_other.zeros(vec![4, 4, 8]).unwrap();
        assert!(vk.causal_gqa(&other_q, &valid_k, &valid_v, 0.25).is_err());
        drop(other_q);
        drop(vk_other);

        drop((
            q_vk, ka_vk, va_vk, kb_vk, vb_vk, valid_q, valid_k, valid_v, bad_q, short_k, rank2,
            zero_q, zero_k, huge_q, huge_k,
        ));
        assert_clean_teardown(&vk);
    }

    // Confirm validation layer availability check ran cleanly.
    let _ = VkInstanceContext::is_validation_layer_available();
}
