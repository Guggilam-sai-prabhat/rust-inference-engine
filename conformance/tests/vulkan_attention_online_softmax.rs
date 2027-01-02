//! Runtime 6C conformance suite: bounded-memory online softmax numerical stability,
//! long-sequence attention without quadratic score-matrix allocation, and GPU-side
//! numerical error status detection.
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, compare_f32, create_validated_vk_backend, det_f32_vec,
    physical_gpu_indices,
};
use engine_backend::{Backend, KvCache, KvCacheConfig, KvCacheSpec};
use engine_backend_cpu::CpuReferenceBackend;
use engine_backend_vk::{VkKvTransactionState, ATTN_STATUS_FLAG_NON_FINITE};

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_online_softmax_extreme_scores_and_bounded_memory() {
    let cpu_ref = CpuReferenceBackend::new();

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);
        vk.clear_uncached_attention_status().unwrap();

        // 1. Extreme positive scores (+500), extreme negative scores (-500), equal scores,
        //    zero query (uniform average), and huge cross-tile score jumps (-1000 <-> +1000).
        type SoftmaxCase = (
            &'static str,
            usize,
            usize,
            usize,
            usize,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            f32,
        );
        let cases: Vec<SoftmaxCase> = {
            let mut list = Vec::new();
            let (seq, qh, kvh, dim) = (17usize, 4usize, 2usize, 16usize);
            let scale = 1.0f32 / (dim as f32).sqrt();
            let v = det_f32_vec(seq * kvh * dim, 701, 2.0);

            // (a) Large positive scores (+500)
            list.push((
                "large_positive_scores",
                seq,
                qh,
                kvh,
                dim,
                vec![25.0f32; seq * qh * dim],
                vec![5.0f32; seq * kvh * dim],
                v.clone(),
                scale,
            ));

            // (b) Large negative scores (-500)
            list.push((
                "large_negative_scores",
                seq,
                qh,
                kvh,
                dim,
                vec![25.0f32; seq * qh * dim],
                vec![-5.0f32; seq * kvh * dim],
                v.clone(),
                scale,
            ));

            // (c) Equal scores across all keys
            list.push((
                "equal_scores",
                seq,
                qh,
                kvh,
                dim,
                vec![1.25f32; seq * qh * dim],
                vec![0.75f32; seq * kvh * dim],
                v.clone(),
                scale,
            ));

            // (d) Zero query vector -> every visible key gets equal weight 1/(t+1)
            list.push((
                "zero_query",
                seq,
                qh,
                kvh,
                dim,
                vec![0.0f32; seq * qh * dim],
                det_f32_vec(seq * kvh * dim, 702, 3.0),
                v.clone(),
                scale,
            ));

            // (e) Huge score jump: early tile has -1000, final tile has +1000 (tests rescaling!)
            let mut k_jump_up = vec![0.0f32; seq * kvh * dim];
            for t in 0..seq {
                let val = if t < 8 { -50.0 } else { 50.0 };
                for h in 0..kvh {
                    k_jump_up[(t * kvh + h) * dim] = val;
                }
            }
            let mut q_unit = vec![0.0f32; seq * qh * dim];
            for t in 0..seq {
                for h in 0..qh {
                    q_unit[(t * qh + h) * dim] = 20.0;
                }
            }
            list.push((
                "cross_tile_jump_neg_to_pos",
                seq,
                qh,
                kvh,
                dim,
                q_unit.clone(),
                k_jump_up,
                v.clone(),
                1.0,
            ));

            // (f) Huge score drop: early tile has +1000, later tile has -1000
            let mut k_jump_dn = vec![0.0f32; seq * kvh * dim];
            for t in 0..seq {
                let val = if t < 8 { 50.0 } else { -50.0 };
                for h in 0..kvh {
                    k_jump_dn[(t * kvh + h) * dim] = val;
                }
            }
            list.push((
                "cross_tile_jump_pos_to_neg",
                seq,
                qh,
                kvh,
                dim,
                q_unit,
                k_jump_dn,
                v,
                1.0,
            ));

            // (g) Small head_dim = 2 with partial tail tile (seq=13)
            list.push((
                "small_head_dim_2",
                13,
                6,
                2,
                2,
                det_f32_vec(13 * 6 * 2, 703, 4.0),
                det_f32_vec(13 * 2 * 2, 704, 4.0),
                det_f32_vec(13 * 2 * 2, 705, 1.5),
                0.70710677,
            ));

            list
        };

        for (label, seq, qh, kvh, dim, q, k, v, scale) in cases {
            let tq_c =
                engine_backend_cpu::CpuTensor::from_vec(vec![seq, qh, dim], q.clone()).unwrap();
            let tk_c =
                engine_backend_cpu::CpuTensor::from_vec(vec![seq, kvh, dim], k.clone()).unwrap();
            let tv_c =
                engine_backend_cpu::CpuTensor::from_vec(vec![seq, kvh, dim], v.clone()).unwrap();
            let out_cpu = cpu_ref
                .tensor_to_f32_vec(&cpu_ref.causal_gqa(&tq_c, &tk_c, &tv_c, scale).unwrap())
                .unwrap();

            let q_vk = vk.upload_f32_tensor(vec![seq, qh, dim], &q).unwrap();
            let k_vk = vk.upload_f32_tensor(vec![seq, kvh, dim], &k).unwrap();
            let v_vk = vk.upload_f32_tensor(vec![seq, kvh, dim], &v).unwrap();
            let out_vk = vk
                .tensor_to_f32_vec(&vk.causal_gqa(&q_vk, &k_vk, &v_vk, scale).unwrap())
                .unwrap();
            assert_eq!(
                vk.last_uncached_attention_status_flags().unwrap(),
                0,
                "{dev_name} case {label}: unexpected GPU status flags"
            );

            let m = compare_f32(&out_cpu, &out_vk);
            assert_eq!(m.non_finite_count, 0, "{dev_name} case {label}: NaN/Inf");
            assert!(
                m.max_abs <= 1e-4,
                "{dev_name} case {label}: max_abs={} rmse={} cos={}",
                m.max_abs,
                m.rmse,
                m.cosine_similarity
            );
        }

        // 2. Long sequence prefill (seq=1024, q_heads=16, kv_heads=4, head_dim=64):
        //    A naive materialized score matrix `[16, 1024, 1024]` FP32 would require 64 MiB!
        //    Verify our online softmax allocates ZERO global score scratch (only Q/K/V/O = ~10 MiB).
        let (long_seq, qh, kvh, dim) = (1024usize, 16usize, 4usize, 64usize);
        let scale = 1.0f32 / (dim as f32).sqrt();
        let q_l = det_f32_vec(long_seq * qh * dim, 801, 0.5);
        let k_l = det_f32_vec(long_seq * kvh * dim, 802, 0.5);
        let v_l = det_f32_vec(long_seq * kvh * dim, 803, 0.5);

        let q_vk = vk.upload_f32_tensor(vec![long_seq, qh, dim], &q_l).unwrap();
        let k_vk = vk
            .upload_f32_tensor(vec![long_seq, kvh, dim], &k_l)
            .unwrap();
        let v_vk = vk
            .upload_f32_tensor(vec![long_seq, kvh, dim], &v_l)
            .unwrap();

        let pre_scratch = vk.context().memory_stats().peak_scratch_bytes;
        let out_vk_t = vk.causal_gqa(&q_vk, &k_vk, &v_vk, scale).unwrap();
        let out_vk = vk.tensor_to_f32_vec(&out_vk_t).unwrap();
        let post_mem = vk.context().memory_stats();

        let naive_score_matrix_bytes = (qh * long_seq * long_seq * 4) as u64; // 64 MiB
        assert!(
            post_mem.peak_scratch_bytes <= pre_scratch + 4096,
            "{dev_name}: attention scratch grew unexpectedly ({} -> {}), must not materialize score matrix ({} B)",
            pre_scratch,
            post_mem.peak_scratch_bytes,
            naive_score_matrix_bytes
        );
        assert!(
            post_mem.peak_activation_allocation_bytes < naive_score_matrix_bytes,
            "{dev_name}: peak activation memory ({}) must stay strictly below naive score matrix ({})",
            post_mem.peak_activation_allocation_bytes,
            naive_score_matrix_bytes
        );

        // Spot-check first, middle, and final rows against CPU reference.
        let tq_c = engine_backend_cpu::CpuTensor::from_vec(vec![long_seq, qh, dim], q_l).unwrap();
        let tk_c = engine_backend_cpu::CpuTensor::from_vec(vec![long_seq, kvh, dim], k_l).unwrap();
        let tv_c = engine_backend_cpu::CpuTensor::from_vec(vec![long_seq, kvh, dim], v_l).unwrap();
        let out_cpu = cpu_ref
            .tensor_to_f32_vec(&cpu_ref.causal_gqa(&tq_c, &tk_c, &tv_c, scale).unwrap())
            .unwrap();
        let m_long = compare_f32(&out_cpu, &out_vk);
        assert_eq!(m_long.non_finite_count, 0);
        assert!(
            m_long.max_abs <= 1e-4 && m_long.cosine_similarity >= 0.999999,
            "{dev_name} long seq=1024 parity: {m_long:?}"
        );

        drop((q_vk, k_vk, v_vk, out_vk_t));
        assert_clean_teardown(&vk);
    }
}

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_attention_gpu_numerical_error_status_blocks_commit() {
    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);
        vk.clear_uncached_attention_status().unwrap();

        // 1. Uncached `causal_gqa` with NaN in active query sets ATTN_STATUS_FLAG_NON_FINITE.
        let mut q = vec![0.5f32; 4 * 4 * 16];
        q[3] = f32::NAN;
        let k = vec![0.25f32; 4 * 2 * 16];
        let v = vec![0.25f32; 4 * 2 * 16];

        let q_vk = vk.upload_f32_tensor(vec![4, 4, 16], &q).unwrap();
        let k_vk = vk.upload_f32_tensor(vec![4, 2, 16], &k).unwrap();
        let v_vk = vk.upload_f32_tensor(vec![4, 2, 16], &v).unwrap();
        let out_nan = vk.causal_gqa(&q_vk, &k_vk, &v_vk, 0.25).unwrap();
        let flags = vk.last_uncached_attention_status_flags().unwrap();
        assert_ne!(
            flags & ATTN_STATUS_FLAG_NON_FINITE,
            0,
            "{dev_name}: expected GPU non-finite status flag on NaN uncached attention, got 0x{flags:x}"
        );
        // Subsequent read after auto-reset is 0.
        assert_eq!(vk.last_uncached_attention_status_flags().unwrap(), 0);
        drop(out_nan);

        // 2. Cached `cached_causal_gqa` with NaN sets cache status and blocks `commit_kv_cache`!
        let spec = KvCacheSpec::f32(1, 2, 16, 32);
        let cfg = KvCacheConfig::with_budget(1024 * 1024).with_initial_capacity(16);
        let mut cache = vk.create_kv_cache(spec, cfg).unwrap();

        // First commit 2 valid tokens cleanly.
        let q_ok = vk
            .upload_f32_tensor(vec![2, 4, 16], &[0.1f32; 2 * 4 * 16])
            .unwrap();
        let k_ok = vk
            .upload_f32_tensor(vec![2, 2, 16], &[0.2f32; 2 * 2 * 16])
            .unwrap();
        let v_ok = vk
            .upload_f32_tensor(vec![2, 2, 16], &[0.3f32; 2 * 2 * 16])
            .unwrap();
        let _ = vk
            .cached_causal_gqa(&mut cache, 0, &q_ok, &k_ok, &v_ok, 0, 0.25)
            .unwrap();
        vk.commit_kv_cache(&mut cache, 2).unwrap();
        assert_eq!(cache.seq_len(), 2);

        // Now append a NaN decode token at pos=2; commit MUST reject and rollback preserves committed len=2!
        let q_bad = vk
            .upload_f32_tensor(vec![1, 4, 16], &{
                let mut tmp = vec![0.1f32; 4 * 16];
                tmp[0] = f32::NAN;
                tmp
            })
            .unwrap();
        let k1 = vk
            .upload_f32_tensor(vec![1, 2, 16], &[0.2f32; 2 * 16])
            .unwrap();
        let v1 = vk
            .upload_f32_tensor(vec![1, 2, 16], &[0.3f32; 2 * 16])
            .unwrap();
        let _ = vk
            .cached_causal_gqa(&mut cache, 0, &q_bad, &k1, &v1, 2, 0.25)
            .unwrap();
        let commit_res = vk.commit_kv_cache(&mut cache, 3);
        assert!(
            commit_res.is_err(),
            "{dev_name}: commit_kv_cache MUST reject when GPU attention detected NaN"
        );
        assert_eq!(cache.seq_len(), 2);
        assert_ne!(cache.last_status_flags() & ATTN_STATUS_FLAG_NON_FINITE, 0);

        vk.rollback_kv_cache(&mut cache);
        assert_eq!(cache.seq_len(), 2);
        assert_eq!(cache.transaction_state(), VkKvTransactionState::Ready);

        // Valid retry at pos=2 succeeds cleanly after rollback!
        let q1_ok = vk
            .upload_f32_tensor(vec![1, 4, 16], &[0.1f32; 4 * 16])
            .unwrap();
        let _ = vk
            .cached_causal_gqa(&mut cache, 0, &q1_ok, &k1, &v1, 2, 0.25)
            .unwrap();
        vk.commit_kv_cache(&mut cache, 3).unwrap();
        assert_eq!(cache.seq_len(), 3);

        drop((
            cache, q_vk, k_vk, v_vk, q_ok, k_ok, v_ok, q_bad, k1, v1, q1_ok,
        ));
        assert_clean_teardown(&vk);
    }
}
