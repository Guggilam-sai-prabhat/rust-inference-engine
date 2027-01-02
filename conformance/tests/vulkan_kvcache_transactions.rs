//! Runtime 6C conformance suite (Section 28): exhaustive GPU KV cache transaction
//! commit, rollback, quarantine, fault injection, and retry parity verification.
//!
//! Covers:
//! - Failure before layer 0, after layer 0, at a middle layer (spanning auto-flushed
//!   submissions + unsubmitted batch), after final layer, during final projection / readback
//! - Duplicate layer append, invalid append position, partial multi-token append mismatch
//! - Attempted commit with incomplete layer writes, attempted reserve during active tx
//! - GPU memory budget exhaustion & descriptor pressure / tight batch split
//! - Controlled completion timeout during commit & rollback (verifying fail-closed quarantine)
//! - Controlled device-lost injection (verifying permanent invalidation)
//! - Bit-identical committed prefix preservation + valid retry parity against a fresh cache
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, create_validated_vk_backend, det_f32_vec, physical_gpu_indices,
};
use engine_backend::{Backend, KvCache, KvCacheConfig, KvCacheSpec, SequenceId};
use engine_backend_vk::{
    VkBackend, VkBackendConfig, VkDeviceSelector, VkInstanceContext, VkKvTransactionState,
    VkMemoryBudgetConfig, VkValidationConfig,
};

fn make_layer_inputs(
    vk: &VkBackend,
    seq: usize,
    qh: usize,
    kvh: usize,
    dim: usize,
    seed: u64,
) -> (
    engine_backend_vk::VkTensor,
    engine_backend_vk::VkTensor,
    engine_backend_vk::VkTensor,
) {
    let q = vk
        .upload_f32_tensor(
            vec![seq, qh, dim],
            &det_f32_vec(seq * qh * dim, seed + 1, 0.5),
        )
        .unwrap();
    let k = vk
        .upload_f32_tensor(
            vec![seq, kvh, dim],
            &det_f32_vec(seq * kvh * dim, seed + 2, 0.5),
        )
        .unwrap();
    let v = vk
        .upload_f32_tensor(
            vec![seq, kvh, dim],
            &det_f32_vec(seq * kvh * dim, seed + 3, 0.5),
        )
        .unwrap();
    (q, k, v)
}

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_kvcache_transactions_failures_rollback_and_retry_parity() {
    for (dev_idx, dev_name) in physical_gpu_indices() {
        // Use small `max_batch_dispatches = 4` so multi-layer steps intentionally span BOTH
        // already-submitted GPU work AND unsubmitted recorded batches (stressing both rollback paths!).
        let mut cfg = VkBackendConfig::default()
            .with_device(VkDeviceSelector::Index(dev_idx))
            .with_max_batch_dispatches(4);
        if VkInstanceContext::is_validation_layer_available() {
            cfg.validation = VkValidationConfig::enabled_with_sync();
        }
        let vk = VkBackend::try_new(cfg).unwrap();

        let (layers, qh, kvh, dim) = (6usize, 8usize, 2usize, 32usize);
        let scale = 1.0f32 / (dim as f32).sqrt();
        let spec = KvCacheSpec::f32(layers, kvh, dim, 64);
        let kv_cfg = KvCacheConfig::for_sequence(SequenceId::new(11), 16 * 1024 * 1024)
            .with_initial_capacity(32);

        let mut cache = vk.create_kv_cache(spec, kv_cfg).unwrap();
        let mut fresh = vk.create_kv_cache(spec, kv_cfg).unwrap();

        // Commit an initial 4-token prefix identically into both `cache` and `fresh`.
        for l in 0..layers {
            let (q, k, v) = make_layer_inputs(&vk, 4, qh, kvh, dim, 100 + l as u64);
            let _ = vk
                .cached_causal_gqa(&mut cache, l, &q, &k, &v, 0, scale)
                .unwrap();
            let _ = vk
                .cached_causal_gqa(&mut fresh, l, &q, &k, &v, 0, scale)
                .unwrap();
        }
        vk.commit_kv_cache(&mut cache, 4).unwrap();
        vk.commit_kv_cache(&mut fresh, 4).unwrap();

        // Snapshot committed prefix bytes across all layers before running every failure scenario.
        let snapshot_prefix = |vk: &VkBackend, c: &engine_backend_vk::VkKvCache| {
            let mut snap = Vec::with_capacity(layers);
            for l in 0..layers {
                snap.push((
                    vk.read_kv_cache_layer_keys(c, l).unwrap(),
                    vk.read_kv_cache_layer_values(c, l).unwrap(),
                ));
            }
            snap
        };
        let baseline_prefix = snapshot_prefix(&vk, &cache);

        let assert_prefix_intact = |label: &str, c: &engine_backend_vk::VkKvCache| {
            assert_eq!(
                c.seq_len(),
                4,
                "{dev_name} [{label}]: committed seq_len changed"
            );
            assert_eq!(
                c.transaction_state(),
                VkKvTransactionState::Ready,
                "{dev_name} [{label}]: tx_state not Ready after rollback"
            );
            assert_eq!(c.layer_written_lens(), vec![4; layers]);
            let cur = snapshot_prefix(&vk, c);
            for l in 0..layers {
                assert_eq!(
                    cur[l].0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    baseline_prefix[l]
                        .0
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    "{dev_name} [{label}]: committed K mutated at layer {l}"
                );
                assert_eq!(
                    cur[l].1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    baseline_prefix[l]
                        .1
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    "{dev_name} [{label}]: committed V mutated at layer {l}"
                );
            }
        };

        // Case 1: Failure BEFORE layer 0 (invalid start_pos = 5 != committed 4).
        {
            let (q, k, v) = make_layer_inputs(&vk, 1, qh, kvh, dim, 200);
            assert!(vk
                .cached_causal_gqa(&mut cache, 0, &q, &k, &v, 5, scale)
                .is_err());
            vk.rollback_kv_cache(&mut cache);
            assert_prefix_intact("before_layer_0", &cache);
        }

        // Case 2: Failure AFTER layer 0 (recorded-unsubmitted batch rollback).
        {
            let (q, k, v) = make_layer_inputs(&vk, 2, qh, kvh, dim, 210);
            let _ = vk
                .cached_causal_gqa(&mut cache, 0, &q, &k, &v, 4, scale)
                .unwrap();
            // Duplicate layer 0 append in same tx MUST fail.
            assert!(vk
                .cached_causal_gqa(&mut cache, 0, &q, &k, &v, 4, scale)
                .is_err());
            // Partial multi-token append length mismatch on layer 1 (1 token vs 2) MUST fail.
            let (q1, k1, v1) = make_layer_inputs(&vk, 1, qh, kvh, dim, 211);
            assert!(vk
                .cached_causal_gqa(&mut cache, 1, &q1, &k1, &v1, 4, scale)
                .is_err());
            // Attempted reserve/growth during an active mutable transaction MUST fail.
            assert!(vk.reserve_kv_cache(&mut cache, 40).is_err());
            // Attempted commit with incomplete layers MUST fail.
            assert!(vk.commit_kv_cache(&mut cache, 6).is_err());

            vk.rollback_kv_cache(&mut cache);
            assert_prefix_intact("after_layer_0", &cache);
        }

        // Case 3: Failure at MIDDLE layer (layer 3 of 6 -> layers 0..2 ALREADY SUBMITTED due to
        // max_batch_dispatches=4, layer 3 recorded-unsubmitted -> tests BOTH submitted drain &
        // unsubmitted discard!).
        {
            for l in 0..4 {
                let (q, k, v) = make_layer_inputs(&vk, 2, qh, kvh, dim, 300 + l as u64);
                let _ = vk
                    .cached_causal_gqa(&mut cache, l, &q, &k, &v, 4, scale)
                    .unwrap();
            }
            // Simulated mid-model error (bad layer index / incomplete commit) -> rollback!
            assert!(vk
                .cached_causal_gqa(
                    &mut cache,
                    99,
                    &vk.zeros(vec![2, qh, dim]).unwrap(),
                    &vk.zeros(vec![2, kvh, dim]).unwrap(),
                    &vk.zeros(vec![2, kvh, dim]).unwrap(),
                    4,
                    scale
                )
                .is_err());
            assert!(vk.commit_kv_cache(&mut cache, 6).is_err());
            vk.rollback_kv_cache(&mut cache);
            assert_prefix_intact("middle_layer_mixed_submitted_unsubmitted", &cache);
        }

        // Case 4: Failure AFTER final layer recording (simulated final projection / readback error).
        {
            for l in 0..layers {
                let (q, k, v) = make_layer_inputs(&vk, 1, qh, kvh, dim, 400 + l as u64);
                let _ = vk
                    .cached_causal_gqa(&mut cache, l, &q, &k, &v, 4, scale)
                    .unwrap();
            }
            // Flush to simulate final projection submitted before readback fails, then roll back!
            let _ = vk.flush().unwrap();
            vk.rollback_kv_cache(&mut cache);
            assert_prefix_intact("after_final_layer_submitted", &cache);
        }

        // Case 5: Valid retry after all those rollbacks MUST match the fresh independent cache!
        let mut out_retry_all = Vec::new();
        let mut out_fresh_all = Vec::new();
        for l in 0..layers {
            let (q, k, v) = make_layer_inputs(&vk, 3, qh, kvh, dim, 500 + l as u64);
            let o1 = vk
                .tensor_to_f32_vec(
                    &vk.cached_causal_gqa(&mut cache, l, &q, &k, &v, 4, scale)
                        .unwrap(),
                )
                .unwrap();
            let o2 = vk
                .tensor_to_f32_vec(
                    &vk.cached_causal_gqa(&mut fresh, l, &q, &k, &v, 4, scale)
                        .unwrap(),
                )
                .unwrap();
            out_retry_all.push(o1);
            out_fresh_all.push(o2);
        }
        vk.commit_kv_cache(&mut cache, 7).unwrap();
        vk.commit_kv_cache(&mut fresh, 7).unwrap();
        assert_eq!(cache.seq_len(), 7);
        for l in 0..layers {
            assert_eq!(
                out_retry_all[l]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                out_fresh_all[l]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                "{dev_name}: valid retry after rollbacks diverged from fresh cache at layer {l}"
            );
        }

        // Case 6: Controlled commit timeout -> quarantines cache fail-closed (no tail reuse!).
        {
            for l in 0..layers {
                let (q, k, v) = make_layer_inputs(&vk, 1, qh, kvh, dim, 600 + l as u64);
                let _ = vk
                    .cached_causal_gqa(&mut cache, l, &q, &k, &v, 7, scale)
                    .unwrap();
            }
            cache.inject_commit_timeout_once_for_test();
            assert!(vk.commit_kv_cache(&mut cache, 8).is_err());
            assert!(cache.is_invalidated());
            assert_eq!(cache.transaction_state(), VkKvTransactionState::Invalidated);
            assert_eq!(cache.seq_len(), 7);

            // Rollback does NOT silently un-quarantine an uncertain timed-out cache!
            vk.rollback_kv_cache(&mut cache);
            assert!(cache.is_invalidated());
            let (q, k, v) = make_layer_inputs(&vk, 1, qh, kvh, dim, 610);
            assert!(vk
                .cached_causal_gqa(&mut cache, 0, &q, &k, &v, 7, scale)
                .is_err());

            // Explicit safe recovery after GPU completion restores usability cleanly!
            vk.synchronize().unwrap();
            cache.try_clear_quarantine_and_reset().unwrap();
            assert!(!cache.is_invalidated());
            assert_eq!(cache.seq_len(), 0);
        }

        // Case 7: Controlled rollback timeout -> quarantines cache fail-closed!
        {
            let (q, k, v) = make_layer_inputs(&vk, 1, qh, kvh, dim, 700);
            let _ = vk
                .cached_causal_gqa(&mut cache, 0, &q, &k, &v, 0, scale)
                .unwrap();
            let _ = vk.flush().unwrap();
            cache.inject_rollback_timeout_once_for_test();
            vk.rollback_kv_cache(&mut cache);
            assert!(cache.is_invalidated());
            assert!(vk
                .cached_causal_gqa(&mut cache, 0, &q, &k, &v, 0, scale)
                .is_err());
        }

        drop((cache, fresh));
        assert_clean_teardown(&vk);

        // Case 8: Tight descriptor pool exhaustion + GPU budget exhaustion during transaction.
        {
            let mut tight = VkBackendConfig::default()
                .with_device(VkDeviceSelector::Index(dev_idx))
                .with_memory_budget(VkMemoryBudgetConfig {
                    max_device_local_bytes: 512 * 1024,
                    slab_size_bytes: 64 * 1024,
                    ..VkMemoryBudgetConfig::default()
                })
                .with_max_kv_cache_bytes(256 * 1024);
            tight.descriptor_pool_sets = 16;
            if VkInstanceContext::is_validation_layer_available() {
                tight.validation = VkValidationConfig::enabled_with_sync();
            }
            let vk_t = VkBackend::try_new(tight).unwrap();
            let mut c_t = vk_t
                .create_kv_cache(
                    KvCacheSpec::f32(2, 2, 32, 32),
                    KvCacheConfig::with_budget(256 * 1024).with_initial_capacity(16),
                )
                .unwrap();
            // First commit succeeds under tight descriptor pool.
            for l in 0..2 {
                let (q, k, v) = make_layer_inputs(&vk_t, 2, 4, 2, 32, 800 + l as u64);
                let _ = vk_t
                    .cached_causal_gqa(&mut c_t, l, &q, &k, &v, 0, scale)
                    .unwrap();
            }
            vk_t.commit_kv_cache(&mut c_t, 2).unwrap();
            assert_eq!(c_t.seq_len(), 2);

            // Attempt an oversized allocation that trips GPU memory budget mid-step, then roll back.
            let (q, k, v) = make_layer_inputs(&vk_t, 1, 4, 2, 32, 810);
            let _ = vk_t
                .cached_causal_gqa(&mut c_t, 0, &q, &k, &v, 2, scale)
                .unwrap();
            assert!(vk_t.zeros(vec![1024, 1024]).is_err());
            vk_t.rollback_kv_cache(&mut c_t);
            assert_eq!(c_t.seq_len(), 2);
            drop((q, k, v, c_t));
            assert_clean_teardown(&vk_t);
        }

        // Case 9: Controlled device-lost injection permanently invalidates both context and cache!
        {
            let vk_dl = create_validated_vk_backend(dev_idx, false);
            let mut c_dl = vk_dl
                .create_kv_cache(
                    KvCacheSpec::f32(1, 2, 16, 16),
                    KvCacheConfig::with_budget(1024 * 1024).with_initial_capacity(8),
                )
                .unwrap();
            let (q, k, v) = make_layer_inputs(&vk_dl, 1, 4, 2, 16, 900);
            let _ = vk_dl
                .cached_causal_gqa(&mut c_dl, 0, &q, &k, &v, 0, 0.25)
                .unwrap();
            vk_dl.commit_kv_cache(&mut c_dl, 1).unwrap();

            // Inject device loss on the VkDeviceContext (safe software state flip; never crashes driver!).
            vk_dl.context().inject_simulated_device_lost_for_test();
            assert!(vk_dl.context().is_device_lost());
            assert!(c_dl.is_invalidated());
            assert!(vk_dl
                .cached_causal_gqa(&mut c_dl, 0, &q, &k, &v, 1, 0.25)
                .is_err());
            assert!(vk_dl.commit_kv_cache(&mut c_dl, 1).is_err());
            vk_dl.rollback_kv_cache(&mut c_dl);
            assert!(c_dl.try_clear_quarantine_and_reset().is_err());
            drop((q, k, v, c_dl, vk_dl));
        }
    }
}
