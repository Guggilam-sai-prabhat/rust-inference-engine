//! Runtime 6C conformance suite: device-local GPU KV cache growth and head-major
//! `vkCmdCopyBuffer` migration (zero host readback, byte-for-byte prefix preservation
//! across head-major stride changes, transient old+new overlap memory accounting,
//! and atomic old-cache preservation on budget exhaustion or migration failure).
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, compare_f32, create_validated_vk_backend, det_f32_vec,
    physical_gpu_indices,
};
use engine_backend::{Backend, KvCache, KvCacheConfig, KvCacheSpec, SequenceId};
use engine_backend_cpu::CpuReferenceBackend;
use engine_backend_vk::{
    VkBackend, VkBackendConfig, VkDeviceSelector, VkInstanceContext, VkMemoryBudgetConfig,
    VkValidationConfig,
};

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_kvcache_growth_migration_byte_exact_and_budget_atomic() {
    let cpu = CpuReferenceBackend::new();

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);
        let (layers, q_heads, kv_heads, head_dim, max_seq) =
            (4usize, 12usize, 3usize, 32usize, 128usize);
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let spec = KvCacheSpec::f32(layers, kv_heads, head_dim, max_seq);

        // Start tiny (initial_capacity = 4, growth_chunk = 8) so we force multiple head-major
        // stride changes: 4 -> 12 -> 20 -> 28 -> 36!
        let cfg = KvCacheConfig::for_sequence(SequenceId::new(7), 32 * 1024 * 1024)
            .with_initial_capacity(4)
            .with_growth_chunk(8);

        let mut cpu_cache = cpu.create_kv_cache(spec, cfg).unwrap();
        let mut vk_cache = vk.create_kv_cache(spec, cfg).unwrap();
        assert_eq!(vk_cache.capacity_tokens(), 4);

        let mut pos = 0usize;
        // Run 30 tokens in varied chunks crossing 3 growth boundaries (4 -> 12 -> 24 -> 48).
        for &chunk in &[4usize, 5usize, 7usize, 8usize, 6usize] {
            // Snapshot exact raw bytes of every (layer, kv_head) committed slice BEFORE growth!
            let mut pre_raw_k: Vec<Vec<Vec<u8>>> = Vec::new();
            let mut pre_raw_v: Vec<Vec<Vec<u8>>> = Vec::new();
            if pos > 0 {
                for layer in 0..layers {
                    let mut lk = Vec::new();
                    let mut lv = Vec::new();
                    for kvh in 0..kv_heads {
                        let kb = vk
                            .read_kv_cache_layer_head_raw_bytes(&vk_cache, layer, kvh, false)
                            .unwrap();
                        let vb = vk
                            .read_kv_cache_layer_head_raw_bytes(&vk_cache, layer, kvh, true)
                            .unwrap();
                        lk.push(kb);
                        lv.push(vb);
                    }
                    pre_raw_k.push(lk);
                    pre_raw_v.push(lv);
                }
            }

            let target = pos + chunk;
            let expect_growth = target > vk_cache.capacity_tokens();
            let pre_rb = vk.scope_stats().host_readback_count;
            let pre_growths = vk_cache.memory_details().growth_count;

            cpu.reserve_kv_cache(&mut cpu_cache, target).unwrap();
            vk.reserve_kv_cache(&mut vk_cache, target).unwrap();

            // Zero host readbacks permitted during device-local KV cache migration!
            assert_eq!(
                vk.scope_stats().host_readback_count,
                pre_rb,
                "{dev_name}: KV cache migration must be purely device-local with ZERO host readback"
            );

            let det = vk_cache.memory_details();
            if expect_growth {
                assert_eq!(det.growth_count, pre_growths + 1);
                assert!(
                    det.peak_growth_transient_bytes > det.backing_allocation_bytes,
                    "{dev_name}: growth must account for temporary old+new overlap ({} vs {})",
                    det.peak_growth_transient_bytes,
                    det.backing_allocation_bytes
                );
                assert!(det.growth_migration_bytes > 0);
            }

            // Verify byte-for-byte identity of every committed (layer, kv_head) slice AFTER stride change!
            if pos > 0 {
                for layer in 0..layers {
                    for kvh in 0..kv_heads {
                        let kb = vk
                            .read_kv_cache_layer_head_raw_bytes(&vk_cache, layer, kvh, false)
                            .unwrap();
                        let vb = vk
                            .read_kv_cache_layer_head_raw_bytes(&vk_cache, layer, kvh, true)
                            .unwrap();
                        assert_eq!(
                            kb, pre_raw_k[layer][kvh],
                            "{dev_name}: K raw bytes diverged across head-major growth at layer={layer} kvh={kvh}"
                        );
                        assert_eq!(
                            vb, pre_raw_v[layer][kvh],
                            "{dev_name}: V raw bytes diverged across head-major growth at layer={layer} kvh={kvh}"
                        );
                    }
                }
            }

            // Append chunk and compare outputs with CpuReferenceBackend.
            for layer in 0..layers {
                let seed = 4000 + (pos as u64) * 31 + layer as u64;
                let q = det_f32_vec(chunk * q_heads * head_dim, seed + 1, 0.5);
                let k = det_f32_vec(chunk * kv_heads * head_dim, seed + 2, 0.5);
                let v = det_f32_vec(chunk * kv_heads * head_dim, seed + 3, 0.5);

                let q_c = engine_backend_cpu::CpuTensor::from_vec(
                    vec![chunk, q_heads, head_dim],
                    q.clone(),
                )
                .unwrap();
                let k_c = engine_backend_cpu::CpuTensor::from_vec(
                    vec![chunk, kv_heads, head_dim],
                    k.clone(),
                )
                .unwrap();
                let v_c = engine_backend_cpu::CpuTensor::from_vec(
                    vec![chunk, kv_heads, head_dim],
                    v.clone(),
                )
                .unwrap();
                let out_c = cpu
                    .tensor_to_f32_vec(
                        &cpu.cached_causal_gqa(&mut cpu_cache, layer, &q_c, &k_c, &v_c, pos, scale)
                            .unwrap(),
                    )
                    .unwrap();

                let q_v = vk
                    .upload_f32_tensor(vec![chunk, q_heads, head_dim], &q)
                    .unwrap();
                let k_v = vk
                    .upload_f32_tensor(vec![chunk, kv_heads, head_dim], &k)
                    .unwrap();
                let v_v = vk
                    .upload_f32_tensor(vec![chunk, kv_heads, head_dim], &v)
                    .unwrap();
                let out_v = vk
                    .tensor_to_f32_vec(
                        &vk.cached_causal_gqa(&mut vk_cache, layer, &q_v, &k_v, &v_v, pos, scale)
                            .unwrap(),
                    )
                    .unwrap();
                let m = compare_f32(&out_c, &out_v);
                assert_eq!(m.non_finite_count, 0);
                assert!(
                    m.max_abs <= 1e-4 && m.cosine_similarity >= 0.999999,
                    "{dev_name} post-growth pos={pos} layer={layer}: {m:?}"
                );
            }
            pos = target;
            cpu.commit_kv_cache(&mut cpu_cache, pos).unwrap();
            vk.commit_kv_cache(&mut vk_cache, pos).unwrap();
        }

        // Injected migration failure: old cache capacity, committed seq_len, and bytes MUST remain intact!
        let cap_before = vk_cache.capacity_tokens();
        let k_pre_fail = vk
            .read_kv_cache_layer_head_raw_bytes(&vk_cache, 0, 1, false)
            .unwrap();
        let v_pre_fail = vk
            .read_kv_cache_layer_head_raw_bytes(&vk_cache, 0, 1, true)
            .unwrap();
        vk_cache.inject_migration_failure_once_for_test();
        assert!(vk.reserve_kv_cache(&mut vk_cache, cap_before + 16).is_err());
        assert_eq!(vk_cache.capacity_tokens(), cap_before);
        assert_eq!(vk_cache.seq_len(), pos);
        let k_post_fail = vk
            .read_kv_cache_layer_head_raw_bytes(&vk_cache, 0, 1, false)
            .unwrap();
        let v_post_fail = vk
            .read_kv_cache_layer_head_raw_bytes(&vk_cache, 0, 1, true)
            .unwrap();
        assert_eq!(k_post_fail, k_pre_fail);
        assert_eq!(v_post_fail, v_pre_fail);

        // Subsequent valid growth succeeds cleanly!
        vk.reserve_kv_cache(&mut vk_cache, cap_before + 16).unwrap();
        assert!(vk_cache.capacity_tokens() >= cap_before + 16);
        let k_after_ok = vk
            .read_kv_cache_layer_head_raw_bytes(&vk_cache, 0, 1, false)
            .unwrap();
        let v_after_ok = vk
            .read_kv_cache_layer_head_raw_bytes(&vk_cache, 0, 1, true)
            .unwrap();
        assert_eq!(k_after_ok, k_pre_fail);
        assert_eq!(v_after_ok, v_pre_fail);

        drop(vk_cache);
        assert_clean_teardown(&vk);

        // Device-local budget exhaustion during growth preserves old cache atomically!
        let tight_spec = KvCacheSpec::f32(4, 4, 64, 128);
        // 4 layers * 4 kv_heads * 64 dim * 16 tokens * 2 * 4 = 131,072 bytes (128 KiB).
        // Growing to 64 tokens needs 512 KiB new + 128 KiB old = 640 KiB overlap!
        // Set device_local budget to 384 KiB so initial 128 KiB succeeds, while growing to 64 fails cleanly!
        let mut tight_cfg = VkBackendConfig::default()
            .with_device(VkDeviceSelector::Index(dev_idx))
            .with_memory_budget(VkMemoryBudgetConfig {
                max_device_local_bytes: 384 * 1024,
                slab_size_bytes: 64 * 1024,
                ..VkMemoryBudgetConfig::default()
            })
            .with_max_kv_cache_bytes(384 * 1024);
        if VkInstanceContext::is_validation_layer_available() {
            tight_cfg.validation = VkValidationConfig::enabled_with_sync();
        }
        let vk_tight = VkBackend::try_new(tight_cfg).unwrap();
        let mut tight_cache = vk_tight
            .create_kv_cache(
                tight_spec,
                KvCacheConfig::with_budget(384 * 1024)
                    .with_initial_capacity(16)
                    .with_growth_chunk(48),
            )
            .unwrap();
        // Commit 4 tokens into tight cache.
        for l in 0..4 {
            let q = vk_tight
                .upload_f32_tensor(vec![4, 4, 64], &det_f32_vec(4 * 4 * 64, 10 + l as u64, 0.3))
                .unwrap();
            let k = vk_tight
                .upload_f32_tensor(vec![4, 4, 64], &det_f32_vec(4 * 4 * 64, 20 + l as u64, 0.3))
                .unwrap();
            let v = vk_tight
                .upload_f32_tensor(vec![4, 4, 64], &det_f32_vec(4 * 4 * 64, 30 + l as u64, 0.3))
                .unwrap();
            let _ = vk_tight
                .cached_causal_gqa(&mut tight_cache, l, &q, &k, &v, 0, 0.125)
                .unwrap();
        }
        vk_tight.commit_kv_cache(&mut tight_cache, 4).unwrap();
        let k_saved = vk_tight
            .read_kv_cache_layer_head_raw_bytes(&tight_cache, 2, 2, false)
            .unwrap();
        let v_saved = vk_tight
            .read_kv_cache_layer_head_raw_bytes(&tight_cache, 2, 2, true)
            .unwrap();

        // Attempt growth to 64 tokens (exceeds tight 384 KiB budget): MUST fail cleanly & preserve old cache!
        assert!(vk_tight.reserve_kv_cache(&mut tight_cache, 64).is_err());
        assert_eq!(tight_cache.capacity_tokens(), 16);
        assert_eq!(tight_cache.seq_len(), 4);
        let k_after = vk_tight
            .read_kv_cache_layer_head_raw_bytes(&tight_cache, 2, 2, false)
            .unwrap();
        let v_after = vk_tight
            .read_kv_cache_layer_head_raw_bytes(&tight_cache, 2, 2, true)
            .unwrap();
        assert_eq!(k_after, k_saved);
        assert_eq!(v_after, v_saved);

        // Cache remains completely usable within its existing 16-token capacity!
        for l in 0..4 {
            let q = vk_tight
                .upload_f32_tensor(vec![1, 4, 64], &det_f32_vec(4 * 64, 40 + l as u64, 0.3))
                .unwrap();
            let k = vk_tight
                .upload_f32_tensor(vec![1, 4, 64], &det_f32_vec(4 * 64, 50 + l as u64, 0.3))
                .unwrap();
            let v = vk_tight
                .upload_f32_tensor(vec![1, 4, 64], &det_f32_vec(4 * 64, 60 + l as u64, 0.3))
                .unwrap();
            let _ = vk_tight
                .cached_causal_gqa(&mut tight_cache, l, &q, &k, &v, 4, 0.125)
                .unwrap();
        }
        vk_tight.commit_kv_cache(&mut tight_cache, 5).unwrap();
        assert_eq!(tight_cache.seq_len(), 5);

        drop(tight_cache);
        assert_clean_teardown(&vk_tight);
    }
}
