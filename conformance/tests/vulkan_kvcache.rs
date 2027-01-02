//! Runtime 6C conformance suite: device-resident FP32 GPU KV cache (`VkKvCache`)
//! geometry, KV-head-only memory sizing, cache content parity against `CpuKvCache`,
//! sequence isolation, reset / sequence reuse without stale tail leakage, and zero
//! full-cache host readback during ordinary cached inference.
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, compare_f32, create_validated_vk_backend, det_f32_vec,
    physical_gpu_indices,
};
use engine_backend::{Backend, KvCache, KvCacheConfig, KvCacheSpec, SequenceId};
use engine_backend_cpu::CpuReferenceBackend;
use engine_backend_vk::{
    checked_kv_head_byte_offset, checked_kv_layer_buffer_bytes, VkBackend, VkBackendConfig,
    VkDeviceSelector,
};

// ---- Pure GPU-independent KV geometry unit tests ----

#[test]
fn vk_kv_cache_sizing_uses_kv_heads_not_query_heads_without_gpu() {
    // SmolLM2-135M geometry: 30 layers, 9 query heads, 3 kv heads, head_dim=64, cap=1024
    let spec = KvCacheSpec::f32(30, 3, 64, 8192);
    let logical_1024 = spec.required_bytes(1024).unwrap();
    // 30 * 3 * 64 * 1024 * 2 * 4 = 47,185,920 bytes (45 MiB), NOT 3x larger for 9 query heads!
    assert_eq!(logical_1024, 30 * 3 * 64 * 1024 * 2 * 4);

    let (elems_per_layer, bytes_per_layer) = checked_kv_layer_buffer_bytes(3, 1024, 64).unwrap();
    assert_eq!(elems_per_layer, 3 * 1024 * 64);
    assert_eq!(bytes_per_layer, (3 * 1024 * 64 * 4) as u64);
    assert_eq!(bytes_per_layer * 2 * 30, logical_1024);

    // Head-major byte offset checks
    assert_eq!(checked_kv_head_byte_offset(0, 1024, 0, 64).unwrap(), 0);
    assert_eq!(
        checked_kv_head_byte_offset(1, 1024, 0, 64).unwrap(),
        (1024 * 64 * 4) as u64
    );
    assert_eq!(
        checked_kv_head_byte_offset(2, 1024, 7, 64).unwrap(),
        (((2 * 1024) + 7) * 64 * 4) as u64
    );
}

// ---- Physical GPU qualification tests ----

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_kvcache_content_parity_prefix_preservation_and_sequence_isolation() {
    let cpu = CpuReferenceBackend::new();

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);
        let (layers, q_heads, kv_heads, head_dim, max_seq) =
            (3usize, 12usize, 3usize, 32usize, 64usize);
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let spec = KvCacheSpec::f32(layers, kv_heads, head_dim, max_seq);
        let cfg = KvCacheConfig::for_sequence(SequenceId::new(42), 16 * 1024 * 1024)
            .with_initial_capacity(16)
            .with_growth_chunk(8);

        let mut cpu_cache = cpu.create_kv_cache(spec, cfg).unwrap();
        let mut vk_cache = vk.create_kv_cache(spec, cfg).unwrap();

        assert_eq!(vk_cache.sequence_id(), SequenceId::new(42));
        assert_eq!(vk_cache.seq_len(), 0);
        assert_eq!(vk_cache.capacity_tokens(), 16);
        assert_eq!(vk_cache.device_id(), vk.device_id());

        let mem_init = vk_cache.memory_details();
        assert_eq!(mem_init.logical_committed_bytes, 0);
        assert_eq!(
            mem_init.logical_capacity_bytes,
            (layers * kv_heads * head_dim * 16 * 2 * 4) as u64
        );
        assert_eq!(
            mem_init.actual_vulkan_buffer_bytes,
            mem_init.logical_capacity_bytes
        );
        assert!(mem_init.backing_allocation_bytes >= mem_init.actual_vulkan_buffer_bytes);

        // 1. Multi-token prefill (5 tokens) across all 3 layers.
        let pre_rb = vk.scope_stats().host_readback_count;
        let prefill_len = 5usize;
        for layer in 0..layers {
            let q = det_f32_vec(prefill_len * q_heads * head_dim, 100 + layer as u64, 0.5);
            let k = det_f32_vec(prefill_len * kv_heads * head_dim, 200 + layer as u64, 0.5);
            let v = det_f32_vec(prefill_len * kv_heads * head_dim, 300 + layer as u64, 0.5);

            let q_c = engine_backend_cpu::CpuTensor::from_vec(
                vec![prefill_len, q_heads, head_dim],
                q.clone(),
            )
            .unwrap();
            let k_c = engine_backend_cpu::CpuTensor::from_vec(
                vec![prefill_len, kv_heads, head_dim],
                k.clone(),
            )
            .unwrap();
            let v_c = engine_backend_cpu::CpuTensor::from_vec(
                vec![prefill_len, kv_heads, head_dim],
                v.clone(),
            )
            .unwrap();
            let out_c = cpu
                .tensor_to_f32_vec(
                    &cpu.cached_causal_gqa(&mut cpu_cache, layer, &q_c, &k_c, &v_c, 0, scale)
                        .unwrap(),
                )
                .unwrap();

            let q_v = vk
                .upload_f32_tensor(vec![prefill_len, q_heads, head_dim], &q)
                .unwrap();
            let k_v = vk
                .upload_f32_tensor(vec![prefill_len, kv_heads, head_dim], &k)
                .unwrap();
            let v_v = vk
                .upload_f32_tensor(vec![prefill_len, kv_heads, head_dim], &v)
                .unwrap();
            let out_vt = vk
                .cached_causal_gqa(&mut vk_cache, layer, &q_v, &k_v, &v_v, 0, scale)
                .unwrap();
            // Committed seq_len MUST NOT advance before commit_kv_cache!
            assert_eq!(vk_cache.seq_len(), 0);
            let out_v = vk.tensor_to_f32_vec(&out_vt).unwrap();

            let m = compare_f32(&out_c, &out_v);
            assert_eq!(m.non_finite_count, 0);
            assert!(
                m.max_abs <= 1e-4 && m.cosine_similarity >= 0.999999,
                "{dev_name} prefill layer {layer}: {m:?}"
            );
        }
        cpu.commit_kv_cache(&mut cpu_cache, prefill_len).unwrap();
        vk.commit_kv_cache(&mut vk_cache, prefill_len).unwrap();
        assert_eq!(vk_cache.seq_len(), prefill_len);
        // Only the 3 explicit output tensor_to_f32_vec calls occurred (zero cache readbacks!).
        assert_eq!(vk.scope_stats().host_readback_count, pre_rb + layers as u64);

        // Save bit-exact snapshot of committed prefix keys/values before incremental decode steps.
        let mut prefix_k_before = Vec::new();
        let mut prefix_v_before = Vec::new();
        for layer in 0..layers {
            let gpu_k = vk.read_kv_cache_layer_keys(&vk_cache, layer).unwrap();
            let gpu_v = vk.read_kv_cache_layer_values(&vk_cache, layer).unwrap();
            assert_eq!(gpu_k.len(), prefill_len * kv_heads * head_dim);
            // Exact bit-level match with CPU KV cache!
            let cpu_k = cpu_cache.layer_keys(layer).unwrap();
            let cpu_v = cpu_cache.layer_values(layer).unwrap();
            assert_eq!(
                gpu_k.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                cpu_k.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "{dev_name} prefill GPU K content mismatch at layer {layer}"
            );
            assert_eq!(
                gpu_v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                cpu_v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "{dev_name} prefill GPU V content mismatch at layer {layer}"
            );
            prefix_k_before.push(gpu_k);
            prefix_v_before.push(gpu_v);
        }

        // 2. Append 4 incremental decode tokens + a 3-token continuation chunk (nonzero start_pos!).
        let steps: &[usize] = &[1, 1, 1, 1, 3];
        let mut pos = prefill_len;
        for (step_idx, &chunk) in steps.iter().enumerate() {
            for layer in 0..layers {
                let seed = 1000 + (step_idx as u64) * 37 + layer as u64;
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
                    "{dev_name} step {step_idx} chunk={chunk} pos={pos} layer {layer}: {m:?}"
                );
            }
            pos += chunk;
            cpu.commit_kv_cache(&mut cpu_cache, pos).unwrap();
            vk.commit_kv_cache(&mut vk_cache, pos).unwrap();
        }
        assert_eq!(vk_cache.seq_len(), 12);

        // Verify original committed prefix [0..5) stayed BIT-IDENTICAL and full [0..12) matches CPU!
        for layer in 0..layers {
            let gpu_k = vk.read_kv_cache_layer_keys(&vk_cache, layer).unwrap();
            let gpu_v = vk.read_kv_cache_layer_values(&vk_cache, layer).unwrap();
            let pref_elems = prefill_len * kv_heads * head_dim;
            assert_eq!(
                gpu_k[..pref_elems]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                prefix_k_before[layer]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                "{dev_name}: committed prefix K mutated during subsequent append at layer {layer}"
            );
            assert_eq!(
                gpu_v[..pref_elems]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                prefix_v_before[layer]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                "{dev_name}: committed prefix V mutated during subsequent append at layer {layer}"
            );
            assert_eq!(
                gpu_k.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                cpu_cache
                    .layer_keys(layer)
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
            );
            assert_eq!(
                gpu_v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                cpu_cache
                    .layer_values(layer)
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
            );
        }

        // 3. Sequence reset & reuse: reset for a brand new sequence ID (99) with totally different values;
        //    even without physical zeroing of unused tail slots [1..12), valid logical bounds MUST
        //    prevent ANY stale value from sequence 42 from influencing sequence 99!
        vk_cache.reset_for_sequence(SequenceId::new(99));
        assert_eq!(vk_cache.sequence_id(), SequenceId::new(99));
        assert_eq!(vk_cache.seq_len(), 0);

        let mut fresh_cache = vk
            .create_kv_cache(
                spec,
                KvCacheConfig::for_sequence(SequenceId::new(99), 16 * 1024 * 1024)
                    .with_initial_capacity(16),
            )
            .unwrap();

        for layer in 0..layers {
            let q = det_f32_vec(3 * q_heads * head_dim, 9001 + layer as u64, 0.4);
            let k = det_f32_vec(3 * kv_heads * head_dim, 9101 + layer as u64, 0.4);
            let v = det_f32_vec(3 * kv_heads * head_dim, 9201 + layer as u64, 0.4);
            let q_v = vk
                .upload_f32_tensor(vec![3, q_heads, head_dim], &q)
                .unwrap();
            let k_v = vk
                .upload_f32_tensor(vec![3, kv_heads, head_dim], &k)
                .unwrap();
            let v_v = vk
                .upload_f32_tensor(vec![3, kv_heads, head_dim], &v)
                .unwrap();

            let out_reused = vk
                .tensor_to_f32_vec(
                    &vk.cached_causal_gqa(&mut vk_cache, layer, &q_v, &k_v, &v_v, 0, scale)
                        .unwrap(),
                )
                .unwrap();
            let out_fresh = vk
                .tensor_to_f32_vec(
                    &vk.cached_causal_gqa(&mut fresh_cache, layer, &q_v, &k_v, &v_v, 0, scale)
                        .unwrap(),
                )
                .unwrap();
            assert_eq!(
                out_reused.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                out_fresh.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "{dev_name}: stale tail data leaked across sequence reset at layer {layer}"
            );
        }
        vk.commit_kv_cache(&mut vk_cache, 3).unwrap();
        vk.commit_kv_cache(&mut fresh_cache, 3).unwrap();

        // 4. Cross-device KV cache rejection.
        let vk_other = VkBackend::try_new(
            VkBackendConfig::default().with_device(VkDeviceSelector::Index(dev_idx)),
        )
        .unwrap();
        let q1 = vk_other.zeros(vec![1, q_heads, head_dim]).unwrap();
        let k1 = vk_other.zeros(vec![1, kv_heads, head_dim]).unwrap();
        assert!(vk_other
            .cached_causal_gqa(&mut vk_cache, 0, &q1, &k1, &k1, 3, scale)
            .is_err());
        assert!(vk_other.reserve_kv_cache(&mut vk_cache, 24).is_err());
        drop((q1, k1, vk_other));

        drop((vk_cache, fresh_cache));
        assert_clean_teardown(&vk);
    }
}
