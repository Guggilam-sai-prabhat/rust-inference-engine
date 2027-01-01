//! Vulkan native SPIR-V compute shader conformance & CPU-vs-GPU differential tests.
#![forbid(unsafe_code)]

use engine_backend_vk::{
    FoundationShader, VkBackendConfig, VkBackendError, VkBarrierKind, VkComputePipelineDesc,
    VkDeviceContext, VkInstanceContext, VkPushConstants, VkSelfTestConfig, VkStorageBinding,
    VkValidationConfig,
};

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_compute_shaders_differential_and_odd_dispatch_dimensions() {
    let mut cfg = VkBackendConfig::default();
    if VkInstanceContext::is_validation_layer_available() {
        cfg.validation = VkValidationConfig::enabled_with_sync();
    }
    let ctx = VkDeviceContext::new(cfg).expect("physical Vulkan GPU required");

    // Test exact representable & general FP32 inputs across odd and boundary dimensions.
    let sizes: &[u32] = &[1, 7, 255, 256, 257, 511, 1025, 65_537, 262_144];
    for &n in sizes {
        let byte_len = u64::from(n) * 4;
        // Exact binary fractions (dyadic rationals) guarantee bit-exact IEEE-754 results!
        let a: Vec<f32> = (0..n).map(|i| ((i % 65) as f32 - 32.0) * 0.25).collect();
        let b: Vec<f32> = (0..n)
            .map(|i| (((i * 7) % 33) as f32 - 16.0) * 0.5)
            .collect();
        let scale = -1.75f32;

        let buf_a = ctx.create_device_local_buffer(byte_len).unwrap();
        let buf_b = ctx.create_device_local_buffer(byte_len).unwrap();
        let buf_add = ctx.create_device_local_buffer(byte_len).unwrap();
        let buf_scaled = ctx.create_device_local_buffer(byte_len).unwrap();

        ctx.upload_f32_slice(&buf_a, 0, &a).unwrap();
        ctx.upload_f32_slice(&buf_b, 0, &b).unwrap();

        // Single batched submission: add -> barrier -> scale -> readback barrier.
        let mut batch = ctx.begin_batch().unwrap();
        ctx.record_vector_add(&mut batch, &buf_a, &buf_b, &buf_add, n)
            .unwrap();
        batch
            .buffer_barrier(&buf_add, 0, byte_len, VkBarrierKind::ComputeToCompute)
            .unwrap();
        ctx.record_vector_scale(&mut batch, &buf_add, &buf_scaled, n, scale)
            .unwrap();
        batch
            .buffer_barrier(&buf_scaled, 0, byte_len, VkBarrierKind::ComputeToReadback)
            .unwrap();
        let sub = batch.submit().unwrap();
        let timing = sub.wait().unwrap();
        assert_eq!(timing.dispatches, 2);
        assert_eq!(timing.barriers, 2);

        let (out_add, _) = ctx.download_f32_vec(&buf_add, 0, n as usize).unwrap();
        let (out_scaled, _) = ctx.download_f32_vec(&buf_scaled, 0, n as usize).unwrap();

        for i in 0..n as usize {
            let exp_add = a[i] + b[i];
            let exp_scaled = exp_add * scale;
            assert_eq!(
                out_add[i].to_bits(),
                exp_add.to_bits(),
                "vector_add mismatch at n={n}, i={i}: got {}, expected {}",
                out_add[i],
                exp_add
            );
            assert_eq!(
                out_scaled[i].to_bits(),
                exp_scaled.to_bits(),
                "vector_scale mismatch at n={n}, i={i}: got {}, expected {}",
                out_scaled[i],
                exp_scaled
            );
        }
    }

    // Shader C: exact 32-bit word copy & XOR pattern verification (odd word count 1,031).
    let words: Vec<u32> = (0..1031u32)
        .map(|i| i.wrapping_mul(0x9E37_79B1) ^ 0x55AA_33CC)
        .collect();
    let word_bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let src = ctx
        .create_device_local_buffer(word_bytes.len() as u64)
        .unwrap();
    let dst = ctx
        .create_device_local_buffer(word_bytes.len() as u64)
        .unwrap();
    ctx.upload_bytes(&src, 0, &word_bytes).unwrap();
    let mask = 0xA5A5_5A5Au32;
    let mut batch = ctx.begin_batch().unwrap();
    ctx.record_copy_words(&mut batch, &src, &dst, words.len() as u32, mask)
        .unwrap();
    batch
        .buffer_barrier(
            &dst,
            0,
            word_bytes.len() as u64,
            VkBarrierKind::ComputeToReadback,
        )
        .unwrap();
    batch.submit().unwrap().wait().unwrap();

    let mut dst_bytes = vec![0u8; word_bytes.len()];
    ctx.download_bytes(&dst, 0, &mut dst_bytes).unwrap();
    for (i, chunk) in dst_bytes.chunks_exact(4).enumerate() {
        let actual = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        assert_eq!(actual, words[i] ^ mask, "copy_bytes mismatch at word {i}");
    }

    // Pipeline reuse verified: only 3 unique pipelines created across 19 dispatches!
    let pstats = ctx.pipeline_stats();
    assert_eq!(pstats.pipelines_created, 3);
    assert!(pstats.pipeline_cache_hits >= 16);

    // Invalid shader / invalid push constant / invalid dispatch rejected cleanly.
    let bad_desc = VkComputePipelineDesc {
        name: "bad".into(),
        entry_point: "main".into(),
        storage_buffer_count: 2,
        push_constant_bytes: 4,
        workgroup_size: [256, 1, 1],
    };
    assert!(matches!(
        ctx.pipeline_registry()
            .create_uncached(&bad_desc, &[0u8; 24]),
        Err(VkBackendError::ShaderValidationFailed(_))
    ));

    let pipe_add = ctx
        .foundation_pipeline(FoundationShader::VectorAddF32)
        .unwrap();
    let mut bad_batch = ctx.begin_batch().unwrap();
    let bad_pc = VkPushConstants::from_bytes(vec![0u8; 12]); // expects 4 bytes
    let dummy_bindings = [
        VkStorageBinding::whole(0, src.clone()),
        VkStorageBinding::whole(1, dst.clone()),
        VkStorageBinding::whole(2, dst.clone()),
    ];
    assert!(matches!(
        bad_batch.dispatch_compute(&pipe_add, &dummy_bindings, &bad_pc, [1, 1, 1]),
        Err(VkBackendError::InvalidArgument { .. })
    ));
    // Dropping abandoned batch cleans up cleanly.
    drop(bad_batch);

    if ctx.enabled_features().validation_layers {
        ctx.check_validation_errors().unwrap();
    }
}

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_chained_self_test_proves_no_intermediate_readback_and_zero_val_errors() {
    let mut cfg = VkBackendConfig::default();
    if VkInstanceContext::is_validation_layer_available() {
        cfg.validation = VkValidationConfig::enabled_with_sync();
    }
    let ctx = VkDeviceContext::new(cfg).expect("physical Vulkan GPU required");

    let report = ctx
        .run_self_test(&VkSelfTestConfig {
            elements: 1_048_576,
            scale: 1.5,
            max_abs_tolerance: 1e-5,
        })
        .expect("end-to-end 1M-element GPU self-test");

    assert!(report.passed);
    assert!(report.no_intermediate_readback_proven);
    assert_eq!(report.uploaded_bytes, 2 * 1_048_576 * 4);
    assert_eq!(report.downloaded_bytes, 1_048_576 * 4);
    assert_eq!(report.dispatches_executed, 2);
    assert_eq!(report.numerical.non_finite_count, 0);
    assert_eq!(report.post_device_local_bytes, 0);
    assert_eq!(
        report.post_live_allocation_bytes,
        report.post_reusable_staging_bytes
    );
    assert_eq!(report.post_in_flight_bytes, 0);
    assert_eq!(report.post_deferred_release_bytes, 0);
    ctx.reclaim_idle_memory();
    assert_eq!(ctx.memory_stats().live_allocation_bytes, 0);
    assert_eq!(ctx.memory_stats().backing_allocation_bytes, 0);
    if report.validation_enabled {
        assert_eq!(report.validation_errors, 0);
    }
}
