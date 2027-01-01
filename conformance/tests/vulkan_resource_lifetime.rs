//! Vulkan in-flight resource retention, deferred release, early handle drops,
//! and repeated allocation/dispatch stability tests.
#![forbid(unsafe_code)]

use engine_backend_vk::{
    DeferredReleaseQueue, FoundationShader, VkBackendConfig, VkBarrierKind, VkDeviceContext,
    VkInstanceContext, VkSelfTestConfig, VkValidationConfig,
};

// ---- Pure GPU-independent test ----

#[test]
fn vulkan_deferred_release_queue_tracks_bytes_and_reclaims_in_order() {
    let mut q: DeferredReleaseQueue<Vec<u8>> = DeferredReleaseQueue::new();
    q.defer(10, 4096, vec![0u8; 4096]);
    q.defer(20, 8192, vec![0u8; 8192]);
    assert_eq!(q.retained_bytes(), 12_288);
    assert_eq!(q.reclaim_up_to(10), 1);
    assert_eq!(q.retained_bytes(), 8192);
    assert_eq!(q.reclaim_up_to(20), 1);
    assert_eq!(q.retained_bytes(), 0);
    assert_eq!(q.peak_retained_bytes(), 12_288);
}

// ---- Physical GPU qualification tests ----

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_drop_buffers_pipelines_and_submission_while_in_flight() {
    let mut cfg = VkBackendConfig::default();
    if VkInstanceContext::is_validation_layer_available() {
        cfg.validation = VkValidationConfig::enabled_with_sync();
    }
    let ctx = VkDeviceContext::new(cfg).expect("physical Vulkan GPU required");

    let n = 65_536u32;
    let byte_len = u64::from(n) * 4;

    let buf_a = ctx.create_device_local_buffer(byte_len).unwrap();
    let buf_b = ctx.create_device_local_buffer(byte_len).unwrap();
    let buf_out = ctx.create_device_local_buffer(byte_len).unwrap();
    let pipeline = ctx
        .foundation_pipeline(FoundationShader::VectorAddF32)
        .unwrap();

    // Clear cache so `pipeline` is the ONLY external handle besides `batch`!
    ctx.pipeline_registry().clear_cache();

    let mut batch = ctx.begin_batch().unwrap();
    ctx.record_vector_add(&mut batch, &buf_a, &buf_b, &buf_out, n)
        .unwrap();
    let sub = batch.submit().unwrap();

    // Drop EVERY external handle (input buffers, output buffer, pipeline, AND submission handle)
    // BEFORE waiting for completion!
    drop(buf_a);
    drop(buf_b);
    drop(buf_out);
    drop(pipeline);
    drop(sub);

    // Wait for all active submissions tracked internally by VkCommandExecutor and reclaim.
    ctx.wait_all_idle()
        .expect("executor must retain dropped handles safely until completion");
    let _ = ctx.reclaim_completed().unwrap();

    let stats = ctx.memory_stats();
    assert_eq!(stats.live_allocation_bytes, 0);
    assert_eq!(stats.in_flight_bytes, 0);
    assert_eq!(stats.deferred_release_bytes, 0);
    assert_eq!(ctx.command_stats().active_in_flight_submissions, 0);
    assert_eq!(ctx.descriptor_stats().sets_currently_in_use, 0);

    if ctx.enabled_features().validation_layers {
        ctx.check_validation_errors()
            .expect("zero validation errors after early resource drops");
    }
}

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_resource_stability_100_cycles_and_1000_dispatches() {
    let ctx =
        VkDeviceContext::new(VkBackendConfig::default()).expect("physical Vulkan GPU required");

    // 1. 100 repeated allocation / upload / compute / readback / release cycles.
    let n = 4096u32;
    let byte_len = u64::from(n) * 4;
    let a = vec![2.0f32; n as usize];
    let b = vec![3.0f32; n as usize];

    for _ in 0..100 {
        let ba = ctx.create_device_local_buffer(byte_len).unwrap();
        let bb = ctx.create_device_local_buffer(byte_len).unwrap();
        let bo = ctx.create_device_local_buffer(byte_len).unwrap();
        ctx.upload_f32_slice(&ba, 0, &a).unwrap();
        ctx.upload_f32_slice(&bb, 0, &b).unwrap();
        let mut batch = ctx.begin_batch().unwrap();
        ctx.record_vector_add(&mut batch, &ba, &bb, &bo, n).unwrap();
        batch
            .buffer_barrier(&bo, 0, byte_len, VkBarrierKind::ComputeToReadback)
            .unwrap();
        batch.submit().unwrap().wait().unwrap();
        let (out, _) = ctx.download_f32_vec(&bo, 0, n as usize).unwrap();
        assert_eq!(out[0], 5.0);
        assert_eq!(out[n as usize - 1], 5.0);
    }

    let after_cycles = ctx.memory_stats();
    let staging_after = ctx.staging_stats();
    assert_eq!(after_cycles.device_local_bytes, 0);
    assert_eq!(
        after_cycles.live_allocation_bytes, staging_after.pooled_bytes,
        "only bounded reusable staging buffers may remain live after cycles"
    );
    assert_eq!(after_cycles.in_flight_bytes, 0);
    assert_eq!(after_cycles.deferred_release_bytes, 0);

    // 2. 1,000 small compute dispatches reusing pipelines, command buffers, and descriptors.
    let ba = ctx.create_device_local_buffer(1024).unwrap();
    let bb = ctx.create_device_local_buffer(1024).unwrap();
    let bo = ctx.create_device_local_buffer(1024).unwrap();
    for _ in 0..1000 {
        let mut batch = ctx.begin_batch().unwrap();
        ctx.record_vector_add(&mut batch, &ba, &bb, &bo, 256)
            .unwrap();
        batch.submit().unwrap().wait().unwrap();
    }
    drop(ba);
    drop(bb);
    drop(bo);
    ctx.wait_all_idle().unwrap();
    ctx.reclaim_idle_memory();

    assert_eq!(ctx.pipeline_stats().pipelines_created, 1);
    assert!(ctx.pipeline_stats().pipeline_cache_hits >= 1099);
    assert!(ctx.command_stats().command_buffer_reuses >= 1000);
    assert!(ctx.descriptor_stats().sets_reused >= 1000);
    assert_eq!(ctx.memory_stats().live_allocation_bytes, 0);
    assert_eq!(ctx.memory_stats().backing_allocation_bytes, 0);
    assert_eq!(ctx.command_stats().active_in_flight_submissions, 0);

    // 3. Multiple sequential independent smoke-test runs + context recreate/teardown.
    for _ in 0..3 {
        let rep = ctx
            .run_self_test(&VkSelfTestConfig {
                elements: 16_384,
                scale: 2.0,
                max_abs_tolerance: 1e-5,
            })
            .unwrap();
        assert!(rep.passed);
    }
    drop(ctx);

    for _ in 0..3 {
        let fresh = VkDeviceContext::new(VkBackendConfig::default()).unwrap();
        let rep = fresh
            .run_self_test(&VkSelfTestConfig {
                elements: 4096,
                scale: 0.5,
                max_abs_tolerance: 1e-5,
            })
            .unwrap();
        assert!(rep.passed);
    }
}
