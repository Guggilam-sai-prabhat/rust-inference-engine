//! Vulkan synchronization, barrier ordering, command reuse, timeout handling,
//! and controlled device-lost state propagation tests.
#![forbid(unsafe_code)]

use engine_backend_vk::{
    VkBackendConfig, VkBackendError, VkBarrierKind, VkCommandState, VkDeviceContext,
    VkInstanceContext, VkSubmissionState, VkValidationConfig,
};
use std::time::Duration;

// ---- Pure GPU-independent tests ----

#[test]
fn vulkan_command_and_submission_state_machines_reject_illegal_transitions() {
    let s = VkCommandState::Available
        .transition(VkCommandState::Recording)
        .unwrap()
        .transition(VkCommandState::Executable)
        .unwrap()
        .transition(VkCommandState::Submitted)
        .unwrap();
    // Recycling while still submitted is forbidden.
    assert!(matches!(
        s.transition(VkCommandState::Recycled),
        Err(VkBackendError::CommandStateViolation { .. })
    ));
    let done = s
        .transition(VkCommandState::Completed)
        .unwrap()
        .transition(VkCommandState::Recycled)
        .unwrap()
        .transition(VkCommandState::Available)
        .unwrap();
    assert_eq!(done, VkCommandState::Available);

    // Timeout keeps submission in-flight; later completion succeeds.
    let sub = VkSubmissionState::Submitted
        .transition(VkSubmissionState::TimedOutStillInFlight)
        .unwrap();
    let sub = sub.transition(VkSubmissionState::Completed).unwrap();
    assert_eq!(sub, VkSubmissionState::Completed);
}

// ---- Physical GPU qualification tests ----

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_repeated_submissions_barrier_chain_and_reuse() {
    let mut cfg = VkBackendConfig::default();
    if VkInstanceContext::is_validation_layer_available() {
        cfg.validation = VkValidationConfig::enabled_with_sync();
    }
    let ctx = VkDeviceContext::new(cfg).expect("physical Vulkan GPU required");

    let n = 4096u32;
    let byte_len = u64::from(n) * 4;
    let ones = vec![1.0f32; n as usize];

    let buf_a = ctx.create_device_local_buffer(byte_len).unwrap();
    let buf_b = ctx.create_device_local_buffer(byte_len).unwrap();
    let buf_acc = ctx.create_device_local_buffer(byte_len).unwrap();
    ctx.upload_f32_slice(&buf_a, 0, &ones).unwrap();
    ctx.upload_f32_slice(&buf_b, 0, &ones).unwrap();

    // Run 64 sequential submissions reusing command buffers, fences, descriptors, and pipelines.
    for iter in 0..64u32 {
        let mut batch = ctx.begin_batch().unwrap();
        if iter == 0 {
            ctx.record_vector_add(&mut batch, &buf_a, &buf_b, &buf_acc, n)
                .unwrap();
        } else {
            ctx.record_vector_add(&mut batch, &buf_acc, &buf_a, &buf_b, n)
                .unwrap();
            batch
                .buffer_barrier(&buf_b, 0, byte_len, VkBarrierKind::ComputeToCompute)
                .unwrap();
            ctx.record_vector_scale(&mut batch, &buf_b, &buf_acc, n, 1.0)
                .unwrap();
        }
        let sub = batch.submit().unwrap();
        let _timing = sub.wait().unwrap();
    }

    // After iter=0: acc = 2.0; after 63 more iterations of acc = (acc + 1.0) * 1.0: acc = 65.0!
    let (result, _) = ctx.download_f32_vec(&buf_acc, 0, n as usize).unwrap();
    assert!(result.iter().all(|&v| v == 65.0), "got {:?}", &result[..8]);

    let cstats = ctx.command_stats();
    assert!(
        cstats.command_buffer_reuses >= 60,
        "expected command buffer reuse, stats={cstats:?}"
    );
    assert_eq!(cstats.active_in_flight_submissions, 0);
    assert!(ctx.descriptor_stats().sets_reused >= 60);

    if ctx.enabled_features().validation_layers {
        ctx.check_validation_errors().unwrap();
    }
}

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_timeout_retains_resources_and_simulated_device_lost_fails_closed() {
    let ctx =
        VkDeviceContext::new(VkBackendConfig::default()).expect("physical Vulkan GPU required");
    let n = 524_288u32;
    let byte_len = u64::from(n) * 4;
    let a = ctx.create_device_local_buffer(byte_len).unwrap();
    let b = ctx.create_device_local_buffer(byte_len).unwrap();
    let out = ctx.create_device_local_buffer(byte_len).unwrap();

    let mut batch = ctx.begin_batch().unwrap();
    ctx.record_vector_add(&mut batch, &a, &b, &out, n).unwrap();
    let sub = batch.submit().unwrap();

    // Non-blocking / 0ns timeout may return Timeout if GPU is still executing;
    // either way, resources MUST remain valid and subsequent wait() MUST succeed!
    match sub.wait_timeout(Duration::from_nanos(1)) {
        Err(VkBackendError::Timeout { .. }) => {
            assert_eq!(sub.state(), VkSubmissionState::TimedOutStillInFlight);
            assert!(
                ctx.memory_stats().in_flight_bytes >= byte_len * 3,
                "resources must remain retained after timeout"
            );
            let timing = sub
                .wait()
                .expect("subsequent wait after timeout must succeed");
            assert_eq!(timing.dispatches, 1);
        }
        Ok(timing) => {
            assert_eq!(timing.dispatches, 1);
        }
        Err(other) => panic!("unexpected error: {other}"),
    }
    assert_eq!(ctx.memory_stats().in_flight_bytes, 0);

    // Controlled simulated VK_ERROR_DEVICE_LOST state propagation (does NOT crash real driver).
    ctx.inject_simulated_device_lost_for_test();
    assert!(ctx.is_device_lost());
    assert!(matches!(
        ctx.begin_batch(),
        Err(VkBackendError::DeviceLost { .. })
    ));
    assert!(matches!(
        ctx.create_device_local_buffer(4096),
        Err(VkBackendError::DeviceLost { .. })
    ));
    assert!(matches!(
        ctx.upload_bytes(&a, 0, &[1, 2, 3, 4]),
        Err(VkBackendError::DeviceLost { .. })
    ));
    // Dropping context after simulated device-lost must clean up safely without panicking.
    drop(a);
    drop(b);
    drop(out);
    drop(ctx);
}
