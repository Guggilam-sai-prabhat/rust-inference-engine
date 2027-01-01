//! Vulkan GPU memory management, budget enforcement, suballocation, zero-length
//! buffer semantics, non-coherent range logic, and cross-device isolation tests.
#![forbid(unsafe_code)]

use engine_backend_vk::{
    align_non_coherent_range, align_up, lcm_alignment, validate_byte_range,
    validate_storage_descriptor_range, VkBackendConfig, VkBackendError, VkBufferUsage,
    VkDeviceContext, VkMemoryBudgetConfig, VkMemoryLocation, VkValidationConfig,
};

// ---- Pure GPU-independent tests ----

#[test]
fn vulkan_memory_alignment_overflow_and_non_coherent_ranges() {
    assert_eq!(align_up(1, 256).unwrap(), 256);
    assert_eq!(lcm_alignment(64, 96).unwrap(), 192);
    assert!(matches!(
        align_up(u64::MAX - 3, 64),
        Err(VkBackendError::ArithmeticOverflow { .. })
    ));

    // Exact end-of-allocation clamping when allocation size is not an atom multiple.
    let r = align_non_coherent_range(65, 30, 64, 100).unwrap().unwrap();
    assert_eq!(r.offset, 64);
    assert_eq!(r.size, 36);
    assert_eq!(r.offset + r.size, 100);

    // Zero-length flush/invalidate is a safe no-op.
    assert!(align_non_coherent_range(0, 0, 64, 100).unwrap().is_none());

    // Storage binding rejects zero length, misalignment, and overflow.
    assert!(validate_storage_descriptor_range("test", 0, 0, 0, 16, 1024).is_err());
    assert!(validate_storage_descriptor_range("test", 256, 8, 64, 16, 1024).is_err());
    assert!(validate_byte_range("test", 256, u64::MAX, 16).is_err());
}

// ---- Physical GPU qualification tests ----

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_allocations_slab_pooling_cloning_and_zero_length_buffers() {
    let mut cfg = VkBackendConfig::default();
    if engine_backend_vk::VkInstanceContext::is_validation_layer_available() {
        cfg.validation = VkValidationConfig::enabled_with_sync();
    }
    let ctx = VkDeviceContext::new(cfg).expect("physical Vulkan GPU required");

    // 1. Zero-length buffer semantics: valid empty sentinel, 0 allocations, rejected for SSBO bind.
    let empty = ctx
        .create_device_local_buffer(0)
        .expect("create zero-length sentinel buffer");
    assert!(empty.is_empty());
    assert_eq!(empty.len_bytes(), 0);
    assert_eq!(empty.aligned_allocation_bytes(), 0);
    assert_eq!(ctx.memory_stats().allocation_count, 0);
    assert!(matches!(
        empty.validate_storage_binding("test", 0, 0),
        Err(VkBackendError::InvalidBufferRange { .. })
    ));

    // 2. Small + multiple independent suballocations share a bounded slab (no 1-alloc-per-buffer explosion).
    let mut bufs = Vec::new();
    for i in 0..32u64 {
        let size = (i + 1) * 4096;
        bufs.push(ctx.create_device_local_buffer(size).expect("suballoc"));
    }
    let stats_mid = ctx.memory_stats();
    assert_eq!(stats_mid.allocation_count, 32);
    assert!(
        stats_mid.backing_vk_allocation_count <= 4,
        "expected bounded slab pooling, got {} VkDeviceMemory blocks",
        stats_mid.backing_vk_allocation_count
    );
    assert!(stats_mid.device_local_bytes >= stats_mid.logical_buffer_bytes);

    // 3. Cloning shares GPU payload without duplicating VRAM.
    let cloned = bufs[0].clone();
    assert!(cloned.ptr_eq(&bufs[0]));
    assert_eq!(
        ctx.memory_stats().live_allocation_bytes,
        stats_mid.live_allocation_bytes
    );
    drop(cloned);

    // 4. Host-visible compute buffer read/write directly.
    let hv = ctx
        .create_buffer(
            4096,
            VkBufferUsage::compute_storage(),
            VkMemoryLocation::HostVisibleCompute,
        )
        .expect("host-visible buffer");
    assert!(hv.is_host_visible());
    let pattern: Vec<u8> = (0..256u32).map(|v| (v as u8).wrapping_mul(13)).collect();
    hv.write_host_bytes(128, &pattern).unwrap();
    let mut back = vec![0u8; 256];
    hv.read_host_bytes(128, &mut back).unwrap();
    assert_eq!(back, pattern);

    // 5. Release everything + reclaim idle slabs -> 0 live and 0 backing bytes.
    drop(bufs);
    drop(hv);
    drop(empty);
    ctx.reclaim_idle_memory();
    let stats_end = ctx.memory_stats();
    assert_eq!(stats_end.allocation_count, 0);
    assert_eq!(stats_end.live_allocation_bytes, 0);
    assert_eq!(stats_end.backing_allocation_bytes, 0);
    assert_eq!(stats_end.backing_vk_allocation_count, 0);

    if ctx.enabled_features().validation_layers {
        ctx.check_validation_errors().unwrap();
    }
}

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_budget_enforcement_rollback_and_cross_device_rejection() {
    let tight_budget = VkMemoryBudgetConfig {
        max_device_local_bytes: 4 * 1024 * 1024,
        max_host_visible_bytes: 4 * 1024 * 1024,
        max_staging_bytes: 2 * 1024 * 1024,
        max_in_flight_bytes: 8 * 1024 * 1024,
        max_allocation_count: 16,
        slab_size_bytes: 2 * 1024 * 1024,
        staging_chunk_bytes: 1024 * 1024,
    };
    let ctx = VkDeviceContext::new(VkBackendConfig::default().with_memory_budget(tight_budget))
        .expect("create bounded VkDeviceContext");

    let b1 = ctx.create_device_local_buffer(2 * 1024 * 1024).unwrap();
    let b2 = ctx.create_device_local_buffer(2 * 1024 * 1024).unwrap();

    // Exceeding configured 4 MiB device-local budget must fail closed BEFORE driver allocation.
    let err = ctx.create_device_local_buffer(1024 * 1024);
    assert!(matches!(
        err,
        Err(VkBackendError::BudgetExceeded {
            category: "device_local",
            ..
        })
    ));
    // Verify failed allocation rolled back cleanly without inflating live counts.
    assert_eq!(ctx.memory_stats().allocation_count, 2);

    // Dropping one 2 MiB dedicated allocation immediately restores budget headroom.
    drop(b1);
    let b3 = ctx.create_device_local_buffer(1024 * 1024).unwrap();
    drop(b2);
    drop(b3);
    ctx.reclaim_idle_memory();
    assert_eq!(ctx.memory_stats().live_allocation_bytes, 0);

    // Cross-device rejection: two independent logical devices must never mix buffers.
    let ctx_other =
        VkDeviceContext::new(VkBackendConfig::default()).expect("second device context");
    assert_ne!(ctx.device_id(), ctx_other.device_id());
    let buf_a = ctx.create_device_local_buffer(4096).unwrap();
    let buf_b = ctx_other.create_device_local_buffer(4096).unwrap();
    let cross_err = ctx.copy_buffer(&buf_a, &buf_b, 0, 0, 4096);
    assert!(matches!(
        cross_err,
        Err(VkBackendError::CrossDeviceResource { .. })
    ));
}
