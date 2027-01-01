//! Vulkan host-to-device, device-to-host, device-to-device, partial-range,
//! chunked, and streaming-reader transfer conformance tests.
#![forbid(unsafe_code)]

use engine_backend_vk::{
    VkBackendConfig, VkBackendError, VkBufferUsage, VkDeviceContext, VkInstanceContext,
    VkMemoryBudgetConfig, VkMemoryLocation, VkValidationConfig,
};
use std::io::Cursor;

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_h2d_d2h_d2d_partial_chunked_and_streaming_transfers() {
    // Use small 1 MiB staging chunks to force multi-chunk streaming and staging reuse.
    let mut cfg = VkBackendConfig::default().with_memory_budget(VkMemoryBudgetConfig {
        max_device_local_bytes: 128 * 1024 * 1024,
        max_host_visible_bytes: 16 * 1024 * 1024,
        max_staging_bytes: 4 * 1024 * 1024,
        max_in_flight_bytes: 32 * 1024 * 1024,
        max_allocation_count: 128,
        slab_size_bytes: 8 * 1024 * 1024,
        staging_chunk_bytes: 1024 * 1024,
    });
    if VkInstanceContext::is_validation_layer_available() {
        cfg.validation = VkValidationConfig::enabled_with_sync();
    }
    let ctx = VkDeviceContext::new(cfg).expect("physical Vulkan GPU required");

    // 1. Full upload & readback byte-for-byte verification (odd byte size: 131,077 B).
    let payload: Vec<u8> = (0..131_077usize)
        .map(|i| ((i.wrapping_mul(37) ^ (i >> 7)) & 0xFF) as u8)
        .collect();
    let dev_a = ctx
        .create_device_local_buffer(payload.len() as u64)
        .unwrap();
    let up = ctx.upload_bytes(&dev_a, 0, &payload).unwrap();
    assert_eq!(up.bytes_transferred, payload.len() as u64);

    let mut readback = vec![0u8; payload.len()];
    let down = ctx.download_bytes(&dev_a, 0, &mut readback).unwrap();
    assert_eq!(down.bytes_transferred, payload.len() as u64);
    assert_eq!(readback, payload, "full H2D -> D2H roundtrip mismatch");

    // 2. Partial-range upload & readback leaves surrounding bytes intact.
    let patch: Vec<u8> = (0..4093usize).map(|i| 0xA5 ^ (i as u8)).collect();
    ctx.upload_bytes(&dev_a, 1000, &patch).unwrap();
    let mut partial_out = vec![0u8; patch.len()];
    ctx.download_bytes(&dev_a, 1000, &mut partial_out).unwrap();
    assert_eq!(partial_out, patch);
    let mut full_after_patch = vec![0u8; payload.len()];
    ctx.download_bytes(&dev_a, 0, &mut full_after_patch)
        .unwrap();
    assert_eq!(&full_after_patch[..1000], &payload[..1000]);
    assert_eq!(&full_after_patch[1000..1000 + patch.len()], &patch[..]);
    assert_eq!(
        &full_after_patch[1000 + patch.len()..],
        &payload[1000 + patch.len()..]
    );

    // 3. Device-to-device copy (partial offset -> partial offset).
    let dev_b = ctx.create_device_local_buffer(65_536).unwrap();
    ctx.upload_bytes(&dev_b, 0, &vec![0x5Au8; 65_536]).unwrap();
    let d2d = ctx
        .copy_buffer(&dev_a, &dev_b, 1000, 2048, patch.len() as u64)
        .unwrap();
    assert_eq!(d2d.bytes_transferred, patch.len() as u64);
    let mut d2d_check = vec![0u8; 65_536];
    ctx.download_bytes(&dev_b, 0, &mut d2d_check).unwrap();
    assert!(d2d_check[..2048].iter().all(|&b| b == 0x5A));
    assert_eq!(&d2d_check[2048..2048 + patch.len()], &patch[..]);
    assert!(d2d_check[2048 + patch.len()..].iter().all(|&b| b == 0x5A));

    // 4. Multi-chunk transfer exceeding staging_chunk_bytes (5.5 MiB over 1 MiB staging chunks).
    let big_len = 5 * 1024 * 1024 + 512 * 1024 + 19usize;
    let big_data: Vec<u8> = (0..big_len)
        .map(|i| ((i.wrapping_mul(131) + 17) & 0xFF) as u8)
        .collect();
    let dev_big = ctx.create_device_local_buffer(big_len as u64).unwrap();
    let up_big = ctx.upload_bytes(&dev_big, 0, &big_data).unwrap();
    assert_eq!(up_big.chunks, 6);
    let mut down_big = vec![0u8; big_len];
    let dl_big = ctx.download_bytes(&dev_big, 0, &mut down_big).unwrap();
    assert_eq!(dl_big.chunks, 6);
    assert_eq!(down_big, big_data, "chunked 5.5 MiB roundtrip mismatch");
    assert!(
        ctx.staging_stats().staging_reuses >= 8,
        "expected staging reuse across chunks, stats={:?}",
        ctx.staging_stats()
    );

    // 5. Streaming reader upload demonstrating future WeightSource -> bounded staging -> VRAM
    //    preserving canonical RIF 1.1 golden fixture bytes verbatim!
    let golden_rif = include_bytes!("../fixtures/rif/v11-mixed.rif");
    let dev_rif = ctx
        .create_device_local_buffer(golden_rif.len() as u64)
        .unwrap();
    let mut cursor = Cursor::new(golden_rif);
    let stream_rcpt = ctx
        .upload_from_reader(&dev_rif, 0, golden_rif.len() as u64, &mut cursor)
        .unwrap();
    assert_eq!(stream_rcpt.bytes_transferred, golden_rif.len() as u64);
    let mut rif_back = vec![0u8; golden_rif.len()];
    ctx.download_bytes(&dev_rif, 0, &mut rif_back).unwrap();
    assert_eq!(
        rif_back.as_slice(),
        golden_rif,
        "RIF 1.1 bytes must remain verbatim across GPU transfer"
    );

    // 6. Zero-length transfer is a validated no-op; out-of-range & missing usage fail closed.
    let zero_rcpt = ctx.upload_bytes(&dev_a, 0, &[]).unwrap();
    assert_eq!(zero_rcpt.bytes_transferred, 0);
    assert!(matches!(
        ctx.upload_bytes(&dev_a, payload.len() as u64, &[1, 2, 3, 4]),
        Err(VkBackendError::InvalidBufferRange { .. })
    ));
    let src_only = ctx
        .create_buffer(
            1024,
            VkBufferUsage::TRANSFER_SRC,
            VkMemoryLocation::DeviceLocal,
        )
        .unwrap();
    assert!(matches!(
        ctx.upload_bytes(&src_only, 0, &[1, 2, 3, 4]),
        Err(VkBackendError::InvalidArgument { .. })
    ));

    if ctx.enabled_features().validation_layers {
        ctx.check_validation_errors().unwrap();
    }
}
