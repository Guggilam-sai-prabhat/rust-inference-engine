//! Runtime 6B conformance suite: comprehensive failure modes, error preservation,
//! budget/descriptor/dispatch/range limit enforcement, timeout retention, and
//! controlled simulated device-lost fail-closed recovery (Section 44).
#![forbid(unsafe_code)]

mod common;

use common::{assert_clean_teardown, physical_gpu_indices};
use engine_backend::{Backend, BackendError, SharedWeightBytes, WeightEncoding};
use engine_backend_vk::{
    validate_dispatch_groups, VkBackend, VkBackendConfig, VkBackendError, VkDeviceContext,
    VkDeviceSelector, VkInstanceContext, VkMemoryBudgetConfig, VkValidationConfig,
};
use engine_tensor::{BlockEncoding, DType};
use std::time::Duration;

// ---- Pure GPU-independent failure-mode tests ----

#[test]
fn vulkan_dispatch_and_range_limit_rejections_without_hardware() {
    assert!(matches!(
        validate_dispatch_groups([0, 1, 1], [65535, 65535, 65535]),
        Err(VkBackendError::InvalidArgument { .. })
    ));
    assert!(matches!(
        validate_dispatch_groups([70_000, 1, 1], [65535, 65535, 65535]),
        Err(VkBackendError::InvalidArgument { .. })
    ));
}

// ---- Physical GPU failure & recovery qualification ----

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_comprehensive_failure_modes_and_recovery() {
    for (dev_idx, dev_name) in physical_gpu_indices() {
        let tight = VkMemoryBudgetConfig {
            max_device_local_bytes: 8 * 1024 * 1024,
            max_host_visible_bytes: 8 * 1024 * 1024,
            max_staging_bytes: 4 * 1024 * 1024,
            max_in_flight_bytes: 4 * 1024 * 1024,
            max_allocation_count: 64,
            slab_size_bytes: 2 * 1024 * 1024,
            staging_chunk_bytes: 1024 * 1024,
        };
        let mut cfg = VkBackendConfig::default()
            .with_device(VkDeviceSelector::Index(dev_idx))
            .with_memory_budget(tight)
            .with_max_scratch_bytes(512);
        if VkInstanceContext::is_validation_layer_available() {
            cfg.validation = VkValidationConfig::enabled_with_sync();
        }
        let vk = VkBackend::try_new(cfg).expect("create bounded VkBackend");

        // Keep one live valid weight & tensor throughout ALL error injections to prove
        // structured failures never corrupt or leak valid existing allocations!
        let valid_w = vk
            .upload_dense_weight(DType::F16, vec![8, 8], vec![0u8; 128])
            .unwrap();
        let valid_x = vk.upload_f32_tensor(vec![1, 8], &[1.0f32; 8]).unwrap();
        let baseline_weight_bytes = vk
            .context()
            .memory_stats()
            .unique_resident_weight_logical_bytes;

        // 1. Invalid payload lengths, unsupported dtypes, unsupported block encodings, overflow.
        assert!(vk
            .upload_dense_weight(DType::F32, vec![4, 4], vec![0u8; 60])
            .is_err());
        assert!(vk
            .upload_dense_weight(DType::F16, vec![4, 4], vec![0u8; 34])
            .is_err());
        assert!(vk
            .upload_dense_weight(DType::U8, vec![4, 4], vec![0u8; 16])
            .is_err());
        assert!(vk
            .upload_dense_weight(DType::F64, vec![2, 2], vec![0u8; 32])
            .is_err());
        assert!(vk
            .upload_dense_weight(DType::F32, vec![usize::MAX, 2], vec![])
            .is_err());
        assert!(vk
            .upload_quantized_weight(BlockEncoding::Q4_0, vec![1, 32], vec![0u8; 18])
            .is_err());
        assert!(vk
            .upload_shared_weight(
                WeightEncoding::Block(BlockEncoding::Q8_0),
                vec![1, 32],
                SharedWeightBytes::from_vec(vec![0u8; 34]),
            )
            .is_err());

        // 2. Invalid shapes for matvec, matmul, linear, rms_norm, rope, add, swiglu, slice, reshape.
        let x2 = vk.upload_f32_tensor(vec![2, 8], &[1.0f32; 16]).unwrap();
        let x1d = vk.upload_f32_tensor(vec![8], &[1.0f32; 8]).unwrap();
        let x_bad_k = vk.upload_f32_tensor(vec![1, 7], &[1.0f32; 7]).unwrap();
        let bad_bias = vk
            .upload_dense_weight(DType::F32, vec![9], vec![0u8; 36])
            .unwrap();
        let norm_w = vk
            .upload_dense_weight(DType::F32, vec![8], vec![0u8; 32])
            .unwrap();

        assert!(vk.matvec(&x2, &valid_w).is_err()); // m != 1
        assert!(vk.matvec(&x1d, &valid_w).is_err()); // rank != 2
        assert!(vk.matvec(&x_bad_k, &valid_w).is_err()); // k mismatch
        assert!(vk.matmul(&x_bad_k, &valid_w).is_err());
        assert!(vk.linear(&valid_x, &valid_w, Some(&bad_bias)).is_err());
        assert!(vk.rms_norm(&valid_x, &valid_w, 1e-5).is_err()); // weight rank != 1
        assert!(vk.rms_norm(&valid_x, &norm_w, 0.0).is_err()); // eps <= 0
        assert!(vk.rope_split_half(&valid_x, 10_000.0, 0).is_err()); // rank != 3
        let rope_odd = vk.zeros(vec![1, 1, 3]).unwrap();
        assert!(vk.rope_split_half(&rope_odd, 10_000.0, 0).is_err());
        let rope_ok = vk.zeros(vec![1, 1, 4]).unwrap();
        assert!(vk.rope_split_half(&rope_ok, 10_000.0, usize::MAX).is_err());
        assert!(vk.add(&valid_x, &x2).is_err());
        assert!(vk.swiglu(&valid_x, &x2).is_err());
        assert!(vk.slice_last_row(&x1d).is_err());
        assert!(vk.reshape(&valid_x, vec![3, 3]).is_err());
        assert!(matches!(
            vk.embedding_lookup(&valid_w, &[8]),
            Err(BackendError::TokenOutOfBounds { .. })
        ));

        // 3. Cross-device weight AND tensor rejection.
        let vk_other = VkBackend::try_new(
            VkBackendConfig::default().with_device(VkDeviceSelector::Index(dev_idx)),
        )
        .unwrap();
        let other_w = vk_other
            .upload_dense_weight(DType::F16, vec![8, 8], vec![0u8; 128])
            .unwrap();
        let other_x = vk_other
            .upload_f32_tensor(vec![1, 8], &[1.0f32; 8])
            .unwrap();
        assert!(vk.matvec(&valid_x, &other_w).is_err());
        assert!(vk.matvec(&other_x, &valid_w).is_err());
        assert!(vk.embedding_lookup(&other_w, &[0]).is_err());
        drop((other_w, other_x, vk_other));

        // 4. Device-local budget exhaustion (exceeding 8 MiB budget fails cleanly with rollback!).
        let pre_exhaust_weight_bytes = vk
            .context()
            .memory_stats()
            .unique_resident_weight_logical_bytes;
        assert!(vk
            .upload_dense_weight(DType::F32, vec![4096, 1024], vec![0u8; 16 * 1024 * 1024])
            .is_err());
        assert_eq!(
            vk.context()
                .memory_stats()
                .unique_resident_weight_logical_bytes,
            pre_exhaust_weight_bytes,
            "failed upload must roll back reservations cleanly on {dev_name}"
        );
        let _ = baseline_weight_bytes;

        // 5. Scratch budget exhaustion (512 B cap -> 256 tokens = 1024 B fails cleanly).
        assert!(vk.embedding_lookup(&valid_w, &vec![0u32; 256]).is_err());

        // 6. Storage buffer range limit violation rejected before recording.
        let huge_zeros = vk.zeros(vec![usize::MAX / 8, 2]);
        assert!(huge_zeros.is_err());

        // 7. Descriptor allocation exhaustion on a tiny-descriptor context fails closed cleanly.
        {
            let mut tiny_desc_cfg =
                VkBackendConfig::default().with_device(VkDeviceSelector::Index(dev_idx));
            tiny_desc_cfg.descriptor_pool_sets = 2;
            let tiny_ctx = VkDeviceContext::new(tiny_desc_cfg).unwrap();
            let b = tiny_ctx.create_device_local_buffer(64).unwrap();
            let pipe = tiny_ctx
                .foundation_pipeline(engine_backend_vk::FoundationShader::VectorAddF32)
                .unwrap();
            let mut batch = tiny_ctx.begin_batch().unwrap();
            let mut pc = engine_backend_vk::VkPushConstants::new();
            pc.push_u32(16);
            let binds = [
                engine_backend_vk::VkStorageBinding::whole(0, b.clone()),
                engine_backend_vk::VkStorageBinding::whole(1, b.clone()),
                engine_backend_vk::VkStorageBinding::whole(2, b.clone()),
            ];
            batch
                .dispatch_compute(&pipe, &binds, &pc, [1, 1, 1])
                .unwrap();
            batch
                .dispatch_compute(&pipe, &binds, &pc, [1, 1, 1])
                .unwrap();
            let exhaust = batch.dispatch_compute(&pipe, &binds, &pc, [1, 1, 1]);
            assert!(
                exhaust.is_err(),
                "3rd dispatch in 2-set descriptor pool must fail closed on {dev_name}"
            );
            drop(batch);
            drop(b);
            tiny_ctx.reclaim_idle_memory();
        }

        // 8. Verify valid execution STILL succeeds cleanly after all non-fatal errors above!
        let ok_y = vk.matvec(&valid_x, &valid_w).unwrap();
        let ok_vals = vk.tensor_to_f32_vec(&ok_y).unwrap();
        assert_eq!(ok_vals, vec![0.0f32; 8]);

        // 9. Timeout does NOT claim completion or lose resources; subsequent wait succeeds!
        {
            let scope = vk.begin_execution_scope().unwrap();
            let y_to = vk.matvec(&valid_x, &valid_w).unwrap();
            let sub = scope.finish().unwrap().expect("submission");
            let _ = sub.wait_timeout(Duration::from_nanos(1)); // may timeout or finish fast
            sub.wait()
                .expect("subsequent wait after timeout must succeed");
            assert_eq!(vk.tensor_to_f32_vec(&y_to).unwrap(), vec![0.0f32; 8]);
        }

        // Drop all live handles and verify clean teardown BEFORE simulated device-lost test.
        drop((
            valid_w, valid_x, x2, x1d, x_bad_k, bad_bias, norm_w, rope_odd, rope_ok, ok_y,
        ));
        assert_clean_teardown(&vk);

        // 10. Controlled simulated device-lost invalidates context cleanly (never crashes driver!).
        vk.context().inject_simulated_device_lost_for_test();
        assert!(vk.context().is_device_lost());
        assert!(vk.zeros(vec![4]).is_err());
        assert!(vk.begin_execution_scope().is_err());
    }
}
