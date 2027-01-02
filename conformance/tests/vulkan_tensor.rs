//! Runtime 6B conformance suite: VkTensor ownership, metadata-only reshape,
//! last-row slicing (aligned & unaligned views), zero initialization, and
//! cross-device isolation.
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, compare_f32, create_validated_vk_backend, det_dense_weight_bytes,
    det_f32_vec, physical_gpu_indices,
};
use engine_backend::Backend;
use engine_backend_cpu::{CpuReferenceBackend, CpuTensor};
use engine_backend_vk::{
    checked_f32_byte_len, checked_tensor_numel, compute_aligned_f32_view_binding, VkBackend,
    VkBackendConfig, VkDeviceSelector, VkTensorLayout, VkTensorReadiness,
};
use engine_tensor::DType;

// ---- Pure GPU-independent tests ----

#[test]
fn vulkan_tensor_geometry_and_aligned_view_binding_without_hardware() {
    assert_eq!(checked_tensor_numel(&[2, 3, 4], "test").unwrap(), 24);
    assert_eq!(checked_tensor_numel(&[0, 128], "test").unwrap(), 0);
    assert!(checked_tensor_numel(&[usize::MAX, 2], "test").is_err());

    assert_eq!(checked_f32_byte_len(&[4, 8], "test").unwrap(), 128);
    assert!(checked_f32_byte_len(&[usize::MAX / 2, 2], "test").is_err());

    // Aligned offset under 16B alignment -> elem_offset == 0.
    let (off, range, elem_off) =
        compute_aligned_f32_view_binding("test", 1024, 64, 128, 16, 4096).unwrap();
    assert_eq!((off, range, elem_off), (64, 128, 0));

    // Unaligned offset (28 B) under 64B alignment (Intel UHD): aligns down to 0, elem_offset = 7!
    let (off2, range2, elem_off2) =
        compute_aligned_f32_view_binding("test", 1024, 28, 12, 64, 4096).unwrap();
    assert_eq!((off2, range2, elem_off2), (0, 40, 7));

    // Unaligned offset (84 B) under 64B alignment: aligns down to 64, elem_offset = 5!
    let (off3, range3, elem_off3) =
        compute_aligned_f32_view_binding("test", 1024, 84, 20, 64, 4096).unwrap();
    assert_eq!((off3, range3, elem_off3), (64, 40, 5));

    // Reject non-4-byte-aligned FP32 offset or range exceeding maxStorageBufferRange.
    assert!(compute_aligned_f32_view_binding("test", 1024, 6, 12, 16, 4096).is_err());
    assert!(compute_aligned_f32_view_binding("test", 1024, 28, 100, 64, 120).is_err());
    assert!(compute_aligned_f32_view_binding("test", 1024, 0, 0, 16, 4096).is_err());
}

// ---- Physical GPU qualification tests ----

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_tensor_reshape_slice_zeros_and_cross_device() {
    let cpu = CpuReferenceBackend::new();

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);

        // 1. Upload & bit-exact roundtrip + metadata inspection.
        let data = det_f32_vec(2 * 3 * 4, 42, 2.0);
        let t = vk.upload_f32_tensor(vec![2, 3, 4], &data).unwrap();
        assert_eq!(t.shape(), &[2, 3, 4]);
        assert_eq!(t.dtype(), DType::F32);
        assert_eq!(t.numel(), 24);
        assert_eq!(t.byte_offset(), 0);
        assert_eq!(t.logical_byte_len(), 96);
        assert_eq!(t.device_id(), vk.device_id());
        assert_eq!(t.layout(), VkTensorLayout::ContiguousRowMajor);
        assert_eq!(t.readiness(), VkTensorReadiness::Ready);
        let back = vk.tensor_to_f32_vec(&t).unwrap();
        assert_eq!(back, data, "FP32 roundtrip must be bit-exact on {dev_name}");

        // 2. Metadata-only reshape: ZERO allocations, ZERO transfers, ZERO dispatches!
        let mem_before = vk.context().memory_stats();
        let exec_before = vk.context().execution_stats();
        let r1 = vk.reshape(&t, vec![6, 4]).unwrap();
        let r2 = vk.reshape(&r1, vec![24]).unwrap();
        let r3 = vk.reshape(&r2, vec![4, 6]).unwrap();
        let mem_after = vk.context().memory_stats();
        let exec_after = vk.context().execution_stats();

        assert!(t.shares_buffer(&r1));
        assert!(t.shares_buffer(&r2));
        assert!(t.shares_buffer(&r3));
        assert_eq!(r3.device_id(), t.device_id());
        assert_eq!(mem_after.allocation_count, mem_before.allocation_count);
        assert_eq!(
            mem_after.live_allocation_bytes,
            mem_before.live_allocation_bytes
        );
        assert_eq!(exec_after.uploaded_bytes, exec_before.uploaded_bytes);
        assert_eq!(exec_after.downloaded_bytes, exec_before.downloaded_bytes);
        assert_eq!(exec_after.dispatch_count, exec_before.dispatch_count);
        assert_eq!(exec_after.submission_count, exec_before.submission_count);

        // Invalid reshape rejected cleanly.
        assert!(vk.reshape(&t, vec![5, 5]).is_err());
        assert_eq!(vk.tensor_to_f32_vec(&r3).unwrap(), data);

        // 3. Last-row slicing on aligned AND odd unaligned widths (no CPU readback during slice!).
        for &(rows, cols) in &[(1, 16), (5, 3), (7, 7), (4, 127), (3, 129), (6, 64)] {
            let vals = det_f32_vec(rows * cols, (rows * 100 + cols) as u64, 1.0);
            let t_vk = vk.upload_f32_tensor(vec![rows, cols], &vals).unwrap();
            let t_cpu = CpuTensor::from_vec(vec![rows, cols], vals).unwrap();

            let rb_before = vk.scope_stats().host_readback_count;
            let sliced_vk = vk.slice_last_row(&t_vk).unwrap();
            let rb_after = vk.scope_stats().host_readback_count;
            assert_eq!(
                rb_before, rb_after,
                "slice_last_row must NOT read back to CPU on {dev_name}"
            );
            assert_eq!(sliced_vk.shape(), &[1, cols]);
            assert_eq!(sliced_vk.device_id(), vk.device_id());

            let sliced_cpu = cpu.slice_last_row(&t_cpu).unwrap();
            let got = vk.tensor_to_f32_vec(&sliced_vk).unwrap();
            let expected = cpu.tensor_to_f32_vec(&sliced_cpu).unwrap();
            assert_eq!(
                got, expected,
                "slice_last_row [{rows},{cols}] must be bit-exact on {dev_name}"
            );

            // Consume sliced view directly inside downstream GPU compute (`add` + `matvec`)!
            let bias_t_vals = det_f32_vec(cols, 777 + cols as u64, 0.5);
            let bias_t_vk = vk.upload_f32_tensor(vec![1, cols], &bias_t_vals).unwrap();
            let bias_t_cpu = CpuTensor::from_vec(vec![1, cols], bias_t_vals).unwrap();
            let added_vk = vk.add(&sliced_vk, &bias_t_vk).unwrap();
            let added_cpu = cpu.add(&sliced_cpu, &bias_t_cpu).unwrap();
            assert_eq!(
                vk.tensor_to_f32_vec(&added_vk).unwrap(),
                cpu.tensor_to_f32_vec(&added_cpu).unwrap(),
                "add consuming unaligned slice view [{rows},{cols}] must match CPU"
            );

            let w_bytes = det_dense_weight_bytes(DType::F16, 5 * cols, 888 + cols as u64, 0.25);
            let w_vk = vk
                .upload_dense_weight(DType::F16, vec![5, cols], w_bytes.clone())
                .unwrap();
            let w_cpu = cpu
                .upload_dense_weight(DType::F16, vec![5, cols], w_bytes)
                .unwrap();
            let mv_vk = vk.matvec(&sliced_vk, &w_vk).unwrap();
            let mv_cpu = cpu.matvec(&sliced_cpu, &w_cpu).unwrap();
            let cmp = compare_f32(
                &cpu.tensor_to_f32_vec(&mv_cpu).unwrap(),
                &vk.tensor_to_f32_vec(&mv_vk).unwrap(),
            );
            assert_eq!(cmp.non_finite_count, 0);
            assert!(
                cmp.max_abs <= 1e-4,
                "matvec on sliced view [{rows},{cols}] failed on {dev_name}: max_abs={}",
                cmp.max_abs
            );
        }

        // Empty [0, 4] slice rejected cleanly; [3, 0] empty cols returns [1, 0].
        let empty_rows = vk.zeros(vec![0, 4]).unwrap();
        assert!(vk.slice_last_row(&empty_rows).is_err());
        let empty_cols = vk.zeros(vec![3, 0]).unwrap();
        let sliced_ec = vk.slice_last_row(&empty_cols).unwrap();
        assert_eq!(sliced_ec.shape(), &[1, 0]);
        assert!(vk.tensor_to_f32_vec(&sliced_ec).unwrap().is_empty());

        // 4. Zero tensor creation + immediate compute dependency inside a scope.
        {
            let scope = vk.begin_execution_scope().unwrap();
            let z = vk.zeros(vec![4, 17]).unwrap();
            let x_vals = det_f32_vec(4 * 17, 99, 1.5);
            let x = vk.upload_f32_tensor(vec![4, 17], &x_vals).unwrap();
            let sum = vk.add(&z, &x).unwrap();
            let _ = scope.finish().unwrap();

            let z_host = vk.tensor_to_f32_vec(&z).unwrap();
            assert!(z_host.iter().all(|&v| v.to_bits() == 0));
            let sum_host = vk.tensor_to_f32_vec(&sum).unwrap();
            assert_eq!(sum_host, x_vals);
        }

        // 5. Cross-device rejection (separate logical device on same physical GPU).
        let vk_other = VkBackend::try_new(
            VkBackendConfig::default().with_device(VkDeviceSelector::Index(dev_idx)),
        )
        .unwrap();
        assert_ne!(vk.device_id(), vk_other.device_id());
        let foreign_t = vk_other
            .upload_f32_tensor(vec![1, 4], &[1.0, 2.0, 3.0, 4.0])
            .unwrap();
        let local_t = vk
            .upload_f32_tensor(vec![1, 4], &[1.0, 2.0, 3.0, 4.0])
            .unwrap();
        assert!(vk.add(&local_t, &foreign_t).is_err());
        assert!(vk.reshape(&foreign_t, vec![4]).is_err());
        assert!(vk.slice_last_row(&foreign_t).is_err());
        assert!(vk.tensor_to_f32_vec(&foreign_t).is_err());
        drop((
            foreign_t, vk_other, local_t, t, r1, r2, r3, empty_rows, empty_cols, sliced_ec,
        ));

        assert_clean_teardown(&vk);
    }
}
