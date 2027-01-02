//! Runtime 6B conformance suite: packed dense weight storage preservation
//! (`F32`/`F16`/`BF16`), physical padding accounting, shared weight ownership
//! (zero duplication on clone), and exhaustive 65,536-value F16 & BF16 GPU decoding.
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, create_validated_vk_backend, det_dense_weight_bytes,
    physical_gpu_indices,
};
use engine_backend::{Backend, SharedWeightBytes, WeightEncoding};
use engine_backend_vk::compute_dense_weight_physical_bytes;
use engine_tensor::{bf16_bits_to_f32, f16_bits_to_f32, DType};

// ---- Pure GPU-independent tests ----

#[test]
fn vulkan_dense_weight_padding_and_overflow_checks_without_hardware() {
    // F32: 4 bytes/elem, always 0 padding.
    assert_eq!(
        compute_dense_weight_physical_bytes(DType::F32, 60).unwrap(),
        (60, 0)
    );
    assert_eq!(
        compute_dense_weight_physical_bytes(DType::F32, 0).unwrap(),
        (0, 0)
    );

    // F16 / BF16: 2 bytes/elem, 0 padding on even counts, +2 bytes padding on odd counts!
    assert_eq!(
        compute_dense_weight_physical_bytes(DType::F16, 64).unwrap(),
        (64, 0)
    );
    assert_eq!(
        compute_dense_weight_physical_bytes(DType::F16, 30).unwrap(),
        (32, 2)
    );
    assert_eq!(
        compute_dense_weight_physical_bytes(DType::F16, 2).unwrap(),
        (4, 2)
    );
    assert_eq!(
        compute_dense_weight_physical_bytes(DType::BF16, 182).unwrap(),
        (184, 2)
    );
    assert_eq!(
        compute_dense_weight_physical_bytes(DType::BF16, 0).unwrap(),
        (0, 0)
    );

    // Unsupported dtypes and overflow rejected.
    assert!(compute_dense_weight_physical_bytes(DType::U8, 4).is_err());
    assert!(compute_dense_weight_physical_bytes(DType::F64, 32).is_err());
    assert!(compute_dense_weight_physical_bytes(DType::F16, u64::MAX - 1).is_err());
}

// ---- Physical GPU qualification tests ----

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_dense_storage_preservation_cloning_and_exhaustive_decode() {
    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);

        // 1. Verify exact logical byte preservation, bounded 4-byte padding, NO FP32 expansion,
        //    and zero-copy shared cloning across F32, F16, BF16 (both even & odd counts).
        for &(dtype, rows, cols) in &[
            (DType::F32, 1, 1),
            (DType::F32, 127, 129),
            (DType::F16, 1, 1),
            (DType::F16, 3, 7),
            (DType::F16, 127, 129),
            (DType::F16, 256, 512),
            (DType::BF16, 1, 1),
            (DType::BF16, 5, 9),
            (DType::BF16, 127, 129),
            (DType::BF16, 256, 512),
        ] {
            let elem_bytes = (dtype.bits() / 8) as u64;
            let raw = det_dense_weight_bytes(dtype, rows * cols, (rows * 31 + cols) as u64, 1.0);
            let expected_logical = (rows * cols) as u64 * elem_bytes;
            let expected_physical = if expected_logical == 0 {
                0
            } else {
                expected_logical.div_ceil(4) * 4
            };
            let expected_pad = expected_physical - expected_logical;

            let w = vk
                .upload_dense_weight(dtype, vec![rows, cols], raw.clone())
                .unwrap();
            assert_eq!(vk.weight_encoding(&w), WeightEncoding::Dense(dtype));
            assert_eq!(vk.weight_shape(&w), &[rows, cols]);
            assert_eq!(vk.weight_byte_len(&w) as u64, expected_logical);
            assert_eq!(w.logical_byte_len(), expected_logical);
            assert_eq!(w.physical_storage_byte_len(), expected_physical);
            assert_eq!(w.padding_bytes(), expected_pad);
            assert_eq!(w.device_id(), vk.device_id());

            // Verify NO persistent FP32 expansion for 16-bit weights.
            if matches!(dtype, DType::F16 | DType::BF16) && rows * cols >= 64 {
                assert!(
                    w.physical_storage_byte_len() < (rows * cols) as u64 * 4,
                    "{dtype} weight must stay compact on {dev_name}"
                );
            }

            // Read back logical bytes and verify bit-for-bit equality with uploaded source!
            let roundtrip = vk.download_weight_logical_bytes(&w).unwrap();
            assert_eq!(
                roundtrip, raw,
                "stored logical bytes mismatch for {dtype} [{rows},{cols}] on {dev_name}"
            );

            // Cloning shares GPU allocation with zero additional VRAM and zero extra upload!
            let mem_before = vk.context().memory_stats();
            let h2d_before = vk.context().execution_stats().uploaded_bytes;
            let c1 = w.clone();
            let c2 = c1.clone();
            assert!(w.ptr_eq(&c1));
            assert!(w.ptr_eq(&c2));
            let mem_after = vk.context().memory_stats();
            let h2d_after = vk.context().execution_stats().uploaded_bytes;
            assert_eq!(
                mem_after.unique_resident_weight_logical_bytes,
                mem_before.unique_resident_weight_logical_bytes
            );
            assert_eq!(
                mem_after.live_allocation_bytes,
                mem_before.live_allocation_bytes
            );
            assert_eq!(h2d_after, h2d_before);
            drop((c1, c2, w));
        }

        // 2. SharedWeightBytes upload preserves exact bytes.
        let shared_raw = det_dense_weight_bytes(DType::BF16, 33, 555, 0.5);
        let shared_w = vk
            .upload_shared_weight(
                WeightEncoding::Dense(DType::BF16),
                vec![3, 11],
                SharedWeightBytes::from_vec(shared_raw.clone()),
            )
            .unwrap();
        assert_eq!(shared_w.logical_byte_len(), 66);
        assert_eq!(shared_w.physical_storage_byte_len(), 68);
        assert_eq!(shared_w.padding_bytes(), 2);
        assert_eq!(
            vk.download_weight_logical_bytes(&shared_w).unwrap(),
            shared_raw
        );
        drop(shared_w);

        // 3. Exhaustive ALL 65,536 F16 bit patterns decoded on GPU (at both even & odd start_elem)!
        let mut all_u16_bytes = Vec::with_capacity(65_536 * 2);
        for bits in 0u16..=u16::MAX {
            all_u16_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        let w_all_f16 = vk
            .upload_dense_weight(DType::F16, vec![65_536], all_u16_bytes.clone())
            .unwrap();
        let gpu_f16_even = vk.decode_weight_on_gpu(&w_all_f16, 0, 65_536).unwrap();
        let gpu_f16_odd = vk.decode_weight_on_gpu(&w_all_f16, 1, 65_535).unwrap();
        for bits in 0u16..=u16::MAX {
            let expected = f16_bits_to_f32(bits);
            let actual = gpu_f16_even[bits as usize];
            if expected.is_nan() {
                assert!(
                    actual.is_nan(),
                    "F16 NaN 0x{bits:04x} did not decode to NaN on {dev_name}: got {actual:?}"
                );
            } else {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "F16 bit mismatch for 0x{bits:04x} on {dev_name}: expected 0x{:08x} ({expected}), got 0x{:08x} ({actual})",
                    expected.to_bits(),
                    actual.to_bits()
                );
            }
            if bits >= 1 {
                let actual_odd = gpu_f16_odd[(bits - 1) as usize];
                if expected.is_nan() {
                    assert!(actual_odd.is_nan());
                } else {
                    assert_eq!(actual_odd.to_bits(), expected.to_bits());
                }
            }
        }
        drop(w_all_f16);

        // 4. Exhaustive ALL 65,536 BF16 bit patterns decoded on GPU (at both even & odd start_elem)!
        let w_all_bf16 = vk
            .upload_dense_weight(DType::BF16, vec![65_536], all_u16_bytes)
            .unwrap();
        let gpu_bf16_even = vk.decode_weight_on_gpu(&w_all_bf16, 0, 65_536).unwrap();
        let gpu_bf16_odd = vk.decode_weight_on_gpu(&w_all_bf16, 1, 65_535).unwrap();
        let mut bf16_subnormal_flushed = 0usize;
        for bits in 0u16..=u16::MAX {
            let expected = bf16_bits_to_f32(bits);
            let actual = gpu_bf16_even[bits as usize];
            let exp_field = (bits >> 7) & 0xFF;
            let mant_field = bits & 0x7F;
            let is_subnormal = exp_field == 0 && mant_field != 0;

            if expected.is_nan() {
                assert!(
                    actual.is_nan(),
                    "BF16 NaN 0x{bits:04x} did not decode to NaN on {dev_name}: got {actual:?}"
                );
            } else if is_subnormal {
                // On GPUs with FTZ on FP32 denormals, either exact subnormal bits OR signed
                // zero is spec-compliant under baseline Vulkan 1.2 without floatControls denorm preserve.
                let signed_zero_bits = (u32::from(bits) & 0x8000) << 16;
                if actual.to_bits() == signed_zero_bits {
                    bf16_subnormal_flushed += 1;
                } else {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            } else {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "BF16 bit mismatch for 0x{bits:04x} on {dev_name}: expected 0x{:08x}, got 0x{:08x}",
                    expected.to_bits(),
                    actual.to_bits()
                );
            }
            if bits >= 1 {
                let actual_odd = gpu_bf16_odd[(bits - 1) as usize];
                if expected.is_nan() {
                    assert!(actual_odd.is_nan());
                } else if !is_subnormal {
                    assert_eq!(actual_odd.to_bits(), expected.to_bits());
                }
            }
        }
        eprintln!(
            "[{dev_name}] Exhaustive F16 (65536) & BF16 (65536) decode PASS \
             (bf16_subnormal_ftz={bf16_subnormal_flushed}/254)"
        );
        drop(w_all_bf16);

        assert_clean_teardown(&vk);
    }
}
