//! Runtime Milestone 5E.3 conformance suite: temporary activation quantization
//! (`Q8_0ActBlock` and `Q8_KActBlock`).
//!
//! Covers:
//! - Deterministic scalar vs AVX2 activation packing bit-for-bit equality.
//! - Zero, negative zero, very small/subnormal, large finite, mixed-sign, and
//!   half-way tie rounding boundary values.
//! - Strict rejection of `NaN`, `+Inf`, and `-Inf` without silent clamping.
//! - Checked geometry and memory budget exhaustion errors.
//! - Invariant enforcement (`qs[j] in [-127, +127]`, never `-128`; consistent
//!   `sum_q` / `bsums`).
#![forbid(unsafe_code)]

use engine_backend_cpu::int_dot_ops::{pack_q8_0_auto, pack_q8_k_auto};
use engine_backend_cpu::{
    ActivationQuantError, PackedQ8KActivations, PackedQ8_0Activations, Q8_0ActBlock, Q8_KActBlock,
    MAX_TEMP_ACT_QUANT_BYTES,
};

#[test]
fn q8_0_and_q8_k_edge_cases_and_scalar_vs_avx2_bit_exact_parity() {
    let cases: &[(&str, Vec<f32>)] = &[
        ("all_zero", vec![0.0f32; 256]),
        ("neg_zero", vec![-0.0f32; 256]),
        ("subnormal_tiny_underflow", vec![1.0e-44f32; 256]),
        ("subnormal_min_normal", vec![1.0e-35f32; 256]),
        ("tiny_threshold_below", vec![5.0e-31f32; 256]),
        ("tiny_threshold_above", vec![2.0e-30f32; 256]),
        ("large_finite_1e35", {
            let mut v = vec![0.0f32; 256];
            for (i, slot) in v.iter_mut().enumerate() {
                *slot = if i % 2 == 0 { 1.0e35 } else { -0.5e35 };
            }
            v
        }),
        ("near_f32_max_safe_sum", {
            let mut v = vec![0.0f32; 256];
            for (i, slot) in v.iter_mut().enumerate() {
                *slot = if i % 3 == 0 {
                    f32::MAX / 64.0
                } else if i % 3 == 1 {
                    -f32::MAX / 128.0
                } else {
                    0.0
                };
            }
            v
        }),
        ("rounding_half_ties", {
            // Exact half-way points when amax = 127.0 -> d = 1.0, inv_d = 1.0:
            // +/-0.5 -> 0 (even), +/-1.5 -> +/-2 (even), +/-2.5 -> +/-2 (even), +/-3.5 -> +/-4.
            let mut v = vec![0.0f32; 256];
            v[0] = 127.0;
            v[1] = -127.0;
            v[2] = 0.5;
            v[3] = -0.5;
            v[4] = 1.5;
            v[5] = -1.5;
            v[6] = 2.5;
            v[7] = -2.5;
            v[8] = 3.5;
            v[9] = -3.5;
            v[10] = 126.5;
            v[11] = -126.5;
            v
        }),
        ("mixed_sign_randomized", {
            let mut s = 0xdead_beef_cafe_babeu64;
            (0..256)
                .map(|_| {
                    s ^= s >> 33;
                    s = s.wrapping_mul(0xff51afd7ed558ccd);
                    s ^= s >> 33;
                    (((s >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 14.0
                })
                .collect()
        }),
    ];

    for (name, data) in cases {
        let q80_s =
            PackedQ8_0Activations::pack_scalar(data, 1, 256, MAX_TEMP_ACT_QUANT_BYTES).unwrap();
        let q80_a = pack_q8_0_auto(data, 1, 256, MAX_TEMP_ACT_QUANT_BYTES).unwrap();
        assert_eq!(q80_s, q80_a, "Q8_0 scalar vs auto mismatch on {name}");

        for blk in q80_a.blocks() {
            assert!(blk.d.is_finite() && blk.d >= 0.0, "{name}: invalid d");
            assert!(blk.sum_x.is_finite(), "{name}: non-finite sum_x");
            let mut s = 0i32;
            for &q in &blk.qs {
                assert!(q >= -127, "{name}: Q8_0 q={q} violated [-127, 127]");
                s += i32::from(q);
            }
            assert_eq!(s, blk.sum_q, "{name}: Q8_0 sum_q mismatch");
        }

        let q8k_s =
            PackedQ8KActivations::pack_scalar(data, 1, 256, MAX_TEMP_ACT_QUANT_BYTES).unwrap();
        let q8k_a = pack_q8_k_auto(data, 1, 256, MAX_TEMP_ACT_QUANT_BYTES).unwrap();
        assert_eq!(q8k_s, q8k_a, "Q8_K scalar vs auto mismatch on {name}");

        for blk in q8k_a.blocks() {
            assert!(blk.d.is_finite() && blk.d >= 0.0, "{name}: invalid Q8_K d");
            for g in 0..16 {
                let mut sg = 0i32;
                for i in 0..16 {
                    let q = blk.qs[g * 16 + i];
                    assert!(q >= -127, "{name}: Q8_K q={q} violated [-127, 127]");
                    sg += i32::from(q);
                }
                assert_eq!(
                    sg,
                    i32::from(blk.bsums[g]),
                    "{name}: Q8_K bsums[{g}] mismatch"
                );
            }
        }
    }

    // Verify exact tie-to-even rounding on the rounding_half_ties block.
    let ties = &cases
        .iter()
        .find(|(n, _)| *n == "rounding_half_ties")
        .unwrap()
        .1;
    let q80 = pack_q8_0_auto(ties, 1, 256, MAX_TEMP_ACT_QUANT_BYTES).unwrap();
    let b0 = &q80.blocks()[0];
    assert_eq!(b0.d, 1.0);
    assert_eq!(
        &b0.qs[0..12],
        &[127, -127, 0, 0, 2, -2, 2, -2, 4, -4, 126, -126]
    );
}

#[test]
fn non_finite_activations_are_rejected_not_clamped() {
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut v = vec![1.0f32; 256];
        v[137] = bad_val;
        let err0 = pack_q8_0_auto(&v, 1, 256, MAX_TEMP_ACT_QUANT_BYTES).unwrap_err();
        assert!(
            matches!(
                err0,
                ActivationQuantError::NonFiniteActivation {
                    row: 0,
                    col: 137,
                    ..
                }
            ),
            "Q8_0 expected NonFiniteActivation at col 137, got {err0:?}"
        );
        let errk = pack_q8_k_auto(&v, 1, 256, MAX_TEMP_ACT_QUANT_BYTES).unwrap_err();
        assert!(
            matches!(
                errk,
                ActivationQuantError::NonFiniteActivation {
                    row: 0,
                    col: 137,
                    ..
                }
            ),
            "Q8_K expected NonFiniteActivation at col 137, got {errk:?}"
        );
    }
}

#[test]
fn geometry_budget_and_validated_constructor_reject_invalid_inputs() {
    // Non-multiple geometry
    assert!(matches!(
        pack_q8_0_auto(&[0.0; 30], 1, 30, MAX_TEMP_ACT_QUANT_BYTES),
        Err(ActivationQuantError::InvalidGeometry { .. })
    ));
    assert!(matches!(
        pack_q8_k_auto(&[0.0; 128], 1, 128, MAX_TEMP_ACT_QUANT_BYTES),
        Err(ActivationQuantError::InvalidGeometry { .. })
    ));
    // Budget exceeded
    assert!(matches!(
        pack_q8_0_auto(&[1.0; 256], 1, 256, 32),
        Err(ActivationQuantError::MemoryBudgetExceeded { .. })
    ));
    assert!(matches!(
        pack_q8_k_auto(&[1.0; 512], 1, 512, 200),
        Err(ActivationQuantError::MemoryBudgetExceeded { .. })
    ));
    // Reject -128 in validated block constructors (saturation safety invariant)
    let mut bad_q80 = Q8_0ActBlock::default();
    bad_q80.qs[5] = i8::MIN;
    bad_q80.sum_q = -128;
    assert!(matches!(
        PackedQ8_0Activations::from_validated_blocks(1, 32, vec![bad_q80]),
        Err(ActivationQuantError::InvalidQuantizedValue { value: -128, .. })
    ));
    let mut bad_q8k = Q8_KActBlock::default();
    bad_q8k.qs[200] = i8::MIN;
    bad_q8k.bsums[12] = -128;
    assert!(matches!(
        PackedQ8KActivations::from_validated_blocks(1, 256, vec![bad_q8k]),
        Err(ActivationQuantError::InvalidQuantizedValue { value: -128, .. })
    ));
    // Reject inconsistent sum_q / bsums metadata
    let mut bad_sum = Q8_0ActBlock::default();
    bad_sum.qs[0] = 10;
    bad_sum.sum_q = 9;
    assert!(matches!(
        PackedQ8_0Activations::from_validated_blocks(1, 32, vec![bad_sum]),
        Err(ActivationQuantError::InconsistentBlockSum { block: 0 })
    ));
    // Extreme finite inputs whose 32-element sum overflows f32::MAX must return ScaleOverflow on Q8_0 (never store Inf in sum_x).
    let overflow_sum = vec![f32::MAX * 0.5; 256];
    assert!(matches!(
        pack_q8_0_auto(&overflow_sum, 1, 256, MAX_TEMP_ACT_QUANT_BYTES),
        Err(ActivationQuantError::ScaleOverflow { .. })
    ));
    assert!(matches!(
        PackedQ8_0Activations::pack_scalar(&overflow_sum, 1, 256, MAX_TEMP_ACT_QUANT_BYTES),
        Err(ActivationQuantError::ScaleOverflow { .. })
    ));
    // Q8_K stores integer bsums (not FP32 sum_x), so it packs cleanly and matches scalar bit-for-bit!
    assert_eq!(
        PackedQ8KActivations::pack_scalar(&overflow_sum, 1, 256, MAX_TEMP_ACT_QUANT_BYTES).unwrap(),
        pack_q8_k_auto(&overflow_sum, 1, 256, MAX_TEMP_ACT_QUANT_BYTES).unwrap()
    );
}
