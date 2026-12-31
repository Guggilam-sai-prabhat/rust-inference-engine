//! Runtime Milestone 5E.3 conformance suite: CPU execution modes, dispatch
//! capability matrix, activation packing reuse, strict/fallback policies,
//! CPU feature fallback, and mixed dense/quantized end-to-end execution.
#![forbid(unsafe_code)]

use engine_backend::{Backend, BackendError, BlockEncoding, LinearProjection};
use engine_backend_cpu::{CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuTensor, SimdTier};
use engine_tensor::quant::BlockFieldType;
use engine_tensor::DType;

fn det_packed(enc: BlockEncoding, n: usize, k: usize, seed: u64) -> Vec<u8> {
    let spec = enc.spec();
    let nb = n * (k / spec.elements);
    let mut out = vec![0u8; nb * spec.bytes];
    let mut s = seed ^ u64::from(enc.id());
    for blk in 0..nb {
        let sl = &mut out[blk * spec.bytes..(blk + 1) * spec.bytes];
        for b in sl.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (s >> 56) as u8;
        }
        for f in spec.fields {
            if f.field_type == BlockFieldType::F16 {
                sl[f.offset..f.offset + 2].copy_from_slice(&0x2400u16.to_le_bytes());
            }
        }
    }
    out
}

#[test]
fn execution_mode_parsing_and_default_never_enables_int_dot_implicitly() {
    assert_eq!(CpuExecutionMode::default(), CpuExecutionMode::Auto);
    assert_eq!(
        CpuExecutionMode::parse_str("auto"),
        Some(CpuExecutionMode::Auto)
    );
    assert_eq!(
        CpuExecutionMode::parse_str("scalar"),
        Some(CpuExecutionMode::ScalarReference)
    );
    assert_eq!(
        CpuExecutionMode::parse_str("simd"),
        Some(CpuExecutionMode::Optimized)
    );
    assert_eq!(
        CpuExecutionMode::parse_str("optimized"),
        Some(CpuExecutionMode::Optimized)
    );
    assert_eq!(
        CpuExecutionMode::parse_str("int-dot"),
        Some(CpuExecutionMode::FastIntDotSimd)
    );
    assert_eq!(CpuExecutionMode::parse_str("invalid"), None);

    // Auto and Optimized must NEVER activate approximate integer dot!
    for mode in [
        CpuExecutionMode::Auto,
        CpuExecutionMode::Optimized,
        CpuExecutionMode::ScalarReference,
    ] {
        let be = CpuBackend::with_config(CpuBackendConfig::default().with_mode(mode));
        let w = be
            .upload_quantized_weight(
                BlockEncoding::Q4_K,
                vec![64, 256],
                det_packed(BlockEncoding::Q4_K, 64, 256, 1),
            )
            .unwrap();
        let x = CpuTensor::from_vec(vec![1, 256], vec![0.25f32; 256]).unwrap();
        let _ = be.linear(&x, &w, None).unwrap();
        let rep = be.kernel_report();
        assert!(!rep.int_dot_active, "mode={mode} must not activate int-dot");
        assert_eq!(
            rep.quant_int_dot_calls, 0,
            "mode={mode} must execute 0 int-dot calls"
        );
        assert_eq!(rep.activation_pack_calls, 0);
    }
}

#[test]
fn grouped_projections_reuse_temporary_packed_activations_and_preserve_mixed_dense() {
    let be = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::FastIntDotSimd)
            .with_threads(4),
    );
    if !be.kernel_report().int_dot_active {
        // Non-AVX2 host: verify documented exact fallback executes cleanly.
        return;
    }

    let k = 512usize;
    let x_data: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.03).sin()).collect();
    let x = CpuTensor::from_vec(vec![1, k], x_data).unwrap();

    // 1. Q/K/V all K-quant (Q4_K, Q4_K, Q6_K) -> ONE Q8_K pack, TWO reuses!
    let wq = be
        .upload_quantized_weight(
            BlockEncoding::Q4_K,
            vec![128, k],
            det_packed(BlockEncoding::Q4_K, 128, k, 1),
        )
        .unwrap();
    let wk = be
        .upload_quantized_weight(
            BlockEncoding::Q4_K,
            vec![64, k],
            det_packed(BlockEncoding::Q4_K, 64, k, 2),
        )
        .unwrap();
    let wv = be
        .upload_quantized_weight(
            BlockEncoding::Q6_K,
            vec![64, k],
            det_packed(BlockEncoding::Q6_K, 64, k, 3),
        )
        .unwrap();
    let outs = be
        .linear_grouped(
            &x,
            &[
                LinearProjection::new(&wq, None),
                LinearProjection::new(&wk, None),
                LinearProjection::new(&wv, None),
            ],
        )
        .unwrap();
    let rep1 = be.kernel_report();
    assert_eq!(
        rep1.activation_pack_calls, 1,
        "Q/K/V K-quant must pack once"
    );
    assert_eq!(
        rep1.activation_pack_reuses, 2,
        "Q/K/V K-quant must record 2 reuses"
    );
    assert!(rep1.quant_int_dot_calls > 0);
    assert!(rep1.peak_temp_act_quant_bytes > 0);

    // Compare grouped output vs independent linear calls -> must be bit-exact!
    assert_eq!(
        outs[0].as_slice(),
        be.linear(&x, &wq, None).unwrap().as_slice()
    );
    assert_eq!(
        outs[1].as_slice(),
        be.linear(&x, &wk, None).unwrap().as_slice()
    );
    assert_eq!(
        outs[2].as_slice(),
        be.linear(&x, &wv, None).unwrap().as_slice()
    );

    // 2. Mixed legacy (Q5_0, Q8_0) + K-quant (Q6_K) + Dense (BF16) -> 2 packs (Q8_0 + Q8_K), 1 reuse (Q5_0+Q8_0), dense exact!
    let be2 = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::FastIntDotSimd)
            .with_threads(1), // Even on 1T, grouped packing reuse must trigger!
    );
    let w_q5 = be2
        .upload_quantized_weight(
            BlockEncoding::Q5_0,
            vec![64, k],
            det_packed(BlockEncoding::Q5_0, 64, k, 4),
        )
        .unwrap();
    let w_q8 = be2
        .upload_quantized_weight(
            BlockEncoding::Q8_0,
            vec![64, k],
            det_packed(BlockEncoding::Q8_0, 64, k, 5),
        )
        .unwrap();
    let w_q6 = be2
        .upload_quantized_weight(
            BlockEncoding::Q6_K,
            vec![64, k],
            det_packed(BlockEncoding::Q6_K, 64, k, 6),
        )
        .unwrap();
    let w_dense = be2
        .upload_dense_weight(DType::BF16, vec![32, k], vec![0x3c; 32 * k * 2])
        .unwrap();
    let _ = be2
        .linear_grouped(
            &x,
            &[
                LinearProjection::new(&w_q5, None),
                LinearProjection::new(&w_q8, None),
                LinearProjection::new(&w_q6, None),
                LinearProjection::new(&w_dense, None),
            ],
        )
        .unwrap();
    let rep2 = be2.kernel_report();
    assert_eq!(rep2.activation_pack_calls, 2, "1 Q8_0 pack + 1 Q8_K pack");
    assert_eq!(
        rep2.activation_pack_reuses, 1,
        "Q8_0 pack reused across Q5_0 and Q8_0"
    );
    assert_eq!(
        rep2.dense_exact_calls, 1,
        "BF16 dense weight must use dense exact kernel"
    );
}

#[test]
fn cpu_feature_fallback_and_non_finite_activations_respect_strict_policy() {
    let k = 256usize;
    let w_bytes = det_packed(BlockEncoding::Q4_K, 16, k, 9);

    // 1. Simulated host without AVX2 (`tier_override = SimdTier::Scalar`)
    let fallback_be = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::FastIntDotSimd)
            .with_tier_override(SimdTier::Scalar)
            .with_strict_int_dot_policy(false),
    );
    let w_fb = fallback_be
        .upload_quantized_weight(BlockEncoding::Q4_K, vec![16, k], w_bytes.clone())
        .unwrap();
    let x = CpuTensor::from_vec(vec![1, k], vec![0.5f32; k]).unwrap();
    let y_fb = fallback_be.linear(&x, &w_fb, None).unwrap();
    let rep_fb = fallback_be.kernel_report();
    assert!(!rep_fb.int_dot_active);
    assert_eq!(rep_fb.quant_int_dot_calls, 0);
    assert!(rep_fb.int_dot_fallback_to_exact_calls >= 1);
    assert!(y_fb.as_slice().iter().all(|v| v.is_finite()));

    let strict_no_isa = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::FastIntDotSimd)
            .with_tier_override(SimdTier::Scalar)
            .with_strict_int_dot_policy(true),
    );
    let w_st = strict_no_isa
        .upload_quantized_weight(BlockEncoding::Q4_K, vec![16, k], w_bytes.clone())
        .unwrap();
    let err = strict_no_isa.linear(&x, &w_st, None).unwrap_err();
    assert!(matches!(err, BackendError::InvalidArgument { .. }));

    // 2. Non-finite activation (`NaN`): non-strict falls back cleanly (preserving NaN), strict errors!
    let mut bad_x_vals = vec![0.5f32; k];
    bad_x_vals[7] = f32::NAN;
    let bad_x = CpuTensor::from_vec(vec![1, k], bad_x_vals).unwrap();

    let int_non_strict = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::FastIntDotSimd)
            .with_strict_int_dot_policy(false)
            .with_threads(1),
    );
    let w_ns = int_non_strict
        .upload_quantized_weight(BlockEncoding::Q4_K, vec![16, k], w_bytes.clone())
        .unwrap();
    let y_nan = int_non_strict.linear(&bad_x, &w_ns, None).unwrap();
    assert!(
        y_nan.as_slice().iter().any(|v| v.is_nan()),
        "NaN activation must propagate via exact fallback, never be silently clamped"
    );
    assert!(
        int_non_strict
            .kernel_report()
            .int_dot_fallback_to_exact_calls
            >= 1
    );

    let int_strict = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::FastIntDotSimd)
            .with_strict_int_dot_policy(true)
            .with_threads(1),
    );
    let w_s2 = int_strict
        .upload_quantized_weight(BlockEncoding::Q4_K, vec![16, k], w_bytes)
        .unwrap();
    assert!(matches!(
        int_strict.linear(&bad_x, &w_s2, None),
        Err(BackendError::InvalidArgument { .. })
    ));
}
