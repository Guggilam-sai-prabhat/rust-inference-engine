//! Runtime Milestone 5E.4 conformance suite: bounded CPU memory accounting,
//! zero whole-model FP32 expansion, tied weight sharing, temporary activation
//! packing budget exhaustion recovery, and residency budget preservation.
#![forbid(unsafe_code)]

use engine_backend::{Backend, BackendError, BlockEncoding, KvCache, KvCacheConfig, SequenceId};
use engine_backend_cpu::{
    CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuTensor, MAX_TEMP_ACT_QUANT_BYTES,
};
use engine_tensor::quant::BlockFieldType;

fn det_q4_k(n: usize, k: usize) -> Vec<u8> {
    let nb = n * (k / 256);
    let mut out = vec![0x22u8; nb * 144];
    for blk in 0..nb {
        let off = blk * 144;
        for f in BlockEncoding::Q4_K.spec().fields {
            if f.field_type == BlockFieldType::F16 {
                out[off + f.offset..off + f.offset + 2].copy_from_slice(&0x2400u16.to_le_bytes());
            }
        }
    }
    out
}

#[test]
fn memory_accounting_has_zero_transformed_weights_and_bounded_temp_act_quant() {
    let be = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::FastIntDotSimd)
            .with_threads(4),
    );
    let n = 512usize;
    let k = 512usize;
    let w_bytes = det_q4_k(n, k);
    let raw_len = w_bytes.len();
    let w = be
        .upload_quantized_weight(BlockEncoding::Q4_K, vec![n, k], w_bytes)
        .unwrap();
    // Canonical packed storage preserved with zero FP32 expansion.
    assert_eq!(w.byte_len(), raw_len);
    // Cloned handle shares immutable backing (e.g., tied embedding/output head).
    let w_alias = w.clone();
    assert!(w.ptr_eq(&w_alias));

    let x_pre = CpuTensor::from_vec(vec![32, k], vec![0.25f32; 32 * k]).unwrap();
    let _ = be.linear(&x_pre, &w, None).unwrap();

    let rep = be.kernel_report();
    assert_eq!(
        rep.transformed_weight_bytes, 0,
        "must never allocate persistent transformed/repacked weight copies"
    );
    if rep.int_dot_active {
        assert!(
            rep.peak_temp_act_quant_bytes > 0
                && rep.peak_temp_act_quant_bytes <= MAX_TEMP_ACT_QUANT_BYTES as u64,
            "temp activation quant bytes {} out of bounds",
            rep.peak_temp_act_quant_bytes
        );
    }
    assert!(
        rep.peak_worker_scratch_bytes <= 8 * 1024 * 1024,
        "per-worker scratch must remain bounded, got {}",
        rep.peak_worker_scratch_bytes
    );

    // Resetting peak clears high-water mark cleanly.
    be.reset_temp_buffer_peak();
    assert_eq!(be.peak_temp_act_quant_bytes(), 0);
}

#[test]
fn temp_activation_budget_exhaustion_recovers_cleanly_in_both_fallback_and_strict_modes() {
    let k = 512usize;
    let n = 32usize;
    let w_bytes = det_q4_k(n, k);
    let x = CpuTensor::from_vec(vec![4, k], vec![0.5f32; 4 * k]).unwrap();

    // Budget smaller than one Q8_KActBlock (292 bytes) forces budget exhaustion.
    let be_fallback = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::FastIntDotSimd)
            .with_max_temp_act_quant_bytes(128)
            .with_strict_int_dot_policy(false)
            .with_threads(2),
    );
    let w_fb = be_fallback
        .upload_quantized_weight(BlockEncoding::Q4_K, vec![n, k], w_bytes.clone())
        .unwrap();
    let y_fb = be_fallback.linear(&x, &w_fb, None).unwrap();
    assert_eq!(y_fb.shape(), &[4, n]);
    assert!(y_fb.as_slice().iter().all(|v| v.is_finite()));
    let rep_fb = be_fallback.kernel_report();
    assert_eq!(rep_fb.peak_temp_act_quant_bytes, 0);
    assert!(rep_fb.int_dot_fallback_to_exact_calls >= 1);

    // Under strict policy, budget exhaustion returns explicit error without corrupting state.
    let be_strict = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::FastIntDotSimd)
            .with_max_temp_act_quant_bytes(128)
            .with_strict_int_dot_policy(true)
            .with_threads(2),
    );
    let w_st = be_strict
        .upload_quantized_weight(BlockEncoding::Q4_K, vec![n, k], w_bytes)
        .unwrap();
    assert!(matches!(
        be_strict.linear(&x, &w_st, None),
        Err(BackendError::InvalidArgument { .. })
    ));
    // Exact path (`linear_exact`) still succeeds cleanly after strict failure!
    let y_ok = be_strict.linear_exact(&x, &w_st, None).unwrap();
    assert_eq!(y_ok.as_slice(), y_fb.as_slice());

    // Verify KV cache budget exhaustion fails cleanly without leaking sequence state.
    let spec = engine_backend::KvCacheSpec::f32(2, 2, 64, 16);
    let tiny_cfg = KvCacheConfig::for_sequence(SequenceId(1), 64);
    assert!(be_strict.create_kv_cache(spec, tiny_cfg).is_err());
    let ok_cfg = KvCacheConfig::for_sequence(SequenceId(1), 1 << 20);
    let mut cache = be_strict.create_kv_cache(spec, ok_cfg).unwrap();
    assert_eq!(cache.seq_len(), 0);
    be_strict.rollback_kv_cache(&mut cache);
    assert_eq!(cache.seq_len(), 0);
}
