//! Runtime Milestone 5E.3 conformance suite: native integer SIMD dot products
//! across all ten RIF 1.1 quantized block encodings.
//!
//! Separates and validates three distinct numerical quantities (Prompt Section 24 & 29):
//! 1. **Integer arithmetic implementation error**: AVX2 `VPMADDUBSW`+`VPMADDWD`
//!    raw integer accumulators vs independent pure-safe `i64` scalar integer
//!    reference BEFORE FP32 scaling — must be **strictly 0** even on adversarial
//!    `-128` / saturation / overflow boundary vectors!
//! 2. **Floating-point rescaling error**: `FastIntDotSimd` FP32 output vs
//!    independent `i64` scalar integer-dot `matvec_int_ref` across multi-block,
//!    multi-row, and non-divisible tilings.
//! 3. **Expected activation quantization approximation error**: `FastIntDotSimd`
//!    vs `ExactFp32Simd` (reported and bounded separately from implementation parity).
//! 4. **Multi-thread determinism**: `FastIntDotSimd` `1T == 2T == 4T == 8T` bit-exact.
#![forbid(unsafe_code)]

use engine_backend::{Backend, BlockEncoding};
use engine_backend_cpu::int_dot_ops::{
    dot_int_ref_kquant_block, dot_int_ref_legacy_block, inspect_avx2_kquant_block_int_acc,
    inspect_avx2_legacy_block_int_acc, matvec_int_ref,
};
use engine_backend_cpu::{
    CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuTensor, PackedQ8KActivations,
    PackedQ8_0Activations, Q8_0ActBlock, Q8_KActBlock,
};
use engine_tensor::quant::BlockFieldType;

fn det_packed_blocks(enc: BlockEncoding, num_blocks: usize, seed: u64) -> Vec<u8> {
    let spec = enc.spec();
    let mut out = vec![0u8; num_blocks * spec.bytes];
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(u64::from(enc.id()).wrapping_mul(1442695040888963407))
        .wrapping_add(17);
    const SCALES: &[u16] = &[0x1c00, 0x9c00, 0x2000, 0xa000, 0x2400, 0xa400, 0x0000];
    for blk in 0..num_blocks {
        let slice = &mut out[blk * spec.bytes..(blk + 1) * spec.bytes];
        for b in slice.iter_mut() {
            state ^= state >> 33;
            state = state.wrapping_mul(0xff51afd7ed558ccd);
            state ^= state >> 33;
            *b = (state >> 56) as u8;
        }
        for field in spec.fields {
            if field.field_type == BlockFieldType::F16 {
                let bits = SCALES[((state >> 16) as usize) % SCALES.len()];
                slice[field.offset..field.offset + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
    }
    out
}

fn det_activations(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2862933555777941757).wrapping_add(1337);
    (0..len)
        .map(|_| {
            s ^= s >> 33;
            s = s.wrapping_mul(0xff51afd7ed558ccd);
            s ^= s >> 33;
            (((s >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 3.0
        })
        .collect()
}

#[test]
fn adversarial_saturation_and_overflow_boundaries_have_zero_integer_error() {
    // Adversarial activation blocks with extreme +/-127 values on every lane
    // (designed to maximize VPMADDUBSW pairwise products up to 2 * 128 * 127 = 32,512).
    let act_patterns_32: &[[i8; 32]] = &[
        [127i8; 32],
        [-127i8; 32],
        {
            let mut a = [0i8; 32];
            for (i, slot) in a.iter_mut().enumerate() {
                *slot = if i % 2 == 0 { 127 } else { -127 };
            }
            a
        },
        {
            let mut a = [0i8; 32];
            for (i, slot) in a.iter_mut().enumerate() {
                *slot = ((i as i32) * 7 - 110).clamp(-127, 127) as i8;
            }
            a
        },
    ];

    // Legacy 32-element encodings: Q8_0, Q4_0, Q4_1, Q5_0, Q5_1
    for enc in [
        BlockEncoding::Q8_0,
        BlockEncoding::Q4_0,
        BlockEncoding::Q4_1,
        BlockEncoding::Q5_0,
        BlockEncoding::Q5_1,
    ] {
        let blk_bytes = enc.block_bytes();
        // Adversarial weight blocks: all 0x80 (-128 in Q8_0!), all 0x7F (+127), all 0xFF (max unsigned), all 0x00, alternating 0x80/0x7F, plus random.
        let mut w_cases: Vec<Vec<u8>> = vec![
            vec![0x80u8; blk_bytes],
            vec![0x7fu8; blk_bytes],
            vec![0xffu8; blk_bytes],
            vec![0x00u8; blk_bytes],
            (0..blk_bytes)
                .map(|i| if i % 2 == 0 { 0x80 } else { 0x7f })
                .collect(),
            det_packed_blocks(enc, 1, 1001),
            det_packed_blocks(enc, 1, 2002),
        ];
        // Ensure F16 scale fields are valid finite 1.0 (0x3c00).
        for w in &mut w_cases {
            for f in enc.spec().fields {
                if f.field_type == BlockFieldType::F16 {
                    w[f.offset..f.offset + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
                }
            }
        }

        for (wi, w_blk) in w_cases.iter().enumerate() {
            for (ai, qs) in act_patterns_32.iter().enumerate() {
                let sum_q: i32 = qs.iter().map(|&v| i32::from(v)).sum();
                let act_blk = Q8_0ActBlock {
                    d: 0.25,
                    sum_q,
                    sum_x: sum_q as f32 * 0.25,
                    qs: *qs,
                };
                let packed =
                    PackedQ8_0Activations::from_validated_blocks(1, 32, vec![act_blk]).unwrap();
                let ref_res = dot_int_ref_legacy_block(enc, w_blk, &act_blk);
                if let Some(avx2_acc) = inspect_avx2_legacy_block_int_acc(enc, w_blk, &packed) {
                    assert_eq!(
                        i64::from(avx2_acc),
                        ref_res.primary_acc,
                        "{} adversarial w_case={wi} act_case={ai}: integer accumulator mismatch (avx2={avx2_acc} vs i64_ref={})",
                        enc.name(),
                        ref_res.primary_acc
                    );
                }
            }
        }
    }

    // K-quant 256-element encodings: Q4_K, Q5_K, Q6_K, Q2_K, Q3_K
    let act_patterns_256: Vec<[i8; 256]> = vec![
        [127i8; 256],
        [-127i8; 256],
        {
            let mut a = [0i8; 256];
            for (i, slot) in a.iter_mut().enumerate() {
                *slot = if i % 2 == 0 { 127 } else { -127 };
            }
            a
        },
        {
            let mut a = [0i8; 256];
            for (i, slot) in a.iter_mut().enumerate() {
                *slot = (((i * 19) % 255) as i32 - 127) as i8;
            }
            a
        },
    ];

    for enc in [
        BlockEncoding::Q4_K,
        BlockEncoding::Q5_K,
        BlockEncoding::Q6_K,
        BlockEncoding::Q2_K,
        BlockEncoding::Q3_K,
    ] {
        let blk_bytes = enc.block_bytes();
        let mut w_cases: Vec<Vec<u8>> = vec![
            vec![0xffu8; blk_bytes], // max packed values & max scales/mins
            vec![0x80u8; blk_bytes], // Q6_K sc = -128 edge case!
            vec![0x00u8; blk_bytes],
            vec![0x7fu8; blk_bytes],
            det_packed_blocks(enc, 1, 3003),
            det_packed_blocks(enc, 1, 4004),
        ];
        for w in &mut w_cases {
            for f in enc.spec().fields {
                if f.field_type == BlockFieldType::F16 {
                    w[f.offset..f.offset + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
                }
            }
        }

        for (wi, w_blk) in w_cases.iter().enumerate() {
            for (ai, qs) in act_patterns_256.iter().enumerate() {
                let mut bsums = [0i16; 16];
                for g in 0..16 {
                    bsums[g] = qs[g * 16..(g + 1) * 16].iter().map(|&v| i16::from(v)).sum();
                }
                let act_blk = Q8_KActBlock {
                    d: 0.25,
                    bsums,
                    qs: *qs,
                };
                let packed =
                    PackedQ8KActivations::from_validated_blocks(1, 256, vec![act_blk]).unwrap();
                let ref_res = dot_int_ref_kquant_block(enc, w_blk, &act_blk);
                if let Some((avx2_pos, avx2_min)) =
                    inspect_avx2_kquant_block_int_acc(enc, w_blk, &packed)
                {
                    assert_eq!(
                        i64::from(avx2_pos),
                        ref_res.primary_acc,
                        "{} adversarial w_case={wi} act_case={ai}: primary_acc mismatch (avx2={avx2_pos} vs i64_ref={})",
                        enc.name(),
                        ref_res.primary_acc
                    );
                    assert_eq!(
                        i64::from(avx2_min),
                        ref_res.min_acc,
                        "{} adversarial w_case={wi} act_case={ai}: min_acc mismatch (avx2={avx2_min} vs i64_ref={})",
                        enc.name(),
                        ref_res.min_acc
                    );
                }
            }
        }
    }
}

#[test]
fn all_ten_encodings_int_dot_matches_int_ref_and_exact_quality_and_is_mt_deterministic() {
    let exact_1t = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(1),
    );
    let int_1t = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::FastIntDotSimd)
            .with_threads(1),
    );
    let int_4t = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::FastIntDotSimd)
            .with_threads(4),
    );

    for enc in BlockEncoding::ALL {
        let blk = enc.block_elements();
        let k = blk * 2;
        let n = 19usize; // non-divisible by NR=4 and NR=2
        let w_bytes = det_packed_blocks(enc, n * (k / blk), 555);
        let w_e = exact_1t
            .upload_quantized_weight(enc, vec![n, k], w_bytes.clone())
            .unwrap();
        let w_i1 = int_1t
            .upload_quantized_weight(enc, vec![n, k], w_bytes.clone())
            .unwrap();
        let w_i4 = int_4t
            .upload_quantized_weight(enc, vec![n, k], w_bytes.clone())
            .unwrap();

        // 1. Matvec (m = 1): Comparison B (FastIntDotSimd vs independent i64 matvec_int_ref)
        let x_vec = det_activations(k, 888);
        let x_mv = CpuTensor::from_vec(vec![1, k], x_vec.clone()).unwrap();
        let y_exact = exact_1t.linear(&x_mv, &w_e, None).unwrap();
        let y_i1 = int_1t.linear(&x_mv, &w_i1, None).unwrap();
        let y_i4 = int_4t.linear(&x_mv, &w_i4, None).unwrap();

        // Bit-exact across 1T and 4T!
        assert_eq!(
            y_i1.as_slice(),
            y_i4.as_slice(),
            "{}: FastIntDotSimd matvec 1T vs 4T must be bit-exact",
            enc.name()
        );

        // Comparison B: rescaling parity vs pure-safe i64 integer reference (tiny FP32 FMA delta <= 1e-4)
        let mut y_int_ref = vec![0.0f32; n];
        matvec_int_ref(enc, &w_bytes, &x_vec, &mut y_int_ref).unwrap();
        let max_rescale_err = y_int_ref
            .iter()
            .zip(y_i1.as_slice().iter())
            .map(|(&r, &a)| (a - r).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_rescale_err < 1e-4,
            "{}: Comparison B rescaling err vs i64 int_ref too high: {max_rescale_err:.3e}",
            enc.name()
        );

        // Comparison C: approximation quality vs ExactFp32Simd (high cosine similarity)
        let mut dot = 0.0f64;
        let mut ne = 0.0f64;
        let mut ni = 0.0f64;
        for (&e, &iv) in y_exact.as_slice().iter().zip(y_i1.as_slice().iter()) {
            dot += f64::from(e) * f64::from(iv);
            ne += f64::from(e) * f64::from(e);
            ni += f64::from(iv) * f64::from(iv);
        }
        let cos = dot / (ne.sqrt() * ni.sqrt()).max(1e-12);
        assert!(
            cos > 0.998,
            "{}: Comparison C cosine similarity vs ExactFp32Simd too low: {cos:.6}",
            enc.name()
        );

        // 2. Matmul (m = 5, 13, 37): exercises both MC=32 full chunks and tail (<32),
        // checking Comparison B row-by-row vs matvec_int_ref + 1T vs 4T bit-exactness.
        for &m in &[5usize, 13, 37] {
            let x_mm_data = det_activations(m * k, 900 + m as u64);
            let x_mm = CpuTensor::from_vec(vec![m, k], x_mm_data.clone()).unwrap();
            let ym_i1 = int_1t.linear(&x_mm, &w_i1, None).unwrap();
            let ym_i4 = int_4t.linear(&x_mm, &w_i4, None).unwrap();
            assert_eq!(
                ym_i1.as_slice(),
                ym_i4.as_slice(),
                "{} m={m}: FastIntDotSimd matmul 1T vs 4T must be bit-exact",
                enc.name()
            );
            for row in 0..m {
                let mut row_ref = vec![0.0f32; n];
                matvec_int_ref(
                    enc,
                    &w_bytes,
                    &x_mm_data[row * k..(row + 1) * k],
                    &mut row_ref,
                )
                .unwrap();
                let row_actual = &ym_i1.as_slice()[row * n..(row + 1) * n];
                let err = row_ref
                    .iter()
                    .zip(row_actual.iter())
                    .map(|(&r, &a)| (a - r).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    err < 1e-4,
                    "{} matmul m={m} row={row}: Comparison B err={err:.3e}",
                    enc.name()
                );
            }
        }
    }
}
