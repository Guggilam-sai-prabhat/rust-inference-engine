//! Runtime Milestone 5E.2 conformance tests: complete Exact FP32 SIMD coverage
//! across all ten RIF 1.1 quantized block encodings (`Q4_0`, `Q4_1`, `Q5_0`,
//! `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`).
//!
//! Validates:
//! - Kernel capability report confirms AVX2 SIMD matvec and matmul on AVX2 hosts
//!   (never silent scalar fallback for any of the 10 encodings).
//! - Single block, multi-block, multi-row, non-divisible output tiling
//!   (`n = 1, 2, 3, 5, 7, 13, 19`), and non-divisible matmul shapes (`m = 1, 5, 7, 13, 65`).
//! - Independent hand-computed golden block vectors for all 10 encodings.
//! - Zero values, positive/negative values, min/max packed values, extreme valid
//!   finite scales, subnormal scales, and valid scale/minimum combinations.
//! - Supported embedding lookup paths across all 10 encodings.
//! - Malformed payload and shape validation failures rejected before unsafe kernels.
//! - Randomized reproducible block parity (`ScalarReference` vs `ExactFp32Simd`,
//!   1T and 4T) within the existing exact operator numerical contract.

use engine_backend::{Backend, BackendError, BlockEncoding, WeightEncoding};
use engine_backend_cpu::{CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuTensor, SimdTier};
use engine_format::reference::decode_block;
use engine_tensor::quant::BlockFieldType;
use engine_tensor::DType;

fn f16_from_f32_exact(val: f32) -> u16 {
    // IEEE 754 binary32 -> binary16 exact helper for clean test constants.
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0 {
        return sign;
    }
    if exp == 0xff {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let unb = exp - 127 + 15;
    if unb <= 0 {
        return sign;
    }
    if unb >= 31 {
        return sign | 0x7bff;
    }
    sign | ((unb as u16) << 10) | ((frac >> 13) as u16)
}

fn det_packed_blocks(
    encoding: BlockEncoding,
    num_blocks: usize,
    seed: u64,
    scales: &[u16],
) -> Vec<u8> {
    let spec = encoding.spec();
    let mut out = vec![0u8; num_blocks * spec.bytes];
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(u64::from(encoding.id()).wrapping_mul(1442695040888963407))
        .wrapping_add(1);
    let mut next_u64 = || {
        state ^= state >> 33;
        state = state.wrapping_mul(0xff51afd7ed558ccd);
        state ^= state >> 33;
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        state
    };
    for blk in 0..num_blocks {
        let slice = &mut out[blk * spec.bytes..(blk + 1) * spec.bytes];
        for b in slice.iter_mut() {
            *b = (next_u64() & 0xff) as u8;
        }
        for field in spec.fields {
            if field.field_type == BlockFieldType::F16 {
                let bits = scales[(next_u64() as usize) % scales.len()];
                slice[field.offset..field.offset + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
    }
    out
}

fn det_activations(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(2862933555777941757)
        .wrapping_add(3037000493);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state ^= state >> 33;
        state = state.wrapping_mul(0xff51afd7ed558ccd);
        state ^= state >> 33;
        let u = ((state >> 40) as f32) / ((1u64 << 24) as f32);
        out.push((u - 0.5) * 2.0 * scale);
    }
    out
}

fn assert_exact_parity(label: &str, reference: &[f32], actual: &[f32], abs_tol: f32, rel_tol: f32) {
    assert_eq!(reference.len(), actual.len(), "{label}: length mismatch");
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (i, (&r, &a)) in reference.iter().zip(actual.iter()).enumerate() {
        assert!(
            r.is_finite() && a.is_finite(),
            "{label}[{i}]: non-finite ref={r} actual={a}"
        );
        let abs = (a - r).abs();
        let rel = abs / r.abs().max(1e-6);
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(rel);
        assert!(
            abs <= abs_tol || rel <= rel_tol,
            "{label}[{i}]: ref={r} actual={a} abs={abs:.3e} rel={rel:.3e} (tol abs={abs_tol:.1e}, rel={rel_tol:.1e})"
        );
    }
    let _ = (max_abs, max_rel);
}

#[test]
fn all_ten_encodings_report_simd_kernels_on_avx2_hosts() {
    let opt = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(1),
    );
    let report = opt.kernel_report();
    if matches!(
        report.active_tier,
        SimdTier::X86Avx2Fma | SimdTier::X86Avx2FmaF16c
    ) {
        for enc in BlockEncoding::ALL {
            let mv = report.quant_matvec_kernel(enc);
            let mm = report.quant_matmul_kernel(enc);
            assert!(
                mv.starts_with("avx2-fma"),
                "{}: expected AVX2 matvec kernel, got {mv}",
                enc.name()
            );
            assert!(
                mm.starts_with("avx2-fma-apack-") && !mm.contains("scalar-decode"),
                "{}: expected native AVX2 decoded matmul kernel, got {mm}",
                enc.name()
            );
        }
    }
    let scalar = CpuBackend::scalar();
    let srep = scalar.kernel_report();
    for enc in BlockEncoding::ALL {
        assert_eq!(srep.quant_matvec_kernel(enc), "scalar-ref");
        assert_eq!(srep.quant_matmul_kernel(enc), "scalar-ref");
    }
}

#[test]
fn independent_golden_block_vectors_all_ten_encodings() {
    let scalar = CpuBackend::scalar();
    let opt = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(1),
    );

    // Construct hand-verifiable deterministic blocks for all 10 encodings and compare:
    // 1. Independently decoded `engine_format::reference::decode_block` f64 dot product
    // 2. `ScalarReference` backend
    // 3. `ExactFp32Simd` backend (both matvec m=1 and matmul m=2)
    for enc in BlockEncoding::ALL {
        let blk_elems = enc.block_elements();
        let blk_bytes = enc.block_bytes();
        let mut block = vec![0u8; blk_bytes];

        let one_f16 = f16_from_f32_exact(1.0).to_le_bytes();
        let half_f16 = f16_from_f32_exact(0.5).to_le_bytes();
        let quarter_f16 = f16_from_f32_exact(0.25).to_le_bytes();

        match enc {
            BlockEncoding::Q4_0 => {
                // d = 0.5; nibbles alternate lo=10 (+2 -> +1.0), hi=5 (-3 -> -1.5)
                block[0..2].copy_from_slice(&half_f16);
                for b in &mut block[2..18] {
                    *b = (5u8 << 4) | 10u8;
                }
            }
            BlockEncoding::Q4_1 => {
                // d = 0.5, m = 0.25; lo=3 (1.75), hi=12 (6.25)
                block[0..2].copy_from_slice(&half_f16);
                block[2..4].copy_from_slice(&quarter_f16);
                for b in &mut block[4..20] {
                    *b = (12u8 << 4) | 3u8;
                }
            }
            BlockEncoding::Q5_0 => {
                // d = 0.5, qh = 0xAAAA_5555, qs[i] = (i as u8) | (((15 - i) as u8) << 4)
                block[0..2].copy_from_slice(&half_f16);
                block[2..6].copy_from_slice(&0xAAAA_5555u32.to_le_bytes());
                for i in 0..16 {
                    block[6 + i] = (i as u8) | (((15 - i) as u8) << 4);
                }
            }
            BlockEncoding::Q5_1 => {
                // d = 0.5, m = 0.25, qh = 0x5555_AAAA
                block[0..2].copy_from_slice(&half_f16);
                block[2..4].copy_from_slice(&quarter_f16);
                block[4..8].copy_from_slice(&0x5555_AAAAu32.to_le_bytes());
                for i in 0..16 {
                    block[8 + i] = ((i * 3) as u8 & 0x0f) | ((((i * 5) as u8) & 0x0f) << 4);
                }
            }
            BlockEncoding::Q8_0 => {
                block[0..2].copy_from_slice(&quarter_f16);
                for i in 0..32 {
                    block[2 + i] = ((i as i8) * 4 - 64) as u8;
                }
            }
            BlockEncoding::Q2_K => {
                // scales[16], qs[64], d=0.25, dmin=0.5
                for (i, slot) in block.iter_mut().enumerate().take(16) {
                    *slot = ((i as u8) & 0x0f) | ((((15 - i) as u8) & 0x0f) << 4);
                }
                for i in 0..64 {
                    block[16 + i] = (i as u8).wrapping_mul(37).wrapping_add(11);
                }
                block[80..82].copy_from_slice(&quarter_f16);
                block[82..84].copy_from_slice(&half_f16);
            }
            BlockEncoding::Q3_K => {
                // hmask[32], qs[64], scales[12], d=0.25
                for (i, slot) in block.iter_mut().enumerate().take(32) {
                    *slot = (i as u8).wrapping_mul(53).wrapping_add(7);
                }
                for i in 0..64 {
                    block[32 + i] = (i as u8).wrapping_mul(29).wrapping_add(3);
                }
                for i in 0..12 {
                    block[96 + i] = (i as u8).wrapping_mul(19).wrapping_add(5);
                }
                block[108..110].copy_from_slice(&quarter_f16);
            }
            BlockEncoding::Q4_K => {
                // d=0.25, dmin=0.5, scales[12], qs[128]
                block[0..2].copy_from_slice(&quarter_f16);
                block[2..4].copy_from_slice(&half_f16);
                for i in 0..12 {
                    block[4 + i] = (i as u8).wrapping_mul(23).wrapping_add(9);
                }
                for i in 0..128 {
                    block[16 + i] = (i as u8).wrapping_mul(41).wrapping_add(13);
                }
            }
            BlockEncoding::Q5_K => {
                // d=0.25, dmin=0.5, scales[12], qh[32], qs[128]
                block[0..2].copy_from_slice(&quarter_f16);
                block[2..4].copy_from_slice(&half_f16);
                for i in 0..12 {
                    block[4 + i] = (i as u8).wrapping_mul(17).wrapping_add(3);
                }
                for i in 0..32 {
                    block[16 + i] = (i as u8).wrapping_mul(61).wrapping_add(1);
                }
                for i in 0..128 {
                    block[48 + i] = (i as u8).wrapping_mul(31).wrapping_add(7);
                }
            }
            BlockEncoding::Q6_K => {
                // ql[128], qh[64], scales[16], d=1.0
                for (i, slot) in block.iter_mut().enumerate().take(128) {
                    *slot = (i as u8).wrapping_mul(43).wrapping_add(5);
                }
                for i in 0..64 {
                    block[128 + i] = (i as u8).wrapping_mul(71).wrapping_add(17);
                }
                for i in 0..16 {
                    block[192 + i] = ((i as i8) * 5 - 35) as u8;
                }
                block[208..210].copy_from_slice(&one_f16);
            }
        }

        let mut decoded = vec![0.0f32; blk_elems];
        decode_block(enc, &block, &mut decoded).expect("reference block decode");

        let x0: Vec<f32> = (0..blk_elems)
            .map(|i| ((i as f32) * 0.03125 - 1.5).sin())
            .collect();
        let x1: Vec<f32> = (0..blk_elems)
            .map(|i| ((i as f32) * 0.0625 + 0.7).cos())
            .collect();
        let dot0_f64: f64 = decoded
            .iter()
            .zip(x0.iter())
            .map(|(&w, &x)| f64::from(w) * f64::from(x))
            .sum();
        let dot1_f64: f64 = decoded
            .iter()
            .zip(x1.iter())
            .map(|(&w, &x)| f64::from(w) * f64::from(x))
            .sum();

        let w_s = scalar
            .upload_quantized_weight(enc, vec![1, blk_elems], block.clone())
            .unwrap();
        let w_o = opt
            .upload_quantized_weight(enc, vec![1, blk_elems], block)
            .unwrap();

        let in_mv = CpuTensor::from_vec(vec![1, blk_elems], x0.clone()).unwrap();
        let out_mv_s = scalar.linear(&in_mv, &w_s, None).unwrap();
        let out_mv_o = opt.linear(&in_mv, &w_o, None).unwrap();

        assert_exact_parity(
            &format!("golden_mv_vs_f64_{}", enc.name()),
            &[dot0_f64 as f32],
            out_mv_o.as_slice(),
            2e-4,
            2e-5,
        );
        assert_exact_parity(
            &format!("golden_mv_vs_scalar_{}", enc.name()),
            out_mv_s.as_slice(),
            out_mv_o.as_slice(),
            2e-4,
            2e-5,
        );

        let mut x_mm = x0.clone();
        x_mm.extend_from_slice(&x1);
        let in_mm = CpuTensor::from_vec(vec![2, blk_elems], x_mm).unwrap();
        let out_mm_s = scalar.linear(&in_mm, &w_s, None).unwrap();
        let out_mm_o = opt.linear(&in_mm, &w_o, None).unwrap();
        assert_exact_parity(
            &format!("golden_mm_vs_f64_{}", enc.name()),
            &[dot0_f64 as f32, dot1_f64 as f32],
            out_mm_o.as_slice(),
            2e-4,
            2e-5,
        );
        assert_exact_parity(
            &format!("golden_mm_vs_scalar_{}", enc.name()),
            out_mm_s.as_slice(),
            out_mm_o.as_slice(),
            2e-4,
            2e-5,
        );
    }
}

#[test]
fn all_ten_encodings_tiling_multiblock_and_multithread_parity() {
    let scalar = CpuBackend::scalar();
    let opt_1t = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(1),
    );
    let opt_4t = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(4),
    );

    const NORMAL_SCALES: &[u16] = &[
        0x1800, // 0.001953125
        0x9800, // -0.001953125
        0x2000, // 0.0078125
        0xa000, // -0.0078125
        0x2400, // 0.015625
        0xa400, // -0.015625
        0x2800, // 0.03125
        0x0000, // 0.0
    ];

    for enc in BlockEncoding::ALL {
        let blk = enc.block_elements();
        // Test single-block k=blk and multi-block k=blk*3 (legacy: 32, 96; k-quant: 256, 768)
        // plus non-divisible output row counts exercising NR=4, NR=2, and remainder tails.
        let k_list = [blk, blk * 3];
        let n_list = [1usize, 2, 3, 5, 7, 13, 19];

        for &k in &k_list {
            for &n in &n_list {
                let bytes =
                    det_packed_blocks(enc, n * (k / blk), 100 + n as u64 + k as u64, NORMAL_SCALES);
                let w_s = scalar
                    .upload_quantized_weight(enc, vec![n, k], bytes.clone())
                    .unwrap();
                let w_1 = opt_1t
                    .upload_quantized_weight(enc, vec![n, k], bytes.clone())
                    .unwrap();
                let w_4 = opt_4t
                    .upload_quantized_weight(enc, vec![n, k], bytes)
                    .unwrap();

                // Matvec (m = 1)
                let x_mv = CpuTensor::from_vec(vec![1, k], det_activations(k, 200 + n as u64, 1.5))
                    .unwrap();
                let y_s = scalar.linear(&x_mv, &w_s, None).unwrap();
                let y_1 = opt_1t.linear(&x_mv, &w_1, None).unwrap();
                let y_4 = opt_4t.linear(&x_mv, &w_4, None).unwrap();
                assert_exact_parity(
                    &format!("mv_{}_n{n}_k{k}", enc.name()),
                    y_s.as_slice(),
                    y_1.as_slice(),
                    5e-4,
                    5e-5,
                );
                assert_eq!(
                    y_1.as_slice(),
                    y_4.as_slice(),
                    "mv_{}_n{n}_k{k}: 1T vs 4T must be bit-exact",
                    enc.name()
                );
            }
        }

        // Matmul across non-divisible m (1, 5, 7, 13, 65) crossing MR=6 and GEMM_MC=64
        let k = blk * 2;
        let n = 19usize;
        let bytes = det_packed_blocks(enc, n * (k / blk), 999, NORMAL_SCALES);
        let w_s = scalar
            .upload_quantized_weight(enc, vec![n, k], bytes.clone())
            .unwrap();
        let w_1 = opt_1t
            .upload_quantized_weight(enc, vec![n, k], bytes.clone())
            .unwrap();
        let w_4 = opt_4t
            .upload_quantized_weight(enc, vec![n, k], bytes)
            .unwrap();

        for &m in &[1usize, 5, 7, 13, 65] {
            let x_mm = CpuTensor::from_vec(vec![m, k], det_activations(m * k, 500 + m as u64, 1.2))
                .unwrap();
            let y_s = scalar.linear(&x_mm, &w_s, None).unwrap();
            let y_1 = opt_1t.linear(&x_mm, &w_1, None).unwrap();
            let y_4 = opt_4t.linear(&x_mm, &w_4, None).unwrap();
            assert_exact_parity(
                &format!("mm_{}_m{m}_n{n}_k{k}", enc.name()),
                y_s.as_slice(),
                y_1.as_slice(),
                2e-4,
                5e-5,
            );
            assert_eq!(
                y_1.as_slice(),
                y_4.as_slice(),
                "mm_{}_m{m}_n{n}_k{k}: 1T vs 4T must be bit-exact",
                enc.name()
            );
        }
    }
}

#[test]
fn all_ten_encodings_extreme_subnormal_zero_and_minmax_packed_values() {
    let scalar = CpuBackend::scalar();
    let opt = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(1),
    );

    // Extreme valid finite scales, subnormal scales, zero scales, and min/max packed bytes.
    let scale_sets: &[(&str, &[u16], f32, f32)] = &[
        ("all_zero_scales", &[0x0000, 0x8000], 1e-6, 1e-6),
        (
            "subnormal_scales",
            &[0x0001, 0x8001, 0x03ff, 0x83ff],
            1e-6,
            1e-4,
        ),
        ("extreme_large_scales", &[0x5c00, 0xdc00], 2.0, 2e-4), // +/- 256.0
        (
            "mixed_scales",
            &[0x0001, 0x3c00, 0xbc00, 0x4800, 0xc800, 0x0000],
            1e-2,
            1e-4,
        ),
    ];

    for enc in BlockEncoding::ALL {
        let blk = enc.block_elements();
        let k = blk * 2;
        let n = 5usize;
        let x_vec = det_activations(k, 777, 0.5);
        let x_mv = CpuTensor::from_vec(vec![1, k], x_vec.clone()).unwrap();
        let mut x_mm_data = x_vec.clone();
        x_mm_data.extend_from_slice(&det_activations(k, 778, 0.5));
        let x_mm = CpuTensor::from_vec(vec![2, k], x_mm_data).unwrap();

        for &(case_name, scales, abs_tol, rel_tol) in scale_sets {
            let bytes = det_packed_blocks(enc, n * (k / blk), 333, scales);
            let w_s = scalar
                .upload_quantized_weight(enc, vec![n, k], bytes.clone())
                .unwrap();
            let w_o = opt.upload_quantized_weight(enc, vec![n, k], bytes).unwrap();

            let mv_s = scalar.linear(&x_mv, &w_s, None).unwrap();
            let mv_o = opt.linear(&x_mv, &w_o, None).unwrap();
            assert_exact_parity(
                &format!("edge_mv_{}_{case_name}", enc.name()),
                mv_s.as_slice(),
                mv_o.as_slice(),
                abs_tol,
                rel_tol,
            );

            let mm_s = scalar.linear(&x_mm, &w_s, None).unwrap();
            let mm_o = opt.linear(&x_mm, &w_o, None).unwrap();
            assert_exact_parity(
                &format!("edge_mm_{}_{case_name}", enc.name()),
                mm_s.as_slice(),
                mm_o.as_slice(),
                abs_tol,
                rel_tol,
            );
        }

        // All-0x00 and all-0xFF packed payloads (with valid finite F16 scale fields).
        for fill_byte in [0x00u8, 0xffu8] {
            let spec = enc.spec();
            let mut bytes = vec![fill_byte; n * (k / blk) * spec.bytes];
            let scale_bits = 0x3800u16.to_le_bytes(); // 0.5
            for b in 0..(n * (k / blk)) {
                let slice = &mut bytes[b * spec.bytes..(b + 1) * spec.bytes];
                for field in spec.fields {
                    if field.field_type == BlockFieldType::F16 {
                        slice[field.offset..field.offset + 2].copy_from_slice(&scale_bits);
                    }
                }
            }
            let w_s = scalar
                .upload_quantized_weight(enc, vec![n, k], bytes.clone())
                .unwrap();
            let w_o = opt.upload_quantized_weight(enc, vec![n, k], bytes).unwrap();
            let mv_s = scalar.linear(&x_mv, &w_s, None).unwrap();
            let mv_o = opt.linear(&x_mv, &w_o, None).unwrap();
            assert_exact_parity(
                &format!("minmax_mv_{}_{fill_byte:#04x}", enc.name()),
                mv_s.as_slice(),
                mv_o.as_slice(),
                5e-3,
                1e-4,
            );
            let mm_s = scalar.linear(&x_mm, &w_s, None).unwrap();
            let mm_o = opt.linear(&x_mm, &w_o, None).unwrap();
            assert_exact_parity(
                &format!("minmax_mm_{}_{fill_byte:#04x}", enc.name()),
                mm_s.as_slice(),
                mm_o.as_slice(),
                5e-3,
                1e-4,
            );
        }
    }
}

#[test]
fn all_ten_encodings_embedding_lookup_parity() {
    let scalar = CpuBackend::scalar();
    let opt = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(2),
    );
    const SCALES: &[u16] = &[0x3400, 0xb400, 0x2c00, 0xac00, 0x0000];
    for enc in BlockEncoding::ALL {
        let hidden = enc.block_elements() * 2;
        let vocab = 11usize;
        let bytes = det_packed_blocks(enc, vocab * (hidden / enc.block_elements()), 42, SCALES);
        let w_s = scalar
            .upload_quantized_weight(enc, vec![vocab, hidden], bytes.clone())
            .unwrap();
        let w_o = opt
            .upload_quantized_weight(enc, vec![vocab, hidden], bytes)
            .unwrap();
        let ids = [0u32, 10, 3, 7, 1, 10, 0];
        let e_s = scalar.embedding_lookup(&w_s, &ids).unwrap();
        let e_o = opt.embedding_lookup(&w_o, &ids).unwrap();
        assert_eq!(
            e_s.as_slice(),
            e_o.as_slice(),
            "embedding_lookup_{}: scalar vs optimized must be bit-exact",
            enc.name()
        );
    }
}

#[test]
fn malformed_quantized_payloads_rejected_before_unsafe_kernels() {
    let opt = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(2),
    );
    for enc in BlockEncoding::ALL {
        let blk = enc.block_elements();
        let blk_bytes = enc.block_bytes();
        // 1. Non-multiple-of-block inner dimension.
        let bad_k = opt.upload_quantized_weight(enc, vec![4, blk - 1], vec![0u8; 4 * blk_bytes]);
        assert!(
            matches!(bad_k, Err(BackendError::ShapeMismatch { .. })),
            "{}: expected ShapeMismatch for k={}",
            enc.name(),
            blk - 1
        );
        // 2. Truncated byte payload.
        let truncated =
            opt.upload_quantized_weight(enc, vec![4, blk], vec![0u8; 4 * blk_bytes - 1]);
        assert!(
            matches!(truncated, Err(BackendError::ShapeMismatch { .. })),
            "{}: expected ShapeMismatch for truncated payload",
            enc.name()
        );
        // 3. Oversized byte payload.
        let oversized =
            opt.upload_quantized_weight(enc, vec![4, blk], vec![0u8; 4 * blk_bytes + 1]);
        assert!(
            matches!(oversized, Err(BackendError::ShapeMismatch { .. })),
            "{}: expected ShapeMismatch for oversized payload",
            enc.name()
        );
        // 4. Valid weight paired with wrong activation width.
        let w = opt
            .upload_quantized_weight(enc, vec![4, blk], vec![0u8; 4 * blk_bytes])
            .unwrap();
        let bad_x = CpuTensor::from_vec(vec![1, blk + 1], vec![0.0; blk + 1]).unwrap();
        assert!(matches!(
            opt.linear(&bad_x, &w, None),
            Err(BackendError::ShapeMismatch { .. })
        ));
        // 5. Quantized weight passed to RMSNorm must be rejected cleanly.
        let ok_x = CpuTensor::from_vec(vec![1, blk], vec![1.0; blk]).unwrap();
        let norm_w = opt
            .upload_quantized_weight(enc, vec![blk], vec![0u8; blk_bytes])
            .unwrap();
        assert!(matches!(
            opt.rms_norm(&ok_x, &norm_w, 1e-5),
            Err(BackendError::UnsupportedEncoding { .. })
        ));
        let _ = WeightEncoding::Dense(DType::F32);
    }
}
