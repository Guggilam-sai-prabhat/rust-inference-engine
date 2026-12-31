//! Audited `x86_64` `AVX2 + FMA (+ F16C)` native integer SIMD dot-product
//! kernels (`FastIntDotSimd`) and bit-exact AVX2 temporary activation packers
//! for all ten RIF 1.1 quantized block encodings:
//! - Priority 1: `Q8_0`, `Q4_K`, `Q6_K`, `Q5_0`
//! - Priority 2: `Q4_0`, `Q4_1`, `Q5_1`, `Q5_K`
//! - Priority 3: `Q2_K`, `Q3_K`
//!
//! # Zero-Saturation & Zero-Overflow Proof
//! Every [`PackedQ8_0Activations`] and [`PackedQ8KActivations`] buffer enforces
//! `qs[j] in [-127, +127]` (never `-128`) at construction time. Under this
//! invariant, every `VPMADDUBSW` (`u8 * i8 -> i16` pairwise sum) in this module
//! stays strictly within `[-32768, +32767]` with zero saturation:
//! - `Q8_0`: `abs_epi8(w)` in `0..=128`, `sign_epi8(xq, w)` exact (never `-(-128)`),
//!   max `|a*b + c*d| = 2 * 128 * 127 = 32,512 <= 32,767`.
//! - `Q6_K`: `u6` in `0..=63`, max `2 * 63 * 127 = 16,002 <= 32,767`.
//! - `Q5_0`, `Q5_1`, `Q5_K`: `u5` in `0..=31`, max `2 * 31 * 127 = 7,874 <= 32,767`.
//! - `Q4_0`, `Q4_1`, `Q4_K`: `u4` in `0..=15`, max `2 * 15 * 127 = 3,810 <= 32,767`.
//! - `Q3_K`: `u3` in `0..=7`, max `2 * 7 * 127 = 1,778 <= 32,767`.
//! - `Q2_K`: `u2` in `0..=3`, max `2 * 3 * 127 = 762 <= 32,767`.
//!
//! All subsequent `i32` block accumulators (`VPMADDWD` + scale weighting) stay
//! far below `i32::MAX` (`<= 134,000,000 << 2,147,483,647`), guaranteeing **zero**
//! integer arithmetic deviation relative to the independent `i64` scalar
//! reference in `act_quant.rs`.
//!
//! # Safety Contract
//! Every public wrapper in `lib.rs` validates runtime capability tokens
//! (`Avx2FmaToken` / `Avx2FmaF16cToken`), exact slice lengths, block geometry,
//! and output ownership before entering this module. All memory operations use
//! unaligned SIMD loads/stores (`_mm*_loadu_*`, `_mm*_storeu_*`).
#![allow(unsafe_code)]

use crate::act_quant::{
    pack_q8_0_block_scalar, pack_q8_k_block_scalar, validate_pack_geometry, ActivationQuantError,
    PackedQ8KActivations, PackedQ8_0Activations, Q8_0ActBlock, Q8_KActBlock,
    ACT_QUANT_TINY_AMAX_THRESHOLD,
};
use crate::x86_avx2::{f16_bits_to_f32_f16c, hsum256_ps, prefetch_t0};
use crate::{f16_bits_to_f32_scalar, q4_k_scale_and_min};
use std::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_epi32(v: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0x4E>(s));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0xB1>(s));
    _mm_cvtsi128_si32(s)
}

/// Simultaneously reduce four 8-lane `i32` vectors `(v0, v1, v2, v3)` into one
/// 4-lane `__m128i` `[sum(v0), sum(v1), sum(v2), sum(v3)]` in 4 instructions.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum4_epi32_avx2(v0: __m256i, v1: __m256i, v2: __m256i, v3: __m256i) -> __m128i {
    let t0 = _mm256_hadd_epi32(v0, v1);
    let t1 = _mm256_hadd_epi32(v2, v3);
    let t2 = _mm256_hadd_epi32(t0, t1);
    _mm_add_epi32(
        _mm256_castsi256_si128(t2),
        _mm256_extracti128_si256::<1>(t2),
    )
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn load_4_f16_f16c(p0: *const u8, p1: *const u8, p2: *const u8, p3: *const u8) -> __m128 {
    // SAFETY: Caller guarantees 2 readable bytes at each of `p0..p3`.
    unsafe {
        let h0 = u16::from_le_bytes([*p0, *p0.add(1)]) as i16;
        let h1 = u16::from_le_bytes([*p1, *p1.add(1)]) as i16;
        let h2 = u16::from_le_bytes([*p2, *p2.add(1)]) as i16;
        let h3 = u16::from_le_bytes([*p3, *p3.add(1)]) as i16;
        _mm_cvtph_ps(_mm_setr_epi16(h0, h1, h2, h3, 0, 0, 0, 0))
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_4_f16_soft(p0: *const u8, p1: *const u8, p2: *const u8, p3: *const u8) -> __m128 {
    // SAFETY: Caller guarantees 2 readable bytes at each of `p0..p3`.
    unsafe {
        _mm_setr_ps(
            read_f16_soft(p0),
            read_f16_soft(p1),
            read_f16_soft(p2),
            read_f16_soft(p3),
        )
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hmax256_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let m = _mm_max_ps(lo, hi);
    let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    let m = _mm_max_ss(m, _mm_shuffle_ps::<0x55>(m, m));
    _mm_cvtss_f32(m)
}

/// Non-saturating 32-element `u8 * i8 -> 8 x i32` dot product kernel.
/// Requires `u` lanes in `0..=128` and `s` lanes strictly in `-127..=127`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dot_u8_i8_32_vec(u: __m256i, s: __m256i, ones16: __m256i) -> __m256i {
    _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), ones16)
}

/// Exact `sum_{g=0..15} (sc[g] as i8) * bsums[g]` using one `VPMADDWD`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_i16_16(sc_128: __m128i, bsums_256: __m256i) -> i32 {
    let sc_i16 = _mm256_cvtepi8_epi16(sc_128);
    // SAFETY: Caller has AVX2 enabled.
    unsafe { hsum256_epi32(_mm256_madd_epi16(sc_i16, bsums_256)) }
}

/// Scale low 4 `i32` lanes by `s0` and high 4 `i32` lanes by `s1`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn scale_halves_i32(v: __m256i, s0: i32, s1: i32) -> __m256i {
    let sv = _mm256_set_epi32(s1, s1, s1, s1, s0, s0, s0, s0);
    _mm256_mullo_epi32(v, sv)
}

#[inline]
fn unpack_q3_k_scales_i8(sc: &[u8]) -> [i8; 16] {
    let mut out = [0i8; 16];
    for (g, dst) in out.iter_mut().enumerate() {
        let low = (sc[g % 8] >> (4 * (g / 8))) & 15;
        let high = (sc[8 + g % 4] >> (2 * (g / 4))) & 3;
        *dst = (i32::from(low | (high << 4)) - 32) as i8;
    }
    out
}

// ============================================================================
// AVX2 Temporary Activation Packing (Bit-Exact with Scalar Reference)
// ============================================================================

/// Pack 32 FP32 values into `[i8; 32]` (strictly in `[-127, +127]`) and return `sum_q`.
/// Matches `((x[j] * inv_d).round_ties_even() as i32).clamp(-127, 127)` bit-for-bit.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn quantize_32_f32_to_i8_avx2(
    src: *const f32,
    inv_d: __m256,
    lo_c: __m256i,
    hi_c: __m256i,
    dst: *mut i8,
) -> i32 {
    // SAFETY: Caller guarantees 32 readable f32s at `src` and 32 writable i8s at `dst`.
    unsafe {
        let v0 = _mm256_loadu_ps(src);
        let v1 = _mm256_loadu_ps(src.add(8));
        let v2 = _mm256_loadu_ps(src.add(16));
        let v3 = _mm256_loadu_ps(src.add(24));

        let q0 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, inv_d)), lo_c),
            hi_c,
        );
        let q1 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, inv_d)), lo_c),
            hi_c,
        );
        let q2 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, inv_d)), lo_c),
            hi_c,
        );
        let q3 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v3, inv_d)), lo_c),
            hi_c,
        );

        let sum_v = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
        let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q0, q1));
        let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q2, q3));
        let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
        _mm256_storeu_si256(dst.cast::<__m256i>(), packed);
        hsum256_epi32(sum_v)
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pack_q8_0_avx2(
    x: &[f32],
    rows: usize,
    k: usize,
    max_bytes: usize,
) -> Result<PackedQ8_0Activations, ActivationQuantError> {
    let num_blocks = validate_pack_geometry(
        x,
        rows,
        k,
        32,
        max_bytes,
        std::mem::size_of::<Q8_0ActBlock>(),
    )?;
    let blocks_per_row = k / 32;
    let mut blocks = Vec::new();
    blocks.try_reserve_exact(num_blocks).map_err(|_| {
        ActivationQuantError::MemoryBudgetExceeded {
            requested_bytes: num_blocks * std::mem::size_of::<Q8_0ActBlock>(),
            max_bytes,
        }
    })?;

    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffffu32 as i32));
    let exp_mask = _mm256_set1_epi32(0x7f80_0000u32 as i32);
    let lo_c = _mm256_set1_epi32(-127);
    let hi_c = _mm256_set1_epi32(127);

    let x_base = x.as_ptr();
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let start = r * k + b * 32;
            // SAFETY: `start + 32 <= x.len()` verified by `validate_pack_geometry`.
            let (has_nonfinite, amax, sum_x) = unsafe {
                let p = x_base.add(start);
                let v0 = _mm256_loadu_ps(p);
                let v1 = _mm256_loadu_ps(p.add(8));
                let v2 = _mm256_loadu_ps(p.add(16));
                let v3 = _mm256_loadu_ps(p.add(24));

                let nf0 = _mm256_cmpeq_epi32(
                    _mm256_and_si256(_mm256_castps_si256(v0), exp_mask),
                    exp_mask,
                );
                let nf1 = _mm256_cmpeq_epi32(
                    _mm256_and_si256(_mm256_castps_si256(v1), exp_mask),
                    exp_mask,
                );
                let nf2 = _mm256_cmpeq_epi32(
                    _mm256_and_si256(_mm256_castps_si256(v2), exp_mask),
                    exp_mask,
                );
                let nf3 = _mm256_cmpeq_epi32(
                    _mm256_and_si256(_mm256_castps_si256(v3), exp_mask),
                    exp_mask,
                );
                let nf = _mm256_or_si256(_mm256_or_si256(nf0, nf1), _mm256_or_si256(nf2, nf3));
                let has_nf = _mm256_movemask_epi8(nf) != 0;

                let m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
                let m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
                let amax = hmax256_ps(_mm256_max_ps(m01, m23));
                let sum_x = hsum256_ps(_mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3)));
                (has_nf, amax, sum_x)
            };

            if has_nonfinite || amax < ACT_QUANT_TINY_AMAX_THRESHOLD || !sum_x.is_finite() {
                // Delegate exact error reporting / zero / subnormal / sum_x overflow to scalar ref.
                blocks.push(pack_q8_0_block_scalar(&x[start..start + 32], r, b)?);
                continue;
            }

            let d = (f64::from(amax) / 127.0_f64) as f32;
            let inv_d = (127.0_f64 / f64::from(amax)) as f32;
            let mut blk = Q8_0ActBlock {
                d,
                sum_q: 0,
                sum_x,
                qs: [0i8; 32],
            };
            // SAFETY: `start + 32 <= x.len()` and `blk.qs` has 32 bytes.
            blk.sum_q = unsafe {
                quantize_32_f32_to_i8_avx2(
                    x_base.add(start),
                    _mm256_set1_ps(inv_d),
                    lo_c,
                    hi_c,
                    blk.qs.as_mut_ptr(),
                )
            };
            blocks.push(blk);
        }
    }
    Ok(PackedQ8_0Activations::from_checked_parts(rows, k, blocks))
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pack_q8_k_avx2(
    x: &[f32],
    rows: usize,
    k: usize,
    max_bytes: usize,
) -> Result<PackedQ8KActivations, ActivationQuantError> {
    let num_blocks = validate_pack_geometry(
        x,
        rows,
        k,
        256,
        max_bytes,
        std::mem::size_of::<Q8_KActBlock>(),
    )?;
    let blocks_per_row = k / 256;
    let mut blocks = Vec::new();
    blocks.try_reserve_exact(num_blocks).map_err(|_| {
        ActivationQuantError::MemoryBudgetExceeded {
            requested_bytes: num_blocks * std::mem::size_of::<Q8_KActBlock>(),
            max_bytes,
        }
    })?;

    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffffu32 as i32));
    let exp_mask = _mm256_set1_epi32(0x7f80_0000u32 as i32);
    let lo_c = _mm256_set1_epi32(-127);
    let hi_c = _mm256_set1_epi32(127);

    let x_base = x.as_ptr();
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let start = r * k + b * 256;
            // SAFETY: `start + 256 <= x.len()` verified by `validate_pack_geometry`.
            let (has_nonfinite, amax) = unsafe {
                let p = x_base.add(start);
                let mut m = _mm256_setzero_ps();
                let mut nf = _mm256_setzero_si256();
                let mut off = 0usize;
                while off < 256 {
                    let v0 = _mm256_loadu_ps(p.add(off));
                    let v1 = _mm256_loadu_ps(p.add(off + 8));
                    let v2 = _mm256_loadu_ps(p.add(off + 16));
                    let v3 = _mm256_loadu_ps(p.add(off + 24));
                    nf = _mm256_or_si256(
                        nf,
                        _mm256_cmpeq_epi32(
                            _mm256_and_si256(_mm256_castps_si256(v0), exp_mask),
                            exp_mask,
                        ),
                    );
                    nf = _mm256_or_si256(
                        nf,
                        _mm256_cmpeq_epi32(
                            _mm256_and_si256(_mm256_castps_si256(v1), exp_mask),
                            exp_mask,
                        ),
                    );
                    nf = _mm256_or_si256(
                        nf,
                        _mm256_cmpeq_epi32(
                            _mm256_and_si256(_mm256_castps_si256(v2), exp_mask),
                            exp_mask,
                        ),
                    );
                    nf = _mm256_or_si256(
                        nf,
                        _mm256_cmpeq_epi32(
                            _mm256_and_si256(_mm256_castps_si256(v3), exp_mask),
                            exp_mask,
                        ),
                    );
                    let m01 =
                        _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
                    let m23 =
                        _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
                    m = _mm256_max_ps(m, _mm256_max_ps(m01, m23));
                    off += 32;
                }
                (_mm256_movemask_epi8(nf) != 0, hmax256_ps(m))
            };

            if has_nonfinite || amax < ACT_QUANT_TINY_AMAX_THRESHOLD {
                blocks.push(pack_q8_k_block_scalar(&x[start..start + 256], r, b)?);
                continue;
            }

            let d = (f64::from(amax) / 127.0_f64) as f32;
            let inv_d = _mm256_set1_ps((127.0_f64 / f64::from(amax)) as f32);
            let mut blk = Q8_KActBlock {
                d,
                bsums: [0i16; 16],
                qs: [0i8; 256],
            };
            // SAFETY: `start + 256 <= x.len()` and `blk.qs` has 256 bytes.
            unsafe {
                let p = x_base.add(start);
                let dst = blk.qs.as_mut_ptr();
                for pair in 0..8 {
                    let base = pair * 32;
                    let v0 = _mm256_loadu_ps(p.add(base));
                    let v1 = _mm256_loadu_ps(p.add(base + 8));
                    let v2 = _mm256_loadu_ps(p.add(base + 16));
                    let v3 = _mm256_loadu_ps(p.add(base + 24));

                    let q0 = _mm256_min_epi32(
                        _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, inv_d)), lo_c),
                        hi_c,
                    );
                    let q1 = _mm256_min_epi32(
                        _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, inv_d)), lo_c),
                        hi_c,
                    );
                    let q2 = _mm256_min_epi32(
                        _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, inv_d)), lo_c),
                        hi_c,
                    );
                    let q3 = _mm256_min_epi32(
                        _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v3, inv_d)), lo_c),
                        hi_c,
                    );

                    blk.bsums[pair * 2] = hsum256_epi32(_mm256_add_epi32(q0, q1)) as i16;
                    blk.bsums[pair * 2 + 1] = hsum256_epi32(_mm256_add_epi32(q2, q3)) as i16;

                    let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q0, q1));
                    let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q2, q3));
                    let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
                    _mm256_storeu_si256(dst.add(base).cast::<__m256i>(), packed);
                }
            }
            blocks.push(blk);
        }
    }
    Ok(PackedQ8KActivations::from_checked_parts(rows, k, blocks))
}

// ============================================================================
// Per-Block Audited Integer Dot Cores (Used by Matvec, Matmul & Parity Tests)
// ============================================================================

/// Vector `i32` partial sums for one `Q8_0` block (34 bytes).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q8_0_block_vec_avx2(w_blk: *const u8, xq: __m256i, ones16: __m256i) -> __m256i {
    // SAFETY: Caller guarantees 34 readable bytes at `w_blk` and `xq` lanes in `[-127, +127]`.
    let q = unsafe { _mm256_loadu_si256(w_blk.add(2).cast::<__m256i>()) };
    let ax = _mm256_abs_epi8(q);
    let sx = _mm256_sign_epi8(xq, q);
    // SAFETY: `ax` is unsigned `0..=128`, `sx` is signed `-127..=127`; max pairwise sum 32,512 <= 32,767.
    unsafe { dot_u8_i8_32_vec(ax, sx, ones16) }
}

/// Exact integer accumulator for one `Q8_0` block (`34` bytes) against `Q8_0ActBlock`.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn q8_0_block_int_acc_avx2(
    w_blk: *const u8,
    xq: __m256i,
    ones16: __m256i,
) -> i32 {
    // SAFETY: Caller guarantees 34 readable bytes at `w_blk` and AVX2 enabled.
    unsafe { hsum256_epi32(q8_0_block_vec_avx2(w_blk, xq, ones16)) }
}

/// Vector `i32` raw dot for one `Q4_0` block (18 bytes).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q4_0_block_vec_avx2(
    w_blk: *const u8,
    xq: __m256i,
    mask_0f_128: __m128i,
    ones16: __m256i,
) -> __m256i {
    // SAFETY: Caller guarantees 18 readable bytes at `w_blk`.
    let qs128 = unsafe { _mm_loadu_si128(w_blk.add(2).cast::<__m128i>()) };
    let lo = _mm_and_si128(qs128, mask_0f_128);
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(qs128), mask_0f_128);
    let q4 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
    // SAFETY: `q4` in `0..=15`, `xq` in `-127..=127`.
    unsafe { dot_u8_i8_32_vec(q4, xq, ones16) }
}

/// Exact integer accumulator for one `Q4_0` block (`18` bytes) against `Q8_0ActBlock`.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn q4_0_block_int_acc_avx2(
    w_blk: *const u8,
    xq: __m256i,
    sum_q: i32,
    mask_0f_128: __m128i,
    ones16: __m256i,
) -> i32 {
    // SAFETY: Caller guarantees 18 readable bytes at `w_blk`.
    let raw = unsafe { hsum256_epi32(q4_0_block_vec_avx2(w_blk, xq, mask_0f_128, ones16)) };
    raw - (sum_q << 3)
}

/// Vector `i32` raw dot for one `Q4_1` block (20 bytes).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q4_1_block_vec_avx2(
    w_blk: *const u8,
    xq: __m256i,
    mask_0f_128: __m128i,
    ones16: __m256i,
) -> __m256i {
    // SAFETY: Caller guarantees 20 readable bytes at `w_blk`.
    let qs128 = unsafe { _mm_loadu_si128(w_blk.add(4).cast::<__m128i>()) };
    let lo = _mm_and_si128(qs128, mask_0f_128);
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(qs128), mask_0f_128);
    let q4 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
    // SAFETY: `q4` in `0..=15`, `xq` in `-127..=127`.
    unsafe { dot_u8_i8_32_vec(q4, xq, ones16) }
}

/// Exact integer accumulator for one `Q4_1` block (`20` bytes) against `Q8_0ActBlock`.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn q4_1_block_int_acc_avx2(
    w_blk: *const u8,
    xq: __m256i,
    mask_0f_128: __m128i,
    ones16: __m256i,
) -> i32 {
    // SAFETY: Caller guarantees 20 readable bytes at `w_blk`.
    unsafe { hsum256_epi32(q4_1_block_vec_avx2(w_blk, xq, mask_0f_128, ones16)) }
}

/// Unpack 32 5-bit unsigned weights (`0..=31`) from `(qh: u32, qs_ptr: *const u8)` into `__m256i`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn unpack_q5_32_u8_avx2(
    qh: u32,
    qs_ptr: *const u8,
    mask_0f_128: __m128i,
    shuf: __m256i,
    bit_mask: __m256i,
    bit_16: __m256i,
) -> __m256i {
    // SAFETY: Caller guarantees 16 readable bytes at `qs_ptr`.
    let qs128 = unsafe { _mm_loadu_si128(qs_ptr.cast::<__m128i>()) };
    let lo = _mm_and_si128(qs128, mask_0f_128);
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(qs128), mask_0f_128);
    let q_lo4 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
    let qh_b = _mm256_shuffle_epi8(_mm256_set1_epi32(qh as i32), shuf);
    let hb = _mm256_and_si256(
        _mm256_cmpeq_epi8(_mm256_and_si256(qh_b, bit_mask), bit_mask),
        bit_16,
    );
    _mm256_or_si256(q_lo4, hb)
}

/// Vector `i32` raw dot for one `Q5_0` block (22 bytes).
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn q5_0_block_vec_avx2(
    w_blk: *const u8,
    xq: __m256i,
    mask_0f_128: __m128i,
    shuf: __m256i,
    bit_mask: __m256i,
    bit_16: __m256i,
    ones16: __m256i,
) -> __m256i {
    // SAFETY: Caller guarantees 22 readable bytes at `w_blk`.
    let q5 = unsafe {
        let qh = u32::from_le_bytes([*w_blk.add(2), *w_blk.add(3), *w_blk.add(4), *w_blk.add(5)]);
        unpack_q5_32_u8_avx2(qh, w_blk.add(6), mask_0f_128, shuf, bit_mask, bit_16)
    };
    // SAFETY: `q5` in `0..=31`, `xq` in `-127..=127`.
    unsafe { dot_u8_i8_32_vec(q5, xq, ones16) }
}

/// Exact integer accumulator for one `Q5_0` block (`22` bytes) against `Q8_0ActBlock`.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn q5_0_block_int_acc_avx2(
    w_blk: *const u8,
    xq: __m256i,
    sum_q: i32,
    mask_0f_128: __m128i,
    shuf: __m256i,
    bit_mask: __m256i,
    bit_16: __m256i,
    ones16: __m256i,
) -> i32 {
    // SAFETY: Caller guarantees 22 readable bytes at `w_blk`.
    let raw = unsafe {
        hsum256_epi32(q5_0_block_vec_avx2(
            w_blk,
            xq,
            mask_0f_128,
            shuf,
            bit_mask,
            bit_16,
            ones16,
        ))
    };
    raw - (sum_q << 4)
}

/// Vector `i32` raw dot for one `Q5_1` block (24 bytes).
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn q5_1_block_vec_avx2(
    w_blk: *const u8,
    xq: __m256i,
    mask_0f_128: __m128i,
    shuf: __m256i,
    bit_mask: __m256i,
    bit_16: __m256i,
    ones16: __m256i,
) -> __m256i {
    // SAFETY: Caller guarantees 24 readable bytes at `w_blk`.
    let q5 = unsafe {
        let qh = u32::from_le_bytes([*w_blk.add(4), *w_blk.add(5), *w_blk.add(6), *w_blk.add(7)]);
        unpack_q5_32_u8_avx2(qh, w_blk.add(8), mask_0f_128, shuf, bit_mask, bit_16)
    };
    // SAFETY: `q5` in `0..=31`, `xq` in `-127..=127`.
    unsafe { dot_u8_i8_32_vec(q5, xq, ones16) }
}

/// Exact integer accumulator for one `Q5_1` block (`24` bytes) against `Q8_0ActBlock`.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn q5_1_block_int_acc_avx2(
    w_blk: *const u8,
    xq: __m256i,
    mask_0f_128: __m128i,
    shuf: __m256i,
    bit_mask: __m256i,
    bit_16: __m256i,
    ones16: __m256i,
) -> i32 {
    // SAFETY: Caller guarantees 24 readable bytes at `w_blk`.
    unsafe {
        hsum256_epi32(q5_1_block_vec_avx2(
            w_blk,
            xq,
            mask_0f_128,
            shuf,
            bit_mask,
            bit_16,
            ones16,
        ))
    }
}

/// Exact integer accumulators `(pos_acc, min_acc)` for one `Q4_K` block (`144` bytes).
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn q4_k_block_int_acc_avx2(
    w_blk: *const u8,
    act: &Q8_KActBlock,
    mask_0f: __m256i,
    ones16: __m256i,
) -> (i32, i32) {
    // SAFETY: Caller guarantees 144 readable bytes at `w_blk`.
    let (sc, qs_base) = unsafe { (std::slice::from_raw_parts(w_blk.add(4), 12), w_blk.add(16)) };
    let x_ptr = act.qs.as_ptr();
    let mut pos_vec = _mm256_setzero_si256();
    let mut min_acc = 0i32;

    for pair in 0..4 {
        let g0 = 2 * pair;
        let g1 = g0 + 1;
        let (s0, m0) = q4_k_scale_and_min(sc, g0);
        let (s1, m1) = q4_k_scale_and_min(sc, g1);
        min_acc += i32::from(m0)
            * (i32::from(act.bsums[2 * g0]) + i32::from(act.bsums[2 * g0 + 1]))
            + i32::from(m1) * (i32::from(act.bsums[2 * g1]) + i32::from(act.bsums[2 * g1 + 1]));
        // SAFETY: `pair * 32 + 32 <= 128` and `g1 * 32 + 32 <= 256`.
        unsafe {
            let qb = _mm256_loadu_si256(qs_base.add(pair * 32).cast::<__m256i>());
            let q0 = _mm256_and_si256(qb, mask_0f);
            let q1 = _mm256_and_si256(_mm256_srli_epi16::<4>(qb), mask_0f);
            let x0 = _mm256_loadu_si256(x_ptr.add(g0 * 32).cast::<__m256i>());
            let x1 = _mm256_loadu_si256(x_ptr.add(g1 * 32).cast::<__m256i>());
            let d0 = dot_u8_i8_32_vec(q0, x0, ones16);
            let d1 = dot_u8_i8_32_vec(q1, x1, ones16);
            pos_vec = _mm256_add_epi32(
                pos_vec,
                _mm256_mullo_epi32(d0, _mm256_set1_epi32(i32::from(s0))),
            );
            pos_vec = _mm256_add_epi32(
                pos_vec,
                _mm256_mullo_epi32(d1, _mm256_set1_epi32(i32::from(s1))),
            );
        }
    }
    // SAFETY: AVX2 enabled.
    (unsafe { hsum256_epi32(pos_vec) }, min_acc)
}

/// Exact integer accumulators `(pos_acc, min_acc)` for one `Q5_K` block (`176` bytes).
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn q5_k_block_int_acc_avx2(
    w_blk: *const u8,
    act: &Q8_KActBlock,
    mask_0f: __m256i,
    bit_16: __m256i,
    ones16: __m256i,
) -> (i32, i32) {
    // SAFETY: Caller guarantees 176 readable bytes at `w_blk`.
    let (sc, qh, qs_base) = unsafe {
        (
            std::slice::from_raw_parts(w_blk.add(4), 12),
            _mm256_loadu_si256(w_blk.add(16).cast::<__m256i>()),
            w_blk.add(48),
        )
    };
    let x_ptr = act.qs.as_ptr();
    let mut pos_vec = _mm256_setzero_si256();
    let mut min_acc = 0i32;

    for pair in 0..4 {
        let g0 = 2 * pair;
        let g1 = g0 + 1;
        let (s0, m0) = q4_k_scale_and_min(sc, g0);
        let (s1, m1) = q4_k_scale_and_min(sc, g1);
        min_acc += i32::from(m0)
            * (i32::from(act.bsums[2 * g0]) + i32::from(act.bsums[2 * g0 + 1]))
            + i32::from(m1) * (i32::from(act.bsums[2 * g1]) + i32::from(act.bsums[2 * g1 + 1]));
        let bm0 = _mm256_set1_epi8((1u8 << g0) as i8);
        let bm1 = _mm256_set1_epi8((1u8 << g1) as i8);
        // SAFETY: `pair * 32 + 32 <= 128` and `g1 * 32 + 32 <= 256`.
        unsafe {
            let qb = _mm256_loadu_si256(qs_base.add(pair * 32).cast::<__m256i>());
            let hb0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bm0), bm0), bit_16);
            let hb1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bm1), bm1), bit_16);
            let q0 = _mm256_or_si256(_mm256_and_si256(qb, mask_0f), hb0);
            let q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(qb), mask_0f), hb1);
            let x0 = _mm256_loadu_si256(x_ptr.add(g0 * 32).cast::<__m256i>());
            let x1 = _mm256_loadu_si256(x_ptr.add(g1 * 32).cast::<__m256i>());
            let d0 = dot_u8_i8_32_vec(q0, x0, ones16);
            let d1 = dot_u8_i8_32_vec(q1, x1, ones16);
            pos_vec = _mm256_add_epi32(
                pos_vec,
                _mm256_mullo_epi32(d0, _mm256_set1_epi32(i32::from(s0))),
            );
            pos_vec = _mm256_add_epi32(
                pos_vec,
                _mm256_mullo_epi32(d1, _mm256_set1_epi32(i32::from(s1))),
            );
        }
    }
    // SAFETY: AVX2 enabled.
    (unsafe { hsum256_epi32(pos_vec) }, min_acc)
}

/// Exact integer accumulator for one `Q6_K` block (`210` bytes).
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn q6_k_block_int_acc_avx2(
    w_blk: *const u8,
    act: &Q8_KActBlock,
    mask_0f: __m256i,
    mask_03: __m256i,
    mask_0c: __m256i,
    mask_30: __m256i,
    ones16: __m256i,
) -> i32 {
    // SAFETY: Caller guarantees 210 readable bytes at `w_blk` and 256 bytes at `act.qs`.
    let (sc, sc_128, bsums_256) = unsafe {
        (
            std::slice::from_raw_parts(w_blk.add(192), 16),
            _mm_loadu_si128(w_blk.add(192).cast::<__m128i>()),
            _mm256_loadu_si256(act.bsums.as_ptr().cast::<__m256i>()),
        )
    };
    let x_ptr = act.qs.as_ptr();
    let mut raw_vec = _mm256_setzero_si256();

    for half in 0..2 {
        let sc_base = half * 8;
        let x_base = half * 128;
        // SAFETY: `half * 64 + 64 <= 128`, `half * 32 + 32 <= 64`, `x_base + 128 <= 256`.
        unsafe {
            let ql0 = _mm256_loadu_si256(w_blk.add(half * 64).cast::<__m256i>());
            let ql1 = _mm256_loadu_si256(w_blk.add(half * 64 + 32).cast::<__m256i>());
            let qh = _mm256_loadu_si256(w_blk.add(128 + half * 32).cast::<__m256i>());

            let q0 = _mm256_or_si256(
                _mm256_and_si256(ql0, mask_0f),
                _mm256_slli_epi16::<4>(_mm256_and_si256(qh, mask_03)),
            );
            let q1 = _mm256_or_si256(
                _mm256_and_si256(ql1, mask_0f),
                _mm256_slli_epi16::<2>(_mm256_and_si256(qh, mask_0c)),
            );
            let q2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_0f),
                _mm256_and_si256(qh, mask_30),
            );
            let q3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_0f),
                _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_30),
            );

            let d0 = dot_u8_i8_32_vec(
                q0,
                _mm256_loadu_si256(x_ptr.add(x_base).cast::<__m256i>()),
                ones16,
            );
            let d1 = dot_u8_i8_32_vec(
                q1,
                _mm256_loadu_si256(x_ptr.add(x_base + 32).cast::<__m256i>()),
                ones16,
            );
            let d2 = dot_u8_i8_32_vec(
                q2,
                _mm256_loadu_si256(x_ptr.add(x_base + 64).cast::<__m256i>()),
                ones16,
            );
            let d3 = dot_u8_i8_32_vec(
                q3,
                _mm256_loadu_si256(x_ptr.add(x_base + 96).cast::<__m256i>()),
                ones16,
            );

            raw_vec = _mm256_add_epi32(
                raw_vec,
                scale_halves_i32(
                    d0,
                    i32::from(sc[sc_base] as i8),
                    i32::from(sc[sc_base + 1] as i8),
                ),
            );
            raw_vec = _mm256_add_epi32(
                raw_vec,
                scale_halves_i32(
                    d1,
                    i32::from(sc[sc_base + 2] as i8),
                    i32::from(sc[sc_base + 3] as i8),
                ),
            );
            raw_vec = _mm256_add_epi32(
                raw_vec,
                scale_halves_i32(
                    d2,
                    i32::from(sc[sc_base + 4] as i8),
                    i32::from(sc[sc_base + 5] as i8),
                ),
            );
            raw_vec = _mm256_add_epi32(
                raw_vec,
                scale_halves_i32(
                    d3,
                    i32::from(sc[sc_base + 6] as i8),
                    i32::from(sc[sc_base + 7] as i8),
                ),
            );
        }
    }
    // SAFETY: AVX2 enabled.
    unsafe { hsum256_epi32(raw_vec) - (dot_i8_i16_16(sc_128, bsums_256) << 5) }
}

/// Exact integer accumulators `(pos_acc, min_acc)` for one `Q2_K` block (`84` bytes).
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn q2_k_block_int_acc_avx2(
    w_blk: *const u8,
    act: &Q8_KActBlock,
    mask_03: __m256i,
    ones16: __m256i,
) -> (i32, i32) {
    // SAFETY: Caller guarantees 84 readable bytes at `w_blk`.
    let (sc, qs_base, bsums_256) = unsafe {
        (
            std::slice::from_raw_parts(w_blk, 16),
            w_blk.add(16),
            _mm256_loadu_si256(act.bsums.as_ptr().cast::<__m256i>()),
        )
    };
    let x_ptr = act.qs.as_ptr();
    // Min weights are `sc[g] >> 4` (in `0..=15`, non-negative i8).
    // SAFETY: Caller guarantees 84 readable bytes at `w_blk` (first 16 bytes are `scales`).
    let min_128 = unsafe {
        let sc128 = _mm_loadu_si128(w_blk.cast::<__m128i>());
        _mm_and_si128(_mm_srli_epi16::<4>(sc128), _mm_set1_epi8(0x0f))
    };
    // SAFETY: Caller has AVX2 enabled.
    let min_acc = unsafe { dot_i8_i16_16(min_128, bsums_256) };

    let mut pos_vec = _mm256_setzero_si256();
    for half in 0..2 {
        let sc_base = half * 8;
        let x_base = half * 128;
        // SAFETY: `half * 32 + 32 <= 64` and `x_base + 128 <= 256`.
        unsafe {
            let qs32 = _mm256_loadu_si256(qs_base.add(half * 32).cast::<__m256i>());
            let q0 = _mm256_and_si256(qs32, mask_03);
            let q1 = _mm256_and_si256(_mm256_srli_epi16::<2>(qs32), mask_03);
            let q2 = _mm256_and_si256(_mm256_srli_epi16::<4>(qs32), mask_03);
            let q3 = _mm256_and_si256(_mm256_srli_epi16::<6>(qs32), mask_03);

            let d0 = dot_u8_i8_32_vec(
                q0,
                _mm256_loadu_si256(x_ptr.add(x_base).cast::<__m256i>()),
                ones16,
            );
            let d1 = dot_u8_i8_32_vec(
                q1,
                _mm256_loadu_si256(x_ptr.add(x_base + 32).cast::<__m256i>()),
                ones16,
            );
            let d2 = dot_u8_i8_32_vec(
                q2,
                _mm256_loadu_si256(x_ptr.add(x_base + 64).cast::<__m256i>()),
                ones16,
            );
            let d3 = dot_u8_i8_32_vec(
                q3,
                _mm256_loadu_si256(x_ptr.add(x_base + 96).cast::<__m256i>()),
                ones16,
            );

            pos_vec = _mm256_add_epi32(
                pos_vec,
                scale_halves_i32(
                    d0,
                    i32::from(sc[sc_base] & 15),
                    i32::from(sc[sc_base + 1] & 15),
                ),
            );
            pos_vec = _mm256_add_epi32(
                pos_vec,
                scale_halves_i32(
                    d1,
                    i32::from(sc[sc_base + 2] & 15),
                    i32::from(sc[sc_base + 3] & 15),
                ),
            );
            pos_vec = _mm256_add_epi32(
                pos_vec,
                scale_halves_i32(
                    d2,
                    i32::from(sc[sc_base + 4] & 15),
                    i32::from(sc[sc_base + 5] & 15),
                ),
            );
            pos_vec = _mm256_add_epi32(
                pos_vec,
                scale_halves_i32(
                    d3,
                    i32::from(sc[sc_base + 6] & 15),
                    i32::from(sc[sc_base + 7] & 15),
                ),
            );
        }
    }
    // SAFETY: AVX2 enabled.
    (unsafe { hsum256_epi32(pos_vec) }, min_acc)
}

/// Exact integer accumulator for one `Q3_K` block (`110` bytes).
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn q3_k_block_int_acc_avx2(
    w_blk: *const u8,
    act: &Q8_KActBlock,
    mask_03: __m256i,
    bit_4: __m256i,
    ones16: __m256i,
) -> i32 {
    // SAFETY: Caller guarantees 110 readable bytes at `w_blk`.
    let (hm, qs_base, sc_raw, bsums_256) = unsafe {
        (
            _mm256_loadu_si256(w_blk.cast::<__m256i>()),
            w_blk.add(32),
            std::slice::from_raw_parts(w_blk.add(96), 12),
            _mm256_loadu_si256(act.bsums.as_ptr().cast::<__m256i>()),
        )
    };
    let sc_i8 = unpack_q3_k_scales_i8(sc_raw);
    // SAFETY: `sc_i8` has 16 bytes; caller has AVX2 enabled.
    let sc_128 = unsafe { _mm_loadu_si128(sc_i8.as_ptr().cast::<__m128i>()) };
    // SAFETY: Caller has AVX2 enabled.
    let bsum_sc = unsafe { dot_i8_i16_16(sc_128, bsums_256) };

    let x_ptr = act.qs.as_ptr();
    let mut raw_vec = _mm256_setzero_si256();
    for half in 0..2 {
        let g_base = half * 8;
        let x_base = half * 128;
        let m0 = _mm256_set1_epi8((1u8 << (half * 4)) as i8);
        let m1 = _mm256_set1_epi8((1u8 << (half * 4 + 1)) as i8);
        let m2 = _mm256_set1_epi8((1u8 << (half * 4 + 2)) as i8);
        let m3 = _mm256_set1_epi8((1u8 << (half * 4 + 3)) as i8);
        // SAFETY: `half * 32 + 32 <= 64` and `x_base + 128 <= 256`.
        unsafe {
            let qs32 = _mm256_loadu_si256(qs_base.add(half * 32).cast::<__m256i>());
            let hb0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m0), m0), bit_4);
            let hb1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m1), m1), bit_4);
            let hb2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m2), m2), bit_4);
            let hb3 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m3), m3), bit_4);

            let q0 = _mm256_or_si256(_mm256_and_si256(qs32, mask_03), hb0);
            let q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<2>(qs32), mask_03), hb1);
            let q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(qs32), mask_03), hb2);
            let q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<6>(qs32), mask_03), hb3);

            let d0 = dot_u8_i8_32_vec(
                q0,
                _mm256_loadu_si256(x_ptr.add(x_base).cast::<__m256i>()),
                ones16,
            );
            let d1 = dot_u8_i8_32_vec(
                q1,
                _mm256_loadu_si256(x_ptr.add(x_base + 32).cast::<__m256i>()),
                ones16,
            );
            let d2 = dot_u8_i8_32_vec(
                q2,
                _mm256_loadu_si256(x_ptr.add(x_base + 64).cast::<__m256i>()),
                ones16,
            );
            let d3 = dot_u8_i8_32_vec(
                q3,
                _mm256_loadu_si256(x_ptr.add(x_base + 96).cast::<__m256i>()),
                ones16,
            );

            raw_vec = _mm256_add_epi32(
                raw_vec,
                scale_halves_i32(d0, i32::from(sc_i8[g_base]), i32::from(sc_i8[g_base + 1])),
            );
            raw_vec = _mm256_add_epi32(
                raw_vec,
                scale_halves_i32(
                    d1,
                    i32::from(sc_i8[g_base + 2]),
                    i32::from(sc_i8[g_base + 3]),
                ),
            );
            raw_vec = _mm256_add_epi32(
                raw_vec,
                scale_halves_i32(
                    d2,
                    i32::from(sc_i8[g_base + 4]),
                    i32::from(sc_i8[g_base + 5]),
                ),
            );
            raw_vec = _mm256_add_epi32(
                raw_vec,
                scale_halves_i32(
                    d3,
                    i32::from(sc_i8[g_base + 6]),
                    i32::from(sc_i8[g_base + 7]),
                ),
            );
        }
    }
    // SAFETY: AVX2 enabled.
    unsafe { hsum256_epi32(raw_vec) - (bsum_sc << 2) }
}

// ============================================================================
// Fused NR = 4 Integer SIMD Matvec Kernels (All 10 RIF 1.1 Block Encodings)
// ============================================================================

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn read_f16_f16c(p: *const u8) -> f32 {
    // SAFETY: Caller guarantees 2 readable bytes at `p`.
    unsafe { f16_bits_to_f32_f16c(u16::from_le_bytes([*p, *p.add(1)])) }
}

#[inline]
unsafe fn read_f16_soft(p: *const u8) -> f32 {
    // SAFETY: Caller guarantees 2 readable bytes at `p`.
    unsafe { f16_bits_to_f32_scalar(u16::from_le_bytes([*p, *p.add(1)])) }
}

macro_rules! impl_legacy_intdot_matvec {
    ($fn_name:ident, $fn_f16c:ident, $blk_bytes:expr, $has_min:expr, $sub_shift:expr, $vec_expr:expr) => {
        #[target_feature(enable = "avx2,fma")]
        pub(crate) unsafe fn $fn_name(
            w_bytes: &[u8],
            act: &PackedQ8_0Activations,
            out: &mut [f32],
        ) {
            let n = out.len();
            let nb = act.blocks_per_row();
            let row_bytes = nb * $blk_bytes;
            let w_base = w_bytes.as_ptr();
            let ab = act.row_blocks(0);
            let mask_0f_128 = _mm_set1_epi8(0x0f);
            let ones16 = _mm256_set1_epi16(1);
            let shuf = _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3,
                3, 3, 3, 3,
            );
            let bit_mask = _mm256_setr_epi8(
                1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
                -128, 1, 2, 4, 8, 16, 32, 64, -128,
            );
            let bit_16 = _mm256_set1_epi8(16);
            let _ = (mask_0f_128, shuf, bit_mask, bit_16);

            let mut r = 0usize;
            while r + 4 <= n {
                // SAFETY: `r + 3 < n`, `w_bytes.len() == n * row_bytes`.
                let (p0, p1, p2, p3) = unsafe {
                    (
                        w_base.add(r * row_bytes),
                        w_base.add((r + 1) * row_bytes),
                        w_base.add((r + 2) * row_bytes),
                        w_base.add((r + 3) * row_bytes),
                    )
                };
                let mut acc4 = _mm_setzero_ps();
                for (blk, xblk) in ab.iter().enumerate() {
                    let boff = blk * $blk_bytes;
                    // SAFETY: `blk < nb`, `boff + $blk_bytes <= row_bytes`.
                    unsafe {
                        if blk + 4 < nb {
                            let pf = (blk + 4) * $blk_bytes;
                            prefetch_t0(p0.add(pf));
                            prefetch_t0(p1.add(pf));
                            prefetch_t0(p2.add(pf));
                            prefetch_t0(p3.add(pf));
                        }
                        let xq = _mm256_loadu_si256(xblk.qs.as_ptr().cast::<__m256i>());
                        let (b0, b1, b2, b3) =
                            (p0.add(boff), p1.add(boff), p2.add(boff), p3.add(boff));
                        let v0 = ($vec_expr)(b0, xq, mask_0f_128, shuf, bit_mask, bit_16, ones16);
                        let v1 = ($vec_expr)(b1, xq, mask_0f_128, shuf, bit_mask, bit_16, ones16);
                        let v2 = ($vec_expr)(b2, xq, mask_0f_128, shuf, bit_mask, bit_16, ones16);
                        let v3 = ($vec_expr)(b3, xq, mask_0f_128, shuf, bit_mask, bit_16, ones16);
                        let mut sums4 = hsum4_epi32_avx2(v0, v1, v2, v3);
                        if $sub_shift > 0 {
                            sums4 = _mm_sub_epi32(sums4, _mm_set1_epi32(xblk.sum_q << $sub_shift));
                        }
                        let d4 = _mm_mul_ps(load_4_f16_soft(b0, b1, b2, b3), _mm_set1_ps(xblk.d));
                        if $has_min {
                            let m4 = load_4_f16_soft(b0.add(2), b1.add(2), b2.add(2), b3.add(2));
                            acc4 = _mm_fmadd_ps(
                                _mm_cvtepi32_ps(sums4),
                                d4,
                                _mm_fmadd_ps(m4, _mm_set1_ps(xblk.sum_x), acc4),
                            );
                        } else {
                            acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), d4, acc4);
                        }
                    }
                }
                // SAFETY: `r + 4 <= n`.
                unsafe { _mm_storeu_ps(out.as_mut_ptr().add(r), acc4) };
                r += 4;
            }
            while r < n {
                // SAFETY: `r < n`.
                let p0 = unsafe { w_base.add(r * row_bytes) };
                let mut s0 = 0.0f32;
                for (blk, xblk) in ab.iter().enumerate() {
                    let boff = blk * $blk_bytes;
                    // SAFETY: `blk < nb`.
                    unsafe {
                        let xq = _mm256_loadu_si256(xblk.qs.as_ptr().cast::<__m256i>());
                        let b0 = p0.add(boff);
                        let mut a0 = hsum256_epi32(($vec_expr)(
                            b0,
                            xq,
                            mask_0f_128,
                            shuf,
                            bit_mask,
                            bit_16,
                            ones16,
                        ));
                        if $sub_shift > 0 {
                            a0 -= xblk.sum_q << $sub_shift;
                        }
                        let d0 = read_f16_soft(b0) * xblk.d;
                        if $has_min {
                            s0 = (a0 as f32)
                                .mul_add(d0, read_f16_soft(b0.add(2)).mul_add(xblk.sum_x, s0));
                        } else {
                            s0 = (a0 as f32).mul_add(d0, s0);
                        }
                    }
                }
                out[r] = s0;
                r += 1;
            }
        }

        #[target_feature(enable = "avx2,fma,f16c")]
        pub(crate) unsafe fn $fn_f16c(
            w_bytes: &[u8],
            act: &PackedQ8_0Activations,
            out: &mut [f32],
        ) {
            let n = out.len();
            let nb = act.blocks_per_row();
            let row_bytes = nb * $blk_bytes;
            let w_base = w_bytes.as_ptr();
            let ab = act.row_blocks(0);
            let mask_0f_128 = _mm_set1_epi8(0x0f);
            let ones16 = _mm256_set1_epi16(1);
            let shuf = _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3,
                3, 3, 3, 3,
            );
            let bit_mask = _mm256_setr_epi8(
                1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
                -128, 1, 2, 4, 8, 16, 32, 64, -128,
            );
            let bit_16 = _mm256_set1_epi8(16);
            let _ = (mask_0f_128, shuf, bit_mask, bit_16);

            let mut r = 0usize;
            while r + 4 <= n {
                // SAFETY: `r + 3 < n`, `w_bytes.len() == n * row_bytes`.
                let (p0, p1, p2, p3) = unsafe {
                    (
                        w_base.add(r * row_bytes),
                        w_base.add((r + 1) * row_bytes),
                        w_base.add((r + 2) * row_bytes),
                        w_base.add((r + 3) * row_bytes),
                    )
                };
                let mut acc4 = _mm_setzero_ps();
                for (blk, xblk) in ab.iter().enumerate() {
                    let boff = blk * $blk_bytes;
                    // SAFETY: `blk < nb`.
                    unsafe {
                        if blk + 4 < nb {
                            let pf = (blk + 4) * $blk_bytes;
                            prefetch_t0(p0.add(pf));
                            prefetch_t0(p1.add(pf));
                            prefetch_t0(p2.add(pf));
                            prefetch_t0(p3.add(pf));
                        }
                        let xq = _mm256_loadu_si256(xblk.qs.as_ptr().cast::<__m256i>());
                        let (b0, b1, b2, b3) =
                            (p0.add(boff), p1.add(boff), p2.add(boff), p3.add(boff));
                        let v0 = ($vec_expr)(b0, xq, mask_0f_128, shuf, bit_mask, bit_16, ones16);
                        let v1 = ($vec_expr)(b1, xq, mask_0f_128, shuf, bit_mask, bit_16, ones16);
                        let v2 = ($vec_expr)(b2, xq, mask_0f_128, shuf, bit_mask, bit_16, ones16);
                        let v3 = ($vec_expr)(b3, xq, mask_0f_128, shuf, bit_mask, bit_16, ones16);
                        let mut sums4 = hsum4_epi32_avx2(v0, v1, v2, v3);
                        if $sub_shift > 0 {
                            sums4 = _mm_sub_epi32(sums4, _mm_set1_epi32(xblk.sum_q << $sub_shift));
                        }
                        let d4 = _mm_mul_ps(load_4_f16_f16c(b0, b1, b2, b3), _mm_set1_ps(xblk.d));
                        if $has_min {
                            let m4 = load_4_f16_f16c(b0.add(2), b1.add(2), b2.add(2), b3.add(2));
                            acc4 = _mm_fmadd_ps(
                                _mm_cvtepi32_ps(sums4),
                                d4,
                                _mm_fmadd_ps(m4, _mm_set1_ps(xblk.sum_x), acc4),
                            );
                        } else {
                            acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), d4, acc4);
                        }
                    }
                }
                // SAFETY: `r + 4 <= n`.
                unsafe { _mm_storeu_ps(out.as_mut_ptr().add(r), acc4) };
                r += 4;
            }
            while r < n {
                // SAFETY: `r < n`.
                let p0 = unsafe { w_base.add(r * row_bytes) };
                let mut s0 = 0.0f32;
                for (blk, xblk) in ab.iter().enumerate() {
                    let boff = blk * $blk_bytes;
                    // SAFETY: `blk < nb`.
                    unsafe {
                        let xq = _mm256_loadu_si256(xblk.qs.as_ptr().cast::<__m256i>());
                        let b0 = p0.add(boff);
                        let mut a0 = hsum256_epi32(($vec_expr)(
                            b0,
                            xq,
                            mask_0f_128,
                            shuf,
                            bit_mask,
                            bit_16,
                            ones16,
                        ));
                        if $sub_shift > 0 {
                            a0 -= xblk.sum_q << $sub_shift;
                        }
                        let d0 = read_f16_f16c(b0) * xblk.d;
                        if $has_min {
                            s0 = (a0 as f32)
                                .mul_add(d0, read_f16_f16c(b0.add(2)).mul_add(xblk.sum_x, s0));
                        } else {
                            s0 = (a0 as f32).mul_add(d0, s0);
                        }
                    }
                }
                out[r] = s0;
                r += 1;
            }
        }
    };
}

impl_legacy_intdot_matvec!(
    matvec_q8_0_intdot_avx2,
    matvec_q8_0_intdot_f16c_avx2,
    34,
    false,
    0,
    |b, xq, _m, _sh, _bm, _b16, o16| q8_0_block_vec_avx2(b, xq, o16)
);
impl_legacy_intdot_matvec!(
    matvec_q4_0_intdot_avx2,
    matvec_q4_0_intdot_f16c_avx2,
    18,
    false,
    3,
    |b, xq, m, _sh, _bm, _b16, o16| q4_0_block_vec_avx2(b, xq, m, o16)
);
impl_legacy_intdot_matvec!(
    matvec_q4_1_intdot_avx2,
    matvec_q4_1_intdot_f16c_avx2,
    20,
    true,
    0,
    |b, xq, m, _sh, _bm, _b16, o16| q4_1_block_vec_avx2(b, xq, m, o16)
);
impl_legacy_intdot_matvec!(
    matvec_q5_0_intdot_avx2,
    matvec_q5_0_intdot_f16c_avx2,
    22,
    false,
    4,
    |b, xq, m, sh, bm, b16, o16| q5_0_block_vec_avx2(b, xq, m, sh, bm, b16, o16)
);
impl_legacy_intdot_matvec!(
    matvec_q5_1_intdot_avx2,
    matvec_q5_1_intdot_f16c_avx2,
    24,
    true,
    0,
    |b, xq, m, sh, bm, b16, o16| q5_1_block_vec_avx2(b, xq, m, sh, bm, b16, o16)
);

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_q4_k_intdot_avx2(
    w_bytes: &[u8],
    act: &PackedQ8KActivations,
    out: &mut [f32],
) {
    let n = out.len();
    let nb = act.blocks_per_row();
    let row_bytes = nb * 144;
    let w_base = w_bytes.as_ptr();
    let ab = act.row_blocks(0);
    let mask_0f = _mm256_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);

    let mut r = 0usize;
    while r + 4 <= n {
        // SAFETY: `r + 3 < n`, `w_bytes.len() == n * row_bytes`.
        let (p0, p1, p2, p3) = unsafe {
            (
                w_base.add(r * row_bytes),
                w_base.add((r + 1) * row_bytes),
                w_base.add((r + 2) * row_bytes),
                w_base.add((r + 3) * row_bytes),
            )
        };
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (blk, xblk) in ab.iter().enumerate() {
            let boff = blk * 144;
            // SAFETY: `blk < nb`.
            unsafe {
                if blk + 2 < nb {
                    let pf = (blk + 2) * 144;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                let xd = xblk.d;
                let (b0, b1, b2, b3) = (p0.add(boff), p1.add(boff), p2.add(boff), p3.add(boff));
                let (pos0, min0) = q4_k_block_int_acc_avx2(b0, xblk, mask_0f, ones16);
                let (pos1, min1) = q4_k_block_int_acc_avx2(b1, xblk, mask_0f, ones16);
                let (pos2, min2) = q4_k_block_int_acc_avx2(b2, xblk, mask_0f, ones16);
                let (pos3, min3) = q4_k_block_int_acc_avx2(b3, xblk, mask_0f, ones16);
                s0 += (read_f16_soft(b0) * xd) * (pos0 as f32)
                    - (read_f16_soft(b0.add(2)) * xd) * (min0 as f32);
                s1 += (read_f16_soft(b1) * xd) * (pos1 as f32)
                    - (read_f16_soft(b1.add(2)) * xd) * (min1 as f32);
                s2 += (read_f16_soft(b2) * xd) * (pos2 as f32)
                    - (read_f16_soft(b2.add(2)) * xd) * (min2 as f32);
                s3 += (read_f16_soft(b3) * xd) * (pos3 as f32)
                    - (read_f16_soft(b3.add(2)) * xd) * (min3 as f32);
            }
        }
        out[r] = s0;
        out[r + 1] = s1;
        out[r + 2] = s2;
        out[r + 3] = s3;
        r += 4;
    }
    while r < n {
        // SAFETY: `r < n`.
        let p0 = unsafe { w_base.add(r * row_bytes) };
        let mut s0 = 0.0f32;
        for (blk, xblk) in ab.iter().enumerate() {
            // SAFETY: `blk < nb`.
            unsafe {
                let b0 = p0.add(blk * 144);
                let (pos0, min0) = q4_k_block_int_acc_avx2(b0, xblk, mask_0f, ones16);
                s0 += (read_f16_soft(b0) * xblk.d) * (pos0 as f32)
                    - (read_f16_soft(b0.add(2)) * xblk.d) * (min0 as f32);
            }
        }
        out[r] = s0;
        r += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_q5_k_intdot_avx2(
    w_bytes: &[u8],
    act: &PackedQ8KActivations,
    out: &mut [f32],
) {
    let n = out.len();
    let nb = act.blocks_per_row();
    let row_bytes = nb * 176;
    let w_base = w_bytes.as_ptr();
    let ab = act.row_blocks(0);
    let mask_0f = _mm256_set1_epi8(0x0f);
    let bit_16 = _mm256_set1_epi8(16);
    let ones16 = _mm256_set1_epi16(1);

    let mut r = 0usize;
    while r + 4 <= n {
        // SAFETY: `r + 3 < n`.
        let (p0, p1, p2, p3) = unsafe {
            (
                w_base.add(r * row_bytes),
                w_base.add((r + 1) * row_bytes),
                w_base.add((r + 2) * row_bytes),
                w_base.add((r + 3) * row_bytes),
            )
        };
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (blk, xblk) in ab.iter().enumerate() {
            let boff = blk * 176;
            // SAFETY: `blk < nb`.
            unsafe {
                if blk + 2 < nb {
                    let pf = (blk + 2) * 176;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                let xd = xblk.d;
                let (b0, b1, b2, b3) = (p0.add(boff), p1.add(boff), p2.add(boff), p3.add(boff));
                let (pos0, min0) = q5_k_block_int_acc_avx2(b0, xblk, mask_0f, bit_16, ones16);
                let (pos1, min1) = q5_k_block_int_acc_avx2(b1, xblk, mask_0f, bit_16, ones16);
                let (pos2, min2) = q5_k_block_int_acc_avx2(b2, xblk, mask_0f, bit_16, ones16);
                let (pos3, min3) = q5_k_block_int_acc_avx2(b3, xblk, mask_0f, bit_16, ones16);
                s0 += (read_f16_soft(b0) * xd) * (pos0 as f32)
                    - (read_f16_soft(b0.add(2)) * xd) * (min0 as f32);
                s1 += (read_f16_soft(b1) * xd) * (pos1 as f32)
                    - (read_f16_soft(b1.add(2)) * xd) * (min1 as f32);
                s2 += (read_f16_soft(b2) * xd) * (pos2 as f32)
                    - (read_f16_soft(b2.add(2)) * xd) * (min2 as f32);
                s3 += (read_f16_soft(b3) * xd) * (pos3 as f32)
                    - (read_f16_soft(b3.add(2)) * xd) * (min3 as f32);
            }
        }
        out[r] = s0;
        out[r + 1] = s1;
        out[r + 2] = s2;
        out[r + 3] = s3;
        r += 4;
    }
    while r < n {
        // SAFETY: `r < n`.
        let p0 = unsafe { w_base.add(r * row_bytes) };
        let mut s0 = 0.0f32;
        for (blk, xblk) in ab.iter().enumerate() {
            // SAFETY: `blk < nb`.
            unsafe {
                let b0 = p0.add(blk * 176);
                let (pos0, min0) = q5_k_block_int_acc_avx2(b0, xblk, mask_0f, bit_16, ones16);
                s0 += (read_f16_soft(b0) * xblk.d) * (pos0 as f32)
                    - (read_f16_soft(b0.add(2)) * xblk.d) * (min0 as f32);
            }
        }
        out[r] = s0;
        r += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_q6_k_intdot_avx2(
    w_bytes: &[u8],
    act: &PackedQ8KActivations,
    out: &mut [f32],
) {
    let n = out.len();
    let nb = act.blocks_per_row();
    let row_bytes = nb * 210;
    let w_base = w_bytes.as_ptr();
    let ab = act.row_blocks(0);
    let mask_0f = _mm256_set1_epi8(0x0f);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mask_0c = _mm256_set1_epi8(0x0c);
    let mask_30 = _mm256_set1_epi8(0x30);
    let ones16 = _mm256_set1_epi16(1);

    let mut r = 0usize;
    while r + 4 <= n {
        // SAFETY: `r + 3 < n`.
        let (p0, p1, p2, p3) = unsafe {
            (
                w_base.add(r * row_bytes),
                w_base.add((r + 1) * row_bytes),
                w_base.add((r + 2) * row_bytes),
                w_base.add((r + 3) * row_bytes),
            )
        };
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (blk, xblk) in ab.iter().enumerate() {
            let boff = blk * 210;
            // SAFETY: `blk < nb`.
            unsafe {
                if blk + 2 < nb {
                    let pf = (blk + 2) * 210;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                let xd = xblk.d;
                let (b0, b1, b2, b3) = (p0.add(boff), p1.add(boff), p2.add(boff), p3.add(boff));
                let a0 =
                    q6_k_block_int_acc_avx2(b0, xblk, mask_0f, mask_03, mask_0c, mask_30, ones16);
                let a1 =
                    q6_k_block_int_acc_avx2(b1, xblk, mask_0f, mask_03, mask_0c, mask_30, ones16);
                let a2 =
                    q6_k_block_int_acc_avx2(b2, xblk, mask_0f, mask_03, mask_0c, mask_30, ones16);
                let a3 =
                    q6_k_block_int_acc_avx2(b3, xblk, mask_0f, mask_03, mask_0c, mask_30, ones16);
                s0 = (a0 as f32).mul_add(read_f16_soft(b0.add(208)) * xd, s0);
                s1 = (a1 as f32).mul_add(read_f16_soft(b1.add(208)) * xd, s1);
                s2 = (a2 as f32).mul_add(read_f16_soft(b2.add(208)) * xd, s2);
                s3 = (a3 as f32).mul_add(read_f16_soft(b3.add(208)) * xd, s3);
            }
        }
        out[r] = s0;
        out[r + 1] = s1;
        out[r + 2] = s2;
        out[r + 3] = s3;
        r += 4;
    }
    while r < n {
        // SAFETY: `r < n`.
        let p0 = unsafe { w_base.add(r * row_bytes) };
        let mut s0 = 0.0f32;
        for (blk, xblk) in ab.iter().enumerate() {
            // SAFETY: `blk < nb`.
            unsafe {
                let b0 = p0.add(blk * 210);
                let a0 =
                    q6_k_block_int_acc_avx2(b0, xblk, mask_0f, mask_03, mask_0c, mask_30, ones16);
                s0 = (a0 as f32).mul_add(read_f16_soft(b0.add(208)) * xblk.d, s0);
            }
        }
        out[r] = s0;
        r += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_q2_k_intdot_avx2(
    w_bytes: &[u8],
    act: &PackedQ8KActivations,
    out: &mut [f32],
) {
    let n = out.len();
    let nb = act.blocks_per_row();
    let row_bytes = nb * 84;
    let w_base = w_bytes.as_ptr();
    let ab = act.row_blocks(0);
    let mask_03 = _mm256_set1_epi8(0x03);
    let ones16 = _mm256_set1_epi16(1);

    let mut r = 0usize;
    while r + 4 <= n {
        // SAFETY: `r + 3 < n`.
        let (p0, p1, p2, p3) = unsafe {
            (
                w_base.add(r * row_bytes),
                w_base.add((r + 1) * row_bytes),
                w_base.add((r + 2) * row_bytes),
                w_base.add((r + 3) * row_bytes),
            )
        };
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (blk, xblk) in ab.iter().enumerate() {
            let boff = blk * 84;
            // SAFETY: `blk < nb`.
            unsafe {
                if blk + 2 < nb {
                    let pf = (blk + 2) * 84;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                let xd = xblk.d;
                let (b0, b1, b2, b3) = (p0.add(boff), p1.add(boff), p2.add(boff), p3.add(boff));
                let (pos0, min0) = q2_k_block_int_acc_avx2(b0, xblk, mask_03, ones16);
                let (pos1, min1) = q2_k_block_int_acc_avx2(b1, xblk, mask_03, ones16);
                let (pos2, min2) = q2_k_block_int_acc_avx2(b2, xblk, mask_03, ones16);
                let (pos3, min3) = q2_k_block_int_acc_avx2(b3, xblk, mask_03, ones16);
                s0 += (read_f16_soft(b0.add(80)) * xd) * (pos0 as f32)
                    - (read_f16_soft(b0.add(82)) * xd) * (min0 as f32);
                s1 += (read_f16_soft(b1.add(80)) * xd) * (pos1 as f32)
                    - (read_f16_soft(b1.add(82)) * xd) * (min1 as f32);
                s2 += (read_f16_soft(b2.add(80)) * xd) * (pos2 as f32)
                    - (read_f16_soft(b2.add(82)) * xd) * (min2 as f32);
                s3 += (read_f16_soft(b3.add(80)) * xd) * (pos3 as f32)
                    - (read_f16_soft(b3.add(82)) * xd) * (min3 as f32);
            }
        }
        out[r] = s0;
        out[r + 1] = s1;
        out[r + 2] = s2;
        out[r + 3] = s3;
        r += 4;
    }
    while r < n {
        // SAFETY: `r < n`.
        let p0 = unsafe { w_base.add(r * row_bytes) };
        let mut s0 = 0.0f32;
        for (blk, xblk) in ab.iter().enumerate() {
            // SAFETY: `blk < nb`.
            unsafe {
                let b0 = p0.add(blk * 84);
                let (pos0, min0) = q2_k_block_int_acc_avx2(b0, xblk, mask_03, ones16);
                s0 += (read_f16_soft(b0.add(80)) * xblk.d) * (pos0 as f32)
                    - (read_f16_soft(b0.add(82)) * xblk.d) * (min0 as f32);
            }
        }
        out[r] = s0;
        r += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_q3_k_intdot_avx2(
    w_bytes: &[u8],
    act: &PackedQ8KActivations,
    out: &mut [f32],
) {
    let n = out.len();
    let nb = act.blocks_per_row();
    let row_bytes = nb * 110;
    let w_base = w_bytes.as_ptr();
    let ab = act.row_blocks(0);
    let mask_03 = _mm256_set1_epi8(0x03);
    let bit_4 = _mm256_set1_epi8(4);
    let ones16 = _mm256_set1_epi16(1);

    let mut r = 0usize;
    while r + 4 <= n {
        // SAFETY: `r + 3 < n`.
        let (p0, p1, p2, p3) = unsafe {
            (
                w_base.add(r * row_bytes),
                w_base.add((r + 1) * row_bytes),
                w_base.add((r + 2) * row_bytes),
                w_base.add((r + 3) * row_bytes),
            )
        };
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (blk, xblk) in ab.iter().enumerate() {
            let boff = blk * 110;
            // SAFETY: `blk < nb`.
            unsafe {
                if blk + 2 < nb {
                    let pf = (blk + 2) * 110;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                let xd = xblk.d;
                let (b0, b1, b2, b3) = (p0.add(boff), p1.add(boff), p2.add(boff), p3.add(boff));
                let a0 = q3_k_block_int_acc_avx2(b0, xblk, mask_03, bit_4, ones16);
                let a1 = q3_k_block_int_acc_avx2(b1, xblk, mask_03, bit_4, ones16);
                let a2 = q3_k_block_int_acc_avx2(b2, xblk, mask_03, bit_4, ones16);
                let a3 = q3_k_block_int_acc_avx2(b3, xblk, mask_03, bit_4, ones16);
                s0 = (a0 as f32).mul_add(read_f16_soft(b0.add(108)) * xd, s0);
                s1 = (a1 as f32).mul_add(read_f16_soft(b1.add(108)) * xd, s1);
                s2 = (a2 as f32).mul_add(read_f16_soft(b2.add(108)) * xd, s2);
                s3 = (a3 as f32).mul_add(read_f16_soft(b3.add(108)) * xd, s3);
            }
        }
        out[r] = s0;
        out[r + 1] = s1;
        out[r + 2] = s2;
        out[r + 3] = s3;
        r += 4;
    }
    while r < n {
        // SAFETY: `r < n`.
        let p0 = unsafe { w_base.add(r * row_bytes) };
        let mut s0 = 0.0f32;
        for (blk, xblk) in ab.iter().enumerate() {
            // SAFETY: `blk < nb`.
            unsafe {
                let b0 = p0.add(blk * 110);
                let a0 = q3_k_block_int_acc_avx2(b0, xblk, mask_03, bit_4, ones16);
                s0 = (a0 as f32).mul_add(read_f16_soft(b0.add(108)) * xblk.d, s0);
            }
        }
        out[r] = s0;
        r += 1;
    }
}

// ============================================================================
// MR = 4 Weight-Reuse Integer SIMD Matmul Kernels (All 10 RIF 1.1 Encodings)
// ============================================================================

/// Unpack each legacy 32-element weight block ONCE per `MC = 32` activation rows
/// and sweep `MR = 4` tokens at a time using 4-way `hsum4_epi32_avx2` + vector FMA.
macro_rules! impl_legacy_intdot_matmul {
    ($fn_name:ident, $blk_bytes:expr, $mode:tt) => {
        #[target_feature(enable = "avx2,fma")]
        pub(crate) unsafe fn $fn_name(
            w_bytes: &[u8],
            act: &PackedQ8_0Activations,
            out: &mut [f32],
            n: usize,
        ) {
            let m = act.rows();
            let nb = act.blocks_per_row();
            let row_bytes = nb * $blk_bytes;
            let w_base = w_bytes.as_ptr();
            let act_base = act.blocks().as_ptr();
            let mask_0f_128 = _mm_set1_epi8(0x0f);
            let ones16 = _mm256_set1_epi16(1);
            let shuf = _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3,
                3, 3, 3, 3,
            );
            let bit_mask = _mm256_setr_epi8(
                1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
                -128, 1, 2, 4, 8, 16, 32, 64, -128,
            );
            let bit_16 = _mm256_set1_epi8(16);
            let _ = (mask_0f_128, shuf, bit_mask, bit_16);

            let mut m0 = 0usize;
            while m0 < m {
                let mc = (m - m0).min(32);
                let full4 = mc / 4;
                let rem_start = full4 * 4;
                for r in 0..n {
                    // SAFETY: `r < n`.
                    let w_row = unsafe { w_base.add(r * row_bytes) };
                    let mut acc4 = [_mm_setzero_ps(); 8];
                    let mut acc_rem = [0.0f32; 4];
                    for blk in 0..nb {
                        // SAFETY: `blk < nb` and `m0 + mc <= m`.
                        unsafe {
                            let b = w_row.add(blk * $blk_bytes);
                            let d_w = read_f16_soft(b);
                            let d_wv = _mm_set1_ps(d_w);
                            impl_legacy_intdot_matmul!(@mc32 $mode, b, d_w, d_wv, mask_0f_128, shuf, bit_mask, bit_16, ones16, act_base, m0, mc, full4, rem_start, nb, blk, acc4, acc_rem);
                        }
                    }
                    for g in 0..full4 {
                        let mut tmp = [0.0f32; 4];
                        // SAFETY: `tmp` has 4 aligned/writable f32 slots.
                        unsafe { _mm_storeu_ps(tmp.as_mut_ptr(), acc4[g]) };
                        out[(m0 + g * 4) * n + r] = tmp[0];
                        out[(m0 + g * 4 + 1) * n + r] = tmp[1];
                        out[(m0 + g * 4 + 2) * n + r] = tmp[2];
                        out[(m0 + g * 4 + 3) * n + r] = tmp[3];
                    }
                    for t in rem_start..mc {
                        out[(m0 + t) * n + r] = acc_rem[t - rem_start];
                    }
                }
                m0 += mc;
            }
        }
    };
    (@mc32 q8_0, $b:expr, $dw:expr, $dwv:expr, $m0f:expr, $sh:expr, $bm:expr, $b16:expr, $o16:expr, $act_base:expr, $m0:expr, $mc:expr, $full4:expr, $rem_start:expr, $nb:expr, $blk:expr, $acc4:ident, $acc_rem:ident) => {
        let q = _mm256_loadu_si256($b.add(2).cast::<__m256i>());
        let ax = _mm256_abs_epi8(q);
        for g in 0..$full4 {
            let t = $m0 + g * 4;
            let x0 = &*$act_base.add(t * $nb + $blk);
            let x1 = &*$act_base.add((t + 1) * $nb + $blk);
            let x2 = &*$act_base.add((t + 2) * $nb + $blk);
            let x3 = &*$act_base.add((t + 3) * $nb + $blk);
            let v0 = dot_u8_i8_32_vec(ax, _mm256_sign_epi8(_mm256_loadu_si256(x0.qs.as_ptr().cast::<__m256i>()), q), $o16);
            let v1 = dot_u8_i8_32_vec(ax, _mm256_sign_epi8(_mm256_loadu_si256(x1.qs.as_ptr().cast::<__m256i>()), q), $o16);
            let v2 = dot_u8_i8_32_vec(ax, _mm256_sign_epi8(_mm256_loadu_si256(x2.qs.as_ptr().cast::<__m256i>()), q), $o16);
            let v3 = dot_u8_i8_32_vec(ax, _mm256_sign_epi8(_mm256_loadu_si256(x3.qs.as_ptr().cast::<__m256i>()), q), $o16);
            let sums4 = hsum4_epi32_avx2(v0, v1, v2, v3);
            let xd4 = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
            $acc4[g] = _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), _mm_mul_ps($dwv, xd4), $acc4[g]);
        }
        for t in $rem_start..$mc {
            let xt = &*$act_base.add(($m0 + t) * $nb + $blk);
            let a = hsum256_epi32(dot_u8_i8_32_vec(ax, _mm256_sign_epi8(_mm256_loadu_si256(xt.qs.as_ptr().cast::<__m256i>()), q), $o16));
            $acc_rem[t - $rem_start] = (a as f32).mul_add($dw * xt.d, $acc_rem[t - $rem_start]);
        }
    };
    (@mc32 q4_0, $b:expr, $dw:expr, $dwv:expr, $m0f:expr, $sh:expr, $bm:expr, $b16:expr, $o16:expr, $act_base:expr, $m0:expr, $mc:expr, $full4:expr, $rem_start:expr, $nb:expr, $blk:expr, $acc4:ident, $acc_rem:ident) => {
        let qs128 = _mm_loadu_si128($b.add(2).cast::<__m128i>());
        let q4 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_and_si128(qs128, $m0f)),
            _mm_and_si128(_mm_srli_epi16::<4>(qs128), $m0f),
        );
        for g in 0..$full4 {
            let t = $m0 + g * 4;
            let x0 = &*$act_base.add(t * $nb + $blk);
            let x1 = &*$act_base.add((t + 1) * $nb + $blk);
            let x2 = &*$act_base.add((t + 2) * $nb + $blk);
            let x3 = &*$act_base.add((t + 3) * $nb + $blk);
            let v0 = dot_u8_i8_32_vec(q4, _mm256_loadu_si256(x0.qs.as_ptr().cast::<__m256i>()), $o16);
            let v1 = dot_u8_i8_32_vec(q4, _mm256_loadu_si256(x1.qs.as_ptr().cast::<__m256i>()), $o16);
            let v2 = dot_u8_i8_32_vec(q4, _mm256_loadu_si256(x2.qs.as_ptr().cast::<__m256i>()), $o16);
            let v3 = dot_u8_i8_32_vec(q4, _mm256_loadu_si256(x3.qs.as_ptr().cast::<__m256i>()), $o16);
            let sq4 = _mm_slli_epi32::<3>(_mm_setr_epi32(x0.sum_q, x1.sum_q, x2.sum_q, x3.sum_q));
            let sums4 = _mm_sub_epi32(hsum4_epi32_avx2(v0, v1, v2, v3), sq4);
            let xd4 = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
            $acc4[g] = _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), _mm_mul_ps($dwv, xd4), $acc4[g]);
        }
        for t in $rem_start..$mc {
            let xt = &*$act_base.add(($m0 + t) * $nb + $blk);
            let a = hsum256_epi32(dot_u8_i8_32_vec(q4, _mm256_loadu_si256(xt.qs.as_ptr().cast::<__m256i>()), $o16)) - (xt.sum_q << 3);
            $acc_rem[t - $rem_start] = (a as f32).mul_add($dw * xt.d, $acc_rem[t - $rem_start]);
        }
    };
    (@mc32 q4_1, $b:expr, $dw:expr, $dwv:expr, $m0f:expr, $sh:expr, $bm:expr, $b16:expr, $o16:expr, $act_base:expr, $m0:expr, $mc:expr, $full4:expr, $rem_start:expr, $nb:expr, $blk:expr, $acc4:ident, $acc_rem:ident) => {
        let mw = read_f16_soft($b.add(2));
        let mwv = _mm_set1_ps(mw);
        let qs128 = _mm_loadu_si128($b.add(4).cast::<__m128i>());
        let q4 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_and_si128(qs128, $m0f)),
            _mm_and_si128(_mm_srli_epi16::<4>(qs128), $m0f),
        );
        for g in 0..$full4 {
            let t = $m0 + g * 4;
            let x0 = &*$act_base.add(t * $nb + $blk);
            let x1 = &*$act_base.add((t + 1) * $nb + $blk);
            let x2 = &*$act_base.add((t + 2) * $nb + $blk);
            let x3 = &*$act_base.add((t + 3) * $nb + $blk);
            let v0 = dot_u8_i8_32_vec(q4, _mm256_loadu_si256(x0.qs.as_ptr().cast::<__m256i>()), $o16);
            let v1 = dot_u8_i8_32_vec(q4, _mm256_loadu_si256(x1.qs.as_ptr().cast::<__m256i>()), $o16);
            let v2 = dot_u8_i8_32_vec(q4, _mm256_loadu_si256(x2.qs.as_ptr().cast::<__m256i>()), $o16);
            let v3 = dot_u8_i8_32_vec(q4, _mm256_loadu_si256(x3.qs.as_ptr().cast::<__m256i>()), $o16);
            let sums4 = hsum4_epi32_avx2(v0, v1, v2, v3);
            let xd4 = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
            let sx4 = _mm_setr_ps(x0.sum_x, x1.sum_x, x2.sum_x, x3.sum_x);
            $acc4[g] = _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), _mm_mul_ps($dwv, xd4), _mm_fmadd_ps(mwv, sx4, $acc4[g]));
        }
        for t in $rem_start..$mc {
            let xt = &*$act_base.add(($m0 + t) * $nb + $blk);
            let a = hsum256_epi32(dot_u8_i8_32_vec(q4, _mm256_loadu_si256(xt.qs.as_ptr().cast::<__m256i>()), $o16));
            $acc_rem[t - $rem_start] = (a as f32).mul_add($dw * xt.d, mw.mul_add(xt.sum_x, $acc_rem[t - $rem_start]));
        }
    };
    (@mc32 q5_0, $b:expr, $dw:expr, $dwv:expr, $m0f:expr, $sh:expr, $bm:expr, $b16:expr, $o16:expr, $act_base:expr, $m0:expr, $mc:expr, $full4:expr, $rem_start:expr, $nb:expr, $blk:expr, $acc4:ident, $acc_rem:ident) => {
        let qh = u32::from_le_bytes([*$b.add(2), *$b.add(3), *$b.add(4), *$b.add(5)]);
        let q5 = unpack_q5_32_u8_avx2(qh, $b.add(6), $m0f, $sh, $bm, $b16);
        for g in 0..$full4 {
            let t = $m0 + g * 4;
            let x0 = &*$act_base.add(t * $nb + $blk);
            let x1 = &*$act_base.add((t + 1) * $nb + $blk);
            let x2 = &*$act_base.add((t + 2) * $nb + $blk);
            let x3 = &*$act_base.add((t + 3) * $nb + $blk);
            let v0 = dot_u8_i8_32_vec(q5, _mm256_loadu_si256(x0.qs.as_ptr().cast::<__m256i>()), $o16);
            let v1 = dot_u8_i8_32_vec(q5, _mm256_loadu_si256(x1.qs.as_ptr().cast::<__m256i>()), $o16);
            let v2 = dot_u8_i8_32_vec(q5, _mm256_loadu_si256(x2.qs.as_ptr().cast::<__m256i>()), $o16);
            let v3 = dot_u8_i8_32_vec(q5, _mm256_loadu_si256(x3.qs.as_ptr().cast::<__m256i>()), $o16);
            let sq4 = _mm_slli_epi32::<4>(_mm_setr_epi32(x0.sum_q, x1.sum_q, x2.sum_q, x3.sum_q));
            let sums4 = _mm_sub_epi32(hsum4_epi32_avx2(v0, v1, v2, v3), sq4);
            let xd4 = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
            $acc4[g] = _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), _mm_mul_ps($dwv, xd4), $acc4[g]);
        }
        for t in $rem_start..$mc {
            let xt = &*$act_base.add(($m0 + t) * $nb + $blk);
            let a = hsum256_epi32(dot_u8_i8_32_vec(q5, _mm256_loadu_si256(xt.qs.as_ptr().cast::<__m256i>()), $o16)) - (xt.sum_q << 4);
            $acc_rem[t - $rem_start] = (a as f32).mul_add($dw * xt.d, $acc_rem[t - $rem_start]);
        }
    };
    (@mc32 q5_1, $b:expr, $dw:expr, $dwv:expr, $m0f:expr, $sh:expr, $bm:expr, $b16:expr, $o16:expr, $act_base:expr, $m0:expr, $mc:expr, $full4:expr, $rem_start:expr, $nb:expr, $blk:expr, $acc4:ident, $acc_rem:ident) => {
        let mw = read_f16_soft($b.add(2));
        let mwv = _mm_set1_ps(mw);
        let qh = u32::from_le_bytes([*$b.add(4), *$b.add(5), *$b.add(6), *$b.add(7)]);
        let q5 = unpack_q5_32_u8_avx2(qh, $b.add(8), $m0f, $sh, $bm, $b16);
        for g in 0..$full4 {
            let t = $m0 + g * 4;
            let x0 = &*$act_base.add(t * $nb + $blk);
            let x1 = &*$act_base.add((t + 1) * $nb + $blk);
            let x2 = &*$act_base.add((t + 2) * $nb + $blk);
            let x3 = &*$act_base.add((t + 3) * $nb + $blk);
            let v0 = dot_u8_i8_32_vec(q5, _mm256_loadu_si256(x0.qs.as_ptr().cast::<__m256i>()), $o16);
            let v1 = dot_u8_i8_32_vec(q5, _mm256_loadu_si256(x1.qs.as_ptr().cast::<__m256i>()), $o16);
            let v2 = dot_u8_i8_32_vec(q5, _mm256_loadu_si256(x2.qs.as_ptr().cast::<__m256i>()), $o16);
            let v3 = dot_u8_i8_32_vec(q5, _mm256_loadu_si256(x3.qs.as_ptr().cast::<__m256i>()), $o16);
            let sums4 = hsum4_epi32_avx2(v0, v1, v2, v3);
            let xd4 = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
            let sx4 = _mm_setr_ps(x0.sum_x, x1.sum_x, x2.sum_x, x3.sum_x);
            $acc4[g] = _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), _mm_mul_ps($dwv, xd4), _mm_fmadd_ps(mwv, sx4, $acc4[g]));
        }
        for t in $rem_start..$mc {
            let xt = &*$act_base.add(($m0 + t) * $nb + $blk);
            let a = hsum256_epi32(dot_u8_i8_32_vec(q5, _mm256_loadu_si256(xt.qs.as_ptr().cast::<__m256i>()), $o16));
            $acc_rem[t - $rem_start] = (a as f32).mul_add($dw * xt.d, mw.mul_add(xt.sum_x, $acc_rem[t - $rem_start]));
        }
    };
}

impl_legacy_intdot_matmul!(matmul_q8_0_intdot_avx2, 34, q8_0);
impl_legacy_intdot_matmul!(matmul_q4_0_intdot_avx2, 18, q4_0);
impl_legacy_intdot_matmul!(matmul_q4_1_intdot_avx2, 20, q4_1);
impl_legacy_intdot_matmul!(matmul_q5_0_intdot_avx2, 22, q5_0);
impl_legacy_intdot_matmul!(matmul_q5_1_intdot_avx2, 24, q5_1);

/// Unpack each `Q4_K` super-block ONCE per `MC = 32` activation rows (8× less unpacking!).
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matmul_q4_k_intdot_avx2(
    w_bytes: &[u8],
    act: &PackedQ8KActivations,
    out: &mut [f32],
    n: usize,
) {
    let m = act.rows();
    let nb = act.blocks_per_row();
    let row_bytes = nb * 144;
    let w_base = w_bytes.as_ptr();
    let act_base = act.blocks().as_ptr();
    let mask_0f = _mm256_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);

    let mut m0 = 0usize;
    while m0 < m {
        let mc = (m - m0).min(32);
        let full4 = mc / 4;
        let rem_start = full4 * 4;
        for r in 0..n {
            // SAFETY: `r < n`.
            let w_row = unsafe { w_base.add(r * row_bytes) };
            let mut acc4 = [_mm_setzero_ps(); 8];
            let mut acc_rem = [0.0f32; 4];
            for blk in 0..nb {
                // SAFETY: `blk < nb`, `m0 + mc <= m`.
                unsafe {
                    let b = w_row.add(blk * 144);
                    let d_w = read_f16_soft(b);
                    let dmin_w = read_f16_soft(b.add(2));
                    let d_wv = _mm_set1_ps(d_w);
                    let dm_wv = _mm_set1_ps(dmin_w);
                    let sc = std::slice::from_raw_parts(b.add(4), 12);
                    let qs_base = b.add(16);

                    let mut qw = [_mm256_setzero_si256(); 8];
                    let mut sv = [_mm256_setzero_si256(); 8];
                    let mut mv = [0i16; 16];
                    for pair in 0..4 {
                        let g0 = 2 * pair;
                        let g1 = g0 + 1;
                        let (s0, m0_s) = q4_k_scale_and_min(sc, g0);
                        let (s1, m1_s) = q4_k_scale_and_min(sc, g1);
                        sv[g0] = _mm256_set1_epi32(i32::from(s0));
                        sv[g1] = _mm256_set1_epi32(i32::from(s1));
                        mv[2 * g0] = i16::from(m0_s);
                        mv[2 * g0 + 1] = i16::from(m0_s);
                        mv[2 * g1] = i16::from(m1_s);
                        mv[2 * g1 + 1] = i16::from(m1_s);
                        let qb = _mm256_loadu_si256(qs_base.add(pair * 32).cast::<__m256i>());
                        qw[g0] = _mm256_and_si256(qb, mask_0f);
                        qw[g1] = _mm256_and_si256(_mm256_srli_epi16::<4>(qb), mask_0f);
                    }
                    let mv_256 = _mm256_loadu_si256(mv.as_ptr().cast::<__m256i>());

                    for (gr, acc_slot) in acc4.iter_mut().enumerate().take(full4) {
                        let t = m0 + gr * 4;
                        let x0 = &*act_base.add(t * nb + blk);
                        let x1 = &*act_base.add((t + 1) * nb + blk);
                        let x2 = &*act_base.add((t + 2) * nb + blk);
                        let x3 = &*act_base.add((t + 3) * nb + blk);
                        let (mut p0, mut p1, mut p2, mut p3) = (
                            _mm256_setzero_si256(),
                            _mm256_setzero_si256(),
                            _mm256_setzero_si256(),
                            _mm256_setzero_si256(),
                        );
                        for j in 0..8 {
                            let off = j * 32;
                            let qj = qw[j];
                            let sj = sv[j];
                            p0 = _mm256_add_epi32(
                                p0,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x0.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                            p1 = _mm256_add_epi32(
                                p1,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x1.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                            p2 = _mm256_add_epi32(
                                p2,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x2.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                            p3 = _mm256_add_epi32(
                                p3,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x3.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                        }
                        let pos4 = hsum4_epi32_avx2(p0, p1, p2, p3);
                        let min4 = hsum4_epi32_avx2(
                            _mm256_madd_epi16(
                                mv_256,
                                _mm256_loadu_si256(x0.bsums.as_ptr().cast::<__m256i>()),
                            ),
                            _mm256_madd_epi16(
                                mv_256,
                                _mm256_loadu_si256(x1.bsums.as_ptr().cast::<__m256i>()),
                            ),
                            _mm256_madd_epi16(
                                mv_256,
                                _mm256_loadu_si256(x2.bsums.as_ptr().cast::<__m256i>()),
                            ),
                            _mm256_madd_epi16(
                                mv_256,
                                _mm256_loadu_si256(x3.bsums.as_ptr().cast::<__m256i>()),
                            ),
                        );
                        let xd4 = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
                        let term = _mm_sub_ps(
                            _mm_mul_ps(_mm_mul_ps(d_wv, xd4), _mm_cvtepi32_ps(pos4)),
                            _mm_mul_ps(_mm_mul_ps(dm_wv, xd4), _mm_cvtepi32_ps(min4)),
                        );
                        *acc_slot = _mm_add_ps(*acc_slot, term);
                    }
                    for t in rem_start..mc {
                        let xt = &*act_base.add((m0 + t) * nb + blk);
                        let mut pt = _mm256_setzero_si256();
                        for j in 0..8 {
                            pt = _mm256_add_epi32(
                                pt,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qw[j],
                                        _mm256_loadu_si256(
                                            xt.qs.as_ptr().add(j * 32).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sv[j],
                                ),
                            );
                        }
                        let pos_a = hsum256_epi32(pt);
                        let min_a = hsum256_epi32(_mm256_madd_epi16(
                            mv_256,
                            _mm256_loadu_si256(xt.bsums.as_ptr().cast::<__m256i>()),
                        ));
                        acc_rem[t - rem_start] +=
                            (d_w * xt.d) * (pos_a as f32) - (dmin_w * xt.d) * (min_a as f32);
                    }
                }
            }
            for gr in 0..full4 {
                let mut tmp = [0.0f32; 4];
                // SAFETY: `tmp` has 4 writable f32 slots.
                unsafe { _mm_storeu_ps(tmp.as_mut_ptr(), acc4[gr]) };
                out[(m0 + gr * 4) * n + r] = tmp[0];
                out[(m0 + gr * 4 + 1) * n + r] = tmp[1];
                out[(m0 + gr * 4 + 2) * n + r] = tmp[2];
                out[(m0 + gr * 4 + 3) * n + r] = tmp[3];
            }
            for t in rem_start..mc {
                out[(m0 + t) * n + r] = acc_rem[t - rem_start];
            }
        }
        m0 += mc;
    }
}

/// Unpack each `Q5_K` super-block ONCE per `MC = 32` activation rows.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matmul_q5_k_intdot_avx2(
    w_bytes: &[u8],
    act: &PackedQ8KActivations,
    out: &mut [f32],
    n: usize,
) {
    let m = act.rows();
    let nb = act.blocks_per_row();
    let row_bytes = nb * 176;
    let w_base = w_bytes.as_ptr();
    let act_base = act.blocks().as_ptr();
    let mask_0f = _mm256_set1_epi8(0x0f);
    let bit_16 = _mm256_set1_epi8(16);
    let ones16 = _mm256_set1_epi16(1);

    let mut m0 = 0usize;
    while m0 < m {
        let mc = (m - m0).min(32);
        let full4 = mc / 4;
        let rem_start = full4 * 4;
        for r in 0..n {
            // SAFETY: `r < n`.
            let w_row = unsafe { w_base.add(r * row_bytes) };
            let mut acc4 = [_mm_setzero_ps(); 8];
            let mut acc_rem = [0.0f32; 4];
            for blk in 0..nb {
                // SAFETY: `blk < nb`.
                unsafe {
                    let b = w_row.add(blk * 176);
                    let d_w = read_f16_soft(b);
                    let dmin_w = read_f16_soft(b.add(2));
                    let d_wv = _mm_set1_ps(d_w);
                    let dm_wv = _mm_set1_ps(dmin_w);
                    let sc = std::slice::from_raw_parts(b.add(4), 12);
                    let qh = _mm256_loadu_si256(b.add(16).cast::<__m256i>());
                    let qs_base = b.add(48);

                    let mut qw = [_mm256_setzero_si256(); 8];
                    let mut sv = [_mm256_setzero_si256(); 8];
                    let mut mv = [0i16; 16];
                    for pair in 0..4 {
                        let g0 = 2 * pair;
                        let g1 = g0 + 1;
                        let (s0, m0_s) = q4_k_scale_and_min(sc, g0);
                        let (s1, m1_s) = q4_k_scale_and_min(sc, g1);
                        sv[g0] = _mm256_set1_epi32(i32::from(s0));
                        sv[g1] = _mm256_set1_epi32(i32::from(s1));
                        mv[2 * g0] = i16::from(m0_s);
                        mv[2 * g0 + 1] = i16::from(m0_s);
                        mv[2 * g1] = i16::from(m1_s);
                        mv[2 * g1 + 1] = i16::from(m1_s);
                        let bm0 = _mm256_set1_epi8((1u8 << g0) as i8);
                        let bm1 = _mm256_set1_epi8((1u8 << g1) as i8);
                        let qb = _mm256_loadu_si256(qs_base.add(pair * 32).cast::<__m256i>());
                        let hb0 = _mm256_and_si256(
                            _mm256_cmpeq_epi8(_mm256_and_si256(qh, bm0), bm0),
                            bit_16,
                        );
                        let hb1 = _mm256_and_si256(
                            _mm256_cmpeq_epi8(_mm256_and_si256(qh, bm1), bm1),
                            bit_16,
                        );
                        qw[g0] = _mm256_or_si256(_mm256_and_si256(qb, mask_0f), hb0);
                        qw[g1] = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(qb), mask_0f),
                            hb1,
                        );
                    }
                    let mv_256 = _mm256_loadu_si256(mv.as_ptr().cast::<__m256i>());

                    for (gr, acc_slot) in acc4.iter_mut().enumerate().take(full4) {
                        let t = m0 + gr * 4;
                        let x0 = &*act_base.add(t * nb + blk);
                        let x1 = &*act_base.add((t + 1) * nb + blk);
                        let x2 = &*act_base.add((t + 2) * nb + blk);
                        let x3 = &*act_base.add((t + 3) * nb + blk);
                        let (mut p0, mut p1, mut p2, mut p3) = (
                            _mm256_setzero_si256(),
                            _mm256_setzero_si256(),
                            _mm256_setzero_si256(),
                            _mm256_setzero_si256(),
                        );
                        for j in 0..8 {
                            let off = j * 32;
                            let qj = qw[j];
                            let sj = sv[j];
                            p0 = _mm256_add_epi32(
                                p0,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x0.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                            p1 = _mm256_add_epi32(
                                p1,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x1.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                            p2 = _mm256_add_epi32(
                                p2,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x2.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                            p3 = _mm256_add_epi32(
                                p3,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x3.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                        }
                        let pos4 = hsum4_epi32_avx2(p0, p1, p2, p3);
                        let min4 = hsum4_epi32_avx2(
                            _mm256_madd_epi16(
                                mv_256,
                                _mm256_loadu_si256(x0.bsums.as_ptr().cast::<__m256i>()),
                            ),
                            _mm256_madd_epi16(
                                mv_256,
                                _mm256_loadu_si256(x1.bsums.as_ptr().cast::<__m256i>()),
                            ),
                            _mm256_madd_epi16(
                                mv_256,
                                _mm256_loadu_si256(x2.bsums.as_ptr().cast::<__m256i>()),
                            ),
                            _mm256_madd_epi16(
                                mv_256,
                                _mm256_loadu_si256(x3.bsums.as_ptr().cast::<__m256i>()),
                            ),
                        );
                        let xd4 = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
                        let term = _mm_sub_ps(
                            _mm_mul_ps(_mm_mul_ps(d_wv, xd4), _mm_cvtepi32_ps(pos4)),
                            _mm_mul_ps(_mm_mul_ps(dm_wv, xd4), _mm_cvtepi32_ps(min4)),
                        );
                        *acc_slot = _mm_add_ps(*acc_slot, term);
                    }
                    for t in rem_start..mc {
                        let xt = &*act_base.add((m0 + t) * nb + blk);
                        let mut pt = _mm256_setzero_si256();
                        for j in 0..8 {
                            pt = _mm256_add_epi32(
                                pt,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qw[j],
                                        _mm256_loadu_si256(
                                            xt.qs.as_ptr().add(j * 32).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sv[j],
                                ),
                            );
                        }
                        let pos_a = hsum256_epi32(pt);
                        let min_a = hsum256_epi32(_mm256_madd_epi16(
                            mv_256,
                            _mm256_loadu_si256(xt.bsums.as_ptr().cast::<__m256i>()),
                        ));
                        acc_rem[t - rem_start] +=
                            (d_w * xt.d) * (pos_a as f32) - (dmin_w * xt.d) * (min_a as f32);
                    }
                }
            }
            for gr in 0..full4 {
                let mut tmp = [0.0f32; 4];
                // SAFETY: `tmp` has 4 writable f32 slots.
                unsafe { _mm_storeu_ps(tmp.as_mut_ptr(), acc4[gr]) };
                out[(m0 + gr * 4) * n + r] = tmp[0];
                out[(m0 + gr * 4 + 1) * n + r] = tmp[1];
                out[(m0 + gr * 4 + 2) * n + r] = tmp[2];
                out[(m0 + gr * 4 + 3) * n + r] = tmp[3];
            }
            for t in rem_start..mc {
                out[(m0 + t) * n + r] = acc_rem[t - rem_start];
            }
        }
        m0 += mc;
    }
}

/// Unpack each `Q6_K` super-block ONCE per `MC = 32` activation rows.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matmul_q6_k_intdot_avx2(
    w_bytes: &[u8],
    act: &PackedQ8KActivations,
    out: &mut [f32],
    n: usize,
) {
    let m = act.rows();
    let nb = act.blocks_per_row();
    let row_bytes = nb * 210;
    let w_base = w_bytes.as_ptr();
    let act_base = act.blocks().as_ptr();
    let mask_0f = _mm256_set1_epi8(0x0f);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mask_0c = _mm256_set1_epi8(0x0c);
    let mask_30 = _mm256_set1_epi8(0x30);
    let ones16 = _mm256_set1_epi16(1);

    let mut m0 = 0usize;
    while m0 < m {
        let mc = (m - m0).min(32);
        let full4 = mc / 4;
        let rem_start = full4 * 4;
        for r in 0..n {
            // SAFETY: `r < n`.
            let w_row = unsafe { w_base.add(r * row_bytes) };
            let mut acc4 = [_mm_setzero_ps(); 8];
            let mut acc_rem = [0.0f32; 4];
            for blk in 0..nb {
                // SAFETY: `blk < nb`.
                unsafe {
                    let b = w_row.add(blk * 210);
                    let sc = std::slice::from_raw_parts(b.add(192), 16);
                    let sc_i16 =
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(192).cast::<__m128i>()));
                    let d_w = read_f16_soft(b.add(208));
                    let d_wv = _mm_set1_ps(d_w);

                    let mut qw = [_mm256_setzero_si256(); 8];
                    let mut sv = [_mm256_setzero_si256(); 8];
                    for half in 0..2 {
                        let sc_base = half * 8;
                        let ql0 = _mm256_loadu_si256(b.add(half * 64).cast::<__m256i>());
                        let ql1 = _mm256_loadu_si256(b.add(half * 64 + 32).cast::<__m256i>());
                        let qh = _mm256_loadu_si256(b.add(128 + half * 32).cast::<__m256i>());
                        let p = half * 4;
                        qw[p] = _mm256_or_si256(
                            _mm256_and_si256(ql0, mask_0f),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(qh, mask_03)),
                        );
                        qw[p + 1] = _mm256_or_si256(
                            _mm256_and_si256(ql1, mask_0f),
                            _mm256_slli_epi16::<2>(_mm256_and_si256(qh, mask_0c)),
                        );
                        qw[p + 2] = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_0f),
                            _mm256_and_si256(qh, mask_30),
                        );
                        qw[p + 3] = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_0f),
                            _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_30),
                        );
                        for k in 0..4 {
                            let s0 = i32::from(sc[sc_base + 2 * k] as i8);
                            let s1 = i32::from(sc[sc_base + 2 * k + 1] as i8);
                            sv[p + k] = _mm256_set_epi32(s1, s1, s1, s1, s0, s0, s0, s0);
                        }
                    }

                    for (gr, acc_slot) in acc4.iter_mut().enumerate().take(full4) {
                        let t = m0 + gr * 4;
                        let x0 = &*act_base.add(t * nb + blk);
                        let x1 = &*act_base.add((t + 1) * nb + blk);
                        let x2 = &*act_base.add((t + 2) * nb + blk);
                        let x3 = &*act_base.add((t + 3) * nb + blk);
                        let (mut r0, mut r1, mut r2, mut r3) = (
                            _mm256_setzero_si256(),
                            _mm256_setzero_si256(),
                            _mm256_setzero_si256(),
                            _mm256_setzero_si256(),
                        );
                        for j in 0..8 {
                            let off = j * 32;
                            let qj = qw[j];
                            let sj = sv[j];
                            r0 = _mm256_add_epi32(
                                r0,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x0.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                            r1 = _mm256_add_epi32(
                                r1,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x1.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                            r2 = _mm256_add_epi32(
                                r2,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x2.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                            r3 = _mm256_add_epi32(
                                r3,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x3.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                        }
                        let raw4 = hsum4_epi32_avx2(r0, r1, r2, r3);
                        let bs4 = hsum4_epi32_avx2(
                            _mm256_madd_epi16(
                                sc_i16,
                                _mm256_loadu_si256(x0.bsums.as_ptr().cast::<__m256i>()),
                            ),
                            _mm256_madd_epi16(
                                sc_i16,
                                _mm256_loadu_si256(x1.bsums.as_ptr().cast::<__m256i>()),
                            ),
                            _mm256_madd_epi16(
                                sc_i16,
                                _mm256_loadu_si256(x2.bsums.as_ptr().cast::<__m256i>()),
                            ),
                            _mm256_madd_epi16(
                                sc_i16,
                                _mm256_loadu_si256(x3.bsums.as_ptr().cast::<__m256i>()),
                            ),
                        );
                        let sums4 = _mm_sub_epi32(raw4, _mm_slli_epi32::<5>(bs4));
                        let xd4 = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
                        *acc_slot =
                            _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), _mm_mul_ps(d_wv, xd4), *acc_slot);
                    }
                    for t in rem_start..mc {
                        let xt = &*act_base.add((m0 + t) * nb + blk);
                        let mut rt = _mm256_setzero_si256();
                        for j in 0..8 {
                            rt = _mm256_add_epi32(
                                rt,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qw[j],
                                        _mm256_loadu_si256(
                                            xt.qs.as_ptr().add(j * 32).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sv[j],
                                ),
                            );
                        }
                        let bs = hsum256_epi32(_mm256_madd_epi16(
                            sc_i16,
                            _mm256_loadu_si256(xt.bsums.as_ptr().cast::<__m256i>()),
                        ));
                        let acc = hsum256_epi32(rt) - (bs << 5);
                        acc_rem[t - rem_start] =
                            (acc as f32).mul_add(d_w * xt.d, acc_rem[t - rem_start]);
                    }
                }
            }
            for gr in 0..full4 {
                let mut tmp = [0.0f32; 4];
                // SAFETY: `tmp` has 4 writable f32 slots.
                unsafe { _mm_storeu_ps(tmp.as_mut_ptr(), acc4[gr]) };
                out[(m0 + gr * 4) * n + r] = tmp[0];
                out[(m0 + gr * 4 + 1) * n + r] = tmp[1];
                out[(m0 + gr * 4 + 2) * n + r] = tmp[2];
                out[(m0 + gr * 4 + 3) * n + r] = tmp[3];
            }
            for t in rem_start..mc {
                out[(m0 + t) * n + r] = acc_rem[t - rem_start];
            }
        }
        m0 += mc;
    }
}

/// Unpack each `Q2_K` super-block ONCE per `MC = 32` activation rows.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matmul_q2_k_intdot_avx2(
    w_bytes: &[u8],
    act: &PackedQ8KActivations,
    out: &mut [f32],
    n: usize,
) {
    let m = act.rows();
    let nb = act.blocks_per_row();
    let row_bytes = nb * 84;
    let w_base = w_bytes.as_ptr();
    let act_base = act.blocks().as_ptr();
    let mask_03 = _mm256_set1_epi8(0x03);
    let ones16 = _mm256_set1_epi16(1);

    let mut m0 = 0usize;
    while m0 < m {
        let mc = (m - m0).min(32);
        let full4 = mc / 4;
        let rem_start = full4 * 4;
        for r in 0..n {
            // SAFETY: `r < n`.
            let w_row = unsafe { w_base.add(r * row_bytes) };
            let mut acc4 = [_mm_setzero_ps(); 8];
            let mut acc_rem = [0.0f32; 4];
            for blk in 0..nb {
                // SAFETY: `blk < nb`.
                unsafe {
                    let b = w_row.add(blk * 84);
                    let sc = std::slice::from_raw_parts(b, 16);
                    let min_i16 = _mm256_cvtepi8_epi16(_mm_and_si128(
                        _mm_srli_epi16::<4>(_mm_loadu_si128(b.cast::<__m128i>())),
                        _mm_set1_epi8(0x0f),
                    ));
                    let qs_base = b.add(16);
                    let d_w = read_f16_soft(b.add(80));
                    let dmin_w = read_f16_soft(b.add(82));
                    let d_wv = _mm_set1_ps(d_w);
                    let dm_wv = _mm_set1_ps(dmin_w);

                    let mut qw = [_mm256_setzero_si256(); 8];
                    let mut sv = [_mm256_setzero_si256(); 8];
                    for half in 0..2 {
                        let sc_base = half * 8;
                        let qs32 = _mm256_loadu_si256(qs_base.add(half * 32).cast::<__m256i>());
                        let p = half * 4;
                        qw[p] = _mm256_and_si256(qs32, mask_03);
                        qw[p + 1] = _mm256_and_si256(_mm256_srli_epi16::<2>(qs32), mask_03);
                        qw[p + 2] = _mm256_and_si256(_mm256_srli_epi16::<4>(qs32), mask_03);
                        qw[p + 3] = _mm256_and_si256(_mm256_srli_epi16::<6>(qs32), mask_03);
                        for k in 0..4 {
                            let s0 = i32::from(sc[sc_base + 2 * k] & 15);
                            let s1 = i32::from(sc[sc_base + 2 * k + 1] & 15);
                            sv[p + k] = _mm256_set_epi32(s1, s1, s1, s1, s0, s0, s0, s0);
                        }
                    }

                    for (gr, acc_slot) in acc4.iter_mut().enumerate().take(full4) {
                        let t = m0 + gr * 4;
                        let x0 = &*act_base.add(t * nb + blk);
                        let x1 = &*act_base.add((t + 1) * nb + blk);
                        let x2 = &*act_base.add((t + 2) * nb + blk);
                        let x3 = &*act_base.add((t + 3) * nb + blk);
                        let (mut p0, mut p1, mut p2, mut p3) = (
                            _mm256_setzero_si256(),
                            _mm256_setzero_si256(),
                            _mm256_setzero_si256(),
                            _mm256_setzero_si256(),
                        );
                        for j in 0..8 {
                            let off = j * 32;
                            let qj = qw[j];
                            let sj = sv[j];
                            p0 = _mm256_add_epi32(
                                p0,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x0.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                            p1 = _mm256_add_epi32(
                                p1,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x1.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                            p2 = _mm256_add_epi32(
                                p2,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x2.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                            p3 = _mm256_add_epi32(
                                p3,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x3.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                        }
                        let pos4 = hsum4_epi32_avx2(p0, p1, p2, p3);
                        let min4 = hsum4_epi32_avx2(
                            _mm256_madd_epi16(
                                min_i16,
                                _mm256_loadu_si256(x0.bsums.as_ptr().cast::<__m256i>()),
                            ),
                            _mm256_madd_epi16(
                                min_i16,
                                _mm256_loadu_si256(x1.bsums.as_ptr().cast::<__m256i>()),
                            ),
                            _mm256_madd_epi16(
                                min_i16,
                                _mm256_loadu_si256(x2.bsums.as_ptr().cast::<__m256i>()),
                            ),
                            _mm256_madd_epi16(
                                min_i16,
                                _mm256_loadu_si256(x3.bsums.as_ptr().cast::<__m256i>()),
                            ),
                        );
                        let xd4 = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
                        let term = _mm_sub_ps(
                            _mm_mul_ps(_mm_mul_ps(d_wv, xd4), _mm_cvtepi32_ps(pos4)),
                            _mm_mul_ps(_mm_mul_ps(dm_wv, xd4), _mm_cvtepi32_ps(min4)),
                        );
                        *acc_slot = _mm_add_ps(*acc_slot, term);
                    }
                    for t in rem_start..mc {
                        let xt = &*act_base.add((m0 + t) * nb + blk);
                        let mut pt = _mm256_setzero_si256();
                        for j in 0..8 {
                            pt = _mm256_add_epi32(
                                pt,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qw[j],
                                        _mm256_loadu_si256(
                                            xt.qs.as_ptr().add(j * 32).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sv[j],
                                ),
                            );
                        }
                        let pos_a = hsum256_epi32(pt);
                        let min_a = hsum256_epi32(_mm256_madd_epi16(
                            min_i16,
                            _mm256_loadu_si256(xt.bsums.as_ptr().cast::<__m256i>()),
                        ));
                        acc_rem[t - rem_start] +=
                            (d_w * xt.d) * (pos_a as f32) - (dmin_w * xt.d) * (min_a as f32);
                    }
                }
            }
            for gr in 0..full4 {
                let mut tmp = [0.0f32; 4];
                // SAFETY: `tmp` has 4 writable f32 slots.
                unsafe { _mm_storeu_ps(tmp.as_mut_ptr(), acc4[gr]) };
                out[(m0 + gr * 4) * n + r] = tmp[0];
                out[(m0 + gr * 4 + 1) * n + r] = tmp[1];
                out[(m0 + gr * 4 + 2) * n + r] = tmp[2];
                out[(m0 + gr * 4 + 3) * n + r] = tmp[3];
            }
            for t in rem_start..mc {
                out[(m0 + t) * n + r] = acc_rem[t - rem_start];
            }
        }
        m0 += mc;
    }
}

/// Unpack each `Q3_K` super-block ONCE per `MC = 32` activation rows.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matmul_q3_k_intdot_avx2(
    w_bytes: &[u8],
    act: &PackedQ8KActivations,
    out: &mut [f32],
    n: usize,
) {
    let m = act.rows();
    let nb = act.blocks_per_row();
    let row_bytes = nb * 110;
    let w_base = w_bytes.as_ptr();
    let act_base = act.blocks().as_ptr();
    let mask_03 = _mm256_set1_epi8(0x03);
    let bit_4 = _mm256_set1_epi8(4);
    let ones16 = _mm256_set1_epi16(1);

    let mut m0 = 0usize;
    while m0 < m {
        let mc = (m - m0).min(32);
        let full4 = mc / 4;
        let rem_start = full4 * 4;
        for r in 0..n {
            // SAFETY: `r < n`.
            let w_row = unsafe { w_base.add(r * row_bytes) };
            let mut acc4 = [_mm_setzero_ps(); 8];
            let mut acc_rem = [0.0f32; 4];
            for blk in 0..nb {
                // SAFETY: `blk < nb`.
                unsafe {
                    let b = w_row.add(blk * 110);
                    let hm = _mm256_loadu_si256(b.cast::<__m256i>());
                    let qs_base = b.add(32);
                    let sc_i8 = unpack_q3_k_scales_i8(std::slice::from_raw_parts(b.add(96), 12));
                    let sc_i16 =
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(sc_i8.as_ptr().cast::<__m128i>()));
                    let d_w = read_f16_soft(b.add(108));
                    let d_wv = _mm_set1_ps(d_w);

                    let mut qw = [_mm256_setzero_si256(); 8];
                    let mut sv = [_mm256_setzero_si256(); 8];
                    for half in 0..2 {
                        let g_base = half * 8;
                        let p = half * 4;
                        let m0_v = _mm256_set1_epi8((1u8 << (half * 4)) as i8);
                        let m1_v = _mm256_set1_epi8((1u8 << (half * 4 + 1)) as i8);
                        let m2_v = _mm256_set1_epi8((1u8 << (half * 4 + 2)) as i8);
                        let m3_v = _mm256_set1_epi8((1u8 << (half * 4 + 3)) as i8);
                        let qs32 = _mm256_loadu_si256(qs_base.add(half * 32).cast::<__m256i>());
                        qw[p] = _mm256_or_si256(
                            _mm256_and_si256(qs32, mask_03),
                            _mm256_and_si256(
                                _mm256_cmpeq_epi8(_mm256_and_si256(hm, m0_v), m0_v),
                                bit_4,
                            ),
                        );
                        qw[p + 1] = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<2>(qs32), mask_03),
                            _mm256_and_si256(
                                _mm256_cmpeq_epi8(_mm256_and_si256(hm, m1_v), m1_v),
                                bit_4,
                            ),
                        );
                        qw[p + 2] = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(qs32), mask_03),
                            _mm256_and_si256(
                                _mm256_cmpeq_epi8(_mm256_and_si256(hm, m2_v), m2_v),
                                bit_4,
                            ),
                        );
                        qw[p + 3] = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<6>(qs32), mask_03),
                            _mm256_and_si256(
                                _mm256_cmpeq_epi8(_mm256_and_si256(hm, m3_v), m3_v),
                                bit_4,
                            ),
                        );
                        for k in 0..4 {
                            let s0 = i32::from(sc_i8[g_base + 2 * k]);
                            let s1 = i32::from(sc_i8[g_base + 2 * k + 1]);
                            sv[p + k] = _mm256_set_epi32(s1, s1, s1, s1, s0, s0, s0, s0);
                        }
                    }

                    for (gr, acc_slot) in acc4.iter_mut().enumerate().take(full4) {
                        let t = m0 + gr * 4;
                        let x0 = &*act_base.add(t * nb + blk);
                        let x1 = &*act_base.add((t + 1) * nb + blk);
                        let x2 = &*act_base.add((t + 2) * nb + blk);
                        let x3 = &*act_base.add((t + 3) * nb + blk);
                        let (mut r0, mut r1, mut r2, mut r3) = (
                            _mm256_setzero_si256(),
                            _mm256_setzero_si256(),
                            _mm256_setzero_si256(),
                            _mm256_setzero_si256(),
                        );
                        for j in 0..8 {
                            let off = j * 32;
                            let qj = qw[j];
                            let sj = sv[j];
                            r0 = _mm256_add_epi32(
                                r0,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x0.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                            r1 = _mm256_add_epi32(
                                r1,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x1.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                            r2 = _mm256_add_epi32(
                                r2,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x2.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                            r3 = _mm256_add_epi32(
                                r3,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qj,
                                        _mm256_loadu_si256(
                                            x3.qs.as_ptr().add(off).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sj,
                                ),
                            );
                        }
                        let raw4 = hsum4_epi32_avx2(r0, r1, r2, r3);
                        let bs4 = hsum4_epi32_avx2(
                            _mm256_madd_epi16(
                                sc_i16,
                                _mm256_loadu_si256(x0.bsums.as_ptr().cast::<__m256i>()),
                            ),
                            _mm256_madd_epi16(
                                sc_i16,
                                _mm256_loadu_si256(x1.bsums.as_ptr().cast::<__m256i>()),
                            ),
                            _mm256_madd_epi16(
                                sc_i16,
                                _mm256_loadu_si256(x2.bsums.as_ptr().cast::<__m256i>()),
                            ),
                            _mm256_madd_epi16(
                                sc_i16,
                                _mm256_loadu_si256(x3.bsums.as_ptr().cast::<__m256i>()),
                            ),
                        );
                        let sums4 = _mm_sub_epi32(raw4, _mm_slli_epi32::<2>(bs4));
                        let xd4 = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
                        *acc_slot =
                            _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), _mm_mul_ps(d_wv, xd4), *acc_slot);
                    }
                    for t in rem_start..mc {
                        let xt = &*act_base.add((m0 + t) * nb + blk);
                        let mut rt = _mm256_setzero_si256();
                        for j in 0..8 {
                            rt = _mm256_add_epi32(
                                rt,
                                _mm256_mullo_epi32(
                                    dot_u8_i8_32_vec(
                                        qw[j],
                                        _mm256_loadu_si256(
                                            xt.qs.as_ptr().add(j * 32).cast::<__m256i>(),
                                        ),
                                        ones16,
                                    ),
                                    sv[j],
                                ),
                            );
                        }
                        let bs = hsum256_epi32(_mm256_madd_epi16(
                            sc_i16,
                            _mm256_loadu_si256(xt.bsums.as_ptr().cast::<__m256i>()),
                        ));
                        let acc = hsum256_epi32(rt) - (bs << 2);
                        acc_rem[t - rem_start] =
                            (acc as f32).mul_add(d_w * xt.d, acc_rem[t - rem_start]);
                    }
                }
            }
            for gr in 0..full4 {
                let mut tmp = [0.0f32; 4];
                // SAFETY: `tmp` has 4 writable f32 slots.
                unsafe { _mm_storeu_ps(tmp.as_mut_ptr(), acc4[gr]) };
                out[(m0 + gr * 4) * n + r] = tmp[0];
                out[(m0 + gr * 4 + 1) * n + r] = tmp[1];
                out[(m0 + gr * 4 + 2) * n + r] = tmp[2];
                out[(m0 + gr * 4 + 3) * n + r] = tmp[3];
            }
            for t in rem_start..mc {
                out[(m0 + t) * n + r] = acc_rem[t - rem_start];
            }
        }
        m0 += mc;
    }
}

// ============================================================================
// Direct Single-Block Integer Accumulator Inspection Helpers (For Qualification)
// ============================================================================

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn inspect_legacy_block_int_acc_avx2(
    tag: u8,
    w_blk: &[u8],
    act: &Q8_0ActBlock,
) -> i32 {
    let mask_0f_128 = _mm_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128,
    );
    let bit_16 = _mm256_set1_epi8(16);
    // SAFETY: Caller validated `w_blk` length for `tag` and `act.qs` invariants.
    unsafe {
        let xq = _mm256_loadu_si256(act.qs.as_ptr().cast::<__m256i>());
        match tag {
            0 => q8_0_block_int_acc_avx2(w_blk.as_ptr(), xq, ones16),
            1 => q4_0_block_int_acc_avx2(w_blk.as_ptr(), xq, act.sum_q, mask_0f_128, ones16),
            2 => q4_1_block_int_acc_avx2(w_blk.as_ptr(), xq, mask_0f_128, ones16),
            3 => q5_0_block_int_acc_avx2(
                w_blk.as_ptr(),
                xq,
                act.sum_q,
                mask_0f_128,
                shuf,
                bit_mask,
                bit_16,
                ones16,
            ),
            4 => q5_1_block_int_acc_avx2(
                w_blk.as_ptr(),
                xq,
                mask_0f_128,
                shuf,
                bit_mask,
                bit_16,
                ones16,
            ),
            _ => unreachable!(),
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn inspect_kquant_block_int_acc_avx2(
    tag: u8,
    w_blk: &[u8],
    act: &Q8_KActBlock,
) -> (i32, i32) {
    let mask_0f = _mm256_set1_epi8(0x0f);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mask_0c = _mm256_set1_epi8(0x0c);
    let mask_30 = _mm256_set1_epi8(0x30);
    let bit_16 = _mm256_set1_epi8(16);
    let bit_4 = _mm256_set1_epi8(4);
    let ones16 = _mm256_set1_epi16(1);
    // SAFETY: Caller validated `w_blk` length for `tag` and `act.qs` invariants.
    unsafe {
        match tag {
            5 => q4_k_block_int_acc_avx2(w_blk.as_ptr(), act, mask_0f, ones16),
            6 => q5_k_block_int_acc_avx2(w_blk.as_ptr(), act, mask_0f, bit_16, ones16),
            7 => (
                q6_k_block_int_acc_avx2(
                    w_blk.as_ptr(),
                    act,
                    mask_0f,
                    mask_03,
                    mask_0c,
                    mask_30,
                    ones16,
                ),
                0,
            ),
            8 => q2_k_block_int_acc_avx2(w_blk.as_ptr(), act, mask_03, ones16),
            9 => (
                q3_k_block_int_acc_avx2(w_blk.as_ptr(), act, mask_03, bit_4, ones16),
                0,
            ),
            _ => unreachable!(),
        }
    }
}
