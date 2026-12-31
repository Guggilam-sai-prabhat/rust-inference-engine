//! Audited `x86_64` `AVX2 + FMA (+ F16C)` exact FP32 SIMD kernels (`ExactFp32Simd`)
//! completing 10/10 RIF 1.1 block encoding coverage: `Q4_0`, `Q4_1`, `Q5_1`,
//! `Q5_K`, `Q2_K`, and `Q3_K` (both fused `NR = 4` `matvec` and AVX2-decoded
//! conflict-free `A_pack` `MR = 6, NR = 2` `matmul`).
//!
//! # Safety Contract
//! All public safe wrappers in `lib.rs` require capability proof tokens
//! (`Avx2FmaToken` / `Avx2FmaF16cToken`) and validate exact slice lengths,
//! block geometry, and output ownership before calling into this module.
//! All memory accesses use unaligned SIMD loads/stores (`_mm*_loadu_*`,
//! `_mm*_storeu_*`) with bounds proven by validated `k` and `n`.
#![allow(unsafe_code)]

use crate::x86_avx2::{
    dot_q6_plane_avx2, f16_bits_to_f32_f16c, gemm_panel_pair_f32_avx2, gemm_panel_single_f32_avx2,
    hsum256_ps, prefetch_t0, store_q6_plane_avx2,
};
use crate::{
    f16_bits_to_f32_scalar, pack_activation_panel, q4_k_scale_and_min, PackedActivationStrip,
    GEMM_KC, GEMM_MC, GEMM_NC,
};
use std::arch::x86_64::*;

#[inline]
fn q3_k_group_scale(sc: &[u8], group: usize) -> f32 {
    let low = (sc[group % 8] >> (4 * (group / 8))) & 15;
    let high = (sc[8 + group % 4] >> (2 * (group / 4))) & 3;
    (i32::from(low | (high << 4)) - 32) as f32
}

// ============================================================================
// 1. Q4_0 Exact FP32 SIMD Matvec (F16C & non-F16C) + Matmul
// ============================================================================

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn q4_0_block_dot_core(
    d: f32,
    qs_ptr: *const u8,
    x0: __m256,
    x1: __m256,
    x2: __m256,
    x3: __m256,
    mask_0f_128: __m128i,
    sub_8: __m256i,
    acc: __m256,
) -> __m256 {
    // SAFETY: Caller guarantees `qs_ptr` points to 16 readable bytes within a Q4_0 block.
    let qs = unsafe { _mm_loadu_si128(qs_ptr.cast::<__m128i>()) };
    let lo_bytes = _mm_and_si128(qs, mask_0f_128);
    let hi_bytes = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask_0f_128);

    let f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo_bytes), sub_8));
    let f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
        _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo_bytes)),
        sub_8,
    ));
    let f2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi_bytes), sub_8));
    let f3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
        _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi_bytes)),
        sub_8,
    ));

    let p0 = _mm256_fmadd_ps(f2, x2, _mm256_mul_ps(f0, x0));
    let p1 = _mm256_fmadd_ps(f3, x3, _mm256_mul_ps(f1, x1));
    _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_add_ps(p0, p1), acc)
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn matvec_q4_0_f16c_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let num_blocks = k / 32;
    let row_bytes = num_blocks * 18;
    let w_base = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();
    let mask_0f_128 = _mm_set1_epi8(0x0f);
    let sub_8 = _mm256_set1_epi32(8);

    let mut r = 0usize;
    while r + 4 <= n {
        // SAFETY: `r + 3 < n` and `w_bytes.len() == n * row_bytes`.
        let (p0, p1, p2, p3) = unsafe {
            (
                w_base.add(r * row_bytes),
                w_base.add((r + 1) * row_bytes),
                w_base.add((r + 2) * row_bytes),
                w_base.add((r + 3) * row_bytes),
            )
        };
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        for blk in 0..num_blocks {
            let boff = blk * 18;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`, so `boff + 18 <= row_bytes` and `xoff + 32 <= k`.
            unsafe {
                if blk + 4 < num_blocks {
                    let pf = (blk + 4) * 18;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                let d0 =
                    f16_bits_to_f32_f16c(u16::from_le_bytes([*p0.add(boff), *p0.add(boff + 1)]));
                let d1 =
                    f16_bits_to_f32_f16c(u16::from_le_bytes([*p1.add(boff), *p1.add(boff + 1)]));
                let d2 =
                    f16_bits_to_f32_f16c(u16::from_le_bytes([*p2.add(boff), *p2.add(boff + 1)]));
                let d3 =
                    f16_bits_to_f32_f16c(u16::from_le_bytes([*p3.add(boff), *p3.add(boff + 1)]));
                a0 = q4_0_block_dot_core(
                    d0,
                    p0.add(boff + 2),
                    x0,
                    x1,
                    x2,
                    x3,
                    mask_0f_128,
                    sub_8,
                    a0,
                );
                a1 = q4_0_block_dot_core(
                    d1,
                    p1.add(boff + 2),
                    x0,
                    x1,
                    x2,
                    x3,
                    mask_0f_128,
                    sub_8,
                    a1,
                );
                a2 = q4_0_block_dot_core(
                    d2,
                    p2.add(boff + 2),
                    x0,
                    x1,
                    x2,
                    x3,
                    mask_0f_128,
                    sub_8,
                    a2,
                );
                a3 = q4_0_block_dot_core(
                    d3,
                    p3.add(boff + 2),
                    x0,
                    x1,
                    x2,
                    x3,
                    mask_0f_128,
                    sub_8,
                    a3,
                );
            }
        }
        // SAFETY: AVX2 enabled by target_feature.
        unsafe {
            out[r] = hsum256_ps(a0);
            out[r + 1] = hsum256_ps(a1);
            out[r + 2] = hsum256_ps(a2);
            out[r + 3] = hsum256_ps(a3);
        }
        r += 4;
    }

    while r < n {
        // SAFETY: `r < n`.
        let p0 = unsafe { w_base.add(r * row_bytes) };
        let mut a0 = _mm256_setzero_ps();
        for blk in 0..num_blocks {
            let boff = blk * 18;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                let d0 =
                    f16_bits_to_f32_f16c(u16::from_le_bytes([*p0.add(boff), *p0.add(boff + 1)]));
                a0 = q4_0_block_dot_core(
                    d0,
                    p0.add(boff + 2),
                    x0,
                    x1,
                    x2,
                    x3,
                    mask_0f_128,
                    sub_8,
                    a0,
                );
            }
        }
        // SAFETY: AVX2 enabled.
        out[r] = unsafe { hsum256_ps(a0) };
        r += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_q4_0_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let num_blocks = k / 32;
    let row_bytes = num_blocks * 18;
    let w_base = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();
    let mask_0f_128 = _mm_set1_epi8(0x0f);
    let sub_8 = _mm256_set1_epi32(8);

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
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        for blk in 0..num_blocks {
            let boff = blk * 18;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                let d0 =
                    f16_bits_to_f32_scalar(u16::from_le_bytes([*p0.add(boff), *p0.add(boff + 1)]));
                let d1 =
                    f16_bits_to_f32_scalar(u16::from_le_bytes([*p1.add(boff), *p1.add(boff + 1)]));
                let d2 =
                    f16_bits_to_f32_scalar(u16::from_le_bytes([*p2.add(boff), *p2.add(boff + 1)]));
                let d3 =
                    f16_bits_to_f32_scalar(u16::from_le_bytes([*p3.add(boff), *p3.add(boff + 1)]));
                a0 = q4_0_block_dot_core(
                    d0,
                    p0.add(boff + 2),
                    x0,
                    x1,
                    x2,
                    x3,
                    mask_0f_128,
                    sub_8,
                    a0,
                );
                a1 = q4_0_block_dot_core(
                    d1,
                    p1.add(boff + 2),
                    x0,
                    x1,
                    x2,
                    x3,
                    mask_0f_128,
                    sub_8,
                    a1,
                );
                a2 = q4_0_block_dot_core(
                    d2,
                    p2.add(boff + 2),
                    x0,
                    x1,
                    x2,
                    x3,
                    mask_0f_128,
                    sub_8,
                    a2,
                );
                a3 = q4_0_block_dot_core(
                    d3,
                    p3.add(boff + 2),
                    x0,
                    x1,
                    x2,
                    x3,
                    mask_0f_128,
                    sub_8,
                    a3,
                );
            }
        }
        // SAFETY: AVX2 enabled.
        unsafe {
            out[r] = hsum256_ps(a0);
            out[r + 1] = hsum256_ps(a1);
            out[r + 2] = hsum256_ps(a2);
            out[r + 3] = hsum256_ps(a3);
        }
        r += 4;
    }

    while r < n {
        // SAFETY: `r < n`.
        let p0 = unsafe { w_base.add(r * row_bytes) };
        let mut a0 = _mm256_setzero_ps();
        for blk in 0..num_blocks {
            let boff = blk * 18;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                let d0 =
                    f16_bits_to_f32_scalar(u16::from_le_bytes([*p0.add(boff), *p0.add(boff + 1)]));
                a0 = q4_0_block_dot_core(
                    d0,
                    p0.add(boff + 2),
                    x0,
                    x1,
                    x2,
                    x3,
                    mask_0f_128,
                    sub_8,
                    a0,
                );
            }
        }
        // SAFETY: AVX2 enabled.
        out[r] = unsafe { hsum256_ps(a0) };
        r += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_q4_0_block_avx2(blk_ptr: *const u8, dst: *mut f32) {
    let mask_0f = _mm_set1_epi8(0x0f);
    let sub_8 = _mm256_set1_epi32(8);
    // SAFETY: Caller guarantees 18-byte Q4_0 block at `blk_ptr` and 32 f32s at `dst`.
    unsafe {
        let d = _mm256_set1_ps(f16_bits_to_f32_scalar(u16::from_le_bytes([
            *blk_ptr,
            *blk_ptr.add(1),
        ])));
        let qs = _mm_loadu_si128(blk_ptr.add(2).cast::<__m128i>());
        let lo = _mm_and_si128(qs, mask_0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask_0f);
        _mm256_storeu_ps(
            dst,
            _mm256_mul_ps(
                d,
                _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), sub_8)),
            ),
        );
        _mm256_storeu_ps(
            dst.add(8),
            _mm256_mul_ps(
                d,
                _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo)),
                    sub_8,
                )),
            ),
        );
        _mm256_storeu_ps(
            dst.add(16),
            _mm256_mul_ps(
                d,
                _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), sub_8)),
            ),
        );
        _mm256_storeu_ps(
            dst.add(24),
            _mm256_mul_ps(
                d,
                _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi)),
                    sub_8,
                )),
            ),
        );
    }
}

// ============================================================================
// 2. Q4_1 Exact FP32 SIMD Matvec (F16C & non-F16C) + Matmul
// ============================================================================

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn q4_1_block_dot_core(
    d: f32,
    m: f32,
    qs_ptr: *const u8,
    x0: __m256,
    x1: __m256,
    x2: __m256,
    x3: __m256,
    x_blk_sum: __m256,
    mask_0f_128: __m128i,
    acc: __m256,
) -> __m256 {
    // SAFETY: Caller guarantees `qs_ptr` points to 16 readable bytes within a Q4_1 block.
    let qs = unsafe { _mm_loadu_si128(qs_ptr.cast::<__m128i>()) };
    let lo_bytes = _mm_and_si128(qs, mask_0f_128);
    let hi_bytes = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask_0f_128);

    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_bytes));
    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo_bytes)));
    let f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_bytes));
    let f3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi_bytes)));

    let p0 = _mm256_fmadd_ps(f2, x2, _mm256_mul_ps(f0, x0));
    let p1 = _mm256_fmadd_ps(f3, x3, _mm256_mul_ps(f1, x1));
    let acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_add_ps(p0, p1), acc);
    _mm256_fmadd_ps(_mm256_set1_ps(m), x_blk_sum, acc1)
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn matvec_q4_1_f16c_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let num_blocks = k / 32;
    let row_bytes = num_blocks * 20;
    let w_base = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();
    let mask_0f_128 = _mm_set1_epi8(0x0f);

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
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        for blk in 0..num_blocks {
            let boff = blk * 20;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`, `boff + 20 <= row_bytes`, `xoff + 32 <= k`.
            unsafe {
                if blk + 4 < num_blocks {
                    let pf = (blk + 4) * 20;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                let x_sum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                let d0 =
                    f16_bits_to_f32_f16c(u16::from_le_bytes([*p0.add(boff), *p0.add(boff + 1)]));
                let m0 = f16_bits_to_f32_f16c(u16::from_le_bytes([
                    *p0.add(boff + 2),
                    *p0.add(boff + 3),
                ]));
                let d1 =
                    f16_bits_to_f32_f16c(u16::from_le_bytes([*p1.add(boff), *p1.add(boff + 1)]));
                let m1 = f16_bits_to_f32_f16c(u16::from_le_bytes([
                    *p1.add(boff + 2),
                    *p1.add(boff + 3),
                ]));
                let d2 =
                    f16_bits_to_f32_f16c(u16::from_le_bytes([*p2.add(boff), *p2.add(boff + 1)]));
                let m2 = f16_bits_to_f32_f16c(u16::from_le_bytes([
                    *p2.add(boff + 2),
                    *p2.add(boff + 3),
                ]));
                let d3 =
                    f16_bits_to_f32_f16c(u16::from_le_bytes([*p3.add(boff), *p3.add(boff + 1)]));
                let m3 = f16_bits_to_f32_f16c(u16::from_le_bytes([
                    *p3.add(boff + 2),
                    *p3.add(boff + 3),
                ]));
                a0 = q4_1_block_dot_core(
                    d0,
                    m0,
                    p0.add(boff + 4),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    mask_0f_128,
                    a0,
                );
                a1 = q4_1_block_dot_core(
                    d1,
                    m1,
                    p1.add(boff + 4),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    mask_0f_128,
                    a1,
                );
                a2 = q4_1_block_dot_core(
                    d2,
                    m2,
                    p2.add(boff + 4),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    mask_0f_128,
                    a2,
                );
                a3 = q4_1_block_dot_core(
                    d3,
                    m3,
                    p3.add(boff + 4),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    mask_0f_128,
                    a3,
                );
            }
        }
        // SAFETY: AVX2 enabled.
        unsafe {
            out[r] = hsum256_ps(a0);
            out[r + 1] = hsum256_ps(a1);
            out[r + 2] = hsum256_ps(a2);
            out[r + 3] = hsum256_ps(a3);
        }
        r += 4;
    }

    while r < n {
        // SAFETY: `r < n`.
        let p0 = unsafe { w_base.add(r * row_bytes) };
        let mut a0 = _mm256_setzero_ps();
        for blk in 0..num_blocks {
            let boff = blk * 20;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                let x_sum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                let d0 =
                    f16_bits_to_f32_f16c(u16::from_le_bytes([*p0.add(boff), *p0.add(boff + 1)]));
                let m0 = f16_bits_to_f32_f16c(u16::from_le_bytes([
                    *p0.add(boff + 2),
                    *p0.add(boff + 3),
                ]));
                a0 = q4_1_block_dot_core(
                    d0,
                    m0,
                    p0.add(boff + 4),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    mask_0f_128,
                    a0,
                );
            }
        }
        // SAFETY: AVX2 enabled.
        out[r] = unsafe { hsum256_ps(a0) };
        r += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_q4_1_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let num_blocks = k / 32;
    let row_bytes = num_blocks * 20;
    let w_base = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();
    let mask_0f_128 = _mm_set1_epi8(0x0f);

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
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        for blk in 0..num_blocks {
            let boff = blk * 20;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                let x_sum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                let d0 =
                    f16_bits_to_f32_scalar(u16::from_le_bytes([*p0.add(boff), *p0.add(boff + 1)]));
                let m0 = f16_bits_to_f32_scalar(u16::from_le_bytes([
                    *p0.add(boff + 2),
                    *p0.add(boff + 3),
                ]));
                let d1 =
                    f16_bits_to_f32_scalar(u16::from_le_bytes([*p1.add(boff), *p1.add(boff + 1)]));
                let m1 = f16_bits_to_f32_scalar(u16::from_le_bytes([
                    *p1.add(boff + 2),
                    *p1.add(boff + 3),
                ]));
                let d2 =
                    f16_bits_to_f32_scalar(u16::from_le_bytes([*p2.add(boff), *p2.add(boff + 1)]));
                let m2 = f16_bits_to_f32_scalar(u16::from_le_bytes([
                    *p2.add(boff + 2),
                    *p2.add(boff + 3),
                ]));
                let d3 =
                    f16_bits_to_f32_scalar(u16::from_le_bytes([*p3.add(boff), *p3.add(boff + 1)]));
                let m3 = f16_bits_to_f32_scalar(u16::from_le_bytes([
                    *p3.add(boff + 2),
                    *p3.add(boff + 3),
                ]));
                a0 = q4_1_block_dot_core(
                    d0,
                    m0,
                    p0.add(boff + 4),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    mask_0f_128,
                    a0,
                );
                a1 = q4_1_block_dot_core(
                    d1,
                    m1,
                    p1.add(boff + 4),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    mask_0f_128,
                    a1,
                );
                a2 = q4_1_block_dot_core(
                    d2,
                    m2,
                    p2.add(boff + 4),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    mask_0f_128,
                    a2,
                );
                a3 = q4_1_block_dot_core(
                    d3,
                    m3,
                    p3.add(boff + 4),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    mask_0f_128,
                    a3,
                );
            }
        }
        // SAFETY: AVX2 enabled.
        unsafe {
            out[r] = hsum256_ps(a0);
            out[r + 1] = hsum256_ps(a1);
            out[r + 2] = hsum256_ps(a2);
            out[r + 3] = hsum256_ps(a3);
        }
        r += 4;
    }

    while r < n {
        // SAFETY: `r < n`.
        let p0 = unsafe { w_base.add(r * row_bytes) };
        let mut a0 = _mm256_setzero_ps();
        for blk in 0..num_blocks {
            let boff = blk * 20;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                let x_sum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                let d0 =
                    f16_bits_to_f32_scalar(u16::from_le_bytes([*p0.add(boff), *p0.add(boff + 1)]));
                let m0 = f16_bits_to_f32_scalar(u16::from_le_bytes([
                    *p0.add(boff + 2),
                    *p0.add(boff + 3),
                ]));
                a0 = q4_1_block_dot_core(
                    d0,
                    m0,
                    p0.add(boff + 4),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    mask_0f_128,
                    a0,
                );
            }
        }
        // SAFETY: AVX2 enabled.
        out[r] = unsafe { hsum256_ps(a0) };
        r += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_q4_1_block_avx2(blk_ptr: *const u8, dst: *mut f32) {
    let mask_0f = _mm_set1_epi8(0x0f);
    // SAFETY: Caller guarantees 20-byte Q4_1 block at `blk_ptr` and 32 f32s at `dst`.
    unsafe {
        let d = _mm256_set1_ps(f16_bits_to_f32_scalar(u16::from_le_bytes([
            *blk_ptr,
            *blk_ptr.add(1),
        ])));
        let m = _mm256_set1_ps(f16_bits_to_f32_scalar(u16::from_le_bytes([
            *blk_ptr.add(2),
            *blk_ptr.add(3),
        ])));
        let qs = _mm_loadu_si128(blk_ptr.add(4).cast::<__m128i>());
        let lo = _mm_and_si128(qs, mask_0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask_0f);
        _mm256_storeu_ps(
            dst,
            _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), m),
        );
        _mm256_storeu_ps(
            dst.add(8),
            _mm256_fmadd_ps(
                d,
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo))),
                m,
            ),
        );
        _mm256_storeu_ps(
            dst.add(16),
            _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), m),
        );
        _mm256_storeu_ps(
            dst.add(24),
            _mm256_fmadd_ps(
                d,
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi))),
                m,
            ),
        );
    }
}

// ============================================================================
// 3. Q5_1 Exact FP32 SIMD Matvec (F16C & non-F16C) + Matmul
// ============================================================================

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn q5_1_block_dot_core(
    d: f32,
    m: f32,
    qh_ptr: *const u8,
    qs_ptr: *const u8,
    x0: __m256,
    x1: __m256,
    x2: __m256,
    x3: __m256,
    x_blk_sum: __m256,
    bit_mask: __m256i,
    zeros: __m256i,
    add_16: __m256i,
    mask_0f_128: __m128i,
    acc: __m256,
) -> __m256 {
    // SAFETY: Caller guarantees 4 readable bytes at `qh_ptr` and 16 readable bytes at `qs_ptr`.
    let (qh0, qh1, qh2, qh3, qs) = unsafe {
        (
            i32::from(*qh_ptr),
            i32::from(*qh_ptr.add(1)),
            i32::from(*qh_ptr.add(2)),
            i32::from(*qh_ptr.add(3)),
            _mm_loadu_si128(qs_ptr.cast::<__m128i>()),
        )
    };
    let lo_bytes = _mm_and_si128(qs, mask_0f_128);
    let hi_bytes = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask_0f_128);

    // `andnot(cmpeq(qh & bit_mask, 0), 16)` yields 16 where bit==1 and 0 where bit==0.
    let h0 = _mm256_andnot_si256(
        _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(qh0), bit_mask), zeros),
        add_16,
    );
    let f0 = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_cvtepu8_epi32(lo_bytes), h0));

    let h1 = _mm256_andnot_si256(
        _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(qh1), bit_mask), zeros),
        add_16,
    );
    let f1 = _mm256_cvtepi32_ps(_mm256_add_epi32(
        _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo_bytes)),
        h1,
    ));

    let h2 = _mm256_andnot_si256(
        _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(qh2), bit_mask), zeros),
        add_16,
    );
    let f2 = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_cvtepu8_epi32(hi_bytes), h2));

    let h3 = _mm256_andnot_si256(
        _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(qh3), bit_mask), zeros),
        add_16,
    );
    let f3 = _mm256_cvtepi32_ps(_mm256_add_epi32(
        _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi_bytes)),
        h3,
    ));

    let p0 = _mm256_fmadd_ps(f2, x2, _mm256_mul_ps(f0, x0));
    let p1 = _mm256_fmadd_ps(f3, x3, _mm256_mul_ps(f1, x1));
    let acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_add_ps(p0, p1), acc);
    _mm256_fmadd_ps(_mm256_set1_ps(m), x_blk_sum, acc1)
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn matvec_q5_1_f16c_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let num_blocks = k / 32;
    let row_bytes = num_blocks * 24;
    let w_base = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();
    let bit_mask = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let zeros = _mm256_setzero_si256();
    let add_16 = _mm256_set1_epi32(16);
    let mask_0f_128 = _mm_set1_epi8(0x0f);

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
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        for blk in 0..num_blocks {
            let boff = blk * 24;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`, `boff + 24 <= row_bytes`, `xoff + 32 <= k`.
            unsafe {
                if blk + 4 < num_blocks {
                    let pf = (blk + 4) * 24;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                let x_sum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                let d0 =
                    f16_bits_to_f32_f16c(u16::from_le_bytes([*p0.add(boff), *p0.add(boff + 1)]));
                let m0 = f16_bits_to_f32_f16c(u16::from_le_bytes([
                    *p0.add(boff + 2),
                    *p0.add(boff + 3),
                ]));
                let d1 =
                    f16_bits_to_f32_f16c(u16::from_le_bytes([*p1.add(boff), *p1.add(boff + 1)]));
                let m1 = f16_bits_to_f32_f16c(u16::from_le_bytes([
                    *p1.add(boff + 2),
                    *p1.add(boff + 3),
                ]));
                let d2 =
                    f16_bits_to_f32_f16c(u16::from_le_bytes([*p2.add(boff), *p2.add(boff + 1)]));
                let m2 = f16_bits_to_f32_f16c(u16::from_le_bytes([
                    *p2.add(boff + 2),
                    *p2.add(boff + 3),
                ]));
                let d3 =
                    f16_bits_to_f32_f16c(u16::from_le_bytes([*p3.add(boff), *p3.add(boff + 1)]));
                let m3 = f16_bits_to_f32_f16c(u16::from_le_bytes([
                    *p3.add(boff + 2),
                    *p3.add(boff + 3),
                ]));
                a0 = q5_1_block_dot_core(
                    d0,
                    m0,
                    p0.add(boff + 4),
                    p0.add(boff + 8),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    bit_mask,
                    zeros,
                    add_16,
                    mask_0f_128,
                    a0,
                );
                a1 = q5_1_block_dot_core(
                    d1,
                    m1,
                    p1.add(boff + 4),
                    p1.add(boff + 8),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    bit_mask,
                    zeros,
                    add_16,
                    mask_0f_128,
                    a1,
                );
                a2 = q5_1_block_dot_core(
                    d2,
                    m2,
                    p2.add(boff + 4),
                    p2.add(boff + 8),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    bit_mask,
                    zeros,
                    add_16,
                    mask_0f_128,
                    a2,
                );
                a3 = q5_1_block_dot_core(
                    d3,
                    m3,
                    p3.add(boff + 4),
                    p3.add(boff + 8),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    bit_mask,
                    zeros,
                    add_16,
                    mask_0f_128,
                    a3,
                );
            }
        }
        // SAFETY: AVX2 enabled.
        unsafe {
            out[r] = hsum256_ps(a0);
            out[r + 1] = hsum256_ps(a1);
            out[r + 2] = hsum256_ps(a2);
            out[r + 3] = hsum256_ps(a3);
        }
        r += 4;
    }

    while r < n {
        // SAFETY: `r < n`.
        let p0 = unsafe { w_base.add(r * row_bytes) };
        let mut a0 = _mm256_setzero_ps();
        for blk in 0..num_blocks {
            let boff = blk * 24;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                let x_sum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                let d0 =
                    f16_bits_to_f32_f16c(u16::from_le_bytes([*p0.add(boff), *p0.add(boff + 1)]));
                let m0 = f16_bits_to_f32_f16c(u16::from_le_bytes([
                    *p0.add(boff + 2),
                    *p0.add(boff + 3),
                ]));
                a0 = q5_1_block_dot_core(
                    d0,
                    m0,
                    p0.add(boff + 4),
                    p0.add(boff + 8),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    bit_mask,
                    zeros,
                    add_16,
                    mask_0f_128,
                    a0,
                );
            }
        }
        // SAFETY: AVX2 enabled.
        out[r] = unsafe { hsum256_ps(a0) };
        r += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_q5_1_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let num_blocks = k / 32;
    let row_bytes = num_blocks * 24;
    let w_base = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();
    let bit_mask = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let zeros = _mm256_setzero_si256();
    let add_16 = _mm256_set1_epi32(16);
    let mask_0f_128 = _mm_set1_epi8(0x0f);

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
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        for blk in 0..num_blocks {
            let boff = blk * 24;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                let x_sum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                let d0 =
                    f16_bits_to_f32_scalar(u16::from_le_bytes([*p0.add(boff), *p0.add(boff + 1)]));
                let m0 = f16_bits_to_f32_scalar(u16::from_le_bytes([
                    *p0.add(boff + 2),
                    *p0.add(boff + 3),
                ]));
                let d1 =
                    f16_bits_to_f32_scalar(u16::from_le_bytes([*p1.add(boff), *p1.add(boff + 1)]));
                let m1 = f16_bits_to_f32_scalar(u16::from_le_bytes([
                    *p1.add(boff + 2),
                    *p1.add(boff + 3),
                ]));
                let d2 =
                    f16_bits_to_f32_scalar(u16::from_le_bytes([*p2.add(boff), *p2.add(boff + 1)]));
                let m2 = f16_bits_to_f32_scalar(u16::from_le_bytes([
                    *p2.add(boff + 2),
                    *p2.add(boff + 3),
                ]));
                let d3 =
                    f16_bits_to_f32_scalar(u16::from_le_bytes([*p3.add(boff), *p3.add(boff + 1)]));
                let m3 = f16_bits_to_f32_scalar(u16::from_le_bytes([
                    *p3.add(boff + 2),
                    *p3.add(boff + 3),
                ]));
                a0 = q5_1_block_dot_core(
                    d0,
                    m0,
                    p0.add(boff + 4),
                    p0.add(boff + 8),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    bit_mask,
                    zeros,
                    add_16,
                    mask_0f_128,
                    a0,
                );
                a1 = q5_1_block_dot_core(
                    d1,
                    m1,
                    p1.add(boff + 4),
                    p1.add(boff + 8),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    bit_mask,
                    zeros,
                    add_16,
                    mask_0f_128,
                    a1,
                );
                a2 = q5_1_block_dot_core(
                    d2,
                    m2,
                    p2.add(boff + 4),
                    p2.add(boff + 8),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    bit_mask,
                    zeros,
                    add_16,
                    mask_0f_128,
                    a2,
                );
                a3 = q5_1_block_dot_core(
                    d3,
                    m3,
                    p3.add(boff + 4),
                    p3.add(boff + 8),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    bit_mask,
                    zeros,
                    add_16,
                    mask_0f_128,
                    a3,
                );
            }
        }
        // SAFETY: AVX2 enabled.
        unsafe {
            out[r] = hsum256_ps(a0);
            out[r + 1] = hsum256_ps(a1);
            out[r + 2] = hsum256_ps(a2);
            out[r + 3] = hsum256_ps(a3);
        }
        r += 4;
    }

    while r < n {
        // SAFETY: `r < n`.
        let p0 = unsafe { w_base.add(r * row_bytes) };
        let mut a0 = _mm256_setzero_ps();
        for blk in 0..num_blocks {
            let boff = blk * 24;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                let x_sum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                let d0 =
                    f16_bits_to_f32_scalar(u16::from_le_bytes([*p0.add(boff), *p0.add(boff + 1)]));
                let m0 = f16_bits_to_f32_scalar(u16::from_le_bytes([
                    *p0.add(boff + 2),
                    *p0.add(boff + 3),
                ]));
                a0 = q5_1_block_dot_core(
                    d0,
                    m0,
                    p0.add(boff + 4),
                    p0.add(boff + 8),
                    x0,
                    x1,
                    x2,
                    x3,
                    x_sum,
                    bit_mask,
                    zeros,
                    add_16,
                    mask_0f_128,
                    a0,
                );
            }
        }
        // SAFETY: AVX2 enabled.
        out[r] = unsafe { hsum256_ps(a0) };
        r += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_q5_1_block_avx2(blk_ptr: *const u8, dst: *mut f32) {
    let bit_mask = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let zeros = _mm256_setzero_si256();
    let add_16 = _mm256_set1_epi32(16);
    let mask_0f = _mm_set1_epi8(0x0f);
    // SAFETY: Caller guarantees 24-byte Q5_1 block at `blk_ptr` and 32 f32s at `dst`.
    unsafe {
        let d = _mm256_set1_ps(f16_bits_to_f32_scalar(u16::from_le_bytes([
            *blk_ptr,
            *blk_ptr.add(1),
        ])));
        let m = _mm256_set1_ps(f16_bits_to_f32_scalar(u16::from_le_bytes([
            *blk_ptr.add(2),
            *blk_ptr.add(3),
        ])));
        let qh0 = i32::from(*blk_ptr.add(4));
        let qh1 = i32::from(*blk_ptr.add(5));
        let qh2 = i32::from(*blk_ptr.add(6));
        let qh3 = i32::from(*blk_ptr.add(7));
        let qs = _mm_loadu_si128(blk_ptr.add(8).cast::<__m128i>());
        let lo = _mm_and_si128(qs, mask_0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask_0f);

        let h0 = _mm256_andnot_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(qh0), bit_mask), zeros),
            add_16,
        );
        let h1 = _mm256_andnot_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(qh1), bit_mask), zeros),
            add_16,
        );
        let h2 = _mm256_andnot_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(qh2), bit_mask), zeros),
            add_16,
        );
        let h3 = _mm256_andnot_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(qh3), bit_mask), zeros),
            add_16,
        );
        _mm256_storeu_ps(
            dst,
            _mm256_fmadd_ps(
                d,
                _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_cvtepu8_epi32(lo), h0)),
                m,
            ),
        );
        _mm256_storeu_ps(
            dst.add(8),
            _mm256_fmadd_ps(
                d,
                _mm256_cvtepi32_ps(_mm256_add_epi32(
                    _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo)),
                    h1,
                )),
                m,
            ),
        );
        _mm256_storeu_ps(
            dst.add(16),
            _mm256_fmadd_ps(
                d,
                _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_cvtepu8_epi32(hi), h2)),
                m,
            ),
        );
        _mm256_storeu_ps(
            dst.add(24),
            _mm256_fmadd_ps(
                d,
                _mm256_cvtepi32_ps(_mm256_add_epi32(
                    _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi)),
                    h3,
                )),
                m,
            ),
        );
    }
}

// ============================================================================
// 4. Q5_K Exact FP32 SIMD Matvec (NR = 4) + Matmul
// ============================================================================

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_u8x32_f32_avx2(q32: __m256i, x_ptr: *const f32, scale: f32, acc: __m256) -> __m256 {
    let lo = _mm256_castsi256_si128(q32);
    let hi = _mm256_extracti128_si256::<1>(q32);
    // SAFETY: Caller guarantees `x_ptr` has 32 readable f32 elements.
    unsafe {
        let mut p0 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)),
            _mm256_loadu_ps(x_ptr),
        );
        let mut p1 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo))),
            _mm256_loadu_ps(x_ptr.add(8)),
        );
        p0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)),
            _mm256_loadu_ps(x_ptr.add(16)),
            p0,
        );
        p1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi))),
            _mm256_loadu_ps(x_ptr.add(24)),
            p1,
        );
        _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_add_ps(p0, p1), acc)
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn q5_k_block_dot_avx2(
    blk_ptr: *const u8,
    x_blk: *const f32,
    x_sums: &[f32; 8],
    mask_0f: __m256i,
    bit_16: __m256i,
    vec_acc: __m256,
    min_acc: &mut f32,
) -> __m256 {
    // SAFETY: Caller guarantees 176-byte Q5_K block (`d, dmin, sc[12], qh[32], qs[128]`) and 256 f32s at `x_blk`.
    let (d, dmin, sc, qh, qs_base) = unsafe {
        let d = f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]));
        let dmin = f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr.add(2), *blk_ptr.add(3)]));
        let sc = std::slice::from_raw_parts(blk_ptr.add(4), 12);
        let qh = _mm256_loadu_si256(blk_ptr.add(16).cast::<__m256i>());
        (d, dmin, sc, qh, blk_ptr.add(48))
    };
    let mut scales = [0.0f32; 8];
    let mut min_term = 0.0f32;
    for g in 0..8 {
        let (s, m) = q4_k_scale_and_min(sc, g);
        scales[g] = f32::from(s);
        min_term += f32::from(m) * x_sums[g];
    }
    *min_acc -= dmin * min_term;

    let mut blk_vec = _mm256_setzero_ps();
    for pair in 0..4 {
        let g0 = 2 * pair;
        let g1 = g0 + 1;
        let m0 = _mm256_set1_epi8((1u8 << g0) as i8);
        let m1 = _mm256_set1_epi8((1u8 << g1) as i8);
        // SAFETY: `pair * 32 + 32 <= 128`, `g1 * 32 + 32 <= 256`.
        let q_bytes = unsafe { _mm256_loadu_si256(qs_base.add(pair * 32).cast::<__m256i>()) };
        let hb0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, m0), m0), bit_16);
        let hb1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, m1), m1), bit_16);
        let q0 = _mm256_or_si256(_mm256_and_si256(q_bytes, mask_0f), hb0);
        let q1 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<4>(q_bytes), mask_0f),
            hb1,
        );
        // SAFETY: `g0 * 32 + 32 <= 256` and `g1 * 32 + 32 <= 256`.
        unsafe {
            blk_vec = dot_u8x32_f32_avx2(q0, x_blk.add(g0 * 32), scales[g0], blk_vec);
            blk_vec = dot_u8x32_f32_avx2(q1, x_blk.add(g1 * 32), scales[g1], blk_vec);
        }
    }
    _mm256_fmadd_ps(_mm256_set1_ps(d), blk_vec, vec_acc)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_q5_k_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let num_blocks = k / 256;
    let row_bytes = num_blocks * 176;
    let w_base = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();
    let mask_0f = _mm256_set1_epi8(0x0f);
    let bit_16 = _mm256_set1_epi8(16);

    let mut stack_sums = [0.0f32; 256];
    let mut heap_sums = Vec::new();
    let x_sums_all: &mut [f32] = if num_blocks * 8 <= stack_sums.len() {
        &mut stack_sums[..num_blocks * 8]
    } else {
        heap_sums.resize(num_blocks * 8, 0.0f32);
        heap_sums.as_mut_slice()
    };
    for blk in 0..num_blocks {
        for g in 0..8 {
            let base = blk * 256 + g * 32;
            // SAFETY: `base + 32 <= k`.
            unsafe {
                let s0 = _mm256_add_ps(
                    _mm256_loadu_ps(x_ptr.add(base)),
                    _mm256_loadu_ps(x_ptr.add(base + 8)),
                );
                let s1 = _mm256_add_ps(
                    _mm256_loadu_ps(x_ptr.add(base + 16)),
                    _mm256_loadu_ps(x_ptr.add(base + 24)),
                );
                x_sums_all[blk * 8 + g] = hsum256_ps(_mm256_add_ps(s0, s1));
            }
        }
    }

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
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let (mut m0, mut m1, mut m2, mut m3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        for blk in 0..num_blocks {
            let boff = blk * 176;
            let x_sums: &[f32; 8] = (&x_sums_all[blk * 8..blk * 8 + 8])
                .try_into()
                .expect("8 group sums per Q5_K block");
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x_blk = x_ptr.add(blk * 256);
                if blk + 1 < num_blocks {
                    let pf = (blk + 1) * 176;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                a0 = q5_k_block_dot_avx2(p0.add(boff), x_blk, x_sums, mask_0f, bit_16, a0, &mut m0);
                a1 = q5_k_block_dot_avx2(p1.add(boff), x_blk, x_sums, mask_0f, bit_16, a1, &mut m1);
                a2 = q5_k_block_dot_avx2(p2.add(boff), x_blk, x_sums, mask_0f, bit_16, a2, &mut m2);
                a3 = q5_k_block_dot_avx2(p3.add(boff), x_blk, x_sums, mask_0f, bit_16, a3, &mut m3);
            }
        }
        // SAFETY: AVX2 enabled.
        unsafe {
            out[r] = hsum256_ps(a0) + m0;
            out[r + 1] = hsum256_ps(a1) + m1;
            out[r + 2] = hsum256_ps(a2) + m2;
            out[r + 3] = hsum256_ps(a3) + m3;
        }
        r += 4;
    }

    while r < n {
        // SAFETY: `r < n`.
        let p0 = unsafe { w_base.add(r * row_bytes) };
        let mut a0 = _mm256_setzero_ps();
        let mut m0 = 0.0f32;
        for blk in 0..num_blocks {
            let boff = blk * 176;
            let x_sums: &[f32; 8] = (&x_sums_all[blk * 8..blk * 8 + 8])
                .try_into()
                .expect("8 group sums per Q5_K block");
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x_blk = x_ptr.add(blk * 256);
                a0 = q5_k_block_dot_avx2(p0.add(boff), x_blk, x_sums, mask_0f, bit_16, a0, &mut m0);
            }
        }
        // SAFETY: AVX2 enabled.
        out[r] = unsafe { hsum256_ps(a0) } + m0;
        r += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_q5_k_block_avx2(blk_ptr: *const u8, dst: *mut f32) {
    let mask_0f = _mm256_set1_epi8(0x0f);
    let bit_16 = _mm256_set1_epi8(16);
    // SAFETY: Caller guarantees 176-byte Q5_K block at `blk_ptr` and 256 f32s at `dst`.
    let (d, dmin, sc, qh, qs_base) = unsafe {
        let d = f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]));
        let dmin = f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr.add(2), *blk_ptr.add(3)]));
        let sc = std::slice::from_raw_parts(blk_ptr.add(4), 12);
        let qh = _mm256_loadu_si256(blk_ptr.add(16).cast::<__m256i>());
        (d, dmin, sc, qh, blk_ptr.add(48))
    };
    for pair in 0..4 {
        let g0 = 2 * pair;
        let g1 = g0 + 1;
        let (s0, m0) = q4_k_scale_and_min(sc, g0);
        let (s1, m1) = q4_k_scale_and_min(sc, g1);
        let ds0 = _mm256_set1_ps(d * f32::from(s0));
        let dm0 = _mm256_set1_ps(dmin * f32::from(m0));
        let ds1 = _mm256_set1_ps(d * f32::from(s1));
        let dm1 = _mm256_set1_ps(dmin * f32::from(m1));
        let bm0 = _mm256_set1_epi8((1u8 << g0) as i8);
        let bm1 = _mm256_set1_epi8((1u8 << g1) as i8);
        // SAFETY: `pair * 32 + 32 <= 128`, `g1 * 32 + 32 <= 256`.
        unsafe {
            let q_bytes = _mm256_loadu_si256(qs_base.add(pair * 32).cast::<__m256i>());
            let hb0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bm0), bm0), bit_16);
            let hb1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bm1), bm1), bit_16);
            let q0 = _mm256_or_si256(_mm256_and_si256(q_bytes, mask_0f), hb0);
            let q1 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(q_bytes), mask_0f),
                hb1,
            );
            let q0_l = _mm256_castsi256_si128(q0);
            let q0_h = _mm256_extracti128_si256::<1>(q0);
            let d0 = dst.add(g0 * 32);
            _mm256_storeu_ps(
                d0,
                _mm256_fmsub_ps(ds0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q0_l)), dm0),
            );
            _mm256_storeu_ps(
                d0.add(8),
                _mm256_fmsub_ps(
                    ds0,
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(q0_l))),
                    dm0,
                ),
            );
            _mm256_storeu_ps(
                d0.add(16),
                _mm256_fmsub_ps(ds0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q0_h)), dm0),
            );
            _mm256_storeu_ps(
                d0.add(24),
                _mm256_fmsub_ps(
                    ds0,
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(q0_h))),
                    dm0,
                ),
            );

            let q1_l = _mm256_castsi256_si128(q1);
            let q1_h = _mm256_extracti128_si256::<1>(q1);
            let d1 = dst.add(g1 * 32);
            _mm256_storeu_ps(
                d1,
                _mm256_fmsub_ps(ds1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1_l)), dm1),
            );
            _mm256_storeu_ps(
                d1.add(8),
                _mm256_fmsub_ps(
                    ds1,
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(q1_l))),
                    dm1,
                ),
            );
            _mm256_storeu_ps(
                d1.add(16),
                _mm256_fmsub_ps(ds1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1_h)), dm1),
            );
            _mm256_storeu_ps(
                d1.add(24),
                _mm256_fmsub_ps(
                    ds1,
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(q1_h))),
                    dm1,
                ),
            );
        }
    }
}

// ============================================================================
// 5. Q2_K Exact FP32 SIMD Matvec (NR = 4) + Matmul
// ============================================================================

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_u8_plane16x2_avx2(
    q32: __m256i,
    x_plane: *const f32,
    sc0: f32,
    sc1: f32,
    blk_vec: __m256,
) -> __m256 {
    let lo128 = _mm256_castsi256_si128(q32);
    let hi128 = _mm256_extracti128_si256::<1>(q32);
    // SAFETY: Caller guarantees `x_plane` has 32 readable f32 elements.
    unsafe {
        let p0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo128))),
            _mm256_loadu_ps(x_plane.add(8)),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo128)),
                _mm256_loadu_ps(x_plane),
            ),
        );
        let p1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi128))),
            _mm256_loadu_ps(x_plane.add(24)),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi128)),
                _mm256_loadu_ps(x_plane.add(16)),
            ),
        );
        let acc1 = _mm256_fmadd_ps(_mm256_set1_ps(sc0), p0, blk_vec);
        _mm256_fmadd_ps(_mm256_set1_ps(sc1), p1, acc1)
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn q2_k_block_dot_avx2(
    blk_ptr: *const u8,
    x_blk: *const f32,
    x_sums: &[f32; 16],
    mask_03: __m256i,
    vec_acc: __m256,
    min_acc: &mut f32,
) -> __m256 {
    // SAFETY: Caller guarantees 84-byte Q2_K block (`sc[16], qs[64], d, dmin`) and 256 f32s at `x_blk`.
    let (sc, qs_base, d, dmin) = unsafe {
        let sc = std::slice::from_raw_parts(blk_ptr, 16);
        let qs_base = blk_ptr.add(16);
        let d = f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr.add(80), *blk_ptr.add(81)]));
        let dmin = f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr.add(82), *blk_ptr.add(83)]));
        (sc, qs_base, d, dmin)
    };
    let mut min_term = 0.0f32;
    for g in 0..16 {
        min_term += f32::from(sc[g] >> 4) * x_sums[g];
    }
    *min_acc -= dmin * min_term;

    let mut blk_vec = _mm256_setzero_ps();
    for hb in 0..2 {
        // SAFETY: `hb * 32 + 32 <= 64`, `hb * 128 + 128 <= 256`.
        let q_bytes = unsafe { _mm256_loadu_si256(qs_base.add(hb * 32).cast::<__m256i>()) };
        let q0 = _mm256_and_si256(q_bytes, mask_03);
        let q1 = _mm256_and_si256(_mm256_srli_epi16::<2>(q_bytes), mask_03);
        let q2 = _mm256_and_si256(_mm256_srli_epi16::<4>(q_bytes), mask_03);
        let q3 = _mm256_and_si256(_mm256_srli_epi16::<6>(q_bytes), mask_03);
        let sb = hb * 8;
        // SAFETY: `hb * 128 + 128 <= 256`.
        unsafe {
            let xb = x_blk.add(hb * 128);
            blk_vec = dot_u8_plane16x2_avx2(
                q0,
                xb,
                f32::from(sc[sb] & 15),
                f32::from(sc[sb + 1] & 15),
                blk_vec,
            );
            blk_vec = dot_u8_plane16x2_avx2(
                q1,
                xb.add(32),
                f32::from(sc[sb + 2] & 15),
                f32::from(sc[sb + 3] & 15),
                blk_vec,
            );
            blk_vec = dot_u8_plane16x2_avx2(
                q2,
                xb.add(64),
                f32::from(sc[sb + 4] & 15),
                f32::from(sc[sb + 5] & 15),
                blk_vec,
            );
            blk_vec = dot_u8_plane16x2_avx2(
                q3,
                xb.add(96),
                f32::from(sc[sb + 6] & 15),
                f32::from(sc[sb + 7] & 15),
                blk_vec,
            );
        }
    }
    _mm256_fmadd_ps(_mm256_set1_ps(d), blk_vec, vec_acc)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_q2_k_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let num_blocks = k / 256;
    let row_bytes = num_blocks * 84;
    let w_base = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();
    let mask_03 = _mm256_set1_epi8(0x03);

    // Precompute 16-element activation sub-block sums once (stack buffer covers k <= 8192).
    let mut stack_sums = [0.0f32; 512];
    let mut heap_sums = Vec::new();
    let x_sums_all: &mut [f32] = if num_blocks * 16 <= stack_sums.len() {
        &mut stack_sums[..num_blocks * 16]
    } else {
        heap_sums.resize(num_blocks * 16, 0.0f32);
        heap_sums.as_mut_slice()
    };
    for blk in 0..num_blocks {
        for g in 0..16 {
            let base = blk * 256 + g * 16;
            // SAFETY: `base + 16 <= k`.
            unsafe {
                let s = _mm256_add_ps(
                    _mm256_loadu_ps(x_ptr.add(base)),
                    _mm256_loadu_ps(x_ptr.add(base + 8)),
                );
                x_sums_all[blk * 16 + g] = hsum256_ps(s);
            }
        }
    }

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
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let (mut m0, mut m1, mut m2, mut m3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        for blk in 0..num_blocks {
            let boff = blk * 84;
            let x_sums: &[f32; 16] = (&x_sums_all[blk * 16..blk * 16 + 16])
                .try_into()
                .expect("16 group sums per Q2_K block");
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x_blk = x_ptr.add(blk * 256);
                if blk + 1 < num_blocks {
                    let pf = (blk + 1) * 84;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                a0 = q2_k_block_dot_avx2(p0.add(boff), x_blk, x_sums, mask_03, a0, &mut m0);
                a1 = q2_k_block_dot_avx2(p1.add(boff), x_blk, x_sums, mask_03, a1, &mut m1);
                a2 = q2_k_block_dot_avx2(p2.add(boff), x_blk, x_sums, mask_03, a2, &mut m2);
                a3 = q2_k_block_dot_avx2(p3.add(boff), x_blk, x_sums, mask_03, a3, &mut m3);
            }
        }
        // SAFETY: AVX2 enabled.
        unsafe {
            out[r] = hsum256_ps(a0) + m0;
            out[r + 1] = hsum256_ps(a1) + m1;
            out[r + 2] = hsum256_ps(a2) + m2;
            out[r + 3] = hsum256_ps(a3) + m3;
        }
        r += 4;
    }

    while r < n {
        // SAFETY: `r < n`.
        let p0 = unsafe { w_base.add(r * row_bytes) };
        let mut a0 = _mm256_setzero_ps();
        let mut m0 = 0.0f32;
        for blk in 0..num_blocks {
            let boff = blk * 84;
            let x_sums: &[f32; 16] = (&x_sums_all[blk * 16..blk * 16 + 16])
                .try_into()
                .expect("16 group sums per Q2_K block");
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x_blk = x_ptr.add(blk * 256);
                a0 = q2_k_block_dot_avx2(p0.add(boff), x_blk, x_sums, mask_03, a0, &mut m0);
            }
        }
        // SAFETY: AVX2 enabled.
        out[r] = unsafe { hsum256_ps(a0) } + m0;
        r += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn store_u8_plane16x2_fmsub_avx2(
    q32: __m256i,
    ds0: __m256,
    dm0: __m256,
    ds1: __m256,
    dm1: __m256,
    dst: *mut f32,
) {
    let lo128 = _mm256_castsi256_si128(q32);
    let hi128 = _mm256_extracti128_si256::<1>(q32);
    // SAFETY: Caller guarantees 32 writable f32s at `dst`.
    unsafe {
        _mm256_storeu_ps(
            dst,
            _mm256_fmsub_ps(ds0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo128)), dm0),
        );
        _mm256_storeu_ps(
            dst.add(8),
            _mm256_fmsub_ps(
                ds0,
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo128))),
                dm0,
            ),
        );
        _mm256_storeu_ps(
            dst.add(16),
            _mm256_fmsub_ps(ds1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi128)), dm1),
        );
        _mm256_storeu_ps(
            dst.add(24),
            _mm256_fmsub_ps(
                ds1,
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi128))),
                dm1,
            ),
        );
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_q2_k_block_avx2(blk_ptr: *const u8, dst: *mut f32) {
    let mask_03 = _mm256_set1_epi8(0x03);
    // SAFETY: Caller guarantees 84-byte Q2_K block at `blk_ptr` and 256 f32s at `dst`.
    let (sc, qs_base, d, dmin) = unsafe {
        (
            std::slice::from_raw_parts(blk_ptr, 16),
            blk_ptr.add(16),
            f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr.add(80), *blk_ptr.add(81)])),
            f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr.add(82), *blk_ptr.add(83)])),
        )
    };
    for hb in 0..2 {
        // SAFETY: `hb * 32 + 32 <= 64`, `hb * 128 + 128 <= 256`.
        unsafe {
            let q_bytes = _mm256_loadu_si256(qs_base.add(hb * 32).cast::<__m256i>());
            let sb = hb * 8;
            let db = dst.add(hb * 128);
            let planes = [
                _mm256_and_si256(q_bytes, mask_03),
                _mm256_and_si256(_mm256_srli_epi16::<2>(q_bytes), mask_03),
                _mm256_and_si256(_mm256_srli_epi16::<4>(q_bytes), mask_03),
                _mm256_and_si256(_mm256_srli_epi16::<6>(q_bytes), mask_03),
            ];
            for (p, &qv) in planes.iter().enumerate() {
                let g0 = sb + 2 * p;
                let g1 = g0 + 1;
                store_u8_plane16x2_fmsub_avx2(
                    qv,
                    _mm256_set1_ps(d * f32::from(sc[g0] & 15)),
                    _mm256_set1_ps(dmin * f32::from(sc[g0] >> 4)),
                    _mm256_set1_ps(d * f32::from(sc[g1] & 15)),
                    _mm256_set1_ps(dmin * f32::from(sc[g1] >> 4)),
                    db.add(p * 32),
                );
            }
        }
    }
}

// ============================================================================
// 6. Q3_K Exact FP32 SIMD Matvec (NR = 4) + Matmul
// ============================================================================

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn q3_k_block_dot_avx2(
    blk_ptr: *const u8,
    x_blk: *const f32,
    mask_03: __m256i,
    four: __m256i,
    zeros: __m256i,
    vec_acc: __m256,
) -> __m256 {
    // SAFETY: Caller guarantees 110-byte Q3_K block (`hm[32], qs[64], sc[12], d`) and 256 f32s at `x_blk`.
    let (hm, qs_base, sc, d) = unsafe {
        let hm = _mm256_loadu_si256(blk_ptr.cast::<__m256i>());
        let qs_base = blk_ptr.add(32);
        let sc = std::slice::from_raw_parts(blk_ptr.add(96), 12);
        let d = f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr.add(108), *blk_ptr.add(109)]));
        (hm, qs_base, sc, d)
    };
    let mut blk_vec = _mm256_setzero_ps();
    for hb in 0..2 {
        // SAFETY: `hb * 32 + 32 <= 64`, `hb * 128 + 128 <= 256`.
        let q_bytes = unsafe { _mm256_loadu_si256(qs_base.add(hb * 32).cast::<__m256i>()) };
        let q_los = [
            _mm256_and_si256(q_bytes, mask_03),
            _mm256_and_si256(_mm256_srli_epi16::<2>(q_bytes), mask_03),
            _mm256_and_si256(_mm256_srli_epi16::<4>(q_bytes), mask_03),
            _mm256_and_si256(_mm256_srli_epi16::<6>(q_bytes), mask_03),
        ];
        let sb = hb * 8;
        // SAFETY: `hb * 128 + 128 <= 256`.
        unsafe {
            let xb = x_blk.add(hb * 128);
            for (plane, &q_lo) in q_los.iter().enumerate() {
                let hm_mask = _mm256_set1_epi8((1u8 << (4 * hb + plane)) as i8);
                let h_zero = _mm256_cmpeq_epi8(_mm256_and_si256(hm, hm_mask), zeros);
                let q_signed = _mm256_sub_epi8(q_lo, _mm256_and_si256(h_zero, four));
                let g0 = sb + 2 * plane;
                let g1 = g0 + 1;
                blk_vec = dot_q6_plane_avx2(
                    q_signed,
                    xb.add(plane * 32),
                    q3_k_group_scale(sc, g0),
                    q3_k_group_scale(sc, g1),
                    blk_vec,
                );
            }
        }
    }
    _mm256_fmadd_ps(_mm256_set1_ps(d), blk_vec, vec_acc)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_q3_k_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let num_blocks = k / 256;
    let row_bytes = num_blocks * 110;
    let w_base = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();
    let mask_03 = _mm256_set1_epi8(0x03);
    let four = _mm256_set1_epi8(4);
    let zeros = _mm256_setzero_si256();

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
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        for blk in 0..num_blocks {
            let boff = blk * 110;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x_blk = x_ptr.add(blk * 256);
                if blk + 1 < num_blocks {
                    let pf = (blk + 1) * 110;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                a0 = q3_k_block_dot_avx2(p0.add(boff), x_blk, mask_03, four, zeros, a0);
                a1 = q3_k_block_dot_avx2(p1.add(boff), x_blk, mask_03, four, zeros, a1);
                a2 = q3_k_block_dot_avx2(p2.add(boff), x_blk, mask_03, four, zeros, a2);
                a3 = q3_k_block_dot_avx2(p3.add(boff), x_blk, mask_03, four, zeros, a3);
            }
        }
        // SAFETY: AVX2 enabled.
        unsafe {
            out[r] = hsum256_ps(a0);
            out[r + 1] = hsum256_ps(a1);
            out[r + 2] = hsum256_ps(a2);
            out[r + 3] = hsum256_ps(a3);
        }
        r += 4;
    }

    while r < n {
        // SAFETY: `r < n`.
        let p0 = unsafe { w_base.add(r * row_bytes) };
        let mut a0 = _mm256_setzero_ps();
        for blk in 0..num_blocks {
            let boff = blk * 110;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x_blk = x_ptr.add(blk * 256);
                a0 = q3_k_block_dot_avx2(p0.add(boff), x_blk, mask_03, four, zeros, a0);
            }
        }
        // SAFETY: AVX2 enabled.
        out[r] = unsafe { hsum256_ps(a0) };
        r += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_q3_k_block_avx2(blk_ptr: *const u8, dst: *mut f32) {
    let mask_03 = _mm256_set1_epi8(0x03);
    let four = _mm256_set1_epi8(4);
    let zeros = _mm256_setzero_si256();
    // SAFETY: Caller guarantees 110-byte Q3_K block at `blk_ptr` and 256 f32s at `dst`.
    let (hm, qs_base, sc, d) = unsafe {
        (
            _mm256_loadu_si256(blk_ptr.cast::<__m256i>()),
            blk_ptr.add(32),
            std::slice::from_raw_parts(blk_ptr.add(96), 12),
            f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr.add(108), *blk_ptr.add(109)])),
        )
    };
    for hb in 0..2 {
        // SAFETY: `hb * 32 + 32 <= 64`, `hb * 128 + 128 <= 256`.
        unsafe {
            let q_bytes = _mm256_loadu_si256(qs_base.add(hb * 32).cast::<__m256i>());
            let q_los = [
                _mm256_and_si256(q_bytes, mask_03),
                _mm256_and_si256(_mm256_srli_epi16::<2>(q_bytes), mask_03),
                _mm256_and_si256(_mm256_srli_epi16::<4>(q_bytes), mask_03),
                _mm256_and_si256(_mm256_srli_epi16::<6>(q_bytes), mask_03),
            ];
            let sb = hb * 8;
            let db = dst.add(hb * 128);
            for (plane, &q_lo) in q_los.iter().enumerate() {
                let hm_mask = _mm256_set1_epi8((1u8 << (4 * hb + plane)) as i8);
                let h_zero = _mm256_cmpeq_epi8(_mm256_and_si256(hm, hm_mask), zeros);
                let q_signed = _mm256_sub_epi8(q_lo, _mm256_and_si256(h_zero, four));
                let g0 = sb + 2 * plane;
                let g1 = g0 + 1;
                store_q6_plane_avx2(
                    q_signed,
                    _mm256_set1_ps(d * q3_k_group_scale(sc, g0)),
                    _mm256_set1_ps(d * q3_k_group_scale(sc, g1)),
                    db.add(plane * 32),
                );
            }
        }
    }
}

// ============================================================================
// 7. Cache-Blocked Exact FP32 SIMD Matmul Wrappers for Q4_0, Q4_1, Q5_1, Q5_K, Q2_K, Q3_K
// ============================================================================

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_quant32_avx2<const BLK_BYTES: usize>(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
    decode_block: unsafe fn(*const u8, *mut f32),
) {
    let row_bytes = (k / 32) * BLK_BYTES;
    let w_base = w_bytes.as_ptr();
    let mut w0_buf = [0.0f32; GEMM_KC];
    let mut w1_buf = [0.0f32; GEMM_KC];

    let mut m0 = 0usize;
    while m0 < m {
        let mc = (m - m0).min(GEMM_MC);
        let mut k0 = 0usize;
        while k0 < k {
            let kc = (k - k0).min(GEMM_KC);
            let blks = kc / 32;
            let blk0 = k0 / 32;
            let (panel, kc_stride) = match prepacked {
                Some(strip) if m0 == 0 => strip.panel_for_k0(k0),
                _ => {
                    let s = pack_activation_panel(x, k, m0, mc, k0, kc, a_pack);
                    (a_pack.as_slice(), s)
                }
            };
            let mut n0 = 0usize;
            while n0 < n {
                let nc = (n - n0).min(GEMM_NC);
                let n_end = n0 + nc;
                let mut r = n0;
                while r + 2 <= n_end {
                    // SAFETY: `r + 1 < n`, `(blk0 + blks) * BLK_BYTES <= row_bytes`, `blks * 32 == kc`.
                    unsafe {
                        let p0 = w_base.add(r * row_bytes + blk0 * BLK_BYTES);
                        let p1 = w_base.add((r + 1) * row_bytes + blk0 * BLK_BYTES);
                        for b in 0..blks {
                            decode_block(p0.add(b * BLK_BYTES), w0_buf.as_mut_ptr().add(b * 32));
                            decode_block(p1.add(b * BLK_BYTES), w1_buf.as_mut_ptr().add(b * 32));
                        }
                        gemm_panel_pair_f32_avx2(
                            panel,
                            kc_stride,
                            &w0_buf[..kc],
                            &w1_buf[..kc],
                            out,
                            m0,
                            mc,
                            n,
                            r,
                        );
                    }
                    r += 2;
                }
                if r < n_end {
                    // SAFETY: `r < n`.
                    unsafe {
                        let p0 = w_base.add(r * row_bytes + blk0 * BLK_BYTES);
                        for b in 0..blks {
                            decode_block(p0.add(b * BLK_BYTES), w0_buf.as_mut_ptr().add(b * 32));
                        }
                        gemm_panel_single_f32_avx2(
                            panel,
                            kc_stride,
                            &w0_buf[..kc],
                            out,
                            m0,
                            mc,
                            n,
                            r,
                        );
                    }
                }
                n0 += nc;
            }
            k0 += kc;
        }
        m0 += mc;
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_quant256_avx2<const BLK_BYTES: usize>(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
    decode_block: unsafe fn(*const u8, *mut f32),
) {
    let row_bytes = (k / 256) * BLK_BYTES;
    let w_base = w_bytes.as_ptr();
    let mut w0_buf = [0.0f32; 256];
    let mut w1_buf = [0.0f32; 256];

    let mut m0 = 0usize;
    while m0 < m {
        let mc = (m - m0).min(GEMM_MC);
        let mut k0 = 0usize;
        while k0 < k {
            let blk_idx = k0 / 256;
            let (panel, kc_stride) = match prepacked {
                Some(strip) if m0 == 0 => strip.panel_for_k0(k0),
                _ => {
                    let s = pack_activation_panel(x, k, m0, mc, k0, 256, a_pack);
                    (a_pack.as_slice(), s)
                }
            };
            let mut n0 = 0usize;
            while n0 < n {
                let nc = (n - n0).min(GEMM_NC);
                let n_end = n0 + nc;
                let mut r = n0;
                while r + 2 <= n_end {
                    // SAFETY: `r + 1 < n`, `blk_idx < k / 256`, `w*_buf` has 256 f32s.
                    unsafe {
                        decode_block(
                            w_base.add(r * row_bytes + blk_idx * BLK_BYTES),
                            w0_buf.as_mut_ptr(),
                        );
                        decode_block(
                            w_base.add((r + 1) * row_bytes + blk_idx * BLK_BYTES),
                            w1_buf.as_mut_ptr(),
                        );
                        gemm_panel_pair_f32_avx2(
                            panel, kc_stride, &w0_buf, &w1_buf, out, m0, mc, n, r,
                        );
                    }
                    r += 2;
                }
                if r < n_end {
                    // SAFETY: `r < n`.
                    unsafe {
                        decode_block(
                            w_base.add(r * row_bytes + blk_idx * BLK_BYTES),
                            w0_buf.as_mut_ptr(),
                        );
                        gemm_panel_single_f32_avx2(panel, kc_stride, &w0_buf, out, m0, mc, n, r);
                    }
                }
                n0 += nc;
            }
            k0 += 256;
        }
        m0 += mc;
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn matmul_q4_0_avx2(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
) {
    // SAFETY: Caller validated exact Q4_0 dimensions and AVX2+FMA availability.
    unsafe {
        matmul_quant32_avx2::<18>(
            w_bytes,
            x,
            out,
            m,
            n,
            k,
            a_pack,
            prepacked,
            decode_q4_0_block_avx2,
        )
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn matmul_q4_1_avx2(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
) {
    // SAFETY: Caller validated exact Q4_1 dimensions and AVX2+FMA availability.
    unsafe {
        matmul_quant32_avx2::<20>(
            w_bytes,
            x,
            out,
            m,
            n,
            k,
            a_pack,
            prepacked,
            decode_q4_1_block_avx2,
        )
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn matmul_q5_1_avx2(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
) {
    // SAFETY: Caller validated exact Q5_1 dimensions and AVX2+FMA availability.
    unsafe {
        matmul_quant32_avx2::<24>(
            w_bytes,
            x,
            out,
            m,
            n,
            k,
            a_pack,
            prepacked,
            decode_q5_1_block_avx2,
        )
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn matmul_q5_k_avx2(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
) {
    // SAFETY: Caller validated exact Q5_K dimensions and AVX2+FMA availability.
    unsafe {
        matmul_quant256_avx2::<176>(
            w_bytes,
            x,
            out,
            m,
            n,
            k,
            a_pack,
            prepacked,
            decode_q5_k_block_avx2,
        )
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn matmul_q2_k_avx2(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
) {
    // SAFETY: Caller validated exact Q2_K dimensions and AVX2+FMA availability.
    unsafe {
        matmul_quant256_avx2::<84>(
            w_bytes,
            x,
            out,
            m,
            n,
            k,
            a_pack,
            prepacked,
            decode_q2_k_block_avx2,
        )
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn matmul_q3_k_avx2(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
) {
    // SAFETY: Caller validated exact Q3_K dimensions and AVX2+FMA availability.
    unsafe {
        matmul_quant256_avx2::<110>(
            w_bytes,
            x,
            out,
            m,
            n,
            k,
            a_pack,
            prepacked,
            decode_q3_k_block_avx2,
        )
    }
}
