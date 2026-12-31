//! Audited `x86_64` `AVX2 + FMA (+ F16C)` leaf kernels (`ExactFp32Simd`).
//!
//! All public callers in `lib.rs` validate exact slice lengths, dimensions, and
//! block alignments before invoking any function in this module, and prove ISA
//! availability via `Avx2FmaToken` / `Avx2FmaF16cToken`.
#![allow(unsafe_code)]

use crate::{
    bf16_bits_to_f32_scalar, f16_bits_to_f32_scalar, pack_activation_panel, q4_k_scale_and_min,
    PackedActivationStrip, GEMM_KC, GEMM_MC, GEMM_NC,
};
use std::arch::x86_64::*;

// ============================================================================
// Low-level AVX2 / FMA / F16C helpers
// ============================================================================

#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_shuffle_ps::<0x55>(sum64, sum64);
    let sum32 = _mm_add_ss(sum64, shuf2);
    _mm_cvtss_f32(sum32)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_f32x8(ptr: *const u8) -> __m256 {
    // SAFETY: Caller guarantees at least 32 readable bytes at `ptr`.
    unsafe { _mm256_loadu_ps(ptr.cast::<f32>()) }
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn load_f16x8_f16c(ptr: *const u8) -> __m256 {
    // SAFETY: Caller guarantees at least 16 readable bytes at `ptr`.
    let bits = unsafe { _mm_loadu_si128(ptr.cast::<__m128i>()) };
    _mm256_cvtph_ps(bits)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_f16x8_soft(ptr: *const u8) -> __m256 {
    // SAFETY: Caller guarantees at least 16 readable bytes at `ptr`.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, 16) };
    let mut tmp = [0.0f32; 8];
    for (slot, chunk) in tmp.iter_mut().zip(bytes.chunks_exact(2)) {
        *slot = f16_bits_to_f32_scalar(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    // SAFETY: `tmp` is a valid 8-element `[f32; 8]` array.
    unsafe { _mm256_loadu_ps(tmp.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_bf16x8(ptr: *const u8) -> __m256 {
    // SAFETY: Caller guarantees at least 16 readable bytes at `ptr`.
    let bits16 = unsafe { _mm_loadu_si128(ptr.cast::<__m128i>()) };
    let bits32 = _mm256_cvtepu16_epi32(bits16);
    _mm256_castsi256_ps(_mm256_slli_epi32::<16>(bits32))
}

#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn prefetch_t0(ptr: *const u8) {
    #[allow(unused_unsafe)]
    // SAFETY: Hardware prefetch hint is non-faulting for any valid address.
    unsafe {
        _mm_prefetch::<_MM_HINT_T0>(ptr.cast::<i8>());
    }
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
pub(crate) unsafe fn f16_bits_to_f32_f16c(bits: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
}

// ============================================================================
// 1. Dense Matvec Kernels (F32, F16+F16C, F16 soft, BF16) — NR = 4, 2x K-unroll
// ============================================================================

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_f32_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let row_bytes = k * 4;
    let x_ptr = x.as_ptr();
    let w_base = w_bytes.as_ptr();
    let k16 = k & !15;
    let k8 = k & !7;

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
        let mut b0 = _mm256_setzero_ps();
        let mut b1 = _mm256_setzero_ps();
        let mut b2 = _mm256_setzero_ps();
        let mut b3 = _mm256_setzero_ps();

        let mut c = 0usize;
        while c < k16 {
            let boff = c * 4;
            // SAFETY: `c + 16 <= k`, so `x_ptr + c..c+16` and `p* + boff..boff+64` are in bounds.
            unsafe {
                let xv0 = _mm256_loadu_ps(x_ptr.add(c));
                let xv1 = _mm256_loadu_ps(x_ptr.add(c + 8));
                a0 = _mm256_fmadd_ps(load_f32x8(p0.add(boff)), xv0, a0);
                a1 = _mm256_fmadd_ps(load_f32x8(p1.add(boff)), xv0, a1);
                a2 = _mm256_fmadd_ps(load_f32x8(p2.add(boff)), xv0, a2);
                a3 = _mm256_fmadd_ps(load_f32x8(p3.add(boff)), xv0, a3);
                b0 = _mm256_fmadd_ps(load_f32x8(p0.add(boff + 32)), xv1, b0);
                b1 = _mm256_fmadd_ps(load_f32x8(p1.add(boff + 32)), xv1, b1);
                b2 = _mm256_fmadd_ps(load_f32x8(p2.add(boff + 32)), xv1, b2);
                b3 = _mm256_fmadd_ps(load_f32x8(p3.add(boff + 32)), xv1, b3);
            }
            c += 16;
        }
        if c < k8 {
            let boff = c * 4;
            // SAFETY: `c + 8 <= k`.
            unsafe {
                let xv0 = _mm256_loadu_ps(x_ptr.add(c));
                a0 = _mm256_fmadd_ps(load_f32x8(p0.add(boff)), xv0, a0);
                a1 = _mm256_fmadd_ps(load_f32x8(p1.add(boff)), xv0, a1);
                a2 = _mm256_fmadd_ps(load_f32x8(p2.add(boff)), xv0, a2);
                a3 = _mm256_fmadd_ps(load_f32x8(p3.add(boff)), xv0, a3);
            }
            c += 8;
        }
        // SAFETY: `hsum256_ps` requires AVX2, enabled by this function's target_feature.
        let (mut s0, mut s1, mut s2, mut s3) = unsafe {
            (
                hsum256_ps(_mm256_add_ps(a0, b0)),
                hsum256_ps(_mm256_add_ps(a1, b1)),
                hsum256_ps(_mm256_add_ps(a2, b2)),
                hsum256_ps(_mm256_add_ps(a3, b3)),
            )
        };
        while c < k {
            let xv = x[c];
            let boff = c * 4;
            s0 += f32::from_le_bytes([
                w_bytes[r * row_bytes + boff],
                w_bytes[r * row_bytes + boff + 1],
                w_bytes[r * row_bytes + boff + 2],
                w_bytes[r * row_bytes + boff + 3],
            ]) * xv;
            s1 += f32::from_le_bytes([
                w_bytes[(r + 1) * row_bytes + boff],
                w_bytes[(r + 1) * row_bytes + boff + 1],
                w_bytes[(r + 1) * row_bytes + boff + 2],
                w_bytes[(r + 1) * row_bytes + boff + 3],
            ]) * xv;
            s2 += f32::from_le_bytes([
                w_bytes[(r + 2) * row_bytes + boff],
                w_bytes[(r + 2) * row_bytes + boff + 1],
                w_bytes[(r + 2) * row_bytes + boff + 2],
                w_bytes[(r + 2) * row_bytes + boff + 3],
            ]) * xv;
            s3 += f32::from_le_bytes([
                w_bytes[(r + 3) * row_bytes + boff],
                w_bytes[(r + 3) * row_bytes + boff + 1],
                w_bytes[(r + 3) * row_bytes + boff + 2],
                w_bytes[(r + 3) * row_bytes + boff + 3],
            ]) * xv;
            c += 1;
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
        let mut a0 = _mm256_setzero_ps();
        let mut b0 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c < k16 {
            let boff = c * 4;
            // SAFETY: `c + 16 <= k`.
            unsafe {
                let xv0 = _mm256_loadu_ps(x_ptr.add(c));
                let xv1 = _mm256_loadu_ps(x_ptr.add(c + 8));
                a0 = _mm256_fmadd_ps(load_f32x8(p0.add(boff)), xv0, a0);
                b0 = _mm256_fmadd_ps(load_f32x8(p0.add(boff + 32)), xv1, b0);
            }
            c += 16;
        }
        if c < k8 {
            let boff = c * 4;
            // SAFETY: `c + 8 <= k`.
            unsafe {
                let xv0 = _mm256_loadu_ps(x_ptr.add(c));
                a0 = _mm256_fmadd_ps(load_f32x8(p0.add(boff)), xv0, a0);
            }
            c += 8;
        }
        // SAFETY: AVX2 enabled.
        let mut s0 = unsafe { hsum256_ps(_mm256_add_ps(a0, b0)) };
        while c < k {
            let boff = r * row_bytes + c * 4;
            s0 += f32::from_le_bytes([
                w_bytes[boff],
                w_bytes[boff + 1],
                w_bytes[boff + 2],
                w_bytes[boff + 3],
            ]) * x[c];
            c += 1;
        }
        out[r] = s0;
        r += 1;
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn matvec_f16_f16c_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let row_bytes = k * 2;
    let x_ptr = x.as_ptr();
    let w_base = w_bytes.as_ptr();
    let k16 = k & !15;
    let k8 = k & !7;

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
        let mut b0 = _mm256_setzero_ps();
        let mut b1 = _mm256_setzero_ps();
        let mut b2 = _mm256_setzero_ps();
        let mut b3 = _mm256_setzero_ps();

        let mut c = 0usize;
        while c < k16 {
            let boff = c * 2;
            // SAFETY: `c + 16 <= k`, so 32 bytes at `p* + boff` and 16 f32s at `x_ptr + c` are valid.
            unsafe {
                if boff + 128 < row_bytes {
                    prefetch_t0(p0.add(boff + 128));
                    prefetch_t0(p1.add(boff + 128));
                    prefetch_t0(p2.add(boff + 128));
                    prefetch_t0(p3.add(boff + 128));
                }
                let xv0 = _mm256_loadu_ps(x_ptr.add(c));
                let xv1 = _mm256_loadu_ps(x_ptr.add(c + 8));
                a0 = _mm256_fmadd_ps(load_f16x8_f16c(p0.add(boff)), xv0, a0);
                a1 = _mm256_fmadd_ps(load_f16x8_f16c(p1.add(boff)), xv0, a1);
                a2 = _mm256_fmadd_ps(load_f16x8_f16c(p2.add(boff)), xv0, a2);
                a3 = _mm256_fmadd_ps(load_f16x8_f16c(p3.add(boff)), xv0, a3);
                b0 = _mm256_fmadd_ps(load_f16x8_f16c(p0.add(boff + 16)), xv1, b0);
                b1 = _mm256_fmadd_ps(load_f16x8_f16c(p1.add(boff + 16)), xv1, b1);
                b2 = _mm256_fmadd_ps(load_f16x8_f16c(p2.add(boff + 16)), xv1, b2);
                b3 = _mm256_fmadd_ps(load_f16x8_f16c(p3.add(boff + 16)), xv1, b3);
            }
            c += 16;
        }
        if c < k8 {
            let boff = c * 2;
            // SAFETY: `c + 8 <= k`.
            unsafe {
                let xv0 = _mm256_loadu_ps(x_ptr.add(c));
                a0 = _mm256_fmadd_ps(load_f16x8_f16c(p0.add(boff)), xv0, a0);
                a1 = _mm256_fmadd_ps(load_f16x8_f16c(p1.add(boff)), xv0, a1);
                a2 = _mm256_fmadd_ps(load_f16x8_f16c(p2.add(boff)), xv0, a2);
                a3 = _mm256_fmadd_ps(load_f16x8_f16c(p3.add(boff)), xv0, a3);
            }
            c += 8;
        }
        // SAFETY: AVX2 enabled.
        let (mut s0, mut s1, mut s2, mut s3) = unsafe {
            (
                hsum256_ps(_mm256_add_ps(a0, b0)),
                hsum256_ps(_mm256_add_ps(a1, b1)),
                hsum256_ps(_mm256_add_ps(a2, b2)),
                hsum256_ps(_mm256_add_ps(a3, b3)),
            )
        };
        while c < k {
            let xv = x[c];
            let boff = c * 2;
            s0 += f16_bits_to_f32_scalar(u16::from_le_bytes([
                w_bytes[r * row_bytes + boff],
                w_bytes[r * row_bytes + boff + 1],
            ])) * xv;
            s1 += f16_bits_to_f32_scalar(u16::from_le_bytes([
                w_bytes[(r + 1) * row_bytes + boff],
                w_bytes[(r + 1) * row_bytes + boff + 1],
            ])) * xv;
            s2 += f16_bits_to_f32_scalar(u16::from_le_bytes([
                w_bytes[(r + 2) * row_bytes + boff],
                w_bytes[(r + 2) * row_bytes + boff + 1],
            ])) * xv;
            s3 += f16_bits_to_f32_scalar(u16::from_le_bytes([
                w_bytes[(r + 3) * row_bytes + boff],
                w_bytes[(r + 3) * row_bytes + boff + 1],
            ])) * xv;
            c += 1;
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
        let mut a0 = _mm256_setzero_ps();
        let mut b0 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c < k16 {
            let boff = c * 2;
            // SAFETY: `c + 16 <= k`.
            unsafe {
                let xv0 = _mm256_loadu_ps(x_ptr.add(c));
                let xv1 = _mm256_loadu_ps(x_ptr.add(c + 8));
                a0 = _mm256_fmadd_ps(load_f16x8_f16c(p0.add(boff)), xv0, a0);
                b0 = _mm256_fmadd_ps(load_f16x8_f16c(p0.add(boff + 16)), xv1, b0);
            }
            c += 16;
        }
        if c < k8 {
            let boff = c * 2;
            // SAFETY: `c + 8 <= k`.
            unsafe {
                let xv0 = _mm256_loadu_ps(x_ptr.add(c));
                a0 = _mm256_fmadd_ps(load_f16x8_f16c(p0.add(boff)), xv0, a0);
            }
            c += 8;
        }
        // SAFETY: AVX2 enabled.
        let mut s0 = unsafe { hsum256_ps(_mm256_add_ps(a0, b0)) };
        while c < k {
            let boff = r * row_bytes + c * 2;
            s0 += f16_bits_to_f32_scalar(u16::from_le_bytes([w_bytes[boff], w_bytes[boff + 1]]))
                * x[c];
            c += 1;
        }
        out[r] = s0;
        r += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_f16_soft_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let row_bytes = k * 2;
    let x_ptr = x.as_ptr();
    let w_base = w_bytes.as_ptr();
    let k8 = k & !7;

    for (r, slot) in out.iter_mut().enumerate().take(n) {
        // SAFETY: `r < n`.
        let p0 = unsafe { w_base.add(r * row_bytes) };
        let mut a0 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c < k8 {
            let boff = c * 2;
            // SAFETY: `c + 8 <= k`.
            unsafe {
                let xv0 = _mm256_loadu_ps(x_ptr.add(c));
                a0 = _mm256_fmadd_ps(load_f16x8_soft(p0.add(boff)), xv0, a0);
            }
            c += 8;
        }
        // SAFETY: AVX2 enabled.
        let mut s0 = unsafe { hsum256_ps(a0) };
        while c < k {
            let boff = r * row_bytes + c * 2;
            s0 += f16_bits_to_f32_scalar(u16::from_le_bytes([w_bytes[boff], w_bytes[boff + 1]]))
                * x[c];
            c += 1;
        }
        *slot = s0;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_bf16_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let row_bytes = k * 2;
    let x_ptr = x.as_ptr();
    let w_base = w_bytes.as_ptr();
    let k16 = k & !15;
    let k8 = k & !7;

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
        let mut b0 = _mm256_setzero_ps();
        let mut b1 = _mm256_setzero_ps();
        let mut b2 = _mm256_setzero_ps();
        let mut b3 = _mm256_setzero_ps();

        let mut c = 0usize;
        while c < k16 {
            let boff = c * 2;
            // SAFETY: `c + 16 <= k`.
            unsafe {
                let xv0 = _mm256_loadu_ps(x_ptr.add(c));
                let xv1 = _mm256_loadu_ps(x_ptr.add(c + 8));
                a0 = _mm256_fmadd_ps(load_bf16x8(p0.add(boff)), xv0, a0);
                a1 = _mm256_fmadd_ps(load_bf16x8(p1.add(boff)), xv0, a1);
                a2 = _mm256_fmadd_ps(load_bf16x8(p2.add(boff)), xv0, a2);
                a3 = _mm256_fmadd_ps(load_bf16x8(p3.add(boff)), xv0, a3);
                b0 = _mm256_fmadd_ps(load_bf16x8(p0.add(boff + 16)), xv1, b0);
                b1 = _mm256_fmadd_ps(load_bf16x8(p1.add(boff + 16)), xv1, b1);
                b2 = _mm256_fmadd_ps(load_bf16x8(p2.add(boff + 16)), xv1, b2);
                b3 = _mm256_fmadd_ps(load_bf16x8(p3.add(boff + 16)), xv1, b3);
            }
            c += 16;
        }
        if c < k8 {
            let boff = c * 2;
            // SAFETY: `c + 8 <= k`.
            unsafe {
                let xv0 = _mm256_loadu_ps(x_ptr.add(c));
                a0 = _mm256_fmadd_ps(load_bf16x8(p0.add(boff)), xv0, a0);
                a1 = _mm256_fmadd_ps(load_bf16x8(p1.add(boff)), xv0, a1);
                a2 = _mm256_fmadd_ps(load_bf16x8(p2.add(boff)), xv0, a2);
                a3 = _mm256_fmadd_ps(load_bf16x8(p3.add(boff)), xv0, a3);
            }
            c += 8;
        }
        // SAFETY: AVX2 enabled.
        let (mut s0, mut s1, mut s2, mut s3) = unsafe {
            (
                hsum256_ps(_mm256_add_ps(a0, b0)),
                hsum256_ps(_mm256_add_ps(a1, b1)),
                hsum256_ps(_mm256_add_ps(a2, b2)),
                hsum256_ps(_mm256_add_ps(a3, b3)),
            )
        };
        while c < k {
            let xv = x[c];
            let boff = c * 2;
            s0 += bf16_bits_to_f32_scalar(u16::from_le_bytes([
                w_bytes[r * row_bytes + boff],
                w_bytes[r * row_bytes + boff + 1],
            ])) * xv;
            s1 += bf16_bits_to_f32_scalar(u16::from_le_bytes([
                w_bytes[(r + 1) * row_bytes + boff],
                w_bytes[(r + 1) * row_bytes + boff + 1],
            ])) * xv;
            s2 += bf16_bits_to_f32_scalar(u16::from_le_bytes([
                w_bytes[(r + 2) * row_bytes + boff],
                w_bytes[(r + 2) * row_bytes + boff + 1],
            ])) * xv;
            s3 += bf16_bits_to_f32_scalar(u16::from_le_bytes([
                w_bytes[(r + 3) * row_bytes + boff],
                w_bytes[(r + 3) * row_bytes + boff + 1],
            ])) * xv;
            c += 1;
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
        let mut a0 = _mm256_setzero_ps();
        let mut b0 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c < k16 {
            let boff = c * 2;
            // SAFETY: `c + 16 <= k`.
            unsafe {
                let xv0 = _mm256_loadu_ps(x_ptr.add(c));
                let xv1 = _mm256_loadu_ps(x_ptr.add(c + 8));
                a0 = _mm256_fmadd_ps(load_bf16x8(p0.add(boff)), xv0, a0);
                b0 = _mm256_fmadd_ps(load_bf16x8(p0.add(boff + 16)), xv1, b0);
            }
            c += 16;
        }
        if c < k8 {
            let boff = c * 2;
            // SAFETY: `c + 8 <= k`.
            unsafe {
                let xv0 = _mm256_loadu_ps(x_ptr.add(c));
                a0 = _mm256_fmadd_ps(load_bf16x8(p0.add(boff)), xv0, a0);
            }
            c += 8;
        }
        // SAFETY: AVX2 enabled.
        let mut s0 = unsafe { hsum256_ps(_mm256_add_ps(a0, b0)) };
        while c < k {
            let boff = r * row_bytes + c * 2;
            s0 += bf16_bits_to_f32_scalar(u16::from_le_bytes([w_bytes[boff], w_bytes[boff + 1]]))
                * x[c];
            c += 1;
        }
        out[r] = s0;
        r += 1;
    }
}

// ============================================================================
// 2. Shared MR = 6, NR = 2 AVX2+FMA Micro-Kernel over Conflict-Free A_pack
// ============================================================================
//
// Uses 12 accumulators (6 tokens x 2 output rows) + 2 weight registers + 1 x
// register = 15 YMM registers (zero register spills on 16-register AVX2).
// Every decoded weight element is reused 6x in registers across 6 tokens.

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_panel_pair_f32_avx2(
    a_pack: &[f32],
    kc_stride: usize,
    w0: &[f32],
    w1: &[f32],
    out: &mut [f32],
    m0: usize,
    mc: usize,
    n: usize,
    r0: usize,
) {
    let kc = w0.len();
    let kc8 = kc & !7;
    let a_ptr = a_pack.as_ptr();
    let w0_ptr = w0.as_ptr();
    let w1_ptr = w1.as_ptr();

    let mut t = 0usize;
    while t + 6 <= mc {
        let mut c00 = _mm256_setzero_ps();
        let mut c01 = _mm256_setzero_ps();
        let mut c10 = _mm256_setzero_ps();
        let mut c11 = _mm256_setzero_ps();
        let mut c20 = _mm256_setzero_ps();
        let mut c21 = _mm256_setzero_ps();
        let mut c30 = _mm256_setzero_ps();
        let mut c31 = _mm256_setzero_ps();
        let mut c40 = _mm256_setzero_ps();
        let mut c41 = _mm256_setzero_ps();
        let mut c50 = _mm256_setzero_ps();
        let mut c51 = _mm256_setzero_ps();

        // SAFETY: `t + 5 < mc` and `a_pack.len() >= mc * kc_stride`.
        let (a0, a1, a2, a3, a4, a5) = unsafe {
            (
                a_ptr.add(t * kc_stride),
                a_ptr.add((t + 1) * kc_stride),
                a_ptr.add((t + 2) * kc_stride),
                a_ptr.add((t + 3) * kc_stride),
                a_ptr.add((t + 4) * kc_stride),
                a_ptr.add((t + 5) * kc_stride),
            )
        };

        let mut c = 0usize;
        while c < kc8 {
            // SAFETY: `c + 8 <= kc <= kc_stride`.
            unsafe {
                let wv0 = _mm256_loadu_ps(w0_ptr.add(c));
                let wv1 = _mm256_loadu_ps(w1_ptr.add(c));

                let x0 = _mm256_loadu_ps(a0.add(c));
                c00 = _mm256_fmadd_ps(wv0, x0, c00);
                c01 = _mm256_fmadd_ps(wv1, x0, c01);

                let x1 = _mm256_loadu_ps(a1.add(c));
                c10 = _mm256_fmadd_ps(wv0, x1, c10);
                c11 = _mm256_fmadd_ps(wv1, x1, c11);

                let x2 = _mm256_loadu_ps(a2.add(c));
                c20 = _mm256_fmadd_ps(wv0, x2, c20);
                c21 = _mm256_fmadd_ps(wv1, x2, c21);

                let x3 = _mm256_loadu_ps(a3.add(c));
                c30 = _mm256_fmadd_ps(wv0, x3, c30);
                c31 = _mm256_fmadd_ps(wv1, x3, c31);

                let x4 = _mm256_loadu_ps(a4.add(c));
                c40 = _mm256_fmadd_ps(wv0, x4, c40);
                c41 = _mm256_fmadd_ps(wv1, x4, c41);

                let x5 = _mm256_loadu_ps(a5.add(c));
                c50 = _mm256_fmadd_ps(wv0, x5, c50);
                c51 = _mm256_fmadd_ps(wv1, x5, c51);
            }
            c += 8;
        }
        // SAFETY: AVX2 enabled.
        let mut s = unsafe {
            [
                [hsum256_ps(c00), hsum256_ps(c01)],
                [hsum256_ps(c10), hsum256_ps(c11)],
                [hsum256_ps(c20), hsum256_ps(c21)],
                [hsum256_ps(c30), hsum256_ps(c31)],
                [hsum256_ps(c40), hsum256_ps(c41)],
                [hsum256_ps(c50), hsum256_ps(c51)],
            ]
        };
        while c < kc {
            let v0 = w0[c];
            let v1 = w1[c];
            for (dt, acc) in s.iter_mut().enumerate() {
                let xv = a_pack[(t + dt) * kc_stride + c];
                acc[0] += v0 * xv;
                acc[1] += v1 * xv;
            }
            c += 1;
        }
        for (dt, acc) in s.iter().enumerate() {
            let base = (m0 + t + dt) * n + r0;
            out[base] += acc[0];
            out[base + 1] += acc[1];
        }
        t += 6;
    }

    while t + 2 <= mc {
        let mut c00 = _mm256_setzero_ps();
        let mut c01 = _mm256_setzero_ps();
        let mut c10 = _mm256_setzero_ps();
        let mut c11 = _mm256_setzero_ps();
        // SAFETY: `t + 1 < mc`.
        let (a0, a1) = unsafe { (a_ptr.add(t * kc_stride), a_ptr.add((t + 1) * kc_stride)) };
        let mut c = 0usize;
        while c < kc8 {
            // SAFETY: `c + 8 <= kc`.
            unsafe {
                let wv0 = _mm256_loadu_ps(w0_ptr.add(c));
                let wv1 = _mm256_loadu_ps(w1_ptr.add(c));
                let x0 = _mm256_loadu_ps(a0.add(c));
                c00 = _mm256_fmadd_ps(wv0, x0, c00);
                c01 = _mm256_fmadd_ps(wv1, x0, c01);
                let x1 = _mm256_loadu_ps(a1.add(c));
                c10 = _mm256_fmadd_ps(wv0, x1, c10);
                c11 = _mm256_fmadd_ps(wv1, x1, c11);
            }
            c += 8;
        }
        // SAFETY: AVX2 enabled.
        let (mut s00, mut s01, mut s10, mut s11) = unsafe {
            (
                hsum256_ps(c00),
                hsum256_ps(c01),
                hsum256_ps(c10),
                hsum256_ps(c11),
            )
        };
        while c < kc {
            let v0 = w0[c];
            let v1 = w1[c];
            let x0 = a_pack[t * kc_stride + c];
            let x1 = a_pack[(t + 1) * kc_stride + c];
            s00 += v0 * x0;
            s01 += v1 * x0;
            s10 += v0 * x1;
            s11 += v1 * x1;
            c += 1;
        }
        let base0 = (m0 + t) * n + r0;
        let base1 = (m0 + t + 1) * n + r0;
        out[base0] += s00;
        out[base0 + 1] += s01;
        out[base1] += s10;
        out[base1 + 1] += s11;
        t += 2;
    }

    if t < mc {
        let mut c00 = _mm256_setzero_ps();
        let mut c01 = _mm256_setzero_ps();
        // SAFETY: `t < mc`.
        let a0 = unsafe { a_ptr.add(t * kc_stride) };
        let mut c = 0usize;
        while c < kc8 {
            // SAFETY: `c + 8 <= kc`.
            unsafe {
                let wv0 = _mm256_loadu_ps(w0_ptr.add(c));
                let wv1 = _mm256_loadu_ps(w1_ptr.add(c));
                let x0 = _mm256_loadu_ps(a0.add(c));
                c00 = _mm256_fmadd_ps(wv0, x0, c00);
                c01 = _mm256_fmadd_ps(wv1, x0, c01);
            }
            c += 8;
        }
        // SAFETY: AVX2 enabled.
        let (mut s00, mut s01) = unsafe { (hsum256_ps(c00), hsum256_ps(c01)) };
        while c < kc {
            let x0 = a_pack[t * kc_stride + c];
            s00 += w0[c] * x0;
            s01 += w1[c] * x0;
            c += 1;
        }
        let base0 = (m0 + t) * n + r0;
        out[base0] += s00;
        out[base0 + 1] += s01;
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_panel_single_f32_avx2(
    a_pack: &[f32],
    kc_stride: usize,
    w0: &[f32],
    out: &mut [f32],
    m0: usize,
    mc: usize,
    n: usize,
    r0: usize,
) {
    let kc = w0.len();
    let kc8 = kc & !7;
    let a_ptr = a_pack.as_ptr();
    let w0_ptr = w0.as_ptr();

    let mut t = 0usize;
    while t + 6 <= mc {
        let mut c0 = _mm256_setzero_ps();
        let mut c1 = _mm256_setzero_ps();
        let mut c2 = _mm256_setzero_ps();
        let mut c3 = _mm256_setzero_ps();
        let mut c4 = _mm256_setzero_ps();
        let mut c5 = _mm256_setzero_ps();
        // SAFETY: `t + 5 < mc`.
        let (a0, a1, a2, a3, a4, a5) = unsafe {
            (
                a_ptr.add(t * kc_stride),
                a_ptr.add((t + 1) * kc_stride),
                a_ptr.add((t + 2) * kc_stride),
                a_ptr.add((t + 3) * kc_stride),
                a_ptr.add((t + 4) * kc_stride),
                a_ptr.add((t + 5) * kc_stride),
            )
        };
        let mut c = 0usize;
        while c < kc8 {
            // SAFETY: `c + 8 <= kc`.
            unsafe {
                let wv = _mm256_loadu_ps(w0_ptr.add(c));
                c0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a0.add(c)), c0);
                c1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a1.add(c)), c1);
                c2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a2.add(c)), c2);
                c3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a3.add(c)), c3);
                c4 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a4.add(c)), c4);
                c5 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a5.add(c)), c5);
            }
            c += 8;
        }
        // SAFETY: AVX2 enabled.
        let mut s = unsafe {
            [
                hsum256_ps(c0),
                hsum256_ps(c1),
                hsum256_ps(c2),
                hsum256_ps(c3),
                hsum256_ps(c4),
                hsum256_ps(c5),
            ]
        };
        while c < kc {
            let v0 = w0[c];
            for (dt, acc) in s.iter_mut().enumerate() {
                *acc += v0 * a_pack[(t + dt) * kc_stride + c];
            }
            c += 1;
        }
        for (dt, &acc) in s.iter().enumerate() {
            out[(m0 + t + dt) * n + r0] += acc;
        }
        t += 6;
    }

    while t < mc {
        let mut c0 = _mm256_setzero_ps();
        // SAFETY: `t < mc`.
        let a0 = unsafe { a_ptr.add(t * kc_stride) };
        let mut c = 0usize;
        while c < kc8 {
            // SAFETY: `c + 8 <= kc`.
            unsafe {
                let wv = _mm256_loadu_ps(w0_ptr.add(c));
                c0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a0.add(c)), c0);
            }
            c += 8;
        }
        // SAFETY: AVX2 enabled.
        let mut s0 = unsafe { hsum256_ps(c0) };
        while c < kc {
            s0 += w0[c] * a_pack[t * kc_stride + c];
            c += 1;
        }
        out[(m0 + t) * n + r0] += s0;
        t += 1;
    }
}

// ============================================================================
// 3. Cache-Blocked Dense Matmul Kernels (F32, F16+F16C, F16 soft, BF16)
// ============================================================================
//
// Solves Runtime 5A's 34x F16 weight re-streaming pathology: each weight tile
// (NC x KC) is converted ONCE into L1-resident `[f32; GEMM_KC]` pairs and
// reused across all MC = 64 tokens via the MR = 6, NR = 2 AVX2 FMA micro-kernel.

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_f32_tile_avx2(src: &[u8], dst: &mut [f32]) {
    let kc = dst.len();
    let kc8 = kc & !7;
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut c = 0usize;
    while c < kc8 {
        // SAFETY: `c + 8 <= kc`, `src.len() == kc * 4`.
        unsafe {
            _mm256_storeu_ps(d_ptr.add(c), load_f32x8(s_ptr.add(c * 4)));
        }
        c += 8;
    }
    while c < kc {
        let o = c * 4;
        dst[c] = f32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
        c += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn decode_f16_tile_f16c(src: &[u8], dst: &mut [f32]) {
    let kc = dst.len();
    let kc8 = kc & !7;
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut c = 0usize;
    while c < kc8 {
        // SAFETY: `c + 8 <= kc`, `src.len() == kc * 2`.
        unsafe {
            _mm256_storeu_ps(d_ptr.add(c), load_f16x8_f16c(s_ptr.add(c * 2)));
        }
        c += 8;
    }
    while c < kc {
        let o = c * 2;
        dst[c] = f16_bits_to_f32_scalar(u16::from_le_bytes([src[o], src[o + 1]]));
        c += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_f16_tile_soft(src: &[u8], dst: &mut [f32]) {
    for (slot, chunk) in dst.iter_mut().zip(src.chunks_exact(2)) {
        *slot = f16_bits_to_f32_scalar(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_bf16_tile_avx2(src: &[u8], dst: &mut [f32]) {
    let kc = dst.len();
    let kc8 = kc & !7;
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut c = 0usize;
    while c < kc8 {
        // SAFETY: `c + 8 <= kc`, `src.len() == kc * 2`.
        unsafe {
            _mm256_storeu_ps(d_ptr.add(c), load_bf16x8(s_ptr.add(c * 2)));
        }
        c += 8;
    }
    while c < kc {
        let o = c * 2;
        dst[c] = bf16_bits_to_f32_scalar(u16::from_le_bytes([src[o], src[o + 1]]));
        c += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn matmul_f32_avx2(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
) {
    let row_bytes = k * 4;
    let mut w0_buf = [0.0f32; GEMM_KC];
    let mut w1_buf = [0.0f32; GEMM_KC];

    let mut m0 = 0usize;
    while m0 < m {
        let mc = (m - m0).min(GEMM_MC);
        let mut k0 = 0usize;
        while k0 < k {
            let kc = (k - k0).min(GEMM_KC);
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
                    let s0 = r * row_bytes + k0 * 4;
                    let s1 = (r + 1) * row_bytes + k0 * 4;
                    // SAFETY: `r + 1 < n`, `k0 + kc <= k`, AVX2+FMA enabled.
                    unsafe {
                        decode_f32_tile_avx2(&w_bytes[s0..s0 + kc * 4], &mut w0_buf[..kc]);
                        decode_f32_tile_avx2(&w_bytes[s1..s1 + kc * 4], &mut w1_buf[..kc]);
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
                    let s0 = r * row_bytes + k0 * 4;
                    // SAFETY: `r < n`, `k0 + kc <= k`, AVX2+FMA enabled.
                    unsafe {
                        decode_f32_tile_avx2(&w_bytes[s0..s0 + kc * 4], &mut w0_buf[..kc]);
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

#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn matmul_f16_f16c_avx2(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
) {
    let row_bytes = k * 2;
    let mut w0_buf = [0.0f32; GEMM_KC];
    let mut w1_buf = [0.0f32; GEMM_KC];

    let mut m0 = 0usize;
    while m0 < m {
        let mc = (m - m0).min(GEMM_MC);
        let mut k0 = 0usize;
        while k0 < k {
            let kc = (k - k0).min(GEMM_KC);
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
                    let s0 = r * row_bytes + k0 * 2;
                    let s1 = (r + 1) * row_bytes + k0 * 2;
                    // SAFETY: `r + 1 < n`, `k0 + kc <= k`, AVX2+FMA+F16C enabled.
                    unsafe {
                        decode_f16_tile_f16c(&w_bytes[s0..s0 + kc * 2], &mut w0_buf[..kc]);
                        decode_f16_tile_f16c(&w_bytes[s1..s1 + kc * 2], &mut w1_buf[..kc]);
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
                    let s0 = r * row_bytes + k0 * 2;
                    // SAFETY: `r < n`, `k0 + kc <= k`, AVX2+FMA+F16C enabled.
                    unsafe {
                        decode_f16_tile_f16c(&w_bytes[s0..s0 + kc * 2], &mut w0_buf[..kc]);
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
pub(crate) unsafe fn matmul_f16_soft_avx2(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
) {
    let row_bytes = k * 2;
    let mut w0_buf = [0.0f32; GEMM_KC];
    let mut w1_buf = [0.0f32; GEMM_KC];

    let mut m0 = 0usize;
    while m0 < m {
        let mc = (m - m0).min(GEMM_MC);
        let mut k0 = 0usize;
        while k0 < k {
            let kc = (k - k0).min(GEMM_KC);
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
                    let s0 = r * row_bytes + k0 * 2;
                    let s1 = (r + 1) * row_bytes + k0 * 2;
                    // SAFETY: `r + 1 < n`, `k0 + kc <= k`, AVX2+FMA enabled.
                    unsafe {
                        decode_f16_tile_soft(&w_bytes[s0..s0 + kc * 2], &mut w0_buf[..kc]);
                        decode_f16_tile_soft(&w_bytes[s1..s1 + kc * 2], &mut w1_buf[..kc]);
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
                    let s0 = r * row_bytes + k0 * 2;
                    // SAFETY: `r < n`, `k0 + kc <= k`, AVX2+FMA enabled.
                    unsafe {
                        decode_f16_tile_soft(&w_bytes[s0..s0 + kc * 2], &mut w0_buf[..kc]);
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
pub(crate) unsafe fn matmul_bf16_avx2(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
) {
    let row_bytes = k * 2;
    let mut w0_buf = [0.0f32; GEMM_KC];
    let mut w1_buf = [0.0f32; GEMM_KC];

    let mut m0 = 0usize;
    while m0 < m {
        let mc = (m - m0).min(GEMM_MC);
        let mut k0 = 0usize;
        while k0 < k {
            let kc = (k - k0).min(GEMM_KC);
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
                    let s0 = r * row_bytes + k0 * 2;
                    let s1 = (r + 1) * row_bytes + k0 * 2;
                    // SAFETY: `r + 1 < n`, `k0 + kc <= k`, AVX2+FMA enabled.
                    unsafe {
                        decode_bf16_tile_avx2(&w_bytes[s0..s0 + kc * 2], &mut w0_buf[..kc]);
                        decode_bf16_tile_avx2(&w_bytes[s1..s1 + kc * 2], &mut w1_buf[..kc]);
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
                    let s0 = r * row_bytes + k0 * 2;
                    // SAFETY: `r < n`, `k0 + kc <= k`, AVX2+FMA enabled.
                    unsafe {
                        decode_bf16_tile_avx2(&w_bytes[s0..s0 + kc * 2], &mut w0_buf[..kc]);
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

// ============================================================================
// 4. Fused Quantized Matvec Kernels (ExactFp32Simd, NR = 4): Q8_0, Q5_0, Q4_K, Q6_K
// ============================================================================

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q8_0_block_dot_f16c_avx2(
    blk_ptr: *const u8,
    x0: __m256,
    x1: __m256,
    x2: __m256,
    x3: __m256,
    acc: __m256,
) -> __m256 {
    // SAFETY: Caller guarantees `blk_ptr` points to a 34-byte Q8_0 block (`d: f16`, `qs: [i8; 32]`).
    let (d, q0_i8, q1_i8, q2_i8, q3_i8) = unsafe {
        let d = f16_bits_to_f32_f16c(u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]));
        let qs = blk_ptr.add(2);
        (
            d,
            _mm_loadl_epi64(qs.cast::<__m128i>()),
            _mm_loadl_epi64(qs.add(8).cast::<__m128i>()),
            _mm_loadl_epi64(qs.add(16).cast::<__m128i>()),
            _mm_loadl_epi64(qs.add(24).cast::<__m128i>()),
        )
    };
    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_i8));
    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1_i8));
    let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2_i8));
    let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3_i8));
    let p0 = _mm256_fmadd_ps(f2, x2, _mm256_mul_ps(f0, x0));
    let p1 = _mm256_fmadd_ps(f3, x3, _mm256_mul_ps(f1, x1));
    _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_add_ps(p0, p1), acc)
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn matvec_q8_0_f16c_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let num_blocks = k / 32;
    let row_bytes = num_blocks * 34;
    let w_base = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();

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
            let boff = blk * 34;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                if blk + 3 < num_blocks {
                    let pf = (blk + 3) * 34;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                a0 = q8_0_block_dot_f16c_avx2(p0.add(boff), x0, x1, x2, x3, a0);
                a1 = q8_0_block_dot_f16c_avx2(p1.add(boff), x0, x1, x2, x3, a1);
                a2 = q8_0_block_dot_f16c_avx2(p2.add(boff), x0, x1, x2, x3, a2);
                a3 = q8_0_block_dot_f16c_avx2(p3.add(boff), x0, x1, x2, x3, a3);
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
            let boff = blk * 34;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                a0 = q8_0_block_dot_f16c_avx2(p0.add(boff), x0, x1, x2, x3, a0);
            }
        }
        // SAFETY: AVX2 enabled.
        out[r] = unsafe { hsum256_ps(a0) };
        r += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn q8_0_block_dot_avx2(
    blk_ptr: *const u8,
    x0: __m256,
    x1: __m256,
    x2: __m256,
    x3: __m256,
    acc: __m256,
) -> __m256 {
    // SAFETY: Caller guarantees `blk_ptr` points to a 34-byte Q8_0 block (`d: f16`, `qs: [i8; 32]`).
    let (d, q0_i8, q1_i8, q2_i8, q3_i8) = unsafe {
        let d_bits = u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]);
        let d = f16_bits_to_f32_scalar(d_bits);
        let qs = blk_ptr.add(2);
        (
            d,
            _mm_loadl_epi64(qs.cast::<__m128i>()),
            _mm_loadl_epi64(qs.add(8).cast::<__m128i>()),
            _mm_loadl_epi64(qs.add(16).cast::<__m128i>()),
            _mm_loadl_epi64(qs.add(24).cast::<__m128i>()),
        )
    };
    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_i8));
    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1_i8));
    let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2_i8));
    let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3_i8));
    let p0 = _mm256_fmadd_ps(f2, x2, _mm256_mul_ps(f0, x0));
    let p1 = _mm256_fmadd_ps(f3, x3, _mm256_mul_ps(f1, x1));
    _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_add_ps(p0, p1), acc)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_q8_0_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let num_blocks = k / 32;
    let row_bytes = num_blocks * 34;
    let w_base = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();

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
            let boff = blk * 34;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`, so `xoff + 32 <= k` and `boff + 34 <= row_bytes`.
            unsafe {
                if blk + 3 < num_blocks {
                    let pf = (blk + 3) * 34;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                a0 = q8_0_block_dot_avx2(p0.add(boff), x0, x1, x2, x3, a0);
                a1 = q8_0_block_dot_avx2(p1.add(boff), x0, x1, x2, x3, a1);
                a2 = q8_0_block_dot_avx2(p2.add(boff), x0, x1, x2, x3, a2);
                a3 = q8_0_block_dot_avx2(p3.add(boff), x0, x1, x2, x3, a3);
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
            let boff = blk * 34;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                a0 = q8_0_block_dot_avx2(p0.add(boff), x0, x1, x2, x3, a0);
            }
        }
        // SAFETY: AVX2 enabled.
        out[r] = unsafe { hsum256_ps(a0) };
        r += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn q5_0_block_dot_f16c_avx2(
    blk_ptr: *const u8,
    x0: __m256,
    x1: __m256,
    x2: __m256,
    x3: __m256,
    bit_mask: __m256i,
    zeros: __m256i,
    mask_0f_128: __m128i,
    acc: __m256,
) -> __m256 {
    // SAFETY: Caller guarantees `blk_ptr` points to a 22-byte Q5_0 block.
    let (d, qh0, qh1, qh2, qh3, qs) = unsafe {
        let d = f16_bits_to_f32_f16c(u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]));
        let qh0 = i32::from(*blk_ptr.add(2));
        let qh1 = i32::from(*blk_ptr.add(3));
        let qh2 = i32::from(*blk_ptr.add(4));
        let qh3 = i32::from(*blk_ptr.add(5));
        let qs = _mm_loadu_si128(blk_ptr.add(6).cast::<__m128i>());
        (d, qh0, qh1, qh2, qh3, qs)
    };
    let lo_bytes = _mm_and_si128(qs, mask_0f_128);
    let hi_bytes = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask_0f_128);

    let lo0 = _mm256_cvtepu8_epi32(lo_bytes);
    let off0 = _mm256_slli_epi32::<4>(_mm256_cmpeq_epi32(
        _mm256_and_si256(_mm256_set1_epi32(qh0), bit_mask),
        zeros,
    ));
    let f0 = _mm256_cvtepi32_ps(_mm256_add_epi32(lo0, off0));

    let lo1 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo_bytes));
    let off1 = _mm256_slli_epi32::<4>(_mm256_cmpeq_epi32(
        _mm256_and_si256(_mm256_set1_epi32(qh1), bit_mask),
        zeros,
    ));
    let f1 = _mm256_cvtepi32_ps(_mm256_add_epi32(lo1, off1));

    let hi0 = _mm256_cvtepu8_epi32(hi_bytes);
    let off2 = _mm256_slli_epi32::<4>(_mm256_cmpeq_epi32(
        _mm256_and_si256(_mm256_set1_epi32(qh2), bit_mask),
        zeros,
    ));
    let f2 = _mm256_cvtepi32_ps(_mm256_add_epi32(hi0, off2));

    let hi1 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi_bytes));
    let off3 = _mm256_slli_epi32::<4>(_mm256_cmpeq_epi32(
        _mm256_and_si256(_mm256_set1_epi32(qh3), bit_mask),
        zeros,
    ));
    let f3 = _mm256_cvtepi32_ps(_mm256_add_epi32(hi1, off3));

    let p0 = _mm256_fmadd_ps(f2, x2, _mm256_mul_ps(f0, x0));
    let p1 = _mm256_fmadd_ps(f3, x3, _mm256_mul_ps(f1, x1));
    _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_add_ps(p0, p1), acc)
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn matvec_q5_0_f16c_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let num_blocks = k / 32;
    let row_bytes = num_blocks * 22;
    let w_base = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();
    let bit_mask = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let zeros = _mm256_setzero_si256();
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
            let boff = blk * 22;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                if blk + 4 < num_blocks {
                    let pf = (blk + 4) * 22;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                a0 = q5_0_block_dot_f16c_avx2(
                    p0.add(boff),
                    x0,
                    x1,
                    x2,
                    x3,
                    bit_mask,
                    zeros,
                    mask_0f_128,
                    a0,
                );
                a1 = q5_0_block_dot_f16c_avx2(
                    p1.add(boff),
                    x0,
                    x1,
                    x2,
                    x3,
                    bit_mask,
                    zeros,
                    mask_0f_128,
                    a1,
                );
                a2 = q5_0_block_dot_f16c_avx2(
                    p2.add(boff),
                    x0,
                    x1,
                    x2,
                    x3,
                    bit_mask,
                    zeros,
                    mask_0f_128,
                    a2,
                );
                a3 = q5_0_block_dot_f16c_avx2(
                    p3.add(boff),
                    x0,
                    x1,
                    x2,
                    x3,
                    bit_mask,
                    zeros,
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
            let boff = blk * 22;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                a0 = q5_0_block_dot_f16c_avx2(
                    p0.add(boff),
                    x0,
                    x1,
                    x2,
                    x3,
                    bit_mask,
                    zeros,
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
#[allow(clippy::too_many_arguments)]
unsafe fn q5_0_block_dot_avx2(
    blk_ptr: *const u8,
    x0: __m256,
    x1: __m256,
    x2: __m256,
    x3: __m256,
    bit_mask: __m256i,
    zeros: __m256i,
    mask_0f_128: __m128i,
    acc: __m256,
) -> __m256 {
    // SAFETY: Caller guarantees `blk_ptr` points to a 22-byte Q5_0 block:
    // `[0..2] d: f16`, `[2..6] qh: u32 LE`, `[6..22] qs: [u8; 16]`.
    let (d, qh0, qh1, qh2, qh3, qs) = unsafe {
        let d = f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]));
        let qh0 = i32::from(*blk_ptr.add(2));
        let qh1 = i32::from(*blk_ptr.add(3));
        let qh2 = i32::from(*blk_ptr.add(4));
        let qh3 = i32::from(*blk_ptr.add(5));
        let qs = _mm_loadu_si128(blk_ptr.add(6).cast::<__m128i>());
        (d, qh0, qh1, qh2, qh3, qs)
    };
    let lo_bytes = _mm_and_si128(qs, mask_0f_128);
    let hi_bytes = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask_0f_128);

    // Algebraic identity: (low4 + (bit << 4) - 16) == low4 + (bit == 0 ? -16 : 0).
    // `cmpeq(qh_byte & bit_mask, 0)` is -1 where bit==0 and 0 where bit==1;
    // shifting left by 4 yields -16 where bit==0 and 0 where bit==1.
    let lo0 = _mm256_cvtepu8_epi32(lo_bytes);
    let off0 = _mm256_slli_epi32::<4>(_mm256_cmpeq_epi32(
        _mm256_and_si256(_mm256_set1_epi32(qh0), bit_mask),
        zeros,
    ));
    let f0 = _mm256_cvtepi32_ps(_mm256_add_epi32(lo0, off0));

    let lo1 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo_bytes));
    let off1 = _mm256_slli_epi32::<4>(_mm256_cmpeq_epi32(
        _mm256_and_si256(_mm256_set1_epi32(qh1), bit_mask),
        zeros,
    ));
    let f1 = _mm256_cvtepi32_ps(_mm256_add_epi32(lo1, off1));

    let hi0 = _mm256_cvtepu8_epi32(hi_bytes);
    let off2 = _mm256_slli_epi32::<4>(_mm256_cmpeq_epi32(
        _mm256_and_si256(_mm256_set1_epi32(qh2), bit_mask),
        zeros,
    ));
    let f2 = _mm256_cvtepi32_ps(_mm256_add_epi32(hi0, off2));

    let hi1 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi_bytes));
    let off3 = _mm256_slli_epi32::<4>(_mm256_cmpeq_epi32(
        _mm256_and_si256(_mm256_set1_epi32(qh3), bit_mask),
        zeros,
    ));
    let f3 = _mm256_cvtepi32_ps(_mm256_add_epi32(hi1, off3));

    let p0 = _mm256_fmadd_ps(f2, x2, _mm256_mul_ps(f0, x0));
    let p1 = _mm256_fmadd_ps(f3, x3, _mm256_mul_ps(f1, x1));
    _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_add_ps(p0, p1), acc)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_q5_0_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let num_blocks = k / 32;
    let row_bytes = num_blocks * 22;
    let w_base = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();
    let bit_mask = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let zeros = _mm256_setzero_si256();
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
            let boff = blk * 22;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                if blk + 4 < num_blocks {
                    let pf = (blk + 4) * 22;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                a0 = q5_0_block_dot_avx2(
                    p0.add(boff),
                    x0,
                    x1,
                    x2,
                    x3,
                    bit_mask,
                    zeros,
                    mask_0f_128,
                    a0,
                );
                a1 = q5_0_block_dot_avx2(
                    p1.add(boff),
                    x0,
                    x1,
                    x2,
                    x3,
                    bit_mask,
                    zeros,
                    mask_0f_128,
                    a1,
                );
                a2 = q5_0_block_dot_avx2(
                    p2.add(boff),
                    x0,
                    x1,
                    x2,
                    x3,
                    bit_mask,
                    zeros,
                    mask_0f_128,
                    a2,
                );
                a3 = q5_0_block_dot_avx2(
                    p3.add(boff),
                    x0,
                    x1,
                    x2,
                    x3,
                    bit_mask,
                    zeros,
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
            let boff = blk * 22;
            let xoff = blk * 32;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x0 = _mm256_loadu_ps(x_ptr.add(xoff));
                let x1 = _mm256_loadu_ps(x_ptr.add(xoff + 8));
                let x2 = _mm256_loadu_ps(x_ptr.add(xoff + 16));
                let x3 = _mm256_loadu_ps(x_ptr.add(xoff + 24));
                a0 = q5_0_block_dot_avx2(
                    p0.add(boff),
                    x0,
                    x1,
                    x2,
                    x3,
                    bit_mask,
                    zeros,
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

/// Fused Q4_K 256-element block dot product with algebraic scale/min factoring:
/// `sum_{g=0..8} (d * sc[g] * sum(q * x) - dmin * min[g] * x_sums[g])`.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn q4_k_block_dot_avx2(
    blk_ptr: *const u8,
    x_blk: *const f32,
    x_sums: &[f32; 8],
    mask_0f: __m256i,
    vec_acc: __m256,
    min_acc: &mut f32,
) -> __m256 {
    // SAFETY: Caller guarantees `blk_ptr` points to a 144-byte Q4_K block and `x_blk` to 256 f32s.
    let (d, dmin, sc) = unsafe {
        let d = f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]));
        let dmin = f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr.add(2), *blk_ptr.add(3)]));
        let sc = std::slice::from_raw_parts(blk_ptr.add(4), 12);
        (d, dmin, sc)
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
    // SAFETY: `blk_ptr + 16` is the 128-byte `qs` region.
    let qs_base = unsafe { blk_ptr.add(16) };

    for pair in 0..4 {
        // SAFETY: `pair * 32 + 32 <= 128`, `pair * 64 + 64 <= 256`.
        let q_bytes = unsafe { _mm256_loadu_si256(qs_base.add(pair * 32).cast::<__m256i>()) };
        let lo = _mm256_and_si256(q_bytes, mask_0f);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(q_bytes), mask_0f);

        let g0 = 2 * pair;
        let g1 = g0 + 1;
        // SAFETY: `g0 * 32 + 32 <= 256` and `g1 * 32 + 32 <= 256`.
        unsafe {
            let x0_base = x_blk.add(g0 * 32);
            let lo_l = _mm256_castsi256_si128(lo);
            let lo_h = _mm256_extracti128_si256::<1>(lo);
            let mut p0 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_l)),
                _mm256_loadu_ps(x0_base),
            );
            let mut p1 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo_l))),
                _mm256_loadu_ps(x0_base.add(8)),
            );
            p0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_h)),
                _mm256_loadu_ps(x0_base.add(16)),
                p0,
            );
            p1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo_h))),
                _mm256_loadu_ps(x0_base.add(24)),
                p1,
            );
            blk_vec = _mm256_fmadd_ps(_mm256_set1_ps(scales[g0]), _mm256_add_ps(p0, p1), blk_vec);

            let x1_base = x_blk.add(g1 * 32);
            let hi_l = _mm256_castsi256_si128(hi);
            let hi_h = _mm256_extracti128_si256::<1>(hi);
            let mut q0 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_l)),
                _mm256_loadu_ps(x1_base),
            );
            let mut q1 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi_l))),
                _mm256_loadu_ps(x1_base.add(8)),
            );
            q0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_h)),
                _mm256_loadu_ps(x1_base.add(16)),
                q0,
            );
            q1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi_h))),
                _mm256_loadu_ps(x1_base.add(24)),
                q1,
            );
            blk_vec = _mm256_fmadd_ps(_mm256_set1_ps(scales[g1]), _mm256_add_ps(q0, q1), blk_vec);
        }
    }
    _mm256_fmadd_ps(_mm256_set1_ps(d), blk_vec, vec_acc)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_q4_k_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let num_blocks = k / 256;
    let row_bytes = num_blocks * 144;
    let w_base = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();
    let mask_0f = _mm256_set1_epi8(0x0f);

    // Precompute the 32-element activation sub-block sums once for the entire matvec
    // (`k / 32` floats — e.g. 64 floats = 256 B for K=2048). Uses a zero-allocation
    // stack buffer for all standard hidden/FFN sizes (`k <= 8192`), avoiding heap
    // allocator contention across parallel workers.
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
            // SAFETY: `base + 32 <= k`, AVX2 enabled.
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
            let boff = blk * 144;
            let x_sums: &[f32; 8] = (&x_sums_all[blk * 8..blk * 8 + 8])
                .try_into()
                .expect("8 group sums per Q4_K block");
            // SAFETY: `blk < num_blocks`, `blk * 256 + 256 <= k`.
            unsafe {
                let x_blk = x_ptr.add(blk * 256);
                if blk + 1 < num_blocks {
                    let pf = (blk + 1) * 144;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                a0 = q4_k_block_dot_avx2(p0.add(boff), x_blk, x_sums, mask_0f, a0, &mut m0);
                a1 = q4_k_block_dot_avx2(p1.add(boff), x_blk, x_sums, mask_0f, a1, &mut m1);
                a2 = q4_k_block_dot_avx2(p2.add(boff), x_blk, x_sums, mask_0f, a2, &mut m2);
                a3 = q4_k_block_dot_avx2(p3.add(boff), x_blk, x_sums, mask_0f, a3, &mut m3);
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
            let boff = blk * 144;
            let x_sums: &[f32; 8] = (&x_sums_all[blk * 8..blk * 8 + 8])
                .try_into()
                .expect("8 group sums per Q4_K block");
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x_blk = x_ptr.add(blk * 256);
                a0 = q4_k_block_dot_avx2(p0.add(boff), x_blk, x_sums, mask_0f, a0, &mut m0);
            }
        }
        // SAFETY: AVX2 enabled.
        out[r] = unsafe { hsum256_ps(a0) } + m0;
        r += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_q6_plane_avx2(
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
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo128))),
            _mm256_loadu_ps(x_plane.add(8)),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128)),
                _mm256_loadu_ps(x_plane),
            ),
        );
        let p1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi128))),
            _mm256_loadu_ps(x_plane.add(24)),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128)),
                _mm256_loadu_ps(x_plane.add(16)),
            ),
        );
        let acc1 = _mm256_fmadd_ps(_mm256_set1_ps(sc0), p0, blk_vec);
        _mm256_fmadd_ps(_mm256_set1_ps(sc1), p1, acc1)
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn q6_k_block_dot_avx2(
    blk_ptr: *const u8,
    x_blk: *const f32,
    mask_0f: __m256i,
    mask_30: __m256i,
    sub_32: __m256i,
    vec_acc: __m256,
) -> __m256 {
    // SAFETY: Caller guarantees `blk_ptr` points to a 210-byte Q6_K block:
    // `[0..128] ql`, `[128..192] qh`, `[192..208] sc: [i8; 16]`, `[208..210] d: f16`.
    let (d, sc) = unsafe {
        let d = f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr.add(208), *blk_ptr.add(209)]));
        let sc = std::slice::from_raw_parts(blk_ptr.add(192), 16);
        (d, sc)
    };
    let mut blk_vec = _mm256_setzero_ps();

    for hb in 0..2 {
        // SAFETY: `hb * 64 + 64 <= 128`, `128 + hb * 32 + 32 <= 192`, `hb * 128 + 128 <= 256`.
        let (ql0, ql1, qh) = unsafe {
            (
                _mm256_loadu_si256(blk_ptr.add(hb * 64).cast::<__m256i>()),
                _mm256_loadu_si256(blk_ptr.add(hb * 64 + 32).cast::<__m256i>()),
                _mm256_loadu_si256(blk_ptr.add(128 + hb * 32).cast::<__m256i>()),
            )
        };
        let q0 = _mm256_sub_epi8(
            _mm256_or_si256(
                _mm256_and_si256(ql0, mask_0f),
                _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_30),
            ),
            sub_32,
        );
        let q1 = _mm256_sub_epi8(
            _mm256_or_si256(
                _mm256_and_si256(ql1, mask_0f),
                _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_30),
            ),
            sub_32,
        );
        let q2 = _mm256_sub_epi8(
            _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_0f),
                _mm256_and_si256(qh, mask_30),
            ),
            sub_32,
        );
        let q3 = _mm256_sub_epi8(
            _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_0f),
                _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_30),
            ),
            sub_32,
        );

        let sb = hb * 8;
        // SAFETY: `hb * 128 + 128 <= 256`, AVX2+FMA enabled.
        unsafe {
            let xb = x_blk.add(hb * 128);
            blk_vec = dot_q6_plane_avx2(
                q0,
                xb,
                f32::from(sc[sb] as i8),
                f32::from(sc[sb + 1] as i8),
                blk_vec,
            );
            blk_vec = dot_q6_plane_avx2(
                q1,
                xb.add(32),
                f32::from(sc[sb + 2] as i8),
                f32::from(sc[sb + 3] as i8),
                blk_vec,
            );
            blk_vec = dot_q6_plane_avx2(
                q2,
                xb.add(64),
                f32::from(sc[sb + 4] as i8),
                f32::from(sc[sb + 5] as i8),
                blk_vec,
            );
            blk_vec = dot_q6_plane_avx2(
                q3,
                xb.add(96),
                f32::from(sc[sb + 6] as i8),
                f32::from(sc[sb + 7] as i8),
                blk_vec,
            );
        }
    }
    _mm256_fmadd_ps(_mm256_set1_ps(d), blk_vec, vec_acc)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_q6_k_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let n = out.len();
    let num_blocks = k / 256;
    let row_bytes = num_blocks * 210;
    let w_base = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();
    let mask_0f = _mm256_set1_epi8(0x0f);
    let mask_30 = _mm256_set1_epi8(0x30);
    let sub_32 = _mm256_set1_epi8(32);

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
            let boff = blk * 210;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x_blk = x_ptr.add(blk * 256);
                if blk + 1 < num_blocks {
                    let pf = (blk + 1) * 210;
                    prefetch_t0(p0.add(pf));
                    prefetch_t0(p1.add(pf));
                    prefetch_t0(p2.add(pf));
                    prefetch_t0(p3.add(pf));
                }
                a0 = q6_k_block_dot_avx2(p0.add(boff), x_blk, mask_0f, mask_30, sub_32, a0);
                a1 = q6_k_block_dot_avx2(p1.add(boff), x_blk, mask_0f, mask_30, sub_32, a1);
                a2 = q6_k_block_dot_avx2(p2.add(boff), x_blk, mask_0f, mask_30, sub_32, a2);
                a3 = q6_k_block_dot_avx2(p3.add(boff), x_blk, mask_0f, mask_30, sub_32, a3);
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
            let boff = blk * 210;
            // SAFETY: `blk < num_blocks`.
            unsafe {
                let x_blk = x_ptr.add(blk * 256);
                a0 = q6_k_block_dot_avx2(p0.add(boff), x_blk, mask_0f, mask_30, sub_32, a0);
            }
        }
        // SAFETY: AVX2 enabled.
        out[r] = unsafe { hsum256_ps(a0) };
        r += 1;
    }
}

// ============================================================================
// 5. Fast AVX2 Block Decoders (for Cache-Blocked Quantized Prefill Matmul)
// ============================================================================

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_q8_0_block_avx2(blk_ptr: *const u8, dst: *mut f32) {
    // SAFETY: Caller guarantees 34-byte Q8_0 block at `blk_ptr` and 32 f32s at `dst`.
    unsafe {
        let d = _mm256_set1_ps(f16_bits_to_f32_scalar(u16::from_le_bytes([
            *blk_ptr,
            *blk_ptr.add(1),
        ])));
        let qs = blk_ptr.add(2);
        let f0 = _mm256_mul_ps(
            d,
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs.cast()))),
        );
        let f1 = _mm256_mul_ps(
            d,
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs.add(8).cast()))),
        );
        let f2 = _mm256_mul_ps(
            d,
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs.add(16).cast()))),
        );
        let f3 = _mm256_mul_ps(
            d,
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs.add(24).cast()))),
        );
        _mm256_storeu_ps(dst, f0);
        _mm256_storeu_ps(dst.add(8), f1);
        _mm256_storeu_ps(dst.add(16), f2);
        _mm256_storeu_ps(dst.add(24), f3);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_q5_0_block_avx2(blk_ptr: *const u8, dst: *mut f32) {
    let bit_mask = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let zeros = _mm256_setzero_si256();
    let mask_0f_128 = _mm_set1_epi8(0x0f);
    // SAFETY: Caller guarantees 22-byte Q5_0 block at `blk_ptr` and 32 f32s at `dst`.
    unsafe {
        let d = _mm256_set1_ps(f16_bits_to_f32_scalar(u16::from_le_bytes([
            *blk_ptr,
            *blk_ptr.add(1),
        ])));
        let qh0 = i32::from(*blk_ptr.add(2));
        let qh1 = i32::from(*blk_ptr.add(3));
        let qh2 = i32::from(*blk_ptr.add(4));
        let qh3 = i32::from(*blk_ptr.add(5));
        let qs = _mm_loadu_si128(blk_ptr.add(6).cast::<__m128i>());
        let lo_bytes = _mm_and_si128(qs, mask_0f_128);
        let hi_bytes = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask_0f_128);

        let f0 = _mm256_mul_ps(
            d,
            _mm256_cvtepi32_ps(_mm256_add_epi32(
                _mm256_cvtepu8_epi32(lo_bytes),
                _mm256_slli_epi32::<4>(_mm256_cmpeq_epi32(
                    _mm256_and_si256(_mm256_set1_epi32(qh0), bit_mask),
                    zeros,
                )),
            )),
        );
        let f1 = _mm256_mul_ps(
            d,
            _mm256_cvtepi32_ps(_mm256_add_epi32(
                _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo_bytes)),
                _mm256_slli_epi32::<4>(_mm256_cmpeq_epi32(
                    _mm256_and_si256(_mm256_set1_epi32(qh1), bit_mask),
                    zeros,
                )),
            )),
        );
        let f2 = _mm256_mul_ps(
            d,
            _mm256_cvtepi32_ps(_mm256_add_epi32(
                _mm256_cvtepu8_epi32(hi_bytes),
                _mm256_slli_epi32::<4>(_mm256_cmpeq_epi32(
                    _mm256_and_si256(_mm256_set1_epi32(qh2), bit_mask),
                    zeros,
                )),
            )),
        );
        let f3 = _mm256_mul_ps(
            d,
            _mm256_cvtepi32_ps(_mm256_add_epi32(
                _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi_bytes)),
                _mm256_slli_epi32::<4>(_mm256_cmpeq_epi32(
                    _mm256_and_si256(_mm256_set1_epi32(qh3), bit_mask),
                    zeros,
                )),
            )),
        );
        _mm256_storeu_ps(dst, f0);
        _mm256_storeu_ps(dst.add(8), f1);
        _mm256_storeu_ps(dst.add(16), f2);
        _mm256_storeu_ps(dst.add(24), f3);
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_q4_k_block_avx2(blk_ptr: *const u8, dst: *mut f32) {
    let mask_0f = _mm256_set1_epi8(0x0f);
    // SAFETY: Caller guarantees 144-byte Q4_K block at `blk_ptr` and 256 f32s at `dst`.
    let (d, dmin, sc, qs_base) = unsafe {
        let d = f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]));
        let dmin = f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr.add(2), *blk_ptr.add(3)]));
        let sc = std::slice::from_raw_parts(blk_ptr.add(4), 12);
        (d, dmin, sc, blk_ptr.add(16))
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

        // SAFETY: `pair * 32 + 32 <= 128`, `g1 * 32 + 32 <= 256`.
        unsafe {
            let q_bytes = _mm256_loadu_si256(qs_base.add(pair * 32).cast::<__m256i>());
            let lo = _mm256_and_si256(q_bytes, mask_0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(q_bytes), mask_0f);

            let lo_l = _mm256_castsi256_si128(lo);
            let lo_h = _mm256_extracti128_si256::<1>(lo);
            let d0 = dst.add(g0 * 32);
            _mm256_storeu_ps(
                d0,
                _mm256_fmsub_ps(ds0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_l)), dm0),
            );
            _mm256_storeu_ps(
                d0.add(8),
                _mm256_fmsub_ps(
                    ds0,
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo_l))),
                    dm0,
                ),
            );
            _mm256_storeu_ps(
                d0.add(16),
                _mm256_fmsub_ps(ds0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_h)), dm0),
            );
            _mm256_storeu_ps(
                d0.add(24),
                _mm256_fmsub_ps(
                    ds0,
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo_h))),
                    dm0,
                ),
            );

            let hi_l = _mm256_castsi256_si128(hi);
            let hi_h = _mm256_extracti128_si256::<1>(hi);
            let d1 = dst.add(g1 * 32);
            _mm256_storeu_ps(
                d1,
                _mm256_fmsub_ps(ds1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_l)), dm1),
            );
            _mm256_storeu_ps(
                d1.add(8),
                _mm256_fmsub_ps(
                    ds1,
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi_l))),
                    dm1,
                ),
            );
            _mm256_storeu_ps(
                d1.add(16),
                _mm256_fmsub_ps(ds1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_h)), dm1),
            );
            _mm256_storeu_ps(
                d1.add(24),
                _mm256_fmsub_ps(
                    ds1,
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi_h))),
                    dm1,
                ),
            );
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn store_q6_plane_avx2(q32: __m256i, ds0: __m256, ds1: __m256, dst: *mut f32) {
    let lo128 = _mm256_castsi256_si128(q32);
    let hi128 = _mm256_extracti128_si256::<1>(q32);
    // SAFETY: Caller guarantees `dst` has 32 writable f32 elements.
    unsafe {
        _mm256_storeu_ps(
            dst,
            _mm256_mul_ps(ds0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128))),
        );
        _mm256_storeu_ps(
            dst.add(8),
            _mm256_mul_ps(
                ds0,
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo128))),
            ),
        );
        _mm256_storeu_ps(
            dst.add(16),
            _mm256_mul_ps(ds1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128))),
        );
        _mm256_storeu_ps(
            dst.add(24),
            _mm256_mul_ps(
                ds1,
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi128))),
            ),
        );
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_q6_k_block_avx2(blk_ptr: *const u8, dst: *mut f32) {
    let mask_0f = _mm256_set1_epi8(0x0f);
    let mask_30 = _mm256_set1_epi8(0x30);
    let sub_32 = _mm256_set1_epi8(32);
    // SAFETY: Caller guarantees 210-byte Q6_K block at `blk_ptr` and 256 f32s at `dst`.
    let (d, sc) = unsafe {
        let d = f16_bits_to_f32_scalar(u16::from_le_bytes([*blk_ptr.add(208), *blk_ptr.add(209)]));
        let sc = std::slice::from_raw_parts(blk_ptr.add(192), 16);
        (d, sc)
    };
    for hb in 0..2 {
        // SAFETY: `hb * 64 + 64 <= 128`, `128 + hb * 32 + 32 <= 192`.
        let (ql0, ql1, qh) = unsafe {
            (
                _mm256_loadu_si256(blk_ptr.add(hb * 64).cast::<__m256i>()),
                _mm256_loadu_si256(blk_ptr.add(hb * 64 + 32).cast::<__m256i>()),
                _mm256_loadu_si256(blk_ptr.add(128 + hb * 32).cast::<__m256i>()),
            )
        };
        let q0 = _mm256_sub_epi8(
            _mm256_or_si256(
                _mm256_and_si256(ql0, mask_0f),
                _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_30),
            ),
            sub_32,
        );
        let q1 = _mm256_sub_epi8(
            _mm256_or_si256(
                _mm256_and_si256(ql1, mask_0f),
                _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_30),
            ),
            sub_32,
        );
        let q2 = _mm256_sub_epi8(
            _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_0f),
                _mm256_and_si256(qh, mask_30),
            ),
            sub_32,
        );
        let q3 = _mm256_sub_epi8(
            _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_0f),
                _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_30),
            ),
            sub_32,
        );

        let sb = hb * 8;
        // SAFETY: `hb * 128 + 128 <= 256`, AVX2 enabled.
        unsafe {
            let db = dst.add(hb * 128);
            store_q6_plane_avx2(
                q0,
                _mm256_set1_ps(d * f32::from(sc[sb] as i8)),
                _mm256_set1_ps(d * f32::from(sc[sb + 1] as i8)),
                db,
            );
            store_q6_plane_avx2(
                q1,
                _mm256_set1_ps(d * f32::from(sc[sb + 2] as i8)),
                _mm256_set1_ps(d * f32::from(sc[sb + 3] as i8)),
                db.add(32),
            );
            store_q6_plane_avx2(
                q2,
                _mm256_set1_ps(d * f32::from(sc[sb + 4] as i8)),
                _mm256_set1_ps(d * f32::from(sc[sb + 5] as i8)),
                db.add(64),
            );
            store_q6_plane_avx2(
                q3,
                _mm256_set1_ps(d * f32::from(sc[sb + 6] as i8)),
                _mm256_set1_ps(d * f32::from(sc[sb + 7] as i8)),
                db.add(96),
            );
        }
    }
}

// ============================================================================
// 6. Cache-Blocked Quantized Matmul Kernels (Conflict-Free A_pack + MR=6, NR=2)
// ============================================================================

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn matmul_q8_0_avx2(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
) {
    let row_bytes = (k / 32) * 34;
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
                    // SAFETY: `r + 1 < n`, `(blk0 + blks) * 34 <= row_bytes`, `blks * 32 == kc <= GEMM_KC`.
                    unsafe {
                        let p0 = w_base.add(r * row_bytes + blk0 * 34);
                        let p1 = w_base.add((r + 1) * row_bytes + blk0 * 34);
                        for b in 0..blks {
                            decode_q8_0_block_avx2(p0.add(b * 34), w0_buf.as_mut_ptr().add(b * 32));
                            decode_q8_0_block_avx2(p1.add(b * 34), w1_buf.as_mut_ptr().add(b * 32));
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
                        let p0 = w_base.add(r * row_bytes + blk0 * 34);
                        for b in 0..blks {
                            decode_q8_0_block_avx2(p0.add(b * 34), w0_buf.as_mut_ptr().add(b * 32));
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
pub(crate) unsafe fn matmul_q5_0_avx2(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
) {
    let row_bytes = (k / 32) * 22;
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
                    // SAFETY: `r + 1 < n`, `(blk0 + blks) * 22 <= row_bytes`.
                    unsafe {
                        let p0 = w_base.add(r * row_bytes + blk0 * 22);
                        let p1 = w_base.add((r + 1) * row_bytes + blk0 * 22);
                        for b in 0..blks {
                            decode_q5_0_block_avx2(p0.add(b * 22), w0_buf.as_mut_ptr().add(b * 32));
                            decode_q5_0_block_avx2(p1.add(b * 22), w1_buf.as_mut_ptr().add(b * 32));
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
                        let p0 = w_base.add(r * row_bytes + blk0 * 22);
                        for b in 0..blks {
                            decode_q5_0_block_avx2(p0.add(b * 22), w0_buf.as_mut_ptr().add(b * 32));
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
pub(crate) unsafe fn matmul_q4_k_avx2(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
) {
    let row_bytes = (k / 256) * 144;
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
                    // SAFETY: `r + 1 < n`, `blk_idx < k / 256`, `w*_buf` has 256 elements.
                    unsafe {
                        decode_q4_k_block_avx2(
                            w_base.add(r * row_bytes + blk_idx * 144),
                            w0_buf.as_mut_ptr(),
                        );
                        decode_q4_k_block_avx2(
                            w_base.add((r + 1) * row_bytes + blk_idx * 144),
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
                        decode_q4_k_block_avx2(
                            w_base.add(r * row_bytes + blk_idx * 144),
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
pub(crate) unsafe fn matmul_q6_k_avx2(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    a_pack: &mut Vec<f32>,
    prepacked: Option<&PackedActivationStrip>,
) {
    let row_bytes = (k / 256) * 210;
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
                    // SAFETY: `r + 1 < n`, `blk_idx < k / 256`, `w*_buf` has 256 elements.
                    unsafe {
                        decode_q6_k_block_avx2(
                            w_base.add(r * row_bytes + blk_idx * 210),
                            w0_buf.as_mut_ptr(),
                        );
                        decode_q6_k_block_avx2(
                            w_base.add((r + 1) * row_bytes + blk_idx * 210),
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
                        decode_q6_k_block_avx2(
                            w_base.add(r * row_bytes + blk_idx * 210),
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
