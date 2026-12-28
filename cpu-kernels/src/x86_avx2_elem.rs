//! Audited `x86_64` `AVX2 + FMA (+ F16C)` leaf kernels for transformer
//! elementwise operators (RMSNorm, SwiGLU, split-half RoPE, residual add,
//! vectorized `exp`) and grouped-query attention vector primitives (`QK^T`
//! scores, stable/online softmax, `PV` accumulation, vector scaling).
//!
//! All public callers in `lib.rs` validate exact slice lengths and dimensions
//! before invoking any function in this module, and prove ISA availability via
//! `Avx2FmaToken` / `Avx2FmaF16cToken`.
#![allow(unsafe_code)]

use crate::{bf16_bits_to_f32_scalar, f16_bits_to_f32_scalar};
use std::arch::x86_64::*;

// ============================================================================
// Shared low-level helpers
// ============================================================================

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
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

/// High-accuracy 8-lane IEEE-754 binary32 `exp(z)` using Cody-Waite
/// extended-precision range reduction, a degree-7 Horner Taylor polynomial on
/// `[-ln(2)/2, ln(2)/2]`, and two-step exponent reconstruction `2^n = 2^n_hi * 2^n_lo`.
///
/// Properties across the full `f32` domain:
/// - `|r| <= ln(2)/2` truncation error `< 6e-9` (well below 1 ULP of binary32).
/// - Exact finite normal and subnormal range `[-103.972084, 88.7228317]` without
///   integer exponent wraparound.
/// - Exact `exp(±0.0) = 1.0`, `exp(+inf) = +inf`, `exp(-inf) = 0.0`,
///   `exp(x > 88.7228317) = +inf`, `exp(x < -103.972084) = 0.0`, and `NaN` propagation.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_f32x8(z: __m256) -> __m256 {
    // Largest f32 with finite exp: 88.72283172607422 (0x42b17217)
    let v_hi = _mm256_set1_ps(f32::from_bits(0x42b1_7217));
    // Underflow cutoff ln(2^-150): -103.97208404541016 (0xc2cff1b5)
    let v_lo = _mm256_set1_ps(f32::from_bits(0xc2cf_f1b5));
    let v_log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    // Cody-Waite split of ln(2): LN2_HI exact in top 14 mantissa bits so n * LN2_HI is exact.
    let v_ln2_hi = _mm256_set1_ps(f32::from_bits(0x3f31_7200)); // 0.693145751953125
    let v_ln2_lo = _mm256_set1_ps(f32::from_bits(0x35bf_be8e)); // 1.428606765330187e-6

    let v_one = _mm256_set1_ps(1.0);
    let v_c2 = _mm256_set1_ps(0.5);
    let v_c3 = _mm256_set1_ps(1.0 / 6.0);
    let v_c4 = _mm256_set1_ps(1.0 / 24.0);
    let v_c5 = _mm256_set1_ps(1.0 / 120.0);
    let v_c6 = _mm256_set1_ps(1.0 / 720.0);
    let v_c7 = _mm256_set1_ps(1.0 / 5040.0);

    // Clamp finite range so `nf` stays strictly in `[-150, 128]`.
    let xc = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, z));
    let nf = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        xc, v_log2e,
    ));

    // r = xc - nf * LN2_HI - nf * LN2_LO
    let mut r = _mm256_fnmadd_ps(nf, v_ln2_hi, xc);
    r = _mm256_fnmadd_ps(nf, v_ln2_lo, r);

    // Degree-7 Horner polynomial: 1 + r * (1 + r * (c2 + r * (c3 + ... + r * c7)))
    let mut p = _mm256_fmadd_ps(v_c7, r, v_c6);
    p = _mm256_fmadd_ps(p, r, v_c5);
    p = _mm256_fmadd_ps(p, r, v_c4);
    p = _mm256_fmadd_ps(p, r, v_c3);
    p = _mm256_fmadd_ps(p, r, v_c2);
    p = _mm256_fmadd_ps(p, r, v_one);
    p = _mm256_fmadd_ps(p, r, v_one);

    // Split 2^n = 2^n_hi * 2^n_lo so both halves stay strictly normal in [-75, 64].
    let ni = _mm256_cvtps_epi32(nf);
    let n_hi = _mm256_srai_epi32::<1>(ni);
    let n_lo = _mm256_sub_epi32(ni, n_hi);
    let bias = _mm256_set1_epi32(127);
    let pow_hi = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(n_hi, bias)));
    let pow_lo = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(n_lo, bias)));

    let mut res = _mm256_mul_ps(_mm256_mul_ps(p, pow_lo), pow_hi);

    // Handle exact overflow (> v_hi), underflow (< v_lo), and NaN propagation.
    let ovf_mask = _mm256_cmp_ps::<_CMP_GT_OQ>(z, v_hi);
    res = _mm256_blendv_ps(res, _mm256_set1_ps(f32::INFINITY), ovf_mask);
    let udf_mask = _mm256_cmp_ps::<_CMP_LT_OQ>(z, v_lo);
    res = _mm256_blendv_ps(res, _mm256_setzero_ps(), udf_mask);
    let nan_mask = _mm256_cmp_ps::<_CMP_UNORD_Q>(z, z);
    _mm256_blendv_ps(res, z, nan_mask)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn exp_f32_avx2(src: &[f32], out: &mut [f32]) {
    let n = src.len();
    let n8 = n & !7;
    let s_ptr = src.as_ptr();
    let d_ptr = out.as_mut_ptr();
    let mut i = 0usize;
    while i < n8 {
        // SAFETY: `i + 8 <= n == src.len() == out.len()`.
        unsafe {
            let v = _mm256_loadu_ps(s_ptr.add(i));
            let e = exp_f32x8(v);
            _mm256_storeu_ps(d_ptr.add(i), e);
        }
        i += 8;
    }
    while i < n {
        out[i] = src[i].exp();
        i += 1;
    }
}

// ============================================================================
// 1. RMSNorm Kernels (F32, F16+F16C, F16 soft, BF16)
// ============================================================================

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_sum_sq_avx2(row: &[f32]) -> f32 {
    let d = row.len();
    let d16 = d & !15;
    let d8 = d & !7;
    let ptr = row.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut c = 0usize;
    while c < d16 {
        // SAFETY: `c + 16 <= d == row.len()`.
        unsafe {
            let v0 = _mm256_loadu_ps(ptr.add(c));
            let v1 = _mm256_loadu_ps(ptr.add(c + 8));
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        }
        c += 16;
    }
    if c < d8 {
        // SAFETY: `c + 8 <= d == row.len()`.
        unsafe {
            let v0 = _mm256_loadu_ps(ptr.add(c));
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        }
        c += 8;
    }
    // SAFETY: AVX2 is enabled by this function's target_feature.
    let mut sum_sq = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while c < d {
        let x = row[c];
        sum_sq += x * x;
        c += 1;
    }
    sum_sq
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn rms_norm_f32_avx2(
    src: &[f32],
    w_bytes: &[u8],
    eps: f32,
    last_dim: usize,
    dst: &mut [f32],
) {
    let d8 = last_dim & !7;
    let inv_d = 1.0f32 / (last_dim as f32);
    let w_ptr = w_bytes.as_ptr();
    for (src_row, dst_row) in src
        .chunks_exact(last_dim)
        .zip(dst.chunks_exact_mut(last_dim))
    {
        // SAFETY: AVX2 + FMA enabled by this function's target_feature.
        let sum_sq = unsafe { row_sum_sq_avx2(src_row) };
        let inv_rms = 1.0f32 / (sum_sq * inv_d + eps).sqrt();
        let v_inv = _mm256_set1_ps(inv_rms);
        let s_ptr = src_row.as_ptr();
        let d_ptr = dst_row.as_mut_ptr();
        let mut c = 0usize;
        while c < d8 {
            // SAFETY: `c + 8 <= last_dim`, `w_bytes.len() == last_dim * 4`.
            unsafe {
                let vx = _mm256_loadu_ps(s_ptr.add(c));
                let vg = _mm256_loadu_ps(w_ptr.add(c * 4).cast::<f32>());
                let vy = _mm256_mul_ps(_mm256_mul_ps(vx, v_inv), vg);
                _mm256_storeu_ps(d_ptr.add(c), vy);
            }
            c += 8;
        }
        while c < last_dim {
            let boff = c * 4;
            let g = f32::from_le_bytes([
                w_bytes[boff],
                w_bytes[boff + 1],
                w_bytes[boff + 2],
                w_bytes[boff + 3],
            ]);
            dst_row[c] = (src_row[c] * inv_rms) * g;
            c += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn rms_norm_f16_f16c_avx2(
    src: &[f32],
    w_bytes: &[u8],
    eps: f32,
    last_dim: usize,
    dst: &mut [f32],
) {
    let d8 = last_dim & !7;
    let inv_d = 1.0f32 / (last_dim as f32);
    let w_ptr = w_bytes.as_ptr();
    for (src_row, dst_row) in src
        .chunks_exact(last_dim)
        .zip(dst.chunks_exact_mut(last_dim))
    {
        // SAFETY: AVX2 + FMA enabled by this function's target_feature.
        let sum_sq = unsafe { row_sum_sq_avx2(src_row) };
        let inv_rms = 1.0f32 / (sum_sq * inv_d + eps).sqrt();
        let v_inv = _mm256_set1_ps(inv_rms);
        let s_ptr = src_row.as_ptr();
        let d_ptr = dst_row.as_mut_ptr();
        let mut c = 0usize;
        while c < d8 {
            // SAFETY: `c + 8 <= last_dim`, `w_bytes.len() == last_dim * 2`.
            unsafe {
                let vx = _mm256_loadu_ps(s_ptr.add(c));
                let vg = load_f16x8_f16c(w_ptr.add(c * 2));
                let vy = _mm256_mul_ps(_mm256_mul_ps(vx, v_inv), vg);
                _mm256_storeu_ps(d_ptr.add(c), vy);
            }
            c += 8;
        }
        while c < last_dim {
            let boff = c * 2;
            let g = f16_bits_to_f32_scalar(u16::from_le_bytes([w_bytes[boff], w_bytes[boff + 1]]));
            dst_row[c] = (src_row[c] * inv_rms) * g;
            c += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn rms_norm_f16_soft_avx2(
    src: &[f32],
    w_bytes: &[u8],
    eps: f32,
    last_dim: usize,
    dst: &mut [f32],
) {
    let d8 = last_dim & !7;
    let inv_d = 1.0f32 / (last_dim as f32);
    let w_ptr = w_bytes.as_ptr();
    for (src_row, dst_row) in src
        .chunks_exact(last_dim)
        .zip(dst.chunks_exact_mut(last_dim))
    {
        // SAFETY: AVX2 + FMA enabled.
        let sum_sq = unsafe { row_sum_sq_avx2(src_row) };
        let inv_rms = 1.0f32 / (sum_sq * inv_d + eps).sqrt();
        let v_inv = _mm256_set1_ps(inv_rms);
        let s_ptr = src_row.as_ptr();
        let d_ptr = dst_row.as_mut_ptr();
        let mut c = 0usize;
        while c < d8 {
            // SAFETY: `c + 8 <= last_dim`, `w_bytes.len() == last_dim * 2`.
            unsafe {
                let vx = _mm256_loadu_ps(s_ptr.add(c));
                let vg = load_f16x8_soft(w_ptr.add(c * 2));
                let vy = _mm256_mul_ps(_mm256_mul_ps(vx, v_inv), vg);
                _mm256_storeu_ps(d_ptr.add(c), vy);
            }
            c += 8;
        }
        while c < last_dim {
            let boff = c * 2;
            let g = f16_bits_to_f32_scalar(u16::from_le_bytes([w_bytes[boff], w_bytes[boff + 1]]));
            dst_row[c] = (src_row[c] * inv_rms) * g;
            c += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn rms_norm_bf16_avx2(
    src: &[f32],
    w_bytes: &[u8],
    eps: f32,
    last_dim: usize,
    dst: &mut [f32],
) {
    let d8 = last_dim & !7;
    let inv_d = 1.0f32 / (last_dim as f32);
    let w_ptr = w_bytes.as_ptr();
    for (src_row, dst_row) in src
        .chunks_exact(last_dim)
        .zip(dst.chunks_exact_mut(last_dim))
    {
        // SAFETY: AVX2 + FMA enabled.
        let sum_sq = unsafe { row_sum_sq_avx2(src_row) };
        let inv_rms = 1.0f32 / (sum_sq * inv_d + eps).sqrt();
        let v_inv = _mm256_set1_ps(inv_rms);
        let s_ptr = src_row.as_ptr();
        let d_ptr = dst_row.as_mut_ptr();
        let mut c = 0usize;
        while c < d8 {
            // SAFETY: `c + 8 <= last_dim`, `w_bytes.len() == last_dim * 2`.
            unsafe {
                let vx = _mm256_loadu_ps(s_ptr.add(c));
                let vg = load_bf16x8(w_ptr.add(c * 2));
                let vy = _mm256_mul_ps(_mm256_mul_ps(vx, v_inv), vg);
                _mm256_storeu_ps(d_ptr.add(c), vy);
            }
            c += 8;
        }
        while c < last_dim {
            let boff = c * 2;
            let g = bf16_bits_to_f32_scalar(u16::from_le_bytes([w_bytes[boff], w_bytes[boff + 1]]));
            dst_row[c] = (src_row[c] * inv_rms) * g;
            c += 1;
        }
    }
}

// ============================================================================
// 2. SwiGLU Kernel: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
// ============================================================================

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn swiglu_f32_avx2(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len();
    let n8 = n & !7;
    let g_ptr = gate.as_ptr();
    let u_ptr = up.as_ptr();
    let o_ptr = out.as_mut_ptr();
    let v_one = _mm256_set1_ps(1.0);
    let v_sign = _mm256_set1_ps(-0.0);

    let mut i = 0usize;
    while i < n8 {
        // SAFETY: `i + 8 <= n == gate.len() == up.len() == out.len()`.
        unsafe {
            let vg = _mm256_loadu_ps(g_ptr.add(i));
            let vu = _mm256_loadu_ps(u_ptr.add(i));
            let neg_g = _mm256_xor_ps(vg, v_sign);
            let e = exp_f32x8(neg_g);
            let denom = _mm256_add_ps(v_one, e);
            let silu = _mm256_div_ps(vg, denom);
            let res = _mm256_mul_ps(silu, vu);
            _mm256_storeu_ps(o_ptr.add(i), res);
        }
        i += 8;
    }
    while i < n {
        let g = gate[i];
        out[i] = (g / (1.0f32 + (-g).exp())) * up[i];
        i += 1;
    }
}

// ============================================================================
// 3. Split-Half RoPE Kernel
// ============================================================================

/// Apply split-half rotary position embeddings for one token across all
/// `num_heads` using precomputed `cos[0..head_dim/2]` and `sin[0..head_dim/2]`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn rope_apply_heads_f32_avx2(
    src: &[f32],
    cos: &[f32],
    sin: &[f32],
    num_heads: usize,
    head_dim: usize,
    dst: &mut [f32],
) {
    let half = head_dim / 2;
    let half8 = half & !7;
    let s_base = src.as_ptr();
    let d_base = dst.as_mut_ptr();
    let c_ptr = cos.as_ptr();
    let sin_ptr = sin.as_ptr();

    for h in 0..num_heads {
        let off = h * head_dim;
        // SAFETY: `off + head_dim <= src.len() == dst.len()`.
        let (s0, s1, d0, d1) = unsafe {
            (
                s_base.add(off),
                s_base.add(off + half),
                d_base.add(off),
                d_base.add(off + half),
            )
        };
        let mut i = 0usize;
        while i < half8 {
            // SAFETY: `i + 8 <= half == cos.len() == sin.len()`.
            unsafe {
                let x0 = _mm256_loadu_ps(s0.add(i));
                let x1 = _mm256_loadu_ps(s1.add(i));
                let vc = _mm256_loadu_ps(c_ptr.add(i));
                let vs = _mm256_loadu_ps(sin_ptr.add(i));
                // y0 = x0 * c - x1 * s
                let y0 = _mm256_fmsub_ps(x0, vc, _mm256_mul_ps(x1, vs));
                // y1 = x1 * c + x0 * s
                let y1 = _mm256_fmadd_ps(x1, vc, _mm256_mul_ps(x0, vs));
                _mm256_storeu_ps(d0.add(i), y0);
                _mm256_storeu_ps(d1.add(i), y1);
            }
            i += 8;
        }
        while i < half {
            let x0 = src[off + i];
            let x1 = src[off + half + i];
            let c = cos[i];
            let s = sin[i];
            dst[off + i] = x0 * c - x1 * s;
            dst[off + half + i] = x1 * c + x0 * s;
            i += 1;
        }
    }
}

// ============================================================================
// 4. Residual Addition Kernel
// ============================================================================

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn add_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32]) {
    let n = a.len();
    let n16 = n & !15;
    let n8 = n & !7;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let o_ptr = out.as_mut_ptr();
    let mut i = 0usize;
    while i < n16 {
        // SAFETY: `i + 16 <= n == a.len() == b.len() == out.len()`.
        unsafe {
            let a0 = _mm256_loadu_ps(a_ptr.add(i));
            let b0 = _mm256_loadu_ps(b_ptr.add(i));
            let a1 = _mm256_loadu_ps(a_ptr.add(i + 8));
            let b1 = _mm256_loadu_ps(b_ptr.add(i + 8));
            _mm256_storeu_ps(o_ptr.add(i), _mm256_add_ps(a0, b0));
            _mm256_storeu_ps(o_ptr.add(i + 8), _mm256_add_ps(a1, b1));
        }
        i += 16;
    }
    if i < n8 {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let a0 = _mm256_loadu_ps(a_ptr.add(i));
            let b0 = _mm256_loadu_ps(b_ptr.add(i));
            _mm256_storeu_ps(o_ptr.add(i), _mm256_add_ps(a0, b0));
        }
        i += 8;
    }
    while i < n {
        out[i] = a[i] + b[i];
        i += 1;
    }
}

// ============================================================================
// 5. Attention Vector Kernels (QK^T Dot, Softmax / Online Exp, PV Accum, Scale)
// ============================================================================

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let n16 = n & !15;
    let n8 = n & !7;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i < n16 {
        // SAFETY: `i + 16 <= n == a.len() == b.len()`.
        unsafe {
            acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a_ptr.add(i)),
                _mm256_loadu_ps(b_ptr.add(i)),
                acc0,
            );
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a_ptr.add(i + 8)),
                _mm256_loadu_ps(b_ptr.add(i + 8)),
                acc1,
            );
        }
        i += 16;
    }
    if i < n8 {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a_ptr.add(i)),
                _mm256_loadu_ps(b_ptr.add(i)),
                acc0,
            );
        }
        i += 8;
    }
    // SAFETY: AVX2 is enabled by this function's target_feature.
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Compute scaled QK^T dot products `scores[s] = dot(q, k_head[s]) * scale`
/// across contiguous head-major keys `k_head[0..len * head_dim]`, processing
/// 4 key positions simultaneously to amortize query loads and hide FMA latency.
///
/// Returns `max_s scores[s]` (or `f32::NEG_INFINITY` if `scores.is_empty()`).
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn qk_scores_f32_avx2(
    q: &[f32],
    k_head: &[f32],
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
) -> f32 {
    let len = scores.len();
    if len == 0 {
        return f32::NEG_INFINITY;
    }
    let d16 = head_dim & !15;
    let d8 = head_dim & !7;
    let q_ptr = q.as_ptr();
    let k_base = k_head.as_ptr();

    let mut max_score = f32::NEG_INFINITY;
    let mut s = 0usize;
    while s + 4 <= len {
        // SAFETY: `(s + 4) * head_dim <= k_head.len()`.
        let (k0, k1, k2, k3) = unsafe {
            (
                k_base.add(s * head_dim),
                k_base.add((s + 1) * head_dim),
                k_base.add((s + 2) * head_dim),
                k_base.add((s + 3) * head_dim),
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
        while c < d16 {
            // SAFETY: `c + 16 <= head_dim`.
            unsafe {
                let q0 = _mm256_loadu_ps(q_ptr.add(c));
                let q1 = _mm256_loadu_ps(q_ptr.add(c + 8));
                a0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(k0.add(c)), a0);
                a1 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(k1.add(c)), a1);
                a2 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(k2.add(c)), a2);
                a3 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(k3.add(c)), a3);
                b0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(k0.add(c + 8)), b0);
                b1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(k1.add(c + 8)), b1);
                b2 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(k2.add(c + 8)), b2);
                b3 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(k3.add(c + 8)), b3);
            }
            c += 16;
        }
        if c < d8 {
            // SAFETY: `c + 8 <= head_dim`.
            unsafe {
                let q0 = _mm256_loadu_ps(q_ptr.add(c));
                a0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(k0.add(c)), a0);
                a1 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(k1.add(c)), a1);
                a2 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(k2.add(c)), a2);
                a3 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(k3.add(c)), a3);
            }
            c += 8;
        }
        // SAFETY: AVX2 enabled.
        let (mut r0, mut r1, mut r2, mut r3) = unsafe {
            (
                hsum256_ps(_mm256_add_ps(a0, b0)),
                hsum256_ps(_mm256_add_ps(a1, b1)),
                hsum256_ps(_mm256_add_ps(a2, b2)),
                hsum256_ps(_mm256_add_ps(a3, b3)),
            )
        };
        while c < head_dim {
            let qv = q[c];
            r0 += qv * k_head[s * head_dim + c];
            r1 += qv * k_head[(s + 1) * head_dim + c];
            r2 += qv * k_head[(s + 2) * head_dim + c];
            r3 += qv * k_head[(s + 3) * head_dim + c];
            c += 1;
        }
        let s0 = r0 * scale;
        let s1 = r1 * scale;
        let s2 = r2 * scale;
        let s3 = r3 * scale;
        scores[s] = s0;
        scores[s + 1] = s1;
        scores[s + 2] = s2;
        scores[s + 3] = s3;
        if s0 > max_score {
            max_score = s0;
        }
        if s1 > max_score {
            max_score = s1;
        }
        if s2 > max_score {
            max_score = s2;
        }
        if s3 > max_score {
            max_score = s3;
        }
        s += 4;
    }

    while s < len {
        let k_slice = &k_head[s * head_dim..(s + 1) * head_dim];
        // SAFETY: AVX2 + FMA enabled.
        let dot = unsafe { dot_f32_avx2(q, k_slice) };
        let sc = dot * scale;
        scores[s] = sc;
        if sc > max_score {
            max_score = sc;
        }
        s += 1;
    }
    max_score
}

/// Overwrite `scores[i] = exp(scores[i] - max_score)` and return `sum_i scores[i]`.
///
/// If `max_score == -inf` (fully masked block), fills `scores` with `0.0` and
/// returns `0.0` without generating `NaN`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn exp_sub_max_sum_f32_avx2(scores: &mut [f32], max_score: f32) -> f32 {
    let n = scores.len();
    if n == 0 {
        return 0.0;
    }
    if !max_score.is_finite() && max_score < 0.0 {
        scores.fill(0.0);
        return 0.0;
    }
    let n8 = n & !7;
    let ptr = scores.as_mut_ptr();
    let v_max = _mm256_set1_ps(max_score);
    let mut v_sum = _mm256_setzero_ps();
    let mut i = 0usize;
    while i < n8 {
        // SAFETY: `i + 8 <= n == scores.len()`.
        unsafe {
            let x = _mm256_loadu_ps(ptr.add(i));
            let e = exp_f32x8(_mm256_sub_ps(x, v_max));
            _mm256_storeu_ps(ptr.add(i), e);
            v_sum = _mm256_add_ps(v_sum, e);
        }
        i += 8;
    }
    // SAFETY: AVX2 enabled.
    let mut sum = unsafe { hsum256_ps(v_sum) };
    while i < n {
        let e = (scores[i] - max_score).exp();
        scores[i] = e;
        sum += e;
        i += 1;
    }
    sum
}

/// Numerically stable in-place softmax over `scores` given precomputed `max_score`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn softmax_inplace_f32_avx2(scores: &mut [f32], max_score: f32) {
    // SAFETY: AVX2 + FMA enabled.
    let sum = unsafe { exp_sub_max_sum_f32_avx2(scores, max_score) };
    if sum > 0.0 {
        // SAFETY: AVX2 enabled.
        unsafe { scale_slice_f32_avx2(scores, 1.0f32 / sum) };
    }
}

/// Multiply every element in `data` by `factor`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn scale_slice_f32_avx2(data: &mut [f32], factor: f32) {
    let n = data.len();
    let n16 = n & !15;
    let n8 = n & !7;
    let ptr = data.as_mut_ptr();
    let vf = _mm256_set1_ps(factor);
    let mut i = 0usize;
    while i < n16 {
        // SAFETY: `i + 16 <= n == data.len()`.
        unsafe {
            let v0 = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(i)), vf);
            let v1 = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(i + 8)), vf);
            _mm256_storeu_ps(ptr.add(i), v0);
            _mm256_storeu_ps(ptr.add(i + 8), v1);
        }
        i += 16;
    }
    if i < n8 {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let v0 = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(i)), vf);
            _mm256_storeu_ps(ptr.add(i), v0);
        }
        i += 8;
    }
    while i < n {
        data[i] *= factor;
        i += 1;
    }
}

/// Register-blocked probability-weighted value accumulation over contiguous
/// head-major values `v_head[0..len * head_dim]`:
/// - `zero_init == true`: `out[d] = sum_s weights[s] * v_head[s * head_dim + d]`
/// - `zero_init == false`: `out[d] += sum_s weights[s] * v_head[s * head_dim + d]`
///
/// Keeps up to 64 FP32 output lanes (8 YMM registers) live in registers across
/// the entire `s = 0..len` stream so `out` is read/written at most once.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn pv_accum_f32_avx2(
    weights: &[f32],
    v_head: &[f32],
    head_dim: usize,
    out: &mut [f32],
    zero_init: bool,
) {
    let len = weights.len();
    if len == 0 {
        if zero_init {
            out.fill(0.0);
        }
        return;
    }
    let w_ptr = weights.as_ptr();
    let v_base = v_head.as_ptr();
    let o_ptr = out.as_mut_ptr();

    let mut d = 0usize;
    // Fast register-blocked path: 64 FP32 lanes = 8 YMM accumulators (exact fit for head_dim=64/128).
    while d + 64 <= head_dim {
        // SAFETY: `d + 64 <= head_dim == out.len()`.
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) = if zero_init {
            (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            )
        } else {
            // SAFETY: `d + 64 <= head_dim == out.len()`.
            unsafe {
                (
                    _mm256_loadu_ps(o_ptr.add(d)),
                    _mm256_loadu_ps(o_ptr.add(d + 8)),
                    _mm256_loadu_ps(o_ptr.add(d + 16)),
                    _mm256_loadu_ps(o_ptr.add(d + 24)),
                    _mm256_loadu_ps(o_ptr.add(d + 32)),
                    _mm256_loadu_ps(o_ptr.add(d + 40)),
                    _mm256_loadu_ps(o_ptr.add(d + 48)),
                    _mm256_loadu_ps(o_ptr.add(d + 56)),
                )
            }
        };
        for s in 0..len {
            // SAFETY: `s < len`, `s * head_dim + d + 64 <= v_head.len()`.
            unsafe {
                let vw = _mm256_set1_ps(*w_ptr.add(s));
                let vp = v_base.add(s * head_dim + d);
                a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp), a0);
                a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(8)), a1);
                a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(16)), a2);
                a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(24)), a3);
                a4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(32)), a4);
                a5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(40)), a5);
                a6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(48)), a6);
                a7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(56)), a7);
            }
        }
        // SAFETY: `d + 64 <= head_dim == out.len()`.
        unsafe {
            _mm256_storeu_ps(o_ptr.add(d), a0);
            _mm256_storeu_ps(o_ptr.add(d + 8), a1);
            _mm256_storeu_ps(o_ptr.add(d + 16), a2);
            _mm256_storeu_ps(o_ptr.add(d + 24), a3);
            _mm256_storeu_ps(o_ptr.add(d + 32), a4);
            _mm256_storeu_ps(o_ptr.add(d + 40), a5);
            _mm256_storeu_ps(o_ptr.add(d + 48), a6);
            _mm256_storeu_ps(o_ptr.add(d + 56), a7);
        }
        d += 64;
    }

    while d + 32 <= head_dim {
        // SAFETY: `d + 32 <= head_dim == out.len()`.
        let (mut a0, mut a1, mut a2, mut a3) = if zero_init {
            (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            )
        } else {
            // SAFETY: `d + 32 <= head_dim == out.len()`.
            unsafe {
                (
                    _mm256_loadu_ps(o_ptr.add(d)),
                    _mm256_loadu_ps(o_ptr.add(d + 8)),
                    _mm256_loadu_ps(o_ptr.add(d + 16)),
                    _mm256_loadu_ps(o_ptr.add(d + 24)),
                )
            }
        };
        for s in 0..len {
            // SAFETY: `s < len`, `s * head_dim + d + 32 <= v_head.len()`.
            unsafe {
                let vw = _mm256_set1_ps(*w_ptr.add(s));
                let vp = v_base.add(s * head_dim + d);
                a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp), a0);
                a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(8)), a1);
                a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(16)), a2);
                a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(24)), a3);
            }
        }
        // SAFETY: `d + 32 <= head_dim == out.len()`.
        unsafe {
            _mm256_storeu_ps(o_ptr.add(d), a0);
            _mm256_storeu_ps(o_ptr.add(d + 8), a1);
            _mm256_storeu_ps(o_ptr.add(d + 16), a2);
            _mm256_storeu_ps(o_ptr.add(d + 24), a3);
        }
        d += 32;
    }

    while d + 8 <= head_dim {
        // SAFETY: `d + 8 <= head_dim == out.len()`.
        let mut a0 = if zero_init {
            _mm256_setzero_ps()
        } else {
            // SAFETY: `d + 8 <= head_dim == out.len()`.
            unsafe { _mm256_loadu_ps(o_ptr.add(d)) }
        };
        for s in 0..len {
            // SAFETY: `s < len`, `s * head_dim + d + 8 <= v_head.len()`.
            unsafe {
                let vw = _mm256_set1_ps(*w_ptr.add(s));
                a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(v_base.add(s * head_dim + d)), a0);
            }
        }
        // SAFETY: `d + 8 <= head_dim == out.len()`.
        unsafe { _mm256_storeu_ps(o_ptr.add(d), a0) };
        d += 8;
    }

    if d < head_dim {
        if zero_init {
            out[d..head_dim].fill(0.0);
        }
        for (s, &w) in weights.iter().enumerate() {
            let v_row = &v_head[s * head_dim + d..(s + 1) * head_dim];
            for (dst, &vv) in out[d..head_dim].iter_mut().zip(v_row.iter()) {
                *dst += w * vv;
            }
        }
    }
}
