//! Audited `aarch64` `NEON` leaf kernels (`ExactFp32Simd`).
#![allow(unsafe_code)]

use crate::{bf16_bits_to_f32_scalar, f16_bits_to_f32_scalar};
use std::arch::aarch64::*;

#[target_feature(enable = "neon")]
pub(crate) unsafe fn matvec_f32_neon(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let row_bytes = k * 4;
    let k4 = k & !3;
    let x_ptr = x.as_ptr();
    let w_base = w_bytes.as_ptr();

    for (r, slot) in out.iter_mut().enumerate() {
        // SAFETY: `r < out.len()` and `w_bytes.len() == out.len() * row_bytes`.
        let p0 = unsafe { w_base.add(r * row_bytes) };
        let mut acc = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c < k4 {
            // SAFETY: `c + 4 <= k`.
            unsafe {
                let xv = vld1q_f32(x_ptr.add(c));
                let wv = vld1q_f32(p0.add(c * 4).cast::<f32>());
                acc = vfmaq_f32(acc, wv, xv);
            }
            c += 4;
        }
        let mut s = vaddvq_f32(acc);
        while c < k {
            let o = r * row_bytes + c * 4;
            s += f32::from_le_bytes([w_bytes[o], w_bytes[o + 1], w_bytes[o + 2], w_bytes[o + 3]])
                * x[c];
            c += 1;
        }
        *slot = s;
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn matvec_f16_neon(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let row_bytes = k * 2;
    let k4 = k & !3;
    let x_ptr = x.as_ptr();

    for (r, slot) in out.iter_mut().enumerate() {
        let row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c < k4 {
            let mut tmp = [0.0f32; 4];
            for i in 0..4 {
                let o = (c + i) * 2;
                tmp[i] = f16_bits_to_f32_scalar(u16::from_le_bytes([row[o], row[o + 1]]));
            }
            // SAFETY: `c + 4 <= k` and `tmp` has 4 elements.
            unsafe {
                let xv = vld1q_f32(x_ptr.add(c));
                let wv = vld1q_f32(tmp.as_ptr());
                acc = vfmaq_f32(acc, wv, xv);
            }
            c += 4;
        }
        let mut s = vaddvq_f32(acc);
        while c < k {
            let o = c * 2;
            s += f16_bits_to_f32_scalar(u16::from_le_bytes([row[o], row[o + 1]])) * x[c];
            c += 1;
        }
        *slot = s;
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn matvec_bf16_neon(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let row_bytes = k * 2;
    let k4 = k & !3;
    let x_ptr = x.as_ptr();

    for (r, slot) in out.iter_mut().enumerate() {
        let row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c < k4 {
            let mut tmp = [0.0f32; 4];
            for i in 0..4 {
                let o = (c + i) * 2;
                tmp[i] = bf16_bits_to_f32_scalar(u16::from_le_bytes([row[o], row[o + 1]]));
            }
            // SAFETY: `c + 4 <= k` and `tmp` has 4 elements.
            unsafe {
                let xv = vld1q_f32(x_ptr.add(c));
                let wv = vld1q_f32(tmp.as_ptr());
                acc = vfmaq_f32(acc, wv, xv);
            }
            c += 4;
        }
        let mut s = vaddvq_f32(acc);
        while c < k {
            let o = c * 2;
            s += bf16_bits_to_f32_scalar(u16::from_le_bytes([row[o], row[o + 1]])) * x[c];
            c += 1;
        }
        *slot = s;
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn matvec_q8_0_neon(w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
    let num_blocks = k / 32;
    let row_bytes = num_blocks * 34;
    let x_ptr = x.as_ptr();

    for (r, slot) in out.iter_mut().enumerate() {
        let row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = vdupq_n_f32(0.0);
        for blk in 0..num_blocks {
            let block = &row[blk * 34..(blk + 1) * 34];
            let d = f16_bits_to_f32_scalar(u16::from_le_bytes([block[0], block[1]]));
            let mut blk_acc = vdupq_n_f32(0.0);
            for chunk in 0..8 {
                let mut qf = [0.0f32; 4];
                for i in 0..4 {
                    qf[i] = f32::from(block[2 + chunk * 4 + i] as i8);
                }
                // SAFETY: `blk * 32 + chunk * 4 + 4 <= k`.
                unsafe {
                    let xv = vld1q_f32(x_ptr.add(blk * 32 + chunk * 4));
                    let wv = vld1q_f32(qf.as_ptr());
                    blk_acc = vfmaq_f32(blk_acc, wv, xv);
                }
            }
            acc = vfmaq_f32(acc, vdupq_n_f32(d), blk_acc);
        }
        *slot = vaddvq_f32(acc);
    }
}

#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_panel_pair_f32_neon(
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
    let kc4 = kc & !3;
    let a_ptr = a_pack.as_ptr();
    let w0_ptr = w0.as_ptr();
    let w1_ptr = w1.as_ptr();

    for t in 0..mc {
        let mut c0 = vdupq_n_f32(0.0);
        let mut c1 = vdupq_n_f32(0.0);
        // SAFETY: `t < mc`.
        let a_row = unsafe { a_ptr.add(t * kc_stride) };
        let mut c = 0usize;
        while c < kc4 {
            // SAFETY: `c + 4 <= kc`.
            unsafe {
                let xv = vld1q_f32(a_row.add(c));
                c0 = vfmaq_f32(c0, vld1q_f32(w0_ptr.add(c)), xv);
                c1 = vfmaq_f32(c1, vld1q_f32(w1_ptr.add(c)), xv);
            }
            c += 4;
        }
        let mut s0 = vaddvq_f32(c0);
        let mut s1 = vaddvq_f32(c1);
        while c < kc {
            let xv = a_pack[t * kc_stride + c];
            s0 += w0[c] * xv;
            s1 += w1[c] * xv;
            c += 1;
        }
        let base = (m0 + t) * n + r0;
        out[base] += s0;
        out[base + 1] += s1;
    }
}

#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_panel_single_f32_neon(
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
    let kc4 = kc & !3;
    let a_ptr = a_pack.as_ptr();
    let w0_ptr = w0.as_ptr();

    for t in 0..mc {
        let mut c0 = vdupq_n_f32(0.0);
        // SAFETY: `t < mc`.
        let a_row = unsafe { a_ptr.add(t * kc_stride) };
        let mut c = 0usize;
        while c < kc4 {
            // SAFETY: `c + 4 <= kc`.
            unsafe {
                let xv = vld1q_f32(a_row.add(c));
                c0 = vfmaq_f32(c0, vld1q_f32(w0_ptr.add(c)), xv);
            }
            c += 4;
        }
        let mut s0 = vaddvq_f32(c0);
        while c < kc {
            s0 += w0[c] * a_pack[t * kc_stride + c];
            c += 1;
        }
        out[(m0 + t) * n + r0] += s0;
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn add_f32_neon(a: &[f32], b: &[f32], out: &mut [f32]) {
    let n = a.len();
    let n4 = n & !3;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let o_ptr = out.as_mut_ptr();
    let mut i = 0usize;
    while i < n4 {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            vst1q_f32(
                o_ptr.add(i),
                vaddq_f32(vld1q_f32(a_ptr.add(i)), vld1q_f32(b_ptr.add(i))),
            );
        }
        i += 4;
    }
    while i < n {
        out[i] = a[i] + b[i];
        i += 1;
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let n4 = n & !3;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i < n4 {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            acc = vfmaq_f32(acc, vld1q_f32(a_ptr.add(i)), vld1q_f32(b_ptr.add(i)));
        }
        i += 4;
    }
    let mut sum = vaddvq_f32(acc);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn pv_accum_f32_neon(
    weights: &[f32],
    v_head: &[f32],
    head_dim: usize,
    out: &mut [f32],
    zero_init: bool,
) {
    if zero_init {
        out.fill(0.0);
    }
    let d4 = head_dim & !3;
    let o_ptr = out.as_mut_ptr();
    let v_base = v_head.as_ptr();
    for (s, &w) in weights.iter().enumerate() {
        let vw = vdupq_n_f32(w);
        let mut d = 0usize;
        while d < d4 {
            // SAFETY: `s * head_dim + d + 4 <= v_head.len()` and `d + 4 <= out.len()`.
            unsafe {
                let acc = vld1q_f32(o_ptr.add(d));
                let vv = vld1q_f32(v_base.add(s * head_dim + d));
                vst1q_f32(o_ptr.add(d), vfmaq_f32(acc, vw, vv));
            }
            d += 4;
        }
        while d < head_dim {
            out[d] += w * v_head[s * head_dim + d];
            d += 1;
        }
    }
}
