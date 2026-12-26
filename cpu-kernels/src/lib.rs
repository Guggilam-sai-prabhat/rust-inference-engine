//! Isolated leaf SIMD computation kernels for CPU inference.
//!
//! # Safety Boundary
//!
//! This crate is the **sole** crate in the workspace permitted to call
//! `std::arch` hardware SIMD intrinsics and `#[target_feature]` leaf functions.
//! All 14 other workspace crates retain `#![forbid(unsafe_code)]`.
//!
//! Safety invariants enforced across this crate:
//! 1. Crate root enforces `#![deny(unsafe_code)]` plus workspace-wide
//!    `unsafe_op_in_unsafe_fn = "deny"` and
//!    `clippy::undocumented_unsafe_blocks = "deny"`.
//! 2. `#[allow(unsafe_code)]` is applied exclusively to audited
//!    `#[target_feature]` leaf functions and their single-line dispatch calls.
//! 3. Every public entry point is a safe Rust function taking slices and a
//!    zero-sized capability proof token (`Avx2FmaF16cToken`, `Avx2FmaToken`,
//!    or `NeonToken`) constructible *only* via `std::arch::is_*_feature_detected!`.
//! 4. All slice lengths, row counts, and block alignments are validated in safe
//!    Rust before entering any `unsafe` block.
//! 5. Only unaligned SIMD loads (`_mm256_loadu_*`, `_mm_loadu_*`, `vld1q_*`)
//!    are used; no `transmute` or lifetime fabrication exists anywhere.
//! 6. Every kernel implements `ExactFp32Simd` (unquantized FP32 activations,
//!    no activation quantization) and is verified against the `#![forbid(unsafe_code)]`
//!    scalar reference oracle.
#![deny(unsafe_code)]

#[cfg(target_arch = "aarch64")]
mod aarch64_neon;
#[cfg(target_arch = "x86_64")]
mod x86_avx2;

/// Cache-blocking tile height (prompt tokens per packed panel).
pub const GEMM_MC: usize = 64;
/// Cache-blocking inner dimension tile (exact multiple of both B=32 and B=256).
pub const GEMM_KC: usize = 256;
/// Cache-blocking output-row tile.
pub const GEMM_NC: usize = 64;

/// Zero-sized capability proof that the current `x86_64` CPU supports
/// `AVX2` and `FMA` at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Avx2FmaToken(());

impl Avx2FmaToken {
    /// Detect `AVX2 + FMA` support at runtime via `is_x86_feature_detected!`.
    pub fn detect() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return Some(Self(()));
            }
        }
        None
    }
}

/// Zero-sized capability proof that the current `x86_64` CPU supports
/// `AVX2`, `FMA`, and `F16C` at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Avx2FmaF16cToken(());

impl Avx2FmaF16cToken {
    /// Detect `AVX2 + FMA + F16C` support at runtime via `is_x86_feature_detected!`.
    pub fn detect() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                return Some(Self(()));
            }
        }
        None
    }

    /// Downgrade an `AVX2 + FMA + F16C` proof to an `AVX2 + FMA` proof.
    pub const fn as_avx2_fma(self) -> Avx2FmaToken {
        Avx2FmaToken(())
    }
}

/// Zero-sized capability proof that the current `aarch64` CPU supports `NEON`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NeonToken(());

impl NeonToken {
    /// Detect `NEON` support at runtime via `is_aarch64_feature_detected!`.
    pub fn detect() -> Option<Self> {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return Some(Self(()));
            }
        }
        None
    }
}

/// Compute a cache-conflict-free row stride for packed activation panels.
///
/// Adding 8 floats (32 bytes) when `kc` is a multiple of 64 floats (256 bytes)
/// breaks power-of-two L1d 8-way set-associativity aliasing on x86_64 and ARM
/// while preserving 32-byte alignment for every row.
#[inline]
pub const fn packed_panel_stride(kc: usize) -> usize {
    let aligned = (kc + 7) & !7;
    if aligned % 64 == 0 {
        aligned + 8
    } else {
        aligned
    }
}

/// Pack activation sub-matrix `x[m0..m0+mc, k0..k0+kc]` into a contiguous,
/// conflict-free panel `[mc, kc_stride]` inside `a_pack`, returning `kc_stride`.
#[inline]
pub fn pack_activation_panel(
    x: &[f32],
    k: usize,
    m0: usize,
    mc: usize,
    k0: usize,
    kc: usize,
    a_pack: &mut Vec<f32>,
) -> usize {
    let kc_stride = packed_panel_stride(kc);
    let needed = mc * kc_stride;
    if a_pack.len() < needed {
        a_pack.resize(needed, 0.0);
    }
    for t in 0..mc {
        let src_start = (m0 + t) * k + k0;
        let dst_start = t * kc_stride;
        a_pack[dst_start..dst_start + kc].copy_from_slice(&x[src_start..src_start + kc]);
    }
    kc_stride
}

/// Software IEEE 754 binary16 -> binary32 fallback (bit-exact with `engine-tensor`).
#[inline]
pub(crate) fn f16_bits_to_f32_scalar(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    match exp {
        0 => {
            if frac == 0 {
                f32::from_bits(sign)
            } else {
                let magnitude = frac as f32 * f32::from_bits(0x3380_0000);
                f32::from_bits(magnitude.to_bits() | sign)
            }
        }
        0x1f => {
            if frac == 0 {
                f32::from_bits(sign | 0x7f80_0000)
            } else {
                f32::from_bits(sign | 0x7fc0_0000 | (frac << 13))
            }
        }
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13)),
    }
}

#[inline]
pub(crate) fn bf16_bits_to_f32_scalar(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
pub(crate) fn q4_k_scale_and_min(sc: &[u8], group: usize) -> (u8, u8) {
    if group < 4 {
        (sc[group] & 63, sc[group + 4] & 63)
    } else {
        let low = sc[group + 4];
        (
            (low & 15) | ((sc[group - 4] >> 6) << 4),
            (low >> 4) | ((sc[group] >> 6) << 4),
        )
    }
}

// ============================================================================
// Public safe dispatch wrappers for x86_64 AVX2 + FMA (+ F16C)
// ============================================================================

#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use super::*;

    /// FP32 dense `matvec`: `out[n] = W[n, k] * x[k]` (`NR = 4`, 2× K-unroll).
    #[allow(unsafe_code)]
    pub fn matvec_f32(_token: Avx2FmaToken, w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
        let n = out.len();
        assert_eq!(x.len(), k, "matvec_f32: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * k * 4,
            "matvec_f32: weight length mismatch"
        );
        if n == 0 || k == 0 {
            out.fill(0.0);
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all slice lengths
        // (`x.len() == k`, `w_bytes.len() == n * k * 4`, `out.len() == n`) were validated above.
        unsafe { x86_avx2::matvec_f32_avx2(w_bytes, x, out, k) }
    }

    /// FP16 dense `matvec` using hardware `F16C` + `AVX2` + `FMA` (`NR = 4`).
    #[allow(unsafe_code)]
    pub fn matvec_f16_f16c(
        _token: Avx2FmaF16cToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        k: usize,
    ) {
        let n = out.len();
        assert_eq!(x.len(), k, "matvec_f16_f16c: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * k * 2,
            "matvec_f16_f16c: weight length mismatch"
        );
        if n == 0 || k == 0 {
            out.fill(0.0);
            return;
        }
        // SAFETY: `Avx2FmaF16cToken` proves AVX2 + FMA + F16C at runtime, and all slice
        // lengths were validated above.
        unsafe { x86_avx2::matvec_f16_f16c_avx2(w_bytes, x, out, k) }
    }

    /// FP16 dense `matvec` on `AVX2 + FMA` hosts without hardware `F16C`.
    #[allow(unsafe_code)]
    pub fn matvec_f16_no_f16c(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        k: usize,
    ) {
        let n = out.len();
        assert_eq!(x.len(), k, "matvec_f16_no_f16c: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * k * 2,
            "matvec_f16_no_f16c: weight length mismatch"
        );
        if n == 0 || k == 0 {
            out.fill(0.0);
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all slice lengths were
        // validated above.
        unsafe { x86_avx2::matvec_f16_soft_avx2(w_bytes, x, out, k) }
    }

    /// BF16 dense `matvec` using `AVX2 + FMA` (`NR = 4`, exact 16-bit shift conversion).
    #[allow(unsafe_code)]
    pub fn matvec_bf16(_token: Avx2FmaToken, w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
        let n = out.len();
        assert_eq!(x.len(), k, "matvec_bf16: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * k * 2,
            "matvec_bf16: weight length mismatch"
        );
        if n == 0 || k == 0 {
            out.fill(0.0);
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all slice lengths were
        // validated above.
        unsafe { x86_avx2::matvec_bf16_avx2(w_bytes, x, out, k) }
    }

    /// Cache-blocked FP32 dense `matmul`: `out[m, n] = x[m, k] * W[n, k]^T`.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_f32(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        assert_eq!(x.len(), m * k, "matmul_f32: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_f32: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * k * 4,
            "matmul_f32: weight length mismatch"
        );
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        if k == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all slice dimensions were
        // validated above.
        unsafe { x86_avx2::matmul_f32_avx2(w_bytes, x, out, m, n, k, a_pack) }
    }

    /// Cache-blocked FP16 dense `matmul` using hardware `F16C` + `AVX2` + `FMA`.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_f16_f16c(
        _token: Avx2FmaF16cToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        assert_eq!(x.len(), m * k, "matmul_f16_f16c: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_f16_f16c: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * k * 2,
            "matmul_f16_f16c: weight length mismatch"
        );
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        if k == 0 {
            return;
        }
        // SAFETY: `Avx2FmaF16cToken` proves AVX2 + FMA + F16C at runtime, and all slice
        // dimensions were validated above.
        unsafe { x86_avx2::matmul_f16_f16c_avx2(w_bytes, x, out, m, n, k, a_pack) }
    }

    /// Cache-blocked FP16 dense `matmul` on `AVX2 + FMA` hosts without `F16C`.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_f16_no_f16c(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        assert_eq!(x.len(), m * k, "matmul_f16_no_f16c: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_f16_no_f16c: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * k * 2,
            "matmul_f16_no_f16c: weight length mismatch"
        );
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        if k == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all slice dimensions were
        // validated above.
        unsafe { x86_avx2::matmul_f16_soft_avx2(w_bytes, x, out, m, n, k, a_pack) }
    }

    /// Cache-blocked BF16 dense `matmul` using `AVX2 + FMA`.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_bf16(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        assert_eq!(x.len(), m * k, "matmul_bf16: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_bf16: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * k * 2,
            "matmul_bf16: weight length mismatch"
        );
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        if k == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all slice dimensions were
        // validated above.
        unsafe { x86_avx2::matmul_bf16_avx2(w_bytes, x, out, m, n, k, a_pack) }
    }

    /// Fused `Q8_0` quantized `matvec` with hardware `F16C` scale conversion (`NR = 4`).
    #[allow(unsafe_code)]
    pub fn matvec_q8_0_f16c(
        _token: Avx2FmaF16cToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        k: usize,
    ) {
        let n = out.len();
        assert!(
            k > 0 && k % 32 == 0,
            "matvec_q8_0_f16c: k must be a positive multiple of 32"
        );
        assert_eq!(x.len(), k, "matvec_q8_0_f16c: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 32) * 34,
            "matvec_q8_0_f16c: weight length mismatch"
        );
        if n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaF16cToken` proves AVX2 + FMA + F16C at runtime, and geometry is validated.
        unsafe { x86_avx2::matvec_q8_0_f16c_avx2(w_bytes, x, out, k) }
    }

    /// Fused `Q8_0` quantized `matvec` (`ExactFp32Simd`, `NR = 4`, zero `[f32; 32]` scratch).
    #[allow(unsafe_code)]
    pub fn matvec_q8_0(_token: Avx2FmaToken, w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
        let n = out.len();
        assert!(
            k > 0 && k % 32 == 0,
            "matvec_q8_0: k must be a positive multiple of 32"
        );
        assert_eq!(x.len(), k, "matvec_q8_0: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 32) * 34,
            "matvec_q8_0: weight length mismatch"
        );
        if n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and block geometry is validated.
        unsafe { x86_avx2::matvec_q8_0_avx2(w_bytes, x, out, k) }
    }

    /// Fused `Q5_0` quantized `matvec` with hardware `F16C` scale conversion (`NR = 4`).
    #[allow(unsafe_code)]
    pub fn matvec_q5_0_f16c(
        _token: Avx2FmaF16cToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        k: usize,
    ) {
        let n = out.len();
        assert!(
            k > 0 && k % 32 == 0,
            "matvec_q5_0_f16c: k must be a positive multiple of 32"
        );
        assert_eq!(x.len(), k, "matvec_q5_0_f16c: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 32) * 22,
            "matvec_q5_0_f16c: weight length mismatch"
        );
        if n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaF16cToken` proves AVX2 + FMA + F16C at runtime, and geometry is validated.
        unsafe { x86_avx2::matvec_q5_0_f16c_avx2(w_bytes, x, out, k) }
    }

    /// Fused `Q5_0` quantized `matvec` (`ExactFp32Simd`, `NR = 4`, SIMD bit-plane unpacking).
    #[allow(unsafe_code)]
    pub fn matvec_q5_0(_token: Avx2FmaToken, w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
        let n = out.len();
        assert!(
            k > 0 && k % 32 == 0,
            "matvec_q5_0: k must be a positive multiple of 32"
        );
        assert_eq!(x.len(), k, "matvec_q5_0: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 32) * 22,
            "matvec_q5_0: weight length mismatch"
        );
        if n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and block geometry is validated.
        unsafe { x86_avx2::matvec_q5_0_avx2(w_bytes, x, out, k) }
    }

    /// Fused `Q4_K` quantized `matvec` (`ExactFp32Simd`, `NR = 4`, algebraic scale/min factoring).
    #[allow(unsafe_code)]
    pub fn matvec_q4_k(_token: Avx2FmaToken, w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
        let n = out.len();
        assert!(
            k > 0 && k % 256 == 0,
            "matvec_q4_k: k must be a positive multiple of 256"
        );
        assert_eq!(x.len(), k, "matvec_q4_k: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 256) * 144,
            "matvec_q4_k: weight length mismatch"
        );
        if n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and block geometry is validated.
        unsafe { x86_avx2::matvec_q4_k_avx2(w_bytes, x, out, k) }
    }

    /// Fused `Q6_K` quantized `matvec` (`ExactFp32Simd`, `NR = 4`, 256-bit plane unpacking).
    #[allow(unsafe_code)]
    pub fn matvec_q6_k(_token: Avx2FmaToken, w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
        let n = out.len();
        assert!(
            k > 0 && k % 256 == 0,
            "matvec_q6_k: k must be a positive multiple of 256"
        );
        assert_eq!(x.len(), k, "matvec_q6_k: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 256) * 210,
            "matvec_q6_k: weight length mismatch"
        );
        if n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and block geometry is validated.
        unsafe { x86_avx2::matvec_q6_k_avx2(w_bytes, x, out, k) }
    }

    /// Cache-blocked `Q8_0` quantized `matmul` with packed `A_pack` and AVX2 FMA micro-kernel.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q8_0(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        assert!(
            k > 0 && k % 32 == 0,
            "matmul_q8_0: k must be a positive multiple of 32"
        );
        assert_eq!(x.len(), m * k, "matmul_q8_0: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_q8_0: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 32) * 34,
            "matmul_q8_0: weight length mismatch"
        );
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all geometry is validated.
        unsafe { x86_avx2::matmul_q8_0_avx2(w_bytes, x, out, m, n, k, a_pack) }
    }

    /// Cache-blocked `Q5_0` quantized `matmul` with packed `A_pack` and AVX2 FMA micro-kernel.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q5_0(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        assert!(
            k > 0 && k % 32 == 0,
            "matmul_q5_0: k must be a positive multiple of 32"
        );
        assert_eq!(x.len(), m * k, "matmul_q5_0: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_q5_0: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 32) * 22,
            "matmul_q5_0: weight length mismatch"
        );
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all geometry is validated.
        unsafe { x86_avx2::matmul_q5_0_avx2(w_bytes, x, out, m, n, k, a_pack) }
    }

    /// Cache-blocked `Q4_K` quantized `matmul` with packed `A_pack` and AVX2 FMA micro-kernel.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q4_k(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        assert!(
            k > 0 && k % 256 == 0,
            "matmul_q4_k: k must be a positive multiple of 256"
        );
        assert_eq!(x.len(), m * k, "matmul_q4_k: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_q4_k: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 256) * 144,
            "matmul_q4_k: weight length mismatch"
        );
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all geometry is validated.
        unsafe { x86_avx2::matmul_q4_k_avx2(w_bytes, x, out, m, n, k, a_pack) }
    }

    /// Cache-blocked `Q6_K` quantized `matmul` with packed `A_pack` and AVX2 FMA micro-kernel.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q6_k(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        assert!(
            k > 0 && k % 256 == 0,
            "matmul_q6_k: k must be a positive multiple of 256"
        );
        assert_eq!(x.len(), m * k, "matmul_q6_k: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_q6_k: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 256) * 210,
            "matmul_q6_k: weight length mismatch"
        );
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all geometry is validated.
        unsafe { x86_avx2::matmul_q6_k_avx2(w_bytes, x, out, m, n, k, a_pack) }
    }

    /// Accumulate a decoded pair of FP32 weight rows `(w0, w1)` of length `kc`
    /// against packed activations `a_pack[0..mc, 0..kc]` (`stride = kc_stride`)
    /// into `out[(m0 + t) * n + r0]` and `out[(m0 + t) * n + r0 + 1]`.
    ///
    /// Allows fallback quantized encodings (`Q4_0`, `Q4_1`, `Q5_1`, `Q2_K`, `Q3_K`, `Q5_K`)
    /// to reuse the exact same conflict-free `A_pack` + `MR = 6, NR = 2` AVX2 FMA kernel.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn gemm_panel_pair_f32(
        _token: Avx2FmaToken,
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
        assert_eq!(w1.len(), kc);
        assert!(kc <= kc_stride);
        assert!(a_pack.len() >= mc * kc_stride);
        assert!(r0 + 1 < n);
        assert!((m0 + mc) * n <= out.len());
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all bounds are validated.
        unsafe { x86_avx2::gemm_panel_pair_f32_avx2(a_pack, kc_stride, w0, w1, out, m0, mc, n, r0) }
    }

    /// Accumulate a single decoded FP32 weight row `w0` against `a_pack`.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn gemm_panel_single_f32(
        _token: Avx2FmaToken,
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
        assert!(kc <= kc_stride);
        assert!(a_pack.len() >= mc * kc_stride);
        assert!(r0 < n);
        assert!((m0 + mc) * n <= out.len());
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all bounds are validated.
        unsafe { x86_avx2::gemm_panel_single_f32_avx2(a_pack, kc_stride, w0, out, m0, mc, n, r0) }
    }
}

// ============================================================================
// Public safe dispatch wrappers for AArch64 NEON
// ============================================================================

#[cfg(target_arch = "aarch64")]
pub mod neon {
    use super::*;

    #[allow(unsafe_code)]
    pub fn matvec_f32(_token: NeonToken, w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
        let n = out.len();
        assert_eq!(x.len(), k);
        assert_eq!(w_bytes.len(), n * k * 4);
        if n == 0 || k == 0 {
            out.fill(0.0);
            return;
        }
        // SAFETY: `NeonToken` proves NEON at runtime and bounds are validated.
        unsafe { aarch64_neon::matvec_f32_neon(w_bytes, x, out, k) }
    }

    #[allow(unsafe_code)]
    pub fn matvec_f16(_token: NeonToken, w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
        let n = out.len();
        assert_eq!(x.len(), k);
        assert_eq!(w_bytes.len(), n * k * 2);
        if n == 0 || k == 0 {
            out.fill(0.0);
            return;
        }
        // SAFETY: `NeonToken` proves NEON at runtime and bounds are validated.
        unsafe { aarch64_neon::matvec_f16_neon(w_bytes, x, out, k) }
    }

    #[allow(unsafe_code)]
    pub fn matvec_bf16(_token: NeonToken, w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
        let n = out.len();
        assert_eq!(x.len(), k);
        assert_eq!(w_bytes.len(), n * k * 2);
        if n == 0 || k == 0 {
            out.fill(0.0);
            return;
        }
        // SAFETY: `NeonToken` proves NEON at runtime and bounds are validated.
        unsafe { aarch64_neon::matvec_bf16_neon(w_bytes, x, out, k) }
    }

    #[allow(unsafe_code)]
    pub fn matvec_q8_0(_token: NeonToken, w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
        let n = out.len();
        assert!(k > 0 && k % 32 == 0);
        assert_eq!(x.len(), k);
        assert_eq!(w_bytes.len(), n * (k / 32) * 34);
        if n == 0 {
            return;
        }
        // SAFETY: `NeonToken` proves NEON at runtime and bounds are validated.
        unsafe { aarch64_neon::matvec_q8_0_neon(w_bytes, x, out, k) }
    }

    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn gemm_panel_pair_f32(
        _token: NeonToken,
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
        assert_eq!(w1.len(), kc);
        assert!(kc <= kc_stride);
        assert!(a_pack.len() >= mc * kc_stride);
        assert!(r0 + 1 < n);
        assert!((m0 + mc) * n <= out.len());
        // SAFETY: `NeonToken` proves NEON at runtime and bounds are validated.
        unsafe {
            aarch64_neon::gemm_panel_pair_f32_neon(a_pack, kc_stride, w0, w1, out, m0, mc, n, r0)
        }
    }

    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn gemm_panel_single_f32(
        _token: NeonToken,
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
        assert!(kc <= kc_stride);
        assert!(a_pack.len() >= mc * kc_stride);
        assert!(r0 < n);
        assert!((m0 + mc) * n <= out.len());
        // SAFETY: `NeonToken` proves NEON at runtime and bounds are validated.
        unsafe {
            aarch64_neon::gemm_panel_single_f32_neon(a_pack, kc_stride, w0, out, m0, mc, n, r0)
        }
    }
}
