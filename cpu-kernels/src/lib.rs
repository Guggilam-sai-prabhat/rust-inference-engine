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

pub mod act_quant;

#[cfg(target_arch = "aarch64")]
mod aarch64_neon;
#[cfg(target_arch = "x86_64")]
mod x86_avx2;
#[cfg(target_arch = "x86_64")]
mod x86_avx2_elem;
#[cfg(target_arch = "x86_64")]
mod x86_avx2_intdot;
#[cfg(target_arch = "x86_64")]
mod x86_avx2_quant_ext;

pub use act_quant::{
    ActivationQuantError, ActivationQuantFormat, IntDotBlockResult, PackedQ8KActivations,
    PackedQ8_0Activations, Q8_0ActBlock, Q8_KActBlock, MAX_TEMP_ACT_QUANT_BYTES,
};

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

/// Maximum byte budget for one shared pre-packed activation strip reused across
/// grouped same-input linear projections (`576 KiB`: covers `mc <= 64, k <= 2048`).
pub const MAX_PREPACKED_STRIP_BYTES: usize = 576 * 1024;

/// Immutable pre-packed activation strip for `mc <= GEMM_MC` rows across all
/// `GEMM_KC` chunks of `k`, shared read-only across workers and independent
/// same-input projections (`Q/K/V`, `Gate/Up`) to avoid redundant activation packing.
#[derive(Debug)]
pub struct PackedActivationStrip {
    mc: usize,
    k: usize,
    /// `(kc_stride, panel_offset, panel_len)` indexed by `k0 / GEMM_KC`.
    panels: Vec<(usize, usize, usize)>,
    data: Vec<f32>,
}

impl PackedActivationStrip {
    /// Pack `x` (`[mc, k]`, `mc <= GEMM_MC`) into conflict-free `GEMM_KC` panels
    /// if the total packed size fits within `MAX_PREPACKED_STRIP_BYTES`.
    pub fn try_pack(x: &[f32], mc: usize, k: usize) -> Option<Self> {
        if mc == 0 || mc > GEMM_MC || k == 0 || x.len() != mc * k {
            return None;
        }
        let num_k_panels = k.div_ceil(GEMM_KC);
        let mut panels = Vec::with_capacity(num_k_panels);
        let mut total_elems = 0usize;
        let mut k0 = 0usize;
        while k0 < k {
            let kc = (k - k0).min(GEMM_KC);
            let kc_stride = packed_panel_stride(kc);
            let panel_elems = mc.checked_mul(kc_stride)?;
            let next_total = total_elems.checked_add(panel_elems)?;
            if next_total.checked_mul(std::mem::size_of::<f32>())? > MAX_PREPACKED_STRIP_BYTES {
                return None;
            }
            panels.push((kc_stride, total_elems, panel_elems));
            total_elems = next_total;
            k0 += kc;
        }
        let mut data = Vec::new();
        data.try_reserve_exact(total_elems).ok()?;
        data.resize(total_elems, 0.0f32);
        let mut k0 = 0usize;
        let mut p_idx = 0usize;
        while k0 < k {
            let kc = (k - k0).min(GEMM_KC);
            let (kc_stride, off, _) = panels[p_idx];
            for t in 0..mc {
                let src = t * k + k0;
                let dst = off + t * kc_stride;
                data[dst..dst + kc].copy_from_slice(&x[src..src + kc]);
            }
            k0 += kc;
            p_idx += 1;
        }
        Some(Self {
            mc,
            k,
            panels,
            data,
        })
    }

    #[inline]
    pub fn mc(&self) -> usize {
        self.mc
    }

    #[inline]
    pub fn k(&self) -> usize {
        self.k
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.data.len() * std::mem::size_of::<f32>()
    }

    /// Borrow the pre-packed `(panel_slice, kc_stride)` for `k0` (multiple of `GEMM_KC`).
    #[inline]
    pub fn panel_for_k0(&self, k0: usize) -> (&[f32], usize) {
        let (kc_stride, off, len) = self.panels[k0 / GEMM_KC];
        (&self.data[off..off + len], kc_stride)
    }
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
        token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        matmul_f32_prepacked(token, w_bytes, x, out, m, n, k, a_pack, None);
    }

    /// Cache-blocked FP32 dense `matmul` with optional shared [`PackedActivationStrip`].
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_f32_prepacked(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
    ) {
        assert_eq!(x.len(), m * k, "matmul_f32: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_f32: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * k * 4,
            "matmul_f32: weight length mismatch"
        );
        if let Some(strip) = prepacked {
            assert_eq!(strip.mc(), m, "matmul_f32: prepacked mc mismatch");
            assert_eq!(strip.k(), k, "matmul_f32: prepacked k mismatch");
        }
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        if k == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all slice dimensions were
        // validated above.
        unsafe { x86_avx2::matmul_f32_avx2(w_bytes, x, out, m, n, k, a_pack, prepacked) }
    }

    /// Cache-blocked FP16 dense `matmul` using hardware `F16C` + `AVX2` + `FMA`.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_f16_f16c(
        token: Avx2FmaF16cToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        matmul_f16_f16c_prepacked(token, w_bytes, x, out, m, n, k, a_pack, None);
    }

    /// Cache-blocked FP16 dense `matmul` (`F16C`) with optional shared [`PackedActivationStrip`].
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_f16_f16c_prepacked(
        _token: Avx2FmaF16cToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
    ) {
        assert_eq!(x.len(), m * k, "matmul_f16_f16c: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_f16_f16c: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * k * 2,
            "matmul_f16_f16c: weight length mismatch"
        );
        if let Some(strip) = prepacked {
            assert_eq!(strip.mc(), m, "matmul_f16_f16c: prepacked mc mismatch");
            assert_eq!(strip.k(), k, "matmul_f16_f16c: prepacked k mismatch");
        }
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        if k == 0 {
            return;
        }
        // SAFETY: `Avx2FmaF16cToken` proves AVX2 + FMA + F16C at runtime, and all slice
        // dimensions were validated above.
        unsafe { x86_avx2::matmul_f16_f16c_avx2(w_bytes, x, out, m, n, k, a_pack, prepacked) }
    }

    /// Cache-blocked FP16 dense `matmul` on `AVX2 + FMA` hosts without `F16C`.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_f16_no_f16c(
        token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        matmul_f16_no_f16c_prepacked(token, w_bytes, x, out, m, n, k, a_pack, None);
    }

    /// Cache-blocked FP16 dense `matmul` (soft F16) with optional shared [`PackedActivationStrip`].
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_f16_no_f16c_prepacked(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
    ) {
        assert_eq!(x.len(), m * k, "matmul_f16_no_f16c: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_f16_no_f16c: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * k * 2,
            "matmul_f16_no_f16c: weight length mismatch"
        );
        if let Some(strip) = prepacked {
            assert_eq!(strip.mc(), m, "matmul_f16_no_f16c: prepacked mc mismatch");
            assert_eq!(strip.k(), k, "matmul_f16_no_f16c: prepacked k mismatch");
        }
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        if k == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all slice dimensions were
        // validated above.
        unsafe { x86_avx2::matmul_f16_soft_avx2(w_bytes, x, out, m, n, k, a_pack, prepacked) }
    }

    /// Cache-blocked BF16 dense `matmul` using `AVX2 + FMA`.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_bf16(
        token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        matmul_bf16_prepacked(token, w_bytes, x, out, m, n, k, a_pack, None);
    }

    /// Cache-blocked BF16 dense `matmul` with optional shared [`PackedActivationStrip`].
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_bf16_prepacked(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
    ) {
        assert_eq!(x.len(), m * k, "matmul_bf16: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_bf16: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * k * 2,
            "matmul_bf16: weight length mismatch"
        );
        if let Some(strip) = prepacked {
            assert_eq!(strip.mc(), m, "matmul_bf16: prepacked mc mismatch");
            assert_eq!(strip.k(), k, "matmul_bf16: prepacked k mismatch");
        }
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        if k == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all slice dimensions were
        // validated above.
        unsafe { x86_avx2::matmul_bf16_avx2(w_bytes, x, out, m, n, k, a_pack, prepacked) }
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

    /// Fused `Q4_0` quantized `matvec` with hardware `F16C` scale conversion (`NR = 4`).
    #[allow(unsafe_code)]
    pub fn matvec_q4_0_f16c(
        _token: Avx2FmaF16cToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        k: usize,
    ) {
        let n = out.len();
        assert!(
            k > 0 && k % 32 == 0,
            "matvec_q4_0_f16c: k must be a positive multiple of 32"
        );
        assert_eq!(x.len(), k, "matvec_q4_0_f16c: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 32) * 18,
            "matvec_q4_0_f16c: weight length mismatch"
        );
        if n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaF16cToken` proves AVX2 + FMA + F16C at runtime, and geometry is validated.
        unsafe { x86_avx2_quant_ext::matvec_q4_0_f16c_avx2(w_bytes, x, out, k) }
    }

    /// Fused `Q4_0` quantized `matvec` (`ExactFp32Simd`, `NR = 4`).
    #[allow(unsafe_code)]
    pub fn matvec_q4_0(_token: Avx2FmaToken, w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
        let n = out.len();
        assert!(
            k > 0 && k % 32 == 0,
            "matvec_q4_0: k must be a positive multiple of 32"
        );
        assert_eq!(x.len(), k, "matvec_q4_0: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 32) * 18,
            "matvec_q4_0: weight length mismatch"
        );
        if n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and block geometry is validated.
        unsafe { x86_avx2_quant_ext::matvec_q4_0_avx2(w_bytes, x, out, k) }
    }

    /// Fused `Q4_1` quantized `matvec` with hardware `F16C` scale/min conversion (`NR = 4`).
    #[allow(unsafe_code)]
    pub fn matvec_q4_1_f16c(
        _token: Avx2FmaF16cToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        k: usize,
    ) {
        let n = out.len();
        assert!(
            k > 0 && k % 32 == 0,
            "matvec_q4_1_f16c: k must be a positive multiple of 32"
        );
        assert_eq!(x.len(), k, "matvec_q4_1_f16c: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 32) * 20,
            "matvec_q4_1_f16c: weight length mismatch"
        );
        if n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaF16cToken` proves AVX2 + FMA + F16C at runtime, and geometry is validated.
        unsafe { x86_avx2_quant_ext::matvec_q4_1_f16c_avx2(w_bytes, x, out, k) }
    }

    /// Fused `Q4_1` quantized `matvec` (`ExactFp32Simd`, `NR = 4`).
    #[allow(unsafe_code)]
    pub fn matvec_q4_1(_token: Avx2FmaToken, w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
        let n = out.len();
        assert!(
            k > 0 && k % 32 == 0,
            "matvec_q4_1: k must be a positive multiple of 32"
        );
        assert_eq!(x.len(), k, "matvec_q4_1: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 32) * 20,
            "matvec_q4_1: weight length mismatch"
        );
        if n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and block geometry is validated.
        unsafe { x86_avx2_quant_ext::matvec_q4_1_avx2(w_bytes, x, out, k) }
    }

    /// Fused `Q5_1` quantized `matvec` with hardware `F16C` scale/min conversion (`NR = 4`).
    #[allow(unsafe_code)]
    pub fn matvec_q5_1_f16c(
        _token: Avx2FmaF16cToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        k: usize,
    ) {
        let n = out.len();
        assert!(
            k > 0 && k % 32 == 0,
            "matvec_q5_1_f16c: k must be a positive multiple of 32"
        );
        assert_eq!(x.len(), k, "matvec_q5_1_f16c: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 32) * 24,
            "matvec_q5_1_f16c: weight length mismatch"
        );
        if n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaF16cToken` proves AVX2 + FMA + F16C at runtime, and geometry is validated.
        unsafe { x86_avx2_quant_ext::matvec_q5_1_f16c_avx2(w_bytes, x, out, k) }
    }

    /// Fused `Q5_1` quantized `matvec` (`ExactFp32Simd`, `NR = 4`).
    #[allow(unsafe_code)]
    pub fn matvec_q5_1(_token: Avx2FmaToken, w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
        let n = out.len();
        assert!(
            k > 0 && k % 32 == 0,
            "matvec_q5_1: k must be a positive multiple of 32"
        );
        assert_eq!(x.len(), k, "matvec_q5_1: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 32) * 24,
            "matvec_q5_1: weight length mismatch"
        );
        if n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and block geometry is validated.
        unsafe { x86_avx2_quant_ext::matvec_q5_1_avx2(w_bytes, x, out, k) }
    }

    /// Fused `Q5_K` quantized `matvec` (`ExactFp32Simd`, `NR = 4`).
    #[allow(unsafe_code)]
    pub fn matvec_q5_k(_token: Avx2FmaToken, w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
        let n = out.len();
        assert!(
            k > 0 && k % 256 == 0,
            "matvec_q5_k: k must be a positive multiple of 256"
        );
        assert_eq!(x.len(), k, "matvec_q5_k: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 256) * 176,
            "matvec_q5_k: weight length mismatch"
        );
        if n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and block geometry is validated.
        unsafe { x86_avx2_quant_ext::matvec_q5_k_avx2(w_bytes, x, out, k) }
    }

    /// Fused `Q2_K` quantized `matvec` (`ExactFp32Simd`, `NR = 4`).
    #[allow(unsafe_code)]
    pub fn matvec_q2_k(_token: Avx2FmaToken, w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
        let n = out.len();
        assert!(
            k > 0 && k % 256 == 0,
            "matvec_q2_k: k must be a positive multiple of 256"
        );
        assert_eq!(x.len(), k, "matvec_q2_k: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 256) * 84,
            "matvec_q2_k: weight length mismatch"
        );
        if n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and block geometry is validated.
        unsafe { x86_avx2_quant_ext::matvec_q2_k_avx2(w_bytes, x, out, k) }
    }

    /// Fused `Q3_K` quantized `matvec` (`ExactFp32Simd`, `NR = 4`).
    #[allow(unsafe_code)]
    pub fn matvec_q3_k(_token: Avx2FmaToken, w_bytes: &[u8], x: &[f32], out: &mut [f32], k: usize) {
        let n = out.len();
        assert!(
            k > 0 && k % 256 == 0,
            "matvec_q3_k: k must be a positive multiple of 256"
        );
        assert_eq!(x.len(), k, "matvec_q3_k: x length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 256) * 110,
            "matvec_q3_k: weight length mismatch"
        );
        if n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and block geometry is validated.
        unsafe { x86_avx2_quant_ext::matvec_q3_k_avx2(w_bytes, x, out, k) }
    }

    /// Cache-blocked `Q8_0` quantized `matmul` with packed `A_pack` and AVX2 FMA micro-kernel.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q8_0(
        token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        matmul_q8_0_prepacked(token, w_bytes, x, out, m, n, k, a_pack, None);
    }

    /// Cache-blocked `Q8_0` quantized `matmul` with optional shared [`PackedActivationStrip`].
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q8_0_prepacked(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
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
        if let Some(strip) = prepacked {
            assert_eq!(strip.mc(), m, "matmul_q8_0: prepacked mc mismatch");
            assert_eq!(strip.k(), k, "matmul_q8_0: prepacked k mismatch");
        }
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all geometry is validated.
        unsafe { x86_avx2::matmul_q8_0_avx2(w_bytes, x, out, m, n, k, a_pack, prepacked) }
    }

    /// Cache-blocked `Q5_0` quantized `matmul` with packed `A_pack` and AVX2 FMA micro-kernel.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q5_0(
        token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        matmul_q5_0_prepacked(token, w_bytes, x, out, m, n, k, a_pack, None);
    }

    /// Cache-blocked `Q5_0` quantized `matmul` with optional shared [`PackedActivationStrip`].
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q5_0_prepacked(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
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
        if let Some(strip) = prepacked {
            assert_eq!(strip.mc(), m, "matmul_q5_0: prepacked mc mismatch");
            assert_eq!(strip.k(), k, "matmul_q5_0: prepacked k mismatch");
        }
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all geometry is validated.
        unsafe { x86_avx2::matmul_q5_0_avx2(w_bytes, x, out, m, n, k, a_pack, prepacked) }
    }

    /// Cache-blocked `Q4_K` quantized `matmul` with packed `A_pack` and AVX2 FMA micro-kernel.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q4_k(
        token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        matmul_q4_k_prepacked(token, w_bytes, x, out, m, n, k, a_pack, None);
    }

    /// Cache-blocked `Q4_K` quantized `matmul` with optional shared [`PackedActivationStrip`].
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q4_k_prepacked(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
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
        if let Some(strip) = prepacked {
            assert_eq!(strip.mc(), m, "matmul_q4_k: prepacked mc mismatch");
            assert_eq!(strip.k(), k, "matmul_q4_k: prepacked k mismatch");
        }
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all geometry is validated.
        unsafe { x86_avx2::matmul_q4_k_avx2(w_bytes, x, out, m, n, k, a_pack, prepacked) }
    }

    /// Cache-blocked `Q6_K` quantized `matmul` with packed `A_pack` and AVX2 FMA micro-kernel.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q6_k(
        token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        matmul_q6_k_prepacked(token, w_bytes, x, out, m, n, k, a_pack, None);
    }

    /// Cache-blocked `Q6_K` quantized `matmul` with optional shared [`PackedActivationStrip`].
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q6_k_prepacked(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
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
        if let Some(strip) = prepacked {
            assert_eq!(strip.mc(), m, "matmul_q6_k: prepacked mc mismatch");
            assert_eq!(strip.k(), k, "matmul_q6_k: prepacked k mismatch");
        }
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all geometry is validated.
        unsafe { x86_avx2::matmul_q6_k_avx2(w_bytes, x, out, m, n, k, a_pack, prepacked) }
    }

    /// Cache-blocked `Q4_0` quantized `matmul` with AVX2 decode + FMA micro-kernel.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q4_0(
        token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        matmul_q4_0_prepacked(token, w_bytes, x, out, m, n, k, a_pack, None);
    }

    /// Cache-blocked `Q4_0` quantized `matmul` with optional shared [`PackedActivationStrip`].
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q4_0_prepacked(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
    ) {
        assert!(
            k > 0 && k % 32 == 0,
            "matmul_q4_0: k must be a positive multiple of 32"
        );
        assert_eq!(x.len(), m * k, "matmul_q4_0: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_q4_0: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 32) * 18,
            "matmul_q4_0: weight length mismatch"
        );
        if let Some(strip) = prepacked {
            assert_eq!(strip.mc(), m, "matmul_q4_0: prepacked mc mismatch");
            assert_eq!(strip.k(), k, "matmul_q4_0: prepacked k mismatch");
        }
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all geometry is validated.
        unsafe { x86_avx2_quant_ext::matmul_q4_0_avx2(w_bytes, x, out, m, n, k, a_pack, prepacked) }
    }

    /// Cache-blocked `Q4_1` quantized `matmul` with AVX2 decode + FMA micro-kernel.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q4_1(
        token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        matmul_q4_1_prepacked(token, w_bytes, x, out, m, n, k, a_pack, None);
    }

    /// Cache-blocked `Q4_1` quantized `matmul` with optional shared [`PackedActivationStrip`].
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q4_1_prepacked(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
    ) {
        assert!(
            k > 0 && k % 32 == 0,
            "matmul_q4_1: k must be a positive multiple of 32"
        );
        assert_eq!(x.len(), m * k, "matmul_q4_1: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_q4_1: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 32) * 20,
            "matmul_q4_1: weight length mismatch"
        );
        if let Some(strip) = prepacked {
            assert_eq!(strip.mc(), m, "matmul_q4_1: prepacked mc mismatch");
            assert_eq!(strip.k(), k, "matmul_q4_1: prepacked k mismatch");
        }
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all geometry is validated.
        unsafe { x86_avx2_quant_ext::matmul_q4_1_avx2(w_bytes, x, out, m, n, k, a_pack, prepacked) }
    }

    /// Cache-blocked `Q5_1` quantized `matmul` with AVX2 decode + FMA micro-kernel.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q5_1(
        token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        matmul_q5_1_prepacked(token, w_bytes, x, out, m, n, k, a_pack, None);
    }

    /// Cache-blocked `Q5_1` quantized `matmul` with optional shared [`PackedActivationStrip`].
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q5_1_prepacked(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
    ) {
        assert!(
            k > 0 && k % 32 == 0,
            "matmul_q5_1: k must be a positive multiple of 32"
        );
        assert_eq!(x.len(), m * k, "matmul_q5_1: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_q5_1: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 32) * 24,
            "matmul_q5_1: weight length mismatch"
        );
        if let Some(strip) = prepacked {
            assert_eq!(strip.mc(), m, "matmul_q5_1: prepacked mc mismatch");
            assert_eq!(strip.k(), k, "matmul_q5_1: prepacked k mismatch");
        }
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all geometry is validated.
        unsafe { x86_avx2_quant_ext::matmul_q5_1_avx2(w_bytes, x, out, m, n, k, a_pack, prepacked) }
    }

    /// Cache-blocked `Q5_K` quantized `matmul` with AVX2 decode + FMA micro-kernel.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q5_k(
        token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        matmul_q5_k_prepacked(token, w_bytes, x, out, m, n, k, a_pack, None);
    }

    /// Cache-blocked `Q5_K` quantized `matmul` with optional shared [`PackedActivationStrip`].
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q5_k_prepacked(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
    ) {
        assert!(
            k > 0 && k % 256 == 0,
            "matmul_q5_k: k must be a positive multiple of 256"
        );
        assert_eq!(x.len(), m * k, "matmul_q5_k: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_q5_k: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 256) * 176,
            "matmul_q5_k: weight length mismatch"
        );
        if let Some(strip) = prepacked {
            assert_eq!(strip.mc(), m, "matmul_q5_k: prepacked mc mismatch");
            assert_eq!(strip.k(), k, "matmul_q5_k: prepacked k mismatch");
        }
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all geometry is validated.
        unsafe { x86_avx2_quant_ext::matmul_q5_k_avx2(w_bytes, x, out, m, n, k, a_pack, prepacked) }
    }

    /// Cache-blocked `Q2_K` quantized `matmul` with AVX2 decode + FMA micro-kernel.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q2_k(
        token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        matmul_q2_k_prepacked(token, w_bytes, x, out, m, n, k, a_pack, None);
    }

    /// Cache-blocked `Q2_K` quantized `matmul` with optional shared [`PackedActivationStrip`].
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q2_k_prepacked(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
    ) {
        assert!(
            k > 0 && k % 256 == 0,
            "matmul_q2_k: k must be a positive multiple of 256"
        );
        assert_eq!(x.len(), m * k, "matmul_q2_k: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_q2_k: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 256) * 84,
            "matmul_q2_k: weight length mismatch"
        );
        if let Some(strip) = prepacked {
            assert_eq!(strip.mc(), m, "matmul_q2_k: prepacked mc mismatch");
            assert_eq!(strip.k(), k, "matmul_q2_k: prepacked k mismatch");
        }
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all geometry is validated.
        unsafe { x86_avx2_quant_ext::matmul_q2_k_avx2(w_bytes, x, out, m, n, k, a_pack, prepacked) }
    }

    /// Cache-blocked `Q3_K` quantized `matmul` with AVX2 decode + FMA micro-kernel.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q3_k(
        token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
    ) {
        matmul_q3_k_prepacked(token, w_bytes, x, out, m, n, k, a_pack, None);
    }

    /// Cache-blocked `Q3_K` quantized `matmul` with optional shared [`PackedActivationStrip`].
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn matmul_q3_k_prepacked(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        a_pack: &mut Vec<f32>,
        prepacked: Option<&PackedActivationStrip>,
    ) {
        assert!(
            k > 0 && k % 256 == 0,
            "matmul_q3_k: k must be a positive multiple of 256"
        );
        assert_eq!(x.len(), m * k, "matmul_q3_k: x length mismatch");
        assert_eq!(out.len(), m * n, "matmul_q3_k: out length mismatch");
        assert_eq!(
            w_bytes.len(),
            n * (k / 256) * 110,
            "matmul_q3_k: weight length mismatch"
        );
        if let Some(strip) = prepacked {
            assert_eq!(strip.mc(), m, "matmul_q3_k: prepacked mc mismatch");
            assert_eq!(strip.k(), k, "matmul_q3_k: prepacked k mismatch");
        }
        if m == 0 || n == 0 {
            return;
        }
        out.fill(0.0);
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime, and all geometry is validated.
        unsafe { x86_avx2_quant_ext::matmul_q3_k_avx2(w_bytes, x, out, m, n, k, a_pack, prepacked) }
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

    // ------------------------------------------------------------------------
    // Runtime 5D: Elementwise & Attention SIMD Kernels
    // ------------------------------------------------------------------------

    /// Vectorized binary32 `exp(src[i])` using Cody-Waite range reduction and a
    /// degree-7 Horner polynomial (exposed for numerical accuracy qualification).
    #[allow(unsafe_code)]
    pub fn exp_f32(_token: Avx2FmaToken, src: &[f32], out: &mut [f32]) {
        assert_eq!(src.len(), out.len(), "exp_f32: length mismatch");
        if src.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime and lengths match.
        unsafe { x86_avx2_elem::exp_f32_avx2(src, out) }
    }

    /// Vectorized FP32 RMSNorm across `src.len() / last_dim` rows with FP32 gain weights.
    #[allow(unsafe_code)]
    pub fn rms_norm_f32(
        _token: Avx2FmaToken,
        src: &[f32],
        w_bytes: &[u8],
        eps: f32,
        last_dim: usize,
        dst: &mut [f32],
    ) {
        assert!(last_dim > 0, "rms_norm_f32: last_dim must be positive");
        assert_eq!(
            src.len(),
            dst.len(),
            "rms_norm_f32: src/dst length mismatch"
        );
        assert_eq!(
            src.len() % last_dim,
            0,
            "rms_norm_f32: src length must be divisible by last_dim"
        );
        assert_eq!(
            w_bytes.len(),
            last_dim * 4,
            "rms_norm_f32: weight byte length mismatch"
        );
        if src.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime and all slice lengths are validated.
        unsafe { x86_avx2_elem::rms_norm_f32_avx2(src, w_bytes, eps, last_dim, dst) }
    }

    /// Vectorized FP32 RMSNorm with FP16 gain weights using hardware `F16C`.
    #[allow(unsafe_code)]
    pub fn rms_norm_f16_f16c(
        _token: Avx2FmaF16cToken,
        src: &[f32],
        w_bytes: &[u8],
        eps: f32,
        last_dim: usize,
        dst: &mut [f32],
    ) {
        assert!(last_dim > 0, "rms_norm_f16_f16c: last_dim must be positive");
        assert_eq!(
            src.len(),
            dst.len(),
            "rms_norm_f16_f16c: src/dst length mismatch"
        );
        assert_eq!(
            src.len() % last_dim,
            0,
            "rms_norm_f16_f16c: src length must be divisible by last_dim"
        );
        assert_eq!(
            w_bytes.len(),
            last_dim * 2,
            "rms_norm_f16_f16c: weight byte length mismatch"
        );
        if src.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaF16cToken` proves AVX2 + FMA + F16C at runtime and all bounds are validated.
        unsafe { x86_avx2_elem::rms_norm_f16_f16c_avx2(src, w_bytes, eps, last_dim, dst) }
    }

    /// Vectorized FP32 RMSNorm with FP16 gain weights without hardware `F16C`.
    #[allow(unsafe_code)]
    pub fn rms_norm_f16_no_f16c(
        _token: Avx2FmaToken,
        src: &[f32],
        w_bytes: &[u8],
        eps: f32,
        last_dim: usize,
        dst: &mut [f32],
    ) {
        assert!(
            last_dim > 0,
            "rms_norm_f16_no_f16c: last_dim must be positive"
        );
        assert_eq!(
            src.len(),
            dst.len(),
            "rms_norm_f16_no_f16c: src/dst length mismatch"
        );
        assert_eq!(
            src.len() % last_dim,
            0,
            "rms_norm_f16_no_f16c: src length must be divisible by last_dim"
        );
        assert_eq!(
            w_bytes.len(),
            last_dim * 2,
            "rms_norm_f16_no_f16c: weight byte length mismatch"
        );
        if src.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime and all bounds are validated.
        unsafe { x86_avx2_elem::rms_norm_f16_soft_avx2(src, w_bytes, eps, last_dim, dst) }
    }

    /// Vectorized FP32 RMSNorm with BF16 gain weights.
    #[allow(unsafe_code)]
    pub fn rms_norm_bf16(
        _token: Avx2FmaToken,
        src: &[f32],
        w_bytes: &[u8],
        eps: f32,
        last_dim: usize,
        dst: &mut [f32],
    ) {
        assert!(last_dim > 0, "rms_norm_bf16: last_dim must be positive");
        assert_eq!(
            src.len(),
            dst.len(),
            "rms_norm_bf16: src/dst length mismatch"
        );
        assert_eq!(
            src.len() % last_dim,
            0,
            "rms_norm_bf16: src length must be divisible by last_dim"
        );
        assert_eq!(
            w_bytes.len(),
            last_dim * 2,
            "rms_norm_bf16: weight byte length mismatch"
        );
        if src.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime and all bounds are validated.
        unsafe { x86_avx2_elem::rms_norm_bf16_avx2(src, w_bytes, eps, last_dim, dst) }
    }

    /// Vectorized SwiGLU: `out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]`.
    #[allow(unsafe_code)]
    pub fn swiglu_f32(_token: Avx2FmaToken, gate: &[f32], up: &[f32], out: &mut [f32]) {
        assert_eq!(gate.len(), up.len(), "swiglu_f32: gate/up length mismatch");
        assert_eq!(
            gate.len(),
            out.len(),
            "swiglu_f32: gate/out length mismatch"
        );
        if gate.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime and all lengths match.
        unsafe { x86_avx2_elem::swiglu_f32_avx2(gate, up, out) }
    }

    /// Vectorized split-half RoPE across `num_heads` heads for one token position.
    #[allow(unsafe_code)]
    pub fn rope_apply_heads_f32(
        _token: Avx2FmaToken,
        src: &[f32],
        cos: &[f32],
        sin: &[f32],
        num_heads: usize,
        head_dim: usize,
        dst: &mut [f32],
    ) {
        assert!(
            head_dim > 0 && head_dim % 2 == 0,
            "rope_apply_heads_f32: head_dim must be positive and even"
        );
        let half = head_dim / 2;
        assert_eq!(cos.len(), half, "rope_apply_heads_f32: cos length mismatch");
        assert_eq!(sin.len(), half, "rope_apply_heads_f32: sin length mismatch");
        assert_eq!(
            src.len(),
            num_heads * head_dim,
            "rope_apply_heads_f32: src length mismatch"
        );
        assert_eq!(
            dst.len(),
            num_heads * head_dim,
            "rope_apply_heads_f32: dst length mismatch"
        );
        if num_heads == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime and all slice lengths are validated.
        unsafe { x86_avx2_elem::rope_apply_heads_f32_avx2(src, cos, sin, num_heads, head_dim, dst) }
    }

    /// Vectorized elementwise FP32 residual addition `out[i] = a[i] + b[i]`.
    #[allow(unsafe_code)]
    pub fn add_f32(_token: Avx2FmaToken, a: &[f32], b: &[f32], out: &mut [f32]) {
        assert_eq!(a.len(), b.len(), "add_f32: a/b length mismatch");
        assert_eq!(a.len(), out.len(), "add_f32: a/out length mismatch");
        if a.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 at runtime and all slice lengths match.
        unsafe { x86_avx2_elem::add_f32_avx2(a, b, out) }
    }

    /// Vectorized FP32 dot product with deterministic 2-accumulator tree reduction.
    #[allow(unsafe_code)]
    pub fn dot_f32(_token: Avx2FmaToken, a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "dot_f32: length mismatch");
        if a.is_empty() {
            return 0.0;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime and lengths match.
        unsafe { x86_avx2_elem::dot_f32_avx2(a, b) }
    }

    /// Vectorized QK^T scaled dot products over contiguous head-major keys
    /// `k_head[0..scores.len() * head_dim]`, returning `max_s scores[s]`.
    #[allow(unsafe_code)]
    pub fn qk_scores_f32(
        _token: Avx2FmaToken,
        q: &[f32],
        k_head: &[f32],
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
    ) -> f32 {
        assert!(head_dim > 0, "qk_scores_f32: head_dim must be positive");
        assert_eq!(q.len(), head_dim, "qk_scores_f32: q length mismatch");
        assert!(
            k_head.len() >= scores.len() * head_dim,
            "qk_scores_f32: k_head too short"
        );
        if scores.is_empty() {
            return f32::NEG_INFINITY;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime and all bounds are validated.
        unsafe { x86_avx2_elem::qk_scores_f32_avx2(q, k_head, head_dim, scale, scores) }
    }

    /// Overwrite `scores[i] = exp(scores[i] - max_score)` and return the sum.
    #[allow(unsafe_code)]
    pub fn exp_sub_max_sum_f32(_token: Avx2FmaToken, scores: &mut [f32], max_score: f32) -> f32 {
        if scores.is_empty() {
            return 0.0;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime.
        unsafe { x86_avx2_elem::exp_sub_max_sum_f32_avx2(scores, max_score) }
    }

    /// Numerically stable in-place softmax over `scores` given precomputed `max_score`.
    #[allow(unsafe_code)]
    pub fn softmax_inplace_f32(_token: Avx2FmaToken, scores: &mut [f32], max_score: f32) {
        if scores.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime.
        unsafe { x86_avx2_elem::softmax_inplace_f32_avx2(scores, max_score) }
    }

    /// Multiply every element in `data` by `factor`.
    #[allow(unsafe_code)]
    pub fn scale_slice_f32(_token: Avx2FmaToken, data: &mut [f32], factor: f32) {
        if data.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2 at runtime.
        unsafe { x86_avx2_elem::scale_slice_f32_avx2(data, factor) }
    }

    /// Register-blocked weighted value accumulation over contiguous head-major
    /// values `v_head[0..weights.len() * head_dim]`.
    #[allow(unsafe_code)]
    pub fn pv_accum_f32(
        _token: Avx2FmaToken,
        weights: &[f32],
        v_head: &[f32],
        head_dim: usize,
        out: &mut [f32],
        zero_init: bool,
    ) {
        assert!(head_dim > 0, "pv_accum_f32: head_dim must be positive");
        assert_eq!(out.len(), head_dim, "pv_accum_f32: out length mismatch");
        assert!(
            v_head.len() >= weights.len() * head_dim,
            "pv_accum_f32: v_head too short"
        );
        // SAFETY: `Avx2FmaToken` proves AVX2 + FMA at runtime and all bounds are validated.
        unsafe { x86_avx2_elem::pv_accum_f32_avx2(weights, v_head, head_dim, out, zero_init) }
    }

    // ------------------------------------------------------------------------
    // Runtime 5E.3: AVX2 Temporary Activation Packing & Integer SIMD Dot Products
    // ------------------------------------------------------------------------

    /// Quantize `[rows, k]` FP32 activations into [`PackedQ8_0Activations`]
    /// using AVX2, matching [`PackedQ8_0Activations::pack_scalar`] bit-for-bit.
    #[allow(unsafe_code)]
    pub fn pack_q8_0_activations(
        _token: Avx2FmaToken,
        x: &[f32],
        rows: usize,
        k: usize,
        max_bytes: usize,
    ) -> Result<PackedQ8_0Activations, ActivationQuantError> {
        // SAFETY: `Avx2FmaToken` proves AVX2 at runtime; geometry/budget validated inside.
        unsafe { x86_avx2_intdot::pack_q8_0_avx2(x, rows, k, max_bytes) }
    }

    /// Quantize `[rows, k]` FP32 activations into [`PackedQ8KActivations`]
    /// using AVX2, matching [`PackedQ8KActivations::pack_scalar`] bit-for-bit.
    #[allow(unsafe_code)]
    pub fn pack_q8_k_activations(
        _token: Avx2FmaToken,
        x: &[f32],
        rows: usize,
        k: usize,
        max_bytes: usize,
    ) -> Result<PackedQ8KActivations, ActivationQuantError> {
        // SAFETY: `Avx2FmaToken` proves AVX2 at runtime; geometry/budget validated inside.
        unsafe { x86_avx2_intdot::pack_q8_k_avx2(x, rows, k, max_bytes) }
    }

    /// Native integer SIMD `matvec` for `Q8_0` weights with `F16C`.
    #[allow(unsafe_code)]
    pub fn matvec_q8_0_intdot_f16c(
        _token: Avx2FmaF16cToken,
        w_bytes: &[u8],
        act: &PackedQ8_0Activations,
        out: &mut [f32],
    ) {
        assert_eq!(act.rows(), 1, "matvec_q8_0_intdot_f16c: requires 1 row");
        assert_eq!(
            w_bytes.len(),
            out.len() * act.blocks_per_row() * 34,
            "matvec_q8_0_intdot_f16c: weight length mismatch"
        );
        if out.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaF16cToken` proves AVX2+FMA+F16C; `PackedQ8_0Activations` enforces `[-127, 127]`.
        unsafe { x86_avx2_intdot::matvec_q8_0_intdot_f16c_avx2(w_bytes, act, out) }
    }

    /// Native integer SIMD `matvec` for `Q8_0` weights (`AVX2 + FMA`).
    #[allow(unsafe_code)]
    pub fn matvec_q8_0_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8_0Activations,
        out: &mut [f32],
    ) {
        assert_eq!(act.rows(), 1, "matvec_q8_0_intdot: requires 1 row");
        assert_eq!(
            w_bytes.len(),
            out.len() * act.blocks_per_row() * 34,
            "matvec_q8_0_intdot: weight length mismatch"
        );
        if out.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; `PackedQ8_0Activations` enforces `[-127, 127]`.
        unsafe { x86_avx2_intdot::matvec_q8_0_intdot_avx2(w_bytes, act, out) }
    }

    /// Native integer SIMD `matvec` for `Q4_0` weights with `F16C`.
    #[allow(unsafe_code)]
    pub fn matvec_q4_0_intdot_f16c(
        _token: Avx2FmaF16cToken,
        w_bytes: &[u8],
        act: &PackedQ8_0Activations,
        out: &mut [f32],
    ) {
        assert_eq!(act.rows(), 1, "matvec_q4_0_intdot_f16c: requires 1 row");
        assert_eq!(
            w_bytes.len(),
            out.len() * act.blocks_per_row() * 18,
            "matvec_q4_0_intdot_f16c: weight length mismatch"
        );
        if out.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaF16cToken` proves AVX2+FMA+F16C; bounds and activation invariants validated.
        unsafe { x86_avx2_intdot::matvec_q4_0_intdot_f16c_avx2(w_bytes, act, out) }
    }

    /// Native integer SIMD `matvec` for `Q4_0` weights (`AVX2 + FMA`).
    #[allow(unsafe_code)]
    pub fn matvec_q4_0_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8_0Activations,
        out: &mut [f32],
    ) {
        assert_eq!(act.rows(), 1, "matvec_q4_0_intdot: requires 1 row");
        assert_eq!(
            w_bytes.len(),
            out.len() * act.blocks_per_row() * 18,
            "matvec_q4_0_intdot: weight length mismatch"
        );
        if out.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; bounds and activation invariants validated.
        unsafe { x86_avx2_intdot::matvec_q4_0_intdot_avx2(w_bytes, act, out) }
    }

    /// Native integer SIMD `matvec` for `Q4_1` weights with `F16C`.
    #[allow(unsafe_code)]
    pub fn matvec_q4_1_intdot_f16c(
        _token: Avx2FmaF16cToken,
        w_bytes: &[u8],
        act: &PackedQ8_0Activations,
        out: &mut [f32],
    ) {
        assert_eq!(act.rows(), 1, "matvec_q4_1_intdot_f16c: requires 1 row");
        assert_eq!(
            w_bytes.len(),
            out.len() * act.blocks_per_row() * 20,
            "matvec_q4_1_intdot_f16c: weight length mismatch"
        );
        if out.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaF16cToken` proves AVX2+FMA+F16C; bounds and activation invariants validated.
        unsafe { x86_avx2_intdot::matvec_q4_1_intdot_f16c_avx2(w_bytes, act, out) }
    }

    /// Native integer SIMD `matvec` for `Q4_1` weights (`AVX2 + FMA`).
    #[allow(unsafe_code)]
    pub fn matvec_q4_1_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8_0Activations,
        out: &mut [f32],
    ) {
        assert_eq!(act.rows(), 1, "matvec_q4_1_intdot: requires 1 row");
        assert_eq!(
            w_bytes.len(),
            out.len() * act.blocks_per_row() * 20,
            "matvec_q4_1_intdot: weight length mismatch"
        );
        if out.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; bounds and activation invariants validated.
        unsafe { x86_avx2_intdot::matvec_q4_1_intdot_avx2(w_bytes, act, out) }
    }

    /// Native integer SIMD `matvec` for `Q5_0` weights with `F16C`.
    #[allow(unsafe_code)]
    pub fn matvec_q5_0_intdot_f16c(
        _token: Avx2FmaF16cToken,
        w_bytes: &[u8],
        act: &PackedQ8_0Activations,
        out: &mut [f32],
    ) {
        assert_eq!(act.rows(), 1, "matvec_q5_0_intdot_f16c: requires 1 row");
        assert_eq!(
            w_bytes.len(),
            out.len() * act.blocks_per_row() * 22,
            "matvec_q5_0_intdot_f16c: weight length mismatch"
        );
        if out.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaF16cToken` proves AVX2+FMA+F16C; bounds and activation invariants validated.
        unsafe { x86_avx2_intdot::matvec_q5_0_intdot_f16c_avx2(w_bytes, act, out) }
    }

    /// Native integer SIMD `matvec` for `Q5_0` weights (`AVX2 + FMA`).
    #[allow(unsafe_code)]
    pub fn matvec_q5_0_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8_0Activations,
        out: &mut [f32],
    ) {
        assert_eq!(act.rows(), 1, "matvec_q5_0_intdot: requires 1 row");
        assert_eq!(
            w_bytes.len(),
            out.len() * act.blocks_per_row() * 22,
            "matvec_q5_0_intdot: weight length mismatch"
        );
        if out.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; bounds and activation invariants validated.
        unsafe { x86_avx2_intdot::matvec_q5_0_intdot_avx2(w_bytes, act, out) }
    }

    /// Native integer SIMD `matvec` for `Q5_1` weights with `F16C`.
    #[allow(unsafe_code)]
    pub fn matvec_q5_1_intdot_f16c(
        _token: Avx2FmaF16cToken,
        w_bytes: &[u8],
        act: &PackedQ8_0Activations,
        out: &mut [f32],
    ) {
        assert_eq!(act.rows(), 1, "matvec_q5_1_intdot_f16c: requires 1 row");
        assert_eq!(
            w_bytes.len(),
            out.len() * act.blocks_per_row() * 24,
            "matvec_q5_1_intdot_f16c: weight length mismatch"
        );
        if out.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaF16cToken` proves AVX2+FMA+F16C; bounds and activation invariants validated.
        unsafe { x86_avx2_intdot::matvec_q5_1_intdot_f16c_avx2(w_bytes, act, out) }
    }

    /// Native integer SIMD `matvec` for `Q5_1` weights (`AVX2 + FMA`).
    #[allow(unsafe_code)]
    pub fn matvec_q5_1_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8_0Activations,
        out: &mut [f32],
    ) {
        assert_eq!(act.rows(), 1, "matvec_q5_1_intdot: requires 1 row");
        assert_eq!(
            w_bytes.len(),
            out.len() * act.blocks_per_row() * 24,
            "matvec_q5_1_intdot: weight length mismatch"
        );
        if out.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; bounds and activation invariants validated.
        unsafe { x86_avx2_intdot::matvec_q5_1_intdot_avx2(w_bytes, act, out) }
    }

    /// Native integer SIMD `matvec` for `Q4_K` weights (`AVX2 + FMA`).
    #[allow(unsafe_code)]
    pub fn matvec_q4_k_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8KActivations,
        out: &mut [f32],
    ) {
        assert_eq!(act.rows(), 1, "matvec_q4_k_intdot: requires 1 row");
        assert_eq!(
            w_bytes.len(),
            out.len() * act.blocks_per_row() * 144,
            "matvec_q4_k_intdot: weight length mismatch"
        );
        if out.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; bounds and activation invariants validated.
        unsafe { x86_avx2_intdot::matvec_q4_k_intdot_avx2(w_bytes, act, out) }
    }

    /// Native integer SIMD `matvec` for `Q5_K` weights (`AVX2 + FMA`).
    #[allow(unsafe_code)]
    pub fn matvec_q5_k_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8KActivations,
        out: &mut [f32],
    ) {
        assert_eq!(act.rows(), 1, "matvec_q5_k_intdot: requires 1 row");
        assert_eq!(
            w_bytes.len(),
            out.len() * act.blocks_per_row() * 176,
            "matvec_q5_k_intdot: weight length mismatch"
        );
        if out.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; bounds and activation invariants validated.
        unsafe { x86_avx2_intdot::matvec_q5_k_intdot_avx2(w_bytes, act, out) }
    }

    /// Native integer SIMD `matvec` for `Q6_K` weights (`AVX2 + FMA`).
    #[allow(unsafe_code)]
    pub fn matvec_q6_k_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8KActivations,
        out: &mut [f32],
    ) {
        assert_eq!(act.rows(), 1, "matvec_q6_k_intdot: requires 1 row");
        assert_eq!(
            w_bytes.len(),
            out.len() * act.blocks_per_row() * 210,
            "matvec_q6_k_intdot: weight length mismatch"
        );
        if out.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; bounds and activation invariants validated.
        unsafe { x86_avx2_intdot::matvec_q6_k_intdot_avx2(w_bytes, act, out) }
    }

    /// Native integer SIMD `matvec` for `Q2_K` weights (`AVX2 + FMA`).
    #[allow(unsafe_code)]
    pub fn matvec_q2_k_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8KActivations,
        out: &mut [f32],
    ) {
        assert_eq!(act.rows(), 1, "matvec_q2_k_intdot: requires 1 row");
        assert_eq!(
            w_bytes.len(),
            out.len() * act.blocks_per_row() * 84,
            "matvec_q2_k_intdot: weight length mismatch"
        );
        if out.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; bounds and activation invariants validated.
        unsafe { x86_avx2_intdot::matvec_q2_k_intdot_avx2(w_bytes, act, out) }
    }

    /// Native integer SIMD `matvec` for `Q3_K` weights (`AVX2 + FMA`).
    #[allow(unsafe_code)]
    pub fn matvec_q3_k_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8KActivations,
        out: &mut [f32],
    ) {
        assert_eq!(act.rows(), 1, "matvec_q3_k_intdot: requires 1 row");
        assert_eq!(
            w_bytes.len(),
            out.len() * act.blocks_per_row() * 110,
            "matvec_q3_k_intdot: weight length mismatch"
        );
        if out.is_empty() {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; bounds and activation invariants validated.
        unsafe { x86_avx2_intdot::matvec_q3_k_intdot_avx2(w_bytes, act, out) }
    }

    /// Native integer SIMD `matmul` (`MR = 4`) for `Q8_0` weights.
    #[allow(unsafe_code)]
    pub fn matmul_q8_0_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8_0Activations,
        out: &mut [f32],
        n: usize,
    ) {
        assert_eq!(
            out.len(),
            act.rows() * n,
            "matmul_q8_0_intdot: out mismatch"
        );
        assert_eq!(
            w_bytes.len(),
            n * act.blocks_per_row() * 34,
            "matmul_q8_0_intdot: weight mismatch"
        );
        if act.rows() == 0 || n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; all dimensions & activation invariants validated.
        unsafe { x86_avx2_intdot::matmul_q8_0_intdot_avx2(w_bytes, act, out, n) }
    }

    /// Native integer SIMD `matmul` (`MR = 4`) for `Q4_0` weights.
    #[allow(unsafe_code)]
    pub fn matmul_q4_0_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8_0Activations,
        out: &mut [f32],
        n: usize,
    ) {
        assert_eq!(
            out.len(),
            act.rows() * n,
            "matmul_q4_0_intdot: out mismatch"
        );
        assert_eq!(
            w_bytes.len(),
            n * act.blocks_per_row() * 18,
            "matmul_q4_0_intdot: weight mismatch"
        );
        if act.rows() == 0 || n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; all dimensions & activation invariants validated.
        unsafe { x86_avx2_intdot::matmul_q4_0_intdot_avx2(w_bytes, act, out, n) }
    }

    /// Native integer SIMD `matmul` (`MR = 4`) for `Q4_1` weights.
    #[allow(unsafe_code)]
    pub fn matmul_q4_1_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8_0Activations,
        out: &mut [f32],
        n: usize,
    ) {
        assert_eq!(
            out.len(),
            act.rows() * n,
            "matmul_q4_1_intdot: out mismatch"
        );
        assert_eq!(
            w_bytes.len(),
            n * act.blocks_per_row() * 20,
            "matmul_q4_1_intdot: weight mismatch"
        );
        if act.rows() == 0 || n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; all dimensions & activation invariants validated.
        unsafe { x86_avx2_intdot::matmul_q4_1_intdot_avx2(w_bytes, act, out, n) }
    }

    /// Native integer SIMD `matmul` (`MR = 4`) for `Q5_0` weights.
    #[allow(unsafe_code)]
    pub fn matmul_q5_0_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8_0Activations,
        out: &mut [f32],
        n: usize,
    ) {
        assert_eq!(
            out.len(),
            act.rows() * n,
            "matmul_q5_0_intdot: out mismatch"
        );
        assert_eq!(
            w_bytes.len(),
            n * act.blocks_per_row() * 22,
            "matmul_q5_0_intdot: weight mismatch"
        );
        if act.rows() == 0 || n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; all dimensions & activation invariants validated.
        unsafe { x86_avx2_intdot::matmul_q5_0_intdot_avx2(w_bytes, act, out, n) }
    }

    /// Native integer SIMD `matmul` (`MR = 4`) for `Q5_1` weights.
    #[allow(unsafe_code)]
    pub fn matmul_q5_1_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8_0Activations,
        out: &mut [f32],
        n: usize,
    ) {
        assert_eq!(
            out.len(),
            act.rows() * n,
            "matmul_q5_1_intdot: out mismatch"
        );
        assert_eq!(
            w_bytes.len(),
            n * act.blocks_per_row() * 24,
            "matmul_q5_1_intdot: weight mismatch"
        );
        if act.rows() == 0 || n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; all dimensions & activation invariants validated.
        unsafe { x86_avx2_intdot::matmul_q5_1_intdot_avx2(w_bytes, act, out, n) }
    }

    /// Native integer SIMD `matmul` (`MR = 4`) for `Q4_K` weights.
    #[allow(unsafe_code)]
    pub fn matmul_q4_k_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8KActivations,
        out: &mut [f32],
        n: usize,
    ) {
        assert_eq!(
            out.len(),
            act.rows() * n,
            "matmul_q4_k_intdot: out mismatch"
        );
        assert_eq!(
            w_bytes.len(),
            n * act.blocks_per_row() * 144,
            "matmul_q4_k_intdot: weight mismatch"
        );
        if act.rows() == 0 || n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; all dimensions & activation invariants validated.
        unsafe { x86_avx2_intdot::matmul_q4_k_intdot_avx2(w_bytes, act, out, n) }
    }

    /// Native integer SIMD `matmul` (`MR = 4`) for `Q5_K` weights.
    #[allow(unsafe_code)]
    pub fn matmul_q5_k_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8KActivations,
        out: &mut [f32],
        n: usize,
    ) {
        assert_eq!(
            out.len(),
            act.rows() * n,
            "matmul_q5_k_intdot: out mismatch"
        );
        assert_eq!(
            w_bytes.len(),
            n * act.blocks_per_row() * 176,
            "matmul_q5_k_intdot: weight mismatch"
        );
        if act.rows() == 0 || n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; all dimensions & activation invariants validated.
        unsafe { x86_avx2_intdot::matmul_q5_k_intdot_avx2(w_bytes, act, out, n) }
    }

    /// Native integer SIMD `matmul` (`MR = 4`) for `Q6_K` weights.
    #[allow(unsafe_code)]
    pub fn matmul_q6_k_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8KActivations,
        out: &mut [f32],
        n: usize,
    ) {
        assert_eq!(
            out.len(),
            act.rows() * n,
            "matmul_q6_k_intdot: out mismatch"
        );
        assert_eq!(
            w_bytes.len(),
            n * act.blocks_per_row() * 210,
            "matmul_q6_k_intdot: weight mismatch"
        );
        if act.rows() == 0 || n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; all dimensions & activation invariants validated.
        unsafe { x86_avx2_intdot::matmul_q6_k_intdot_avx2(w_bytes, act, out, n) }
    }

    /// Native integer SIMD `matmul` (`MR = 4`) for `Q2_K` weights.
    #[allow(unsafe_code)]
    pub fn matmul_q2_k_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8KActivations,
        out: &mut [f32],
        n: usize,
    ) {
        assert_eq!(
            out.len(),
            act.rows() * n,
            "matmul_q2_k_intdot: out mismatch"
        );
        assert_eq!(
            w_bytes.len(),
            n * act.blocks_per_row() * 84,
            "matmul_q2_k_intdot: weight mismatch"
        );
        if act.rows() == 0 || n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; all dimensions & activation invariants validated.
        unsafe { x86_avx2_intdot::matmul_q2_k_intdot_avx2(w_bytes, act, out, n) }
    }

    /// Native integer SIMD `matmul` (`MR = 4`) for `Q3_K` weights.
    #[allow(unsafe_code)]
    pub fn matmul_q3_k_intdot(
        _token: Avx2FmaToken,
        w_bytes: &[u8],
        act: &PackedQ8KActivations,
        out: &mut [f32],
        n: usize,
    ) {
        assert_eq!(
            out.len(),
            act.rows() * n,
            "matmul_q3_k_intdot: out mismatch"
        );
        assert_eq!(
            w_bytes.len(),
            n * act.blocks_per_row() * 110,
            "matmul_q3_k_intdot: weight mismatch"
        );
        if act.rows() == 0 || n == 0 {
            return;
        }
        // SAFETY: `Avx2FmaToken` proves AVX2+FMA; all dimensions & activation invariants validated.
        unsafe { x86_avx2_intdot::matmul_q3_k_intdot_avx2(w_bytes, act, out, n) }
    }

    /// Inspect raw integer accumulator produced by AVX2 `VPMADDUBSW`+`VPMADDWD`
    /// for one validated legacy block (`tag`: 0=Q8_0, 1=Q4_0, 2=Q4_1, 3=Q5_0, 4=Q5_1).
    #[allow(unsafe_code)]
    pub fn inspect_legacy_block_int_acc(
        _token: Avx2FmaToken,
        tag: u8,
        w_blk: &[u8],
        act: &PackedQ8_0Activations,
    ) -> i32 {
        let expected_len = match tag {
            0 => 34,
            1 => 18,
            2 => 20,
            3 => 22,
            4 => 24,
            _ => panic!("invalid legacy encoding tag {tag}"),
        };
        assert_eq!(w_blk.len(), expected_len);
        assert!(act.blocks().len() == 1);
        // SAFETY: `Avx2FmaToken` proves AVX2; `PackedQ8_0Activations` enforces `[-127, 127]`.
        unsafe { x86_avx2_intdot::inspect_legacy_block_int_acc_avx2(tag, w_blk, &act.blocks()[0]) }
    }

    /// Inspect raw integer accumulators `(primary_acc, min_acc)` produced by AVX2
    /// `VPMADDUBSW`+`VPMADDWD` for one validated K-quant block
    /// (`tag`: 5=Q4_K, 6=Q5_K, 7=Q6_K, 8=Q2_K, 9=Q3_K).
    #[allow(unsafe_code)]
    pub fn inspect_kquant_block_int_acc(
        _token: Avx2FmaToken,
        tag: u8,
        w_blk: &[u8],
        act: &PackedQ8KActivations,
    ) -> (i32, i32) {
        let expected_len = match tag {
            5 => 144,
            6 => 176,
            7 => 210,
            8 => 84,
            9 => 110,
            _ => panic!("invalid k-quant encoding tag {tag}"),
        };
        assert_eq!(w_blk.len(), expected_len);
        assert!(act.blocks().len() == 1);
        // SAFETY: `Avx2FmaToken` proves AVX2; `PackedQ8KActivations` enforces `[-127, 127]`.
        unsafe { x86_avx2_intdot::inspect_kquant_block_int_acc_avx2(tag, w_blk, &act.blocks()[0]) }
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

    #[allow(unsafe_code)]
    pub fn add_f32(_token: NeonToken, a: &[f32], b: &[f32], out: &mut [f32]) {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), out.len());
        if a.is_empty() {
            return;
        }
        // SAFETY: `NeonToken` proves NEON at runtime and lengths match.
        unsafe { aarch64_neon::add_f32_neon(a, b, out) }
    }

    #[allow(unsafe_code)]
    pub fn dot_f32(_token: NeonToken, a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        if a.is_empty() {
            return 0.0;
        }
        // SAFETY: `NeonToken` proves NEON at runtime and lengths match.
        unsafe { aarch64_neon::dot_f32_neon(a, b) }
    }

    #[allow(unsafe_code)]
    pub fn pv_accum_f32(
        _token: NeonToken,
        weights: &[f32],
        v_head: &[f32],
        head_dim: usize,
        out: &mut [f32],
        zero_init: bool,
    ) {
        assert!(head_dim > 0);
        assert_eq!(out.len(), head_dim);
        assert!(v_head.len() >= weights.len() * head_dim);
        // SAFETY: `NeonToken` proves NEON at runtime and bounds are validated.
        unsafe { aarch64_neon::pv_accum_f32_neon(weights, v_head, head_dim, out, zero_init) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_exp_accuracy_boundaries_and_special_values() {
        let Some(tok) = Avx2FmaToken::detect() else {
            return;
        };
        // Sweep across normal, subnormal, boundary, and special values.
        let mut inputs: Vec<f32> = Vec::new();
        for i in -1100..=950 {
            inputs.push((i as f32) * 0.1);
        }
        inputs.extend_from_slice(&[
            0.0,
            -0.0,
            1e-7,
            -1e-7,
            std::f32::consts::LN_2 * 0.5,
            -std::f32::consts::LN_2 * 0.5,
            std::f32::consts::LN_2,
            -std::f32::consts::LN_2,
            -87.33654,
            -88.0,
            -103.0,
            -103.97,
            -104.0,
            88.72283,
            88.72284,
            100.0,
            -1000.0,
            1000.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ]);
        let mut out = vec![0.0f32; inputs.len()];
        avx2::exp_f32(tok, &inputs, &mut out);

        let mut max_rel = 0.0f64;
        let mut max_ulp = 0u32;
        for (&x, &y) in inputs.iter().zip(out.iter()) {
            let expected = x.exp();
            if x.is_nan() {
                assert!(y.is_nan(), "exp(NaN) must be NaN, got {y}");
                continue;
            }
            if expected.is_infinite() {
                assert!(
                    y.is_infinite() && y.is_sign_positive(),
                    "exp({x}) expected +inf, got {y}"
                );
                continue;
            }
            if expected == 0.0 {
                assert_eq!(y, 0.0, "exp({x}) expected 0.0, got {y}");
                continue;
            }
            if x == 0.0 {
                assert_eq!(y.to_bits(), 1.0f32.to_bits(), "exp({x}) must be exact 1.0");
                continue;
            }
            let rel = ((f64::from(y) - f64::from(expected)).abs()) / f64::from(expected).abs();
            if expected.is_normal() {
                max_rel = max_rel.max(rel);
                let ulp = y.to_bits().abs_diff(expected.to_bits());
                max_ulp = max_ulp.max(ulp);
                assert!(
                    ulp <= 4 && rel <= 5e-7,
                    "exp({x}): got {y} ({:#010x}) vs {expected} ({:#010x}), rel={rel:.3e}, ulp={ulp}",
                    y.to_bits(),
                    expected.to_bits()
                );
            } else {
                // Subnormal domain [-103.97, -87.34]: allow small subnormal rounding tolerance.
                assert!(
                    (f64::from(y) - f64::from(expected)).abs() <= 1e-39,
                    "subnormal exp({x}): got {y:e} vs {expected:e}"
                );
            }
        }
        assert!(max_rel <= 5e-7, "max_rel={max_rel}");
        assert!(max_ulp <= 4, "max_ulp={max_ulp}");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_all_ten_encodings_misaligned_and_malformed_bounds_checks() {
        let Some(tok) = Avx2FmaToken::detect() else {
            return;
        };
        let tok_f16c = Avx2FmaF16cToken::detect();

        type Avx2QuantMatvecFn = fn(Avx2FmaToken, &[u8], &[f32], &mut [f32], usize);
        // Test unaligned byte & f32 slice views (&buf[1..], &x[1..]) for every encoding.
        let legacy_specs: &[(&str, usize, Avx2QuantMatvecFn)] = &[
            ("Q4_0", 18, avx2::matvec_q4_0),
            ("Q4_1", 20, avx2::matvec_q4_1),
            ("Q5_0", 22, avx2::matvec_q5_0),
            ("Q5_1", 24, avx2::matvec_q5_1),
            ("Q8_0", 34, avx2::matvec_q8_0),
        ];
        for &(name, blk_bytes, kernel) in legacy_specs {
            let n = 5usize;
            let k = 64usize;
            let w_len = n * (k / 32) * blk_bytes;
            let mut w_pad = vec![0x3cu8; w_len + 7];
            for off in 0..w_len {
                w_pad[1 + off] = ((off * 37 + 13) & 0xff) as u8;
            }
            // Zero scale bytes so values stay finite.
            for blk in 0..(n * (k / 32)) {
                let s = 1 + blk * blk_bytes;
                w_pad[s] = 0x00;
                w_pad[s + 1] = 0x38; // 0.5
                if matches!(name, "Q4_1" | "Q5_1") {
                    w_pad[s + 2] = 0x00;
                    w_pad[s + 3] = 0x34; // 0.25
                }
            }
            let x_pad: Vec<f32> = (0..k + 3).map(|i| (i as f32) * 0.05 - 1.0).collect();
            let mut out_aligned = vec![0.0f32; n];
            let mut out_unaligned_buf = vec![0.0f32; n + 3];
            let w_aligned = w_pad[1..1 + w_len].to_vec();
            let x_aligned = x_pad[1..1 + k].to_vec();
            kernel(tok, &w_aligned, &x_aligned, &mut out_aligned, k);
            kernel(
                tok,
                &w_pad[1..1 + w_len],
                &x_pad[1..1 + k],
                &mut out_unaligned_buf[1..1 + n],
                k,
            );
            assert_eq!(
                out_aligned,
                out_unaligned_buf[1..1 + n],
                "{name}: unaligned slice call must match aligned slice bit-for-bit"
            );

            // Verify malformed payload length panics safely BEFORE unsafe intrinsics.
            let bad = std::panic::catch_unwind(|| {
                let mut o = vec![0.0f32; n];
                kernel(tok, &w_aligned[..w_len - 1], &x_aligned, &mut o, k);
            });
            assert!(bad.is_err(), "{name}: truncated payload must be rejected");
        }

        if let Some(ftok) = tok_f16c {
            let mut o = vec![0.0f32; 5];
            let x = vec![0.5f32; 64];
            avx2::matvec_q4_0_f16c(ftok, &[0u8; 5 * 2 * 18], &x, &mut o, 64);
            avx2::matvec_q4_1_f16c(ftok, &[0u8; 5 * 2 * 20], &x, &mut o, 64);
            avx2::matvec_q5_0_f16c(ftok, &[0u8; 5 * 2 * 22], &x, &mut o, 64);
            avx2::matvec_q5_1_f16c(ftok, &[0u8; 5 * 2 * 24], &x, &mut o, 64);
            avx2::matvec_q8_0_f16c(ftok, &[0u8; 5 * 2 * 34], &x, &mut o, 64);
        }

        let kquant_specs: &[(&str, usize, Avx2QuantMatvecFn)] = &[
            ("Q2_K", 84, avx2::matvec_q2_k),
            ("Q3_K", 110, avx2::matvec_q3_k),
            ("Q4_K", 144, avx2::matvec_q4_k),
            ("Q5_K", 176, avx2::matvec_q5_k),
            ("Q6_K", 210, avx2::matvec_q6_k),
        ];
        for &(name, blk_bytes, kernel) in kquant_specs {
            let n = 5usize;
            let k = 256usize;
            let w_len = n * blk_bytes;
            let w_pad = vec![0u8; w_len + 5];
            let x_pad: Vec<f32> = (0..k + 3).map(|i| ((i as f32) * 0.01).sin()).collect();
            let mut out_aligned = vec![0.0f32; n];
            let mut out_unaligned_buf = vec![0.0f32; n + 3];
            let w_aligned = w_pad[1..1 + w_len].to_vec();
            let x_aligned = x_pad[1..1 + k].to_vec();
            kernel(tok, &w_aligned, &x_aligned, &mut out_aligned, k);
            kernel(
                tok,
                &w_pad[1..1 + w_len],
                &x_pad[1..1 + k],
                &mut out_unaligned_buf[1..1 + n],
                k,
            );
            assert_eq!(
                out_aligned,
                out_unaligned_buf[1..1 + n],
                "{name} misaligned"
            );

            let bad = std::panic::catch_unwind(|| {
                let mut o = vec![0.0f32; n];
                kernel(tok, &w_aligned[..w_len - 1], &x_aligned, &mut o, k);
            });
            assert!(bad.is_err(), "{name}: truncated payload must be rejected");
        }
    }
}
