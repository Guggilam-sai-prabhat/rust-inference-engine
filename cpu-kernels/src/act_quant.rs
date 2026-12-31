//! Safe temporary activation quantization (`Q8_0` and `Q8_K` execution-time
//! packed activation representations) and independent pure-safe `i64` scalar
//! integer-dot reference kernels for all ten RIF 1.1 quantized block encodings.
//!
//! # Invariants
//! - Every quantized activation byte `qs[j]` is strictly clamped to `[-127, +127]`
//!   (never `-128`). This invariant is enforced on all constructors and guarantees
//!   that `x86_64` AVX2 `VPMADDUBSW` (`u8 * i8 -> saturated i16` pairwise sum)
//!   and `VPSIGNB` (`-(-128)` wraparound) can **never** saturate or wrap for any
//!   supported RIF 1.1 block encoding.
//! - Non-finite activations (`NaN`, `+Inf`, `-Inf`) are **never** silently clamped
//!   or discarded; packing returns [`ActivationQuantError::NonFiniteActivation`]
//!   so the dispatcher can fall back cleanly to `ExactFp32Simd` (or fail under a
//!   strict integer-dot policy).
//! - Packed activation buffers are strictly execution-time scratch bounded by
//!   `max_bytes` (default [`MAX_TEMP_ACT_QUANT_BYTES`]) and never persisted or
//!   cached across independent calls.

use crate::{f16_bits_to_f32_scalar, q4_k_scale_and_min};
use std::fmt;

/// Default hard memory cap for one temporary quantized activation buffer (`4 MiB`).
pub const MAX_TEMP_ACT_QUANT_BYTES: usize = 4 * 1024 * 1024;

/// Threshold below which activation scale reciprocation switches from FP32 to
/// FP64 so tiny subnormal blocks never overflow `127.0 / amax` in FP32.
pub const ACT_QUANT_TINY_AMAX_THRESHOLD: f32 = 1.0e-30;

/// Supported temporary activation block packing formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActivationQuantFormat {
    /// 32-element symmetric `Q8_0`-style temporary activation block with
    /// integer sum `sum_q` (for `Q4_0`/`Q5_0` offset) and exact FP32 sum `sum_x`
    /// (for `Q4_1`/`Q5_1` affine minimum correction).
    Q8_0,
    /// 256-element symmetric `Q8_K`-style temporary activation block with 16
    /// exact 16-element sub-block integer sums `bsums[0..16]` (for `Q2_K`,
    /// `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`).
    Q8K,
}

impl ActivationQuantFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0_act",
            Self::Q8K => "q8_k_act",
        }
    }

    pub const fn block_elements(self) -> usize {
        match self {
            Self::Q8_0 => 32,
            Self::Q8K => 256,
        }
    }
}

/// Errors produced when temporary activation quantization cannot validly proceed.
#[derive(Debug, Clone, PartialEq)]
pub enum ActivationQuantError {
    /// Activation contained `NaN` or `+/-Inf` at `(row, col)`.
    NonFiniteActivation { row: usize, col: usize, value: f32 },
    /// Input dimensions do not match a valid positive block multiple.
    InvalidGeometry {
        rows: usize,
        k: usize,
        block_elements: usize,
        actual_len: usize,
    },
    /// Computed scale was non-finite.
    ScaleOverflow { row: usize, block: usize, amax: f32 },
    /// Requested temporary packed activation buffer exceeds the configured cap.
    MemoryBudgetExceeded {
        requested_bytes: usize,
        max_bytes: usize,
    },
    /// Caller supplied a block violating the `qs[j] in [-127, +127]` invariant.
    InvalidQuantizedValue {
        block: usize,
        lane: usize,
        value: i8,
    },
    /// Caller supplied a block whose `sum_q` or `bsums` metadata disagrees with `qs`.
    InconsistentBlockSum { block: usize },
}

impl fmt::Display for ActivationQuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteActivation { row, col, value } => write!(
                f,
                "non-finite activation value {value} at row={row}, col={col}"
            ),
            Self::InvalidGeometry {
                rows,
                k,
                block_elements,
                actual_len,
            } => write!(
                f,
                "invalid activation geometry rows={rows}, k={k} (len={actual_len}, block={block_elements})"
            ),
            Self::ScaleOverflow { row, block, amax } => write!(
                f,
                "activation scale overflow at row={row}, block={block} (amax={amax})"
            ),
            Self::MemoryBudgetExceeded {
                requested_bytes,
                max_bytes,
            } => write!(
                f,
                "temporary activation packing requires {requested_bytes} bytes, exceeding budget {max_bytes}"
            ),
            Self::InvalidQuantizedValue { block, lane, value } => write!(
                f,
                "invalid quantized activation value {value} at block={block}, lane={lane} (must be in -127..=127)"
            ),
            Self::InconsistentBlockSum { block } => {
                write!(f, "inconsistent activation block sum metadata at block={block}")
            }
        }
    }
}

impl std::error::Error for ActivationQuantError {}

/// Temporary 32-element quantized activation block for legacy RIF 1.1 weights
/// (`Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Q8_0ActBlock {
    /// Positive scale `amax / 127.0` (`0.0` for zero/underflow block).
    pub d: f32,
    /// Exact integer sum `sum_{j=0..31} i32::from(qs[j])`, bounded in `[-4064, +4064]`.
    pub sum_q: i32,
    /// Exact FP32 sum `sum_{j=0..31} x[j]` (used for `Q4_1` / `Q5_1` affine `m * sum_x`).
    pub sum_x: f32,
    /// Symmetric quantized values strictly in `[-127, +127]` (never `-128`).
    pub qs: [i8; 32],
}

impl Default for Q8_0ActBlock {
    fn default() -> Self {
        Self {
            d: 0.0,
            sum_q: 0,
            sum_x: 0.0,
            qs: [0i8; 32],
        }
    }
}

/// Temporary 256-element quantized activation super-block for K-quant RIF 1.1
/// weights (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Q8_KActBlock {
    /// Positive scale `amax / 127.0` (`0.0` for zero/underflow block).
    pub d: f32,
    /// Exact 16-element sub-block integer sums `bsums[g] = sum_{i=0..15} qs[g*16+i]`,
    /// each bounded in `[-2032, +2032]`.
    pub bsums: [i16; 16],
    /// Symmetric quantized values strictly in `[-127, +127]` (never `-128`).
    pub qs: [i8; 256],
}

impl Default for Q8_KActBlock {
    fn default() -> Self {
        Self {
            d: 0.0,
            bsums: [0i16; 16],
            qs: [0i8; 256],
        }
    }
}

/// Validated temporary matrix of [`Q8_0ActBlock`]s with `rows` rows and
/// `k / 32` blocks per row.
///
/// The private `blocks` field guarantees every `qs[j]` lies in `[-127, +127]`
/// and every `sum_q` matches `qs`, making AVX2 `VPMADDUBSW` non-saturation
/// unconditionally upheld at the type boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedQ8_0Activations {
    rows: usize,
    k: usize,
    blocks: Vec<Q8_0ActBlock>,
}

impl PackedQ8_0Activations {
    /// Quantize `[rows, k]` FP32 activations using the pure-safe scalar reference.
    pub fn pack_scalar(
        x: &[f32],
        rows: usize,
        k: usize,
        max_bytes: usize,
    ) -> Result<Self, ActivationQuantError> {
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
        for r in 0..rows {
            for b in 0..blocks_per_row {
                let start = r * k + b * 32;
                let blk = pack_q8_0_block_scalar(&x[start..start + 32], r, b)?;
                blocks.push(blk);
            }
        }
        Ok(Self { rows, k, blocks })
    }

    /// Construct from pre-built blocks (e.g., for adversarial unit tests),
    /// strictly validating `qs[j] in [-127, +127]`, finite `d`/`sum_x`, and `sum_q`.
    pub fn from_validated_blocks(
        rows: usize,
        k: usize,
        blocks: Vec<Q8_0ActBlock>,
    ) -> Result<Self, ActivationQuantError> {
        if rows == 0 || k == 0 || k % 32 != 0 || blocks.len() != rows * (k / 32) {
            return Err(ActivationQuantError::InvalidGeometry {
                rows,
                k,
                block_elements: 32,
                actual_len: blocks.len() * 32,
            });
        }
        for (bi, blk) in blocks.iter().enumerate() {
            if !blk.d.is_finite() || !blk.sum_x.is_finite() {
                return Err(ActivationQuantError::ScaleOverflow {
                    row: bi / (k / 32),
                    block: bi % (k / 32),
                    amax: blk.d,
                });
            }
            let mut sum_q = 0i32;
            for (lane, &q) in blk.qs.iter().enumerate() {
                if q == i8::MIN {
                    return Err(ActivationQuantError::InvalidQuantizedValue {
                        block: bi,
                        lane,
                        value: q,
                    });
                }
                sum_q += i32::from(q);
            }
            if sum_q != blk.sum_q {
                return Err(ActivationQuantError::InconsistentBlockSum { block: bi });
            }
        }
        Ok(Self { rows, k, blocks })
    }

    /// Internal constructor for crate-audited SIMD packers that enforce all invariants.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn from_checked_parts(rows: usize, k: usize, blocks: Vec<Q8_0ActBlock>) -> Self {
        debug_assert_eq!(blocks.len(), rows * (k / 32));
        Self { rows, k, blocks }
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn k(&self) -> usize {
        self.k
    }

    #[inline]
    pub fn blocks_per_row(&self) -> usize {
        self.k / 32
    }

    #[inline]
    pub fn blocks(&self) -> &[Q8_0ActBlock] {
        &self.blocks
    }

    #[inline]
    pub fn row_blocks(&self, row: usize) -> &[Q8_0ActBlock] {
        let bpr = self.blocks_per_row();
        &self.blocks[row * bpr..(row + 1) * bpr]
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<Q8_0ActBlock>()
    }
}

/// Validated temporary matrix of [`Q8_KActBlock`]s with `rows` rows and
/// `k / 256` blocks per row.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedQ8KActivations {
    rows: usize,
    k: usize,
    blocks: Vec<Q8_KActBlock>,
}

impl PackedQ8KActivations {
    /// Quantize `[rows, k]` FP32 activations using the pure-safe scalar reference.
    pub fn pack_scalar(
        x: &[f32],
        rows: usize,
        k: usize,
        max_bytes: usize,
    ) -> Result<Self, ActivationQuantError> {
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
        for r in 0..rows {
            for b in 0..blocks_per_row {
                let start = r * k + b * 256;
                let blk = pack_q8_k_block_scalar(&x[start..start + 256], r, b)?;
                blocks.push(blk);
            }
        }
        Ok(Self { rows, k, blocks })
    }

    /// Construct from pre-built blocks (e.g., for adversarial unit tests),
    /// strictly validating `qs[j] in [-127, +127]`, finite `d`, and `bsums`.
    pub fn from_validated_blocks(
        rows: usize,
        k: usize,
        blocks: Vec<Q8_KActBlock>,
    ) -> Result<Self, ActivationQuantError> {
        if rows == 0 || k == 0 || k % 256 != 0 || blocks.len() != rows * (k / 256) {
            return Err(ActivationQuantError::InvalidGeometry {
                rows,
                k,
                block_elements: 256,
                actual_len: blocks.len() * 256,
            });
        }
        for (bi, blk) in blocks.iter().enumerate() {
            if !blk.d.is_finite() {
                return Err(ActivationQuantError::ScaleOverflow {
                    row: bi / (k / 256),
                    block: bi % (k / 256),
                    amax: blk.d,
                });
            }
            for g in 0..16 {
                let mut sum_g = 0i32;
                for i in 0..16 {
                    let lane = g * 16 + i;
                    let q = blk.qs[lane];
                    if q == i8::MIN {
                        return Err(ActivationQuantError::InvalidQuantizedValue {
                            block: bi,
                            lane,
                            value: q,
                        });
                    }
                    sum_g += i32::from(q);
                }
                if sum_g != i32::from(blk.bsums[g]) {
                    return Err(ActivationQuantError::InconsistentBlockSum { block: bi });
                }
            }
        }
        Ok(Self { rows, k, blocks })
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) fn from_checked_parts(rows: usize, k: usize, blocks: Vec<Q8_KActBlock>) -> Self {
        debug_assert_eq!(blocks.len(), rows * (k / 256));
        Self { rows, k, blocks }
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn k(&self) -> usize {
        self.k
    }

    #[inline]
    pub fn blocks_per_row(&self) -> usize {
        self.k / 256
    }

    #[inline]
    pub fn blocks(&self) -> &[Q8_KActBlock] {
        &self.blocks
    }

    #[inline]
    pub fn row_blocks(&self, row: usize) -> &[Q8_KActBlock] {
        let bpr = self.blocks_per_row();
        &self.blocks[row * bpr..(row + 1) * bpr]
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<Q8_KActBlock>()
    }
}

pub(crate) fn validate_pack_geometry(
    x: &[f32],
    rows: usize,
    k: usize,
    block_elements: usize,
    max_bytes: usize,
    block_struct_bytes: usize,
) -> Result<usize, ActivationQuantError> {
    let expected = rows
        .checked_mul(k)
        .ok_or(ActivationQuantError::InvalidGeometry {
            rows,
            k,
            block_elements,
            actual_len: x.len(),
        })?;
    if rows == 0 || k == 0 || k % block_elements != 0 || x.len() != expected {
        return Err(ActivationQuantError::InvalidGeometry {
            rows,
            k,
            block_elements,
            actual_len: x.len(),
        });
    }
    let num_blocks =
        rows.checked_mul(k / block_elements)
            .ok_or(ActivationQuantError::InvalidGeometry {
                rows,
                k,
                block_elements,
                actual_len: x.len(),
            })?;
    let requested_bytes = num_blocks.checked_mul(block_struct_bytes).ok_or(
        ActivationQuantError::MemoryBudgetExceeded {
            requested_bytes: usize::MAX,
            max_bytes,
        },
    )?;
    if requested_bytes > max_bytes {
        return Err(ActivationQuantError::MemoryBudgetExceeded {
            requested_bytes,
            max_bytes,
        });
    }
    Ok(num_blocks)
}

/// Deterministic scalar reference packer for one 32-element [`Q8_0ActBlock`].
///
/// Uses IEEE 754 round-to-nearest-even (`f32::round_ties_even`) clamped to
/// `[-127, +127]`, matching `x86_64` AVX2 `_mm256_cvtps_epi32` bit-for-bit on
/// all finite inputs.
#[inline]
pub fn pack_q8_0_block_scalar(
    x: &[f32],
    row: usize,
    block: usize,
) -> Result<Q8_0ActBlock, ActivationQuantError> {
    debug_assert_eq!(x.len(), 32);
    let mut amax = 0.0f32;
    for (j, &v) in x.iter().enumerate() {
        if !v.is_finite() {
            return Err(ActivationQuantError::NonFiniteActivation {
                row,
                col: block * 32 + j,
                value: v,
            });
        }
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    // 8-lane tree sum matching AVX2 `hsum256_ps((v0 + v1) + (v2 + v3))` bit-for-bit.
    let mut lanes = [0.0f32; 8];
    for i in 0..8 {
        lanes[i] = (x[i] + x[i + 8]) + (x[i + 16] + x[i + 24]);
    }
    let s0 = lanes[0] + lanes[4];
    let s1 = lanes[1] + lanes[5];
    let s2 = lanes[2] + lanes[6];
    let s3 = lanes[3] + lanes[7];
    let sum_x = (s0 + s2) + (s1 + s3);
    if !sum_x.is_finite() {
        return Err(ActivationQuantError::ScaleOverflow { row, block, amax });
    }
    if amax == 0.0 {
        return Ok(Q8_0ActBlock {
            d: 0.0,
            sum_q: 0,
            sum_x,
            qs: [0i8; 32],
        });
    }
    let d = (f64::from(amax) / 127.0_f64) as f32;
    if !d.is_finite() {
        return Err(ActivationQuantError::ScaleOverflow { row, block, amax });
    }
    if d == 0.0 {
        return Ok(Q8_0ActBlock {
            d: 0.0,
            sum_q: 0,
            sum_x,
            qs: [0i8; 32],
        });
    }
    let mut qs = [0i8; 32];
    let mut sum_q = 0i32;
    if amax >= ACT_QUANT_TINY_AMAX_THRESHOLD {
        let inv_d = (127.0_f64 / f64::from(amax)) as f32;
        for j in 0..32 {
            let q = ((x[j] * inv_d).round_ties_even() as i32).clamp(-127, 127);
            qs[j] = q as i8;
            sum_q += q;
        }
    } else {
        let inv_d64 = 127.0_f64 / f64::from(amax);
        for j in 0..32 {
            let q = ((f64::from(x[j]) * inv_d64).round_ties_even() as i32).clamp(-127, 127);
            qs[j] = q as i8;
            sum_q += q;
        }
    }
    Ok(Q8_0ActBlock {
        d,
        sum_q,
        sum_x,
        qs,
    })
}

/// Deterministic scalar reference packer for one 256-element [`Q8_KActBlock`].
#[inline]
pub fn pack_q8_k_block_scalar(
    x: &[f32],
    row: usize,
    block: usize,
) -> Result<Q8_KActBlock, ActivationQuantError> {
    debug_assert_eq!(x.len(), 256);
    let mut amax = 0.0f32;
    for (j, &v) in x.iter().enumerate() {
        if !v.is_finite() {
            return Err(ActivationQuantError::NonFiniteActivation {
                row,
                col: block * 256 + j,
                value: v,
            });
        }
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        return Ok(Q8_KActBlock::default());
    }
    let d = (f64::from(amax) / 127.0_f64) as f32;
    if !d.is_finite() {
        return Err(ActivationQuantError::ScaleOverflow { row, block, amax });
    }
    if d == 0.0 {
        return Ok(Q8_KActBlock::default());
    }
    let mut qs = [0i8; 256];
    let mut bsums = [0i16; 16];
    if amax >= ACT_QUANT_TINY_AMAX_THRESHOLD {
        let inv_d = (127.0_f64 / f64::from(amax)) as f32;
        for (g, bsum) in bsums.iter_mut().enumerate() {
            let mut s = 0i32;
            for i in 0..16 {
                let idx = g * 16 + i;
                let q = ((x[idx] * inv_d).round_ties_even() as i32).clamp(-127, 127);
                qs[idx] = q as i8;
                s += q;
            }
            *bsum = s as i16;
        }
    } else {
        let inv_d64 = 127.0_f64 / f64::from(amax);
        for (g, bsum) in bsums.iter_mut().enumerate() {
            let mut s = 0i32;
            for i in 0..16 {
                let idx = g * 16 + i;
                let q = ((f64::from(x[idx]) * inv_d64).round_ties_even() as i32).clamp(-127, 127);
                qs[idx] = q as i8;
                s += q;
            }
            *bsum = s as i16;
        }
    }
    Ok(Q8_KActBlock { d, bsums, qs })
}

// ============================================================================
// Independent Pure-Safe Wide-Integer (`i64`) Scalar Reference Dot Products
// ============================================================================

/// Separate integer-dot block decomposition returned by the independent `i64`
/// scalar reference so qualification tests can verify integer accumulation
/// independently of FP32 rescaling and activation quantization error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntDotBlockResult {
    /// Exact primary weighted integer accumulator computed in `i64` (no saturation).
    pub primary_acc: i64,
    /// Exact affine/min integer accumulator in `i64` (`0` for non-affine encodings
    /// or encodings where the constant offset is folded into `primary_acc`).
    pub min_acc: i64,
    /// Final FP32 block dot-product contribution after applying scales and offsets.
    pub scaled_f32: f32,
}

#[inline]
fn q3_k_group_scale_i64(sc: &[u8], group: usize) -> i64 {
    let low = (sc[group % 8] >> (4 * (group / 8))) & 15;
    let high = (sc[8 + group % 4] >> (2 * (group / 4))) & 3;
    i64::from(low | (high << 4)) - 32
}

/// Pure-safe `i64` reference integer dot for one `Q8_0` block (34 bytes).
pub fn dot_int_ref_q8_0_block(w_blk: &[u8], act: &Q8_0ActBlock) -> IntDotBlockResult {
    assert_eq!(w_blk.len(), 34);
    let d_w = f16_bits_to_f32_scalar(u16::from_le_bytes([w_blk[0], w_blk[1]]));
    let mut acc = 0i64;
    for j in 0..32 {
        acc += i64::from(w_blk[2 + j] as i8) * i64::from(act.qs[j]);
    }
    let scaled_f32 = (d_w * act.d) * (acc as f32);
    IntDotBlockResult {
        primary_acc: acc,
        min_acc: 0,
        scaled_f32,
    }
}

/// Pure-safe `i64` reference integer dot for one `Q4_0` block (18 bytes).
pub fn dot_int_ref_q4_0_block(w_blk: &[u8], act: &Q8_0ActBlock) -> IntDotBlockResult {
    assert_eq!(w_blk.len(), 18);
    let d_w = f16_bits_to_f32_scalar(u16::from_le_bytes([w_blk[0], w_blk[1]]));
    let mut raw_dot = 0i64;
    for j in 0..16 {
        let byte = w_blk[2 + j];
        let q_lo = i64::from(byte & 0x0f);
        let q_hi = i64::from(byte >> 4);
        raw_dot += q_lo * i64::from(act.qs[j]) + q_hi * i64::from(act.qs[j + 16]);
    }
    let acc = raw_dot - 8 * i64::from(act.sum_q);
    let scaled_f32 = (d_w * act.d) * (acc as f32);
    IntDotBlockResult {
        primary_acc: acc,
        min_acc: 0,
        scaled_f32,
    }
}

/// Pure-safe `i64` reference integer dot for one `Q4_1` block (20 bytes).
pub fn dot_int_ref_q4_1_block(w_blk: &[u8], act: &Q8_0ActBlock) -> IntDotBlockResult {
    assert_eq!(w_blk.len(), 20);
    let d_w = f16_bits_to_f32_scalar(u16::from_le_bytes([w_blk[0], w_blk[1]]));
    let m_w = f16_bits_to_f32_scalar(u16::from_le_bytes([w_blk[2], w_blk[3]]));
    let mut acc = 0i64;
    for j in 0..16 {
        let byte = w_blk[4 + j];
        let q_lo = i64::from(byte & 0x0f);
        let q_hi = i64::from(byte >> 4);
        acc += q_lo * i64::from(act.qs[j]) + q_hi * i64::from(act.qs[j + 16]);
    }
    let scaled_f32 = (d_w * act.d) * (acc as f32) + m_w * act.sum_x;
    IntDotBlockResult {
        primary_acc: acc,
        min_acc: 0,
        scaled_f32,
    }
}

/// Pure-safe `i64` reference integer dot for one `Q5_0` block (22 bytes).
pub fn dot_int_ref_q5_0_block(w_blk: &[u8], act: &Q8_0ActBlock) -> IntDotBlockResult {
    assert_eq!(w_blk.len(), 22);
    let d_w = f16_bits_to_f32_scalar(u16::from_le_bytes([w_blk[0], w_blk[1]]));
    let qh = u32::from_le_bytes([w_blk[2], w_blk[3], w_blk[4], w_blk[5]]);
    let mut raw_dot = 0i64;
    for j in 0..16 {
        let byte = w_blk[6 + j];
        let hi_lo = ((qh >> j) & 1) << 4;
        let hi_hi = ((qh >> (j + 16)) & 1) << 4;
        let q_lo = i64::from(u32::from(byte & 0x0f) | hi_lo);
        let q_hi = i64::from(u32::from(byte >> 4) | hi_hi);
        raw_dot += q_lo * i64::from(act.qs[j]) + q_hi * i64::from(act.qs[j + 16]);
    }
    let acc = raw_dot - 16 * i64::from(act.sum_q);
    let scaled_f32 = (d_w * act.d) * (acc as f32);
    IntDotBlockResult {
        primary_acc: acc,
        min_acc: 0,
        scaled_f32,
    }
}

/// Pure-safe `i64` reference integer dot for one `Q5_1` block (24 bytes).
pub fn dot_int_ref_q5_1_block(w_blk: &[u8], act: &Q8_0ActBlock) -> IntDotBlockResult {
    assert_eq!(w_blk.len(), 24);
    let d_w = f16_bits_to_f32_scalar(u16::from_le_bytes([w_blk[0], w_blk[1]]));
    let m_w = f16_bits_to_f32_scalar(u16::from_le_bytes([w_blk[2], w_blk[3]]));
    let qh = u32::from_le_bytes([w_blk[4], w_blk[5], w_blk[6], w_blk[7]]);
    let mut acc = 0i64;
    for j in 0..16 {
        let byte = w_blk[8 + j];
        let hi_lo = ((qh >> j) & 1) << 4;
        let hi_hi = ((qh >> (j + 16)) & 1) << 4;
        let q_lo = i64::from(u32::from(byte & 0x0f) | hi_lo);
        let q_hi = i64::from(u32::from(byte >> 4) | hi_hi);
        acc += q_lo * i64::from(act.qs[j]) + q_hi * i64::from(act.qs[j + 16]);
    }
    let scaled_f32 = (d_w * act.d) * (acc as f32) + m_w * act.sum_x;
    IntDotBlockResult {
        primary_acc: acc,
        min_acc: 0,
        scaled_f32,
    }
}

/// Pure-safe `i64` reference integer dot for one `Q4_K` block (144 bytes).
pub fn dot_int_ref_q4_k_block(w_blk: &[u8], act: &Q8_KActBlock) -> IntDotBlockResult {
    assert_eq!(w_blk.len(), 144);
    let d_w = f16_bits_to_f32_scalar(u16::from_le_bytes([w_blk[0], w_blk[1]]));
    let dmin_w = f16_bits_to_f32_scalar(u16::from_le_bytes([w_blk[2], w_blk[3]]));
    let sc = &w_blk[4..16];
    let qs = &w_blk[16..144];
    let mut pos_acc = 0i64;
    let mut min_acc = 0i64;
    for pair in 0..4 {
        let g0 = 2 * pair;
        let g1 = g0 + 1;
        let (s0, m0) = q4_k_scale_and_min(sc, g0);
        let (s1, m1) = q4_k_scale_and_min(sc, g1);
        let mut dot0 = 0i64;
        let mut dot1 = 0i64;
        for i in 0..32 {
            let b = qs[pair * 32 + i];
            dot0 += i64::from(b & 0x0f) * i64::from(act.qs[g0 * 32 + i]);
            dot1 += i64::from(b >> 4) * i64::from(act.qs[g1 * 32 + i]);
        }
        pos_acc += i64::from(s0) * dot0 + i64::from(s1) * dot1;
        min_acc += i64::from(m0)
            * (i64::from(act.bsums[2 * g0]) + i64::from(act.bsums[2 * g0 + 1]))
            + i64::from(m1) * (i64::from(act.bsums[2 * g1]) + i64::from(act.bsums[2 * g1 + 1]));
    }
    let scaled_f32 = (d_w * act.d) * (pos_acc as f32) - (dmin_w * act.d) * (min_acc as f32);
    IntDotBlockResult {
        primary_acc: pos_acc,
        min_acc,
        scaled_f32,
    }
}

/// Pure-safe `i64` reference integer dot for one `Q5_K` block (176 bytes).
pub fn dot_int_ref_q5_k_block(w_blk: &[u8], act: &Q8_KActBlock) -> IntDotBlockResult {
    assert_eq!(w_blk.len(), 176);
    let d_w = f16_bits_to_f32_scalar(u16::from_le_bytes([w_blk[0], w_blk[1]]));
    let dmin_w = f16_bits_to_f32_scalar(u16::from_le_bytes([w_blk[2], w_blk[3]]));
    let sc = &w_blk[4..16];
    let qh = &w_blk[16..48];
    let qs = &w_blk[48..176];
    let mut pos_acc = 0i64;
    let mut min_acc = 0i64;
    for pair in 0..4 {
        let g0 = 2 * pair;
        let g1 = g0 + 1;
        let (s0, m0) = q4_k_scale_and_min(sc, g0);
        let (s1, m1) = q4_k_scale_and_min(sc, g1);
        let bit0 = 1u8 << g0;
        let bit1 = 1u8 << g1;
        let mut dot0 = 0i64;
        let mut dot1 = 0i64;
        for i in 0..32 {
            let b = qs[pair * 32 + i];
            let hb0 = if (qh[i] & bit0) != 0 { 16 } else { 0 };
            let hb1 = if (qh[i] & bit1) != 0 { 16 } else { 0 };
            let q0 = i64::from((b & 0x0f) | hb0);
            let q1 = i64::from((b >> 4) | hb1);
            dot0 += q0 * i64::from(act.qs[g0 * 32 + i]);
            dot1 += q1 * i64::from(act.qs[g1 * 32 + i]);
        }
        pos_acc += i64::from(s0) * dot0 + i64::from(s1) * dot1;
        min_acc += i64::from(m0)
            * (i64::from(act.bsums[2 * g0]) + i64::from(act.bsums[2 * g0 + 1]))
            + i64::from(m1) * (i64::from(act.bsums[2 * g1]) + i64::from(act.bsums[2 * g1 + 1]));
    }
    let scaled_f32 = (d_w * act.d) * (pos_acc as f32) - (dmin_w * act.d) * (min_acc as f32);
    IntDotBlockResult {
        primary_acc: pos_acc,
        min_acc,
        scaled_f32,
    }
}

/// Pure-safe `i64` reference integer dot for one `Q6_K` block (210 bytes).
pub fn dot_int_ref_q6_k_block(w_blk: &[u8], act: &Q8_KActBlock) -> IntDotBlockResult {
    assert_eq!(w_blk.len(), 210);
    let ql = &w_blk[0..128];
    let qh = &w_blk[128..192];
    let sc = &w_blk[192..208];
    let d_w = f16_bits_to_f32_scalar(u16::from_le_bytes([w_blk[208], w_blk[209]]));
    let mut raw_acc = 0i64;
    for half in 0..2 {
        let ql_h = &ql[half * 64..(half + 1) * 64];
        let qh_h = &qh[half * 32..(half + 1) * 32];
        let sc_base = half * 8;
        let x_base = half * 128;
        for l in 0..32 {
            let is = l / 16;
            let q0 = i64::from((ql_h[l] & 0x0f) | ((qh_h[l] & 0x03) << 4));
            let q1 = i64::from((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 0x03) << 4));
            let q2 = i64::from((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4));
            let q3 = i64::from((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4));
            raw_acc += i64::from(sc[sc_base + is] as i8) * q0 * i64::from(act.qs[x_base + l]);
            raw_acc +=
                i64::from(sc[sc_base + is + 2] as i8) * q1 * i64::from(act.qs[x_base + l + 32]);
            raw_acc +=
                i64::from(sc[sc_base + is + 4] as i8) * q2 * i64::from(act.qs[x_base + l + 64]);
            raw_acc +=
                i64::from(sc[sc_base + is + 6] as i8) * q3 * i64::from(act.qs[x_base + l + 96]);
        }
    }
    let mut bsum_sc = 0i64;
    for g in 0..16 {
        bsum_sc += i64::from(sc[g] as i8) * i64::from(act.bsums[g]);
    }
    let acc = raw_acc - 32 * bsum_sc;
    let scaled_f32 = (d_w * act.d) * (acc as f32);
    IntDotBlockResult {
        primary_acc: acc,
        min_acc: 0,
        scaled_f32,
    }
}

/// Pure-safe `i64` reference integer dot for one `Q2_K` block (84 bytes).
pub fn dot_int_ref_q2_k_block(w_blk: &[u8], act: &Q8_KActBlock) -> IntDotBlockResult {
    assert_eq!(w_blk.len(), 84);
    let sc = &w_blk[0..16];
    let qs = &w_blk[16..80];
    let d_w = f16_bits_to_f32_scalar(u16::from_le_bytes([w_blk[80], w_blk[81]]));
    let dmin_w = f16_bits_to_f32_scalar(u16::from_le_bytes([w_blk[82], w_blk[83]]));
    let mut pos_acc = 0i64;
    let mut min_acc = 0i64;
    for g in 0..16 {
        min_acc += i64::from(sc[g] >> 4) * i64::from(act.bsums[g]);
    }
    for half in 0..2 {
        let qh_slice = &qs[half * 32..(half + 1) * 32];
        let x_base = half * 128;
        let sc_base = half * 8;
        for plane in 0..4 {
            let shift = plane * 2;
            let mut d0 = 0i64;
            let mut d1 = 0i64;
            for i in 0..16 {
                let q0 = i64::from((qh_slice[i] >> shift) & 3);
                let q1 = i64::from((qh_slice[i + 16] >> shift) & 3);
                d0 += q0 * i64::from(act.qs[x_base + plane * 32 + i]);
                d1 += q1 * i64::from(act.qs[x_base + plane * 32 + 16 + i]);
            }
            pos_acc += i64::from(sc[sc_base + plane * 2] & 0x0f) * d0
                + i64::from(sc[sc_base + plane * 2 + 1] & 0x0f) * d1;
        }
    }
    let scaled_f32 = (d_w * act.d) * (pos_acc as f32) - (dmin_w * act.d) * (min_acc as f32);
    IntDotBlockResult {
        primary_acc: pos_acc,
        min_acc,
        scaled_f32,
    }
}

/// Pure-safe `i64` reference integer dot for one `Q3_K` block (110 bytes).
pub fn dot_int_ref_q3_k_block(w_blk: &[u8], act: &Q8_KActBlock) -> IntDotBlockResult {
    assert_eq!(w_blk.len(), 110);
    let hmask = &w_blk[0..32];
    let qs = &w_blk[32..96];
    let sc = &w_blk[96..108];
    let d_w = f16_bits_to_f32_scalar(u16::from_le_bytes([w_blk[108], w_blk[109]]));
    let mut raw_acc = 0i64;
    let mut bsum_sc = 0i64;
    for (g, &bsum) in act.bsums.iter().enumerate() {
        bsum_sc += q3_k_group_scale_i64(sc, g) * i64::from(bsum);
    }
    for half in 0..2 {
        let qs_h = &qs[half * 32..(half + 1) * 32];
        let x_base = half * 128;
        let g_base = half * 8;
        for plane in 0..4 {
            let shift = plane * 2;
            let hm_bit = 1u8 << (half * 4 + plane);
            let mut d0 = 0i64;
            let mut d1 = 0i64;
            for i in 0..16 {
                let q0 = i64::from(
                    ((qs_h[i] >> shift) & 3) + if (hmask[i] & hm_bit) != 0 { 4 } else { 0 },
                );
                let q1 = i64::from(
                    ((qs_h[i + 16] >> shift) & 3)
                        + if (hmask[i + 16] & hm_bit) != 0 { 4 } else { 0 },
                );
                d0 += q0 * i64::from(act.qs[x_base + plane * 32 + i]);
                d1 += q1 * i64::from(act.qs[x_base + plane * 32 + 16 + i]);
            }
            raw_acc += q3_k_group_scale_i64(sc, g_base + plane * 2) * d0
                + q3_k_group_scale_i64(sc, g_base + plane * 2 + 1) * d1;
        }
    }
    let acc = raw_acc - 4 * bsum_sc;
    let scaled_f32 = (d_w * act.d) * (acc as f32);
    IntDotBlockResult {
        primary_acc: acc,
        min_acc: 0,
        scaled_f32,
    }
}

/// Pure-safe `i64` scalar integer-dot `matvec` for legacy 32-element block encodings.
pub fn matvec_int_ref_q8_0_act(
    blk_bytes: usize,
    dot_blk: fn(&[u8], &Q8_0ActBlock) -> IntDotBlockResult,
    w_bytes: &[u8],
    act: &PackedQ8_0Activations,
    out: &mut [f32],
) {
    assert_eq!(act.rows(), 1, "matvec_int_ref_q8_0_act requires rows == 1");
    let bpr = act.blocks_per_row();
    let row_bytes = bpr * blk_bytes;
    assert_eq!(w_bytes.len(), out.len() * row_bytes);
    let act_row = act.row_blocks(0);
    for (r, dst) in out.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        let row_w = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        for (b, ab) in act_row.iter().enumerate() {
            sum += dot_blk(&row_w[b * blk_bytes..(b + 1) * blk_bytes], ab).scaled_f32;
        }
        *dst = sum;
    }
}

/// Pure-safe `i64` scalar integer-dot `matvec` for K-quant 256-element block encodings.
pub fn matvec_int_ref_q8_k_act(
    blk_bytes: usize,
    dot_blk: fn(&[u8], &Q8_KActBlock) -> IntDotBlockResult,
    w_bytes: &[u8],
    act: &PackedQ8KActivations,
    out: &mut [f32],
) {
    assert_eq!(act.rows(), 1, "matvec_int_ref_q8_k_act requires rows == 1");
    let bpr = act.blocks_per_row();
    let row_bytes = bpr * blk_bytes;
    assert_eq!(w_bytes.len(), out.len() * row_bytes);
    let act_row = act.row_blocks(0);
    for (r, dst) in out.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        let row_w = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        for (b, ab) in act_row.iter().enumerate() {
            sum += dot_blk(&row_w[b * blk_bytes..(b + 1) * blk_bytes], ab).scaled_f32;
        }
        *dst = sum;
    }
}
