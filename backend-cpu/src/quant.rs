//! Scalar FP32 reference kernels over packed RIF 1.1 block-quantized weights.
//!
//! Every kernel keeps weights in their canonical packed byte representation and
//! decodes at most one block (`32` or `256` FP32 values, <= 1 KiB) on the stack
//! at a time using the exact RIF 1.1 reference reconstruction semantics from
//! `engine_tensor::quant`. No full-tensor dequantization ever occurs.

use engine_backend::{BackendError, Result};
use engine_tensor::quant::{
    decode_q2_k_block, decode_q3_k_block, decode_q4_0_block, decode_q4_1_block, decode_q4_k_block,
    decode_q5_0_block, decode_q5_1_block, decode_q5_k_block, decode_q6_k_block, decode_q8_0_block,
};
use engine_tensor::BlockEncoding;

/// Decode one complete packed row of length `dst.len()` elements directly into
/// caller-owned `dst` (used by quantized `embedding_lookup`).
pub(crate) fn decode_row(encoding: BlockEncoding, packed_row: &[u8], dst: &mut [f32]) {
    use BlockEncoding::*;
    match encoding {
        Q4_0 => decode_row_fixed::<32, 18>(packed_row, dst, decode_q4_0_block),
        Q4_1 => decode_row_fixed::<32, 20>(packed_row, dst, decode_q4_1_block),
        Q5_0 => decode_row_fixed::<32, 22>(packed_row, dst, decode_q5_0_block),
        Q5_1 => decode_row_fixed::<32, 24>(packed_row, dst, decode_q5_1_block),
        Q8_0 => decode_row_fixed::<32, 34>(packed_row, dst, decode_q8_0_block),
        Q2_K => decode_row_fixed::<256, 84>(packed_row, dst, decode_q2_k_block),
        Q3_K => decode_row_fixed::<256, 110>(packed_row, dst, decode_q3_k_block),
        Q4_K => decode_row_fixed::<256, 144>(packed_row, dst, decode_q4_k_block),
        Q5_K => decode_row_fixed::<256, 176>(packed_row, dst, decode_q5_k_block),
        Q6_K => decode_row_fixed::<256, 210>(packed_row, dst, decode_q6_k_block),
    }
}

fn decode_row_fixed<const B: usize, const S: usize>(
    packed_row: &[u8],
    dst: &mut [f32],
    decode: impl Fn(&[u8], &mut [f32; B]),
) {
    for (block, dst_chunk) in packed_row.chunks_exact(S).zip(dst.chunks_exact_mut(B)) {
        let dst_arr: &mut [f32; B] = dst_chunk
            .try_into()
            .expect("chunk size equals compile-time block element count");
        decode(block, dst_arr);
    }
}

/// Scalar quantized matrix-vector product: `x` (`[k]`) times `W^T` (`[n, k]`) -> `out` (`[n]`).
///
/// Decodes one block at a time into a fixed stack buffer (`[f32; 32]` or `[f32; 256]`)
/// and accumulates in strictly increasing column order `0..k` using binary32 arithmetic,
/// matching an independently decoded FP32 `matvec` bit-for-bit.
pub(crate) fn matvec(
    encoding: BlockEncoding,
    w_data: &[u8],
    x: &[f32],
    out: &mut [f32],
    k: usize,
) -> Result<()> {
    let row_bytes = encoding
        .checked_row_bytes(k)
        .ok_or_else(|| BackendError::ShapeMismatch {
            op: "matvec",
            message: format!(
                "weight inner dimension {k} is not a valid multiple of {} block size {}",
                encoding.name(),
                encoding.block_elements()
            ),
        })?;

    use BlockEncoding::*;
    match encoding {
        Q4_0 => matvec_fixed::<32, 18>(w_data, x, out, row_bytes, decode_q4_0_block),
        Q4_1 => matvec_fixed::<32, 20>(w_data, x, out, row_bytes, decode_q4_1_block),
        Q5_0 => matvec_fixed::<32, 22>(w_data, x, out, row_bytes, decode_q5_0_block),
        Q5_1 => matvec_fixed::<32, 24>(w_data, x, out, row_bytes, decode_q5_1_block),
        Q8_0 => matvec_fixed::<32, 34>(w_data, x, out, row_bytes, decode_q8_0_block),
        Q2_K => matvec_fixed::<256, 84>(w_data, x, out, row_bytes, decode_q2_k_block),
        Q3_K => matvec_fixed::<256, 110>(w_data, x, out, row_bytes, decode_q3_k_block),
        Q4_K => matvec_fixed::<256, 144>(w_data, x, out, row_bytes, decode_q4_k_block),
        Q5_K => matvec_fixed::<256, 176>(w_data, x, out, row_bytes, decode_q5_k_block),
        Q6_K => matvec_fixed::<256, 210>(w_data, x, out, row_bytes, decode_q6_k_block),
    }
    Ok(())
}

fn matvec_fixed<const B: usize, const S: usize>(
    w_data: &[u8],
    x: &[f32],
    out: &mut [f32],
    row_bytes: usize,
    decode: impl Fn(&[u8], &mut [f32; B]),
) {
    let mut buf = [0.0f32; B];
    for (row_idx, slot) in out.iter_mut().enumerate() {
        let row = &w_data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
        let mut acc = 0.0f32;
        for (block, x_chunk) in row.chunks_exact(S).zip(x.chunks_exact(B)) {
            decode(block, &mut buf);
            for (&w, &xv) in buf.iter().zip(x_chunk.iter()) {
                acc += w * xv;
            }
        }
        *slot = acc;
    }
}

/// Scalar quantized matrix-matrix product: `x` (`[m, k]`) times `W^T` (`[n, k]`) -> `out` (`[m, n]`).
///
/// Decodes each packed weight block once into a bounded stack buffer (`[f32; 32]` or
/// `[f32; 256]`) and reuses that decoded block across all `m` input rows while keeping
/// a tiny per-row accumulator slice `[f32; m]`. Each `(t, row_idx)` accumulates strictly
/// in column order `0..k`, matching an independently decoded FP32 `matmul` bit-for-bit.
pub(crate) fn matmul(
    encoding: BlockEncoding,
    w_data: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    if m == 1 {
        return matvec(encoding, w_data, x, out, k);
    }
    let row_bytes = encoding
        .checked_row_bytes(k)
        .ok_or_else(|| BackendError::ShapeMismatch {
            op: "matmul",
            message: format!(
                "weight inner dimension {k} is not a valid multiple of {} block size {}",
                encoding.name(),
                encoding.block_elements()
            ),
        })?;

    use BlockEncoding::*;
    match encoding {
        Q4_0 => matmul_fixed::<32, 18>(w_data, x, out, m, n, k, row_bytes, decode_q4_0_block),
        Q4_1 => matmul_fixed::<32, 20>(w_data, x, out, m, n, k, row_bytes, decode_q4_1_block),
        Q5_0 => matmul_fixed::<32, 22>(w_data, x, out, m, n, k, row_bytes, decode_q5_0_block),
        Q5_1 => matmul_fixed::<32, 24>(w_data, x, out, m, n, k, row_bytes, decode_q5_1_block),
        Q8_0 => matmul_fixed::<32, 34>(w_data, x, out, m, n, k, row_bytes, decode_q8_0_block),
        Q2_K => matmul_fixed::<256, 84>(w_data, x, out, m, n, k, row_bytes, decode_q2_k_block),
        Q3_K => matmul_fixed::<256, 110>(w_data, x, out, m, n, k, row_bytes, decode_q3_k_block),
        Q4_K => matmul_fixed::<256, 144>(w_data, x, out, m, n, k, row_bytes, decode_q4_k_block),
        Q5_K => matmul_fixed::<256, 176>(w_data, x, out, m, n, k, row_bytes, decode_q5_k_block),
        Q6_K => matmul_fixed::<256, 210>(w_data, x, out, m, n, k, row_bytes, decode_q6_k_block),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn matmul_fixed<const B: usize, const S: usize>(
    w_data: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    row_bytes: usize,
    decode: impl Fn(&[u8], &mut [f32; B]),
) {
    let mut buf = [0.0f32; B];
    let mut row_acc = vec![0.0f32; m];
    for row_idx in 0..n {
        row_acc.fill(0.0);
        let row = &w_data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
        for (blk_idx, block) in row.chunks_exact(S).enumerate() {
            decode(block, &mut buf);
            let col_start = blk_idx * B;
            for (t, acc) in row_acc.iter_mut().enumerate() {
                let x_chunk = &x[t * k + col_start..t * k + col_start + B];
                let mut sum = *acc;
                for (&w, &xv) in buf.iter().zip(x_chunk.iter()) {
                    sum += w * xv;
                }
                *acc = sum;
            }
        }
        for (t, &acc) in row_acc.iter().enumerate() {
            out[t * n + row_idx] = acc;
        }
    }
}
