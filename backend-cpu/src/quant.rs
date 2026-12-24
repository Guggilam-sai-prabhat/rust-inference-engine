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
use std::time::Instant;

/// Optional per-call telemetry returned by quantized kernels when profiling is active.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct QuantKernelMetrics {
    pub blocks_decoded: u64,
    pub decode_ns: u64,
    pub scratch_alloc_ns: u64,
    pub scratch_alloc_count: u64,
    pub scratch_alloc_bytes: u64,
}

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

/// Decode one packed row while timing every block decode call.
pub(crate) fn decode_row_timed(
    encoding: BlockEncoding,
    packed_row: &[u8],
    dst: &mut [f32],
) -> (u64, u64) {
    use BlockEncoding::*;
    match encoding {
        Q4_0 => decode_row_fixed_timed::<32, 18>(packed_row, dst, decode_q4_0_block),
        Q4_1 => decode_row_fixed_timed::<32, 20>(packed_row, dst, decode_q4_1_block),
        Q5_0 => decode_row_fixed_timed::<32, 22>(packed_row, dst, decode_q5_0_block),
        Q5_1 => decode_row_fixed_timed::<32, 24>(packed_row, dst, decode_q5_1_block),
        Q8_0 => decode_row_fixed_timed::<32, 34>(packed_row, dst, decode_q8_0_block),
        Q2_K => decode_row_fixed_timed::<256, 84>(packed_row, dst, decode_q2_k_block),
        Q3_K => decode_row_fixed_timed::<256, 110>(packed_row, dst, decode_q3_k_block),
        Q4_K => decode_row_fixed_timed::<256, 144>(packed_row, dst, decode_q4_k_block),
        Q5_K => decode_row_fixed_timed::<256, 176>(packed_row, dst, decode_q5_k_block),
        Q6_K => decode_row_fixed_timed::<256, 210>(packed_row, dst, decode_q6_k_block),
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

fn decode_row_fixed_timed<const B: usize, const S: usize>(
    packed_row: &[u8],
    dst: &mut [f32],
    decode: impl Fn(&[u8], &mut [f32; B]),
) -> (u64, u64) {
    let mut blocks = 0u64;
    let mut decode_ns = 0u64;
    for (block, dst_chunk) in packed_row.chunks_exact(S).zip(dst.chunks_exact_mut(B)) {
        let dst_arr: &mut [f32; B] = dst_chunk
            .try_into()
            .expect("chunk size equals compile-time block element count");
        let t0 = Instant::now();
        decode(block, dst_arr);
        decode_ns += t0.elapsed().as_nanos() as u64;
        blocks += 1;
    }
    (blocks, decode_ns)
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
    let _ = matvec_profiled(encoding, w_data, x, out, k, false)?;
    Ok(())
}

pub(crate) fn matvec_profiled(
    encoding: BlockEncoding,
    w_data: &[u8],
    x: &[f32],
    out: &mut [f32],
    k: usize,
    time_blocks: bool,
) -> Result<QuantKernelMetrics> {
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
    let blocks_decoded = (out.len() as u64) * ((k / encoding.block_elements()) as u64);

    if !time_blocks {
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
        return Ok(QuantKernelMetrics {
            blocks_decoded,
            ..QuantKernelMetrics::default()
        });
    }

    use BlockEncoding::*;
    let decode_ns = match encoding {
        Q4_0 => matvec_fixed_timed::<32, 18>(w_data, x, out, row_bytes, decode_q4_0_block),
        Q4_1 => matvec_fixed_timed::<32, 20>(w_data, x, out, row_bytes, decode_q4_1_block),
        Q5_0 => matvec_fixed_timed::<32, 22>(w_data, x, out, row_bytes, decode_q5_0_block),
        Q5_1 => matvec_fixed_timed::<32, 24>(w_data, x, out, row_bytes, decode_q5_1_block),
        Q8_0 => matvec_fixed_timed::<32, 34>(w_data, x, out, row_bytes, decode_q8_0_block),
        Q2_K => matvec_fixed_timed::<256, 84>(w_data, x, out, row_bytes, decode_q2_k_block),
        Q3_K => matvec_fixed_timed::<256, 110>(w_data, x, out, row_bytes, decode_q3_k_block),
        Q4_K => matvec_fixed_timed::<256, 144>(w_data, x, out, row_bytes, decode_q4_k_block),
        Q5_K => matvec_fixed_timed::<256, 176>(w_data, x, out, row_bytes, decode_q5_k_block),
        Q6_K => matvec_fixed_timed::<256, 210>(w_data, x, out, row_bytes, decode_q6_k_block),
    };
    Ok(QuantKernelMetrics {
        blocks_decoded,
        decode_ns,
        ..QuantKernelMetrics::default()
    })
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

fn matvec_fixed_timed<const B: usize, const S: usize>(
    w_data: &[u8],
    x: &[f32],
    out: &mut [f32],
    row_bytes: usize,
    decode: impl Fn(&[u8], &mut [f32; B]),
) -> u64 {
    let mut buf = [0.0f32; B];
    let mut decode_ns = 0u64;
    for (row_idx, slot) in out.iter_mut().enumerate() {
        let row = &w_data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
        let mut acc = 0.0f32;
        for (block, x_chunk) in row.chunks_exact(S).zip(x.chunks_exact(B)) {
            let t0 = Instant::now();
            decode(block, &mut buf);
            decode_ns += t0.elapsed().as_nanos() as u64;
            for (&w, &xv) in buf.iter().zip(x_chunk.iter()) {
                acc += w * xv;
            }
        }
        *slot = acc;
    }
    decode_ns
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
    let _ = matmul_profiled(encoding, w_data, x, out, m, n, k, false, false)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_profiled(
    encoding: BlockEncoding,
    w_data: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    time_scratch_alloc: bool,
    time_blocks: bool,
) -> Result<QuantKernelMetrics> {
    if m == 0 || n == 0 {
        return Ok(QuantKernelMetrics::default());
    }
    if m == 1 {
        return matvec_profiled(encoding, w_data, x, out, k, time_blocks);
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
    let blocks_decoded = (n as u64) * ((k / encoding.block_elements()) as u64);

    let (mut row_acc, scratch_alloc_ns) = if time_scratch_alloc {
        let t0 = Instant::now();
        let v = vec![0.0f32; m];
        (v, t0.elapsed().as_nanos() as u64)
    } else {
        (vec![0.0f32; m], 0)
    };
    let scratch_alloc_bytes = (m * std::mem::size_of::<f32>()) as u64;

    if !time_blocks {
        use BlockEncoding::*;
        match encoding {
            Q4_0 => matmul_fixed::<32, 18>(
                w_data,
                x,
                out,
                &mut row_acc,
                n,
                k,
                row_bytes,
                decode_q4_0_block,
            ),
            Q4_1 => matmul_fixed::<32, 20>(
                w_data,
                x,
                out,
                &mut row_acc,
                n,
                k,
                row_bytes,
                decode_q4_1_block,
            ),
            Q5_0 => matmul_fixed::<32, 22>(
                w_data,
                x,
                out,
                &mut row_acc,
                n,
                k,
                row_bytes,
                decode_q5_0_block,
            ),
            Q5_1 => matmul_fixed::<32, 24>(
                w_data,
                x,
                out,
                &mut row_acc,
                n,
                k,
                row_bytes,
                decode_q5_1_block,
            ),
            Q8_0 => matmul_fixed::<32, 34>(
                w_data,
                x,
                out,
                &mut row_acc,
                n,
                k,
                row_bytes,
                decode_q8_0_block,
            ),
            Q2_K => matmul_fixed::<256, 84>(
                w_data,
                x,
                out,
                &mut row_acc,
                n,
                k,
                row_bytes,
                decode_q2_k_block,
            ),
            Q3_K => matmul_fixed::<256, 110>(
                w_data,
                x,
                out,
                &mut row_acc,
                n,
                k,
                row_bytes,
                decode_q3_k_block,
            ),
            Q4_K => matmul_fixed::<256, 144>(
                w_data,
                x,
                out,
                &mut row_acc,
                n,
                k,
                row_bytes,
                decode_q4_k_block,
            ),
            Q5_K => matmul_fixed::<256, 176>(
                w_data,
                x,
                out,
                &mut row_acc,
                n,
                k,
                row_bytes,
                decode_q5_k_block,
            ),
            Q6_K => matmul_fixed::<256, 210>(
                w_data,
                x,
                out,
                &mut row_acc,
                n,
                k,
                row_bytes,
                decode_q6_k_block,
            ),
        }
        return Ok(QuantKernelMetrics {
            blocks_decoded,
            decode_ns: 0,
            scratch_alloc_ns,
            scratch_alloc_count: 1,
            scratch_alloc_bytes,
        });
    }

    use BlockEncoding::*;
    let decode_ns = match encoding {
        Q4_0 => matmul_fixed_timed::<32, 18>(
            w_data,
            x,
            out,
            &mut row_acc,
            n,
            k,
            row_bytes,
            decode_q4_0_block,
        ),
        Q4_1 => matmul_fixed_timed::<32, 20>(
            w_data,
            x,
            out,
            &mut row_acc,
            n,
            k,
            row_bytes,
            decode_q4_1_block,
        ),
        Q5_0 => matmul_fixed_timed::<32, 22>(
            w_data,
            x,
            out,
            &mut row_acc,
            n,
            k,
            row_bytes,
            decode_q5_0_block,
        ),
        Q5_1 => matmul_fixed_timed::<32, 24>(
            w_data,
            x,
            out,
            &mut row_acc,
            n,
            k,
            row_bytes,
            decode_q5_1_block,
        ),
        Q8_0 => matmul_fixed_timed::<32, 34>(
            w_data,
            x,
            out,
            &mut row_acc,
            n,
            k,
            row_bytes,
            decode_q8_0_block,
        ),
        Q2_K => matmul_fixed_timed::<256, 84>(
            w_data,
            x,
            out,
            &mut row_acc,
            n,
            k,
            row_bytes,
            decode_q2_k_block,
        ),
        Q3_K => matmul_fixed_timed::<256, 110>(
            w_data,
            x,
            out,
            &mut row_acc,
            n,
            k,
            row_bytes,
            decode_q3_k_block,
        ),
        Q4_K => matmul_fixed_timed::<256, 144>(
            w_data,
            x,
            out,
            &mut row_acc,
            n,
            k,
            row_bytes,
            decode_q4_k_block,
        ),
        Q5_K => matmul_fixed_timed::<256, 176>(
            w_data,
            x,
            out,
            &mut row_acc,
            n,
            k,
            row_bytes,
            decode_q5_k_block,
        ),
        Q6_K => matmul_fixed_timed::<256, 210>(
            w_data,
            x,
            out,
            &mut row_acc,
            n,
            k,
            row_bytes,
            decode_q6_k_block,
        ),
    };
    Ok(QuantKernelMetrics {
        blocks_decoded,
        decode_ns,
        scratch_alloc_ns,
        scratch_alloc_count: 1,
        scratch_alloc_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
fn matmul_fixed<const B: usize, const S: usize>(
    w_data: &[u8],
    x: &[f32],
    out: &mut [f32],
    row_acc: &mut [f32],
    n: usize,
    k: usize,
    row_bytes: usize,
    decode: impl Fn(&[u8], &mut [f32; B]),
) {
    let mut buf = [0.0f32; B];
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

#[allow(clippy::too_many_arguments)]
fn matmul_fixed_timed<const B: usize, const S: usize>(
    w_data: &[u8],
    x: &[f32],
    out: &mut [f32],
    row_acc: &mut [f32],
    n: usize,
    k: usize,
    row_bytes: usize,
    decode: impl Fn(&[u8], &mut [f32; B]),
) -> u64 {
    let mut buf = [0.0f32; B];
    let mut decode_ns = 0u64;
    for row_idx in 0..n {
        row_acc.fill(0.0);
        let row = &w_data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
        for (blk_idx, block) in row.chunks_exact(S).enumerate() {
            let t0 = Instant::now();
            decode(block, &mut buf);
            decode_ns += t0.elapsed().as_nanos() as u64;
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
    decode_ns
}
