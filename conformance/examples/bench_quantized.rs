//! Milestone 4 quantized microbenchmark harness: block decoding overhead and
//! dense vs quantized matvec/matmul latency across all 10 RIF 1.1 encodings.

use engine_backend::{Backend, BlockEncoding};
use engine_backend_cpu::{CpuReferenceBackend, CpuTensor};
use engine_tensor::{decode_block_validated, BlockFieldType, DType};
use std::hint::black_box;
use std::time::Instant;

fn make_packed(encoding: BlockEncoding, num_blocks: usize) -> Vec<u8> {
    let spec = encoding.spec();
    let mut out = vec![0u8; num_blocks * spec.bytes];
    let mut s = 0x1234_5678_9abc_def0u64 ^ u64::from(encoding.id());
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        s ^ (s >> 29)
    };
    for blk in 0..num_blocks {
        let slice = &mut out[blk * spec.bytes..(blk + 1) * spec.bytes];
        for b in slice.iter_mut() {
            *b = (next() & 0xff) as u8;
        }
        for field in spec.fields {
            if field.field_type == BlockFieldType::F16 {
                // Finite scale 0.03125 (0x2800)
                slice[field.offset..field.offset + 2].copy_from_slice(&0x2800u16.to_le_bytes());
            }
        }
    }
    out
}

fn make_dense(dtype: DType, count: usize) -> Vec<u8> {
    match dtype {
        DType::F32 => (0..count)
            .flat_map(|i| (((i % 17) as f32 - 8.0) * 0.03125).to_le_bytes())
            .collect(),
        DType::F16 => (0..count).flat_map(|_| 0x2800u16.to_le_bytes()).collect(),
        DType::BF16 => (0..count).flat_map(|_| 0x3d00u16.to_le_bytes()).collect(),
        _ => unreachable!(),
    }
}

fn main() {
    println!("=== Pure Block Decoding Overhead (single-threaded scalar) ===");
    println!(
        "{:<6} {:>6} {:>6} {:>10} {:>12} {:>12}",
        "Enc", "B", "S(B)", "ns/block", "Melem/s", "Packed MB/s"
    );
    let mut buf = [0.0f32; 256];
    for enc in BlockEncoding::ALL {
        let spec = enc.spec();
        // ~4M elements per encoding so timings are clean and stable.
        let total_elems = 4 * 1024 * 1024;
        let num_blocks = total_elems / spec.elements;
        let packed = make_packed(enc, num_blocks);
        // Warmup
        for block in packed.chunks_exact(spec.bytes).take(64) {
            decode_block_validated(enc, block, &mut buf[..spec.elements]);
            black_box(&buf[..spec.elements]);
        }
        let iters = 3usize;
        let mut best_ns = f64::INFINITY;
        for _ in 0..iters {
            let t0 = Instant::now();
            for block in packed.chunks_exact(spec.bytes) {
                decode_block_validated(enc, block, &mut buf[..spec.elements]);
                black_box(buf[0]);
            }
            let elapsed_ns = t0.elapsed().as_secs_f64() * 1e9;
            best_ns = best_ns.min(elapsed_ns);
        }
        let ns_per_block = best_ns / (num_blocks as f64);
        let melem_s = (total_elems as f64) / (best_ns * 1e-3);
        let mb_s = (packed.len() as f64) / (best_ns * 1e-3);
        println!(
            "{:<6} {:>6} {:>6} {:>10.1} {:>12.1} {:>12.1}",
            enc.name(),
            spec.elements,
            spec.bytes,
            ns_per_block,
            melem_s,
            mb_s
        );
    }

    println!();
    println!("=== Operator Latency: [N=512, K=1536] matvec (M=1) and matmul (M=32) ===");
    println!(
        "{:<6} {:>10} {:>12} {:>12} {:>12} {:>12}",
        "Enc", "Bytes", "matvec ms", "decode %*", "matmul32 ms", "ms/tok(m32)"
    );
    let backend = CpuReferenceBackend::new();
    let n = 512usize;
    let k = 1536usize; // Divisible by both 32 and 256 (matches SmolLM2-135M intermediate_size)
    let x1 = CpuTensor::from_vec(
        vec![1, k],
        (0..k).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect(),
    )
    .unwrap();
    let x32 = CpuTensor::from_vec(
        vec![32, k],
        (0..32 * k)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect(),
    )
    .unwrap();

    // Dense baselines first
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let bytes = make_dense(dtype, n * k);
        let byte_len = bytes.len();
        let w = backend
            .upload_dense_weight(dtype, vec![n, k], bytes)
            .unwrap();
        let _ = black_box(backend.matvec(&x1, &w).unwrap());
        let mv_iters = 20;
        let t0 = Instant::now();
        for _ in 0..mv_iters {
            black_box(backend.matvec(&x1, &w).unwrap());
        }
        let mv_ms = t0.elapsed().as_secs_f64() * 1000.0 / (mv_iters as f64);

        let _ = black_box(backend.matmul(&x32, &w).unwrap());
        let mm_iters = 5;
        let t1 = Instant::now();
        for _ in 0..mm_iters {
            black_box(backend.matmul(&x32, &w).unwrap());
        }
        let mm_ms = t1.elapsed().as_secs_f64() * 1000.0 / (mm_iters as f64);
        println!(
            "{:<6} {:>10} {:>12.3} {:>12} {:>12.3} {:>12.3}",
            dtype.as_str(),
            byte_len,
            mv_ms,
            "-",
            mm_ms,
            mm_ms / 32.0
        );
    }

    // All 10 quantized encodings
    for enc in BlockEncoding::ALL {
        let spec = enc.spec();
        let num_blocks = (n * k) / spec.elements;
        let packed = make_packed(enc, num_blocks);
        let byte_len = packed.len();

        // Measure pure decode time of the exact same matrix
        let dec_iters = 20;
        let t_dec = Instant::now();
        for _ in 0..dec_iters {
            for block in packed.chunks_exact(spec.bytes) {
                decode_block_validated(enc, block, &mut buf[..spec.elements]);
                black_box(buf[0]);
            }
        }
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0 / (dec_iters as f64);

        let w = backend
            .upload_quantized_weight(enc, vec![n, k], packed)
            .unwrap();
        let _ = black_box(backend.matvec(&x1, &w).unwrap());
        let mv_iters = 20;
        let t0 = Instant::now();
        for _ in 0..mv_iters {
            black_box(backend.matvec(&x1, &w).unwrap());
        }
        let mv_ms = t0.elapsed().as_secs_f64() * 1000.0 / (mv_iters as f64);

        let _ = black_box(backend.matmul(&x32, &w).unwrap());
        let mm_iters = 5;
        let t1 = Instant::now();
        for _ in 0..mm_iters {
            black_box(backend.matmul(&x32, &w).unwrap());
        }
        let mm_ms = t1.elapsed().as_secs_f64() * 1000.0 / (mm_iters as f64);
        let decode_pct = (dec_ms / mv_ms) * 100.0;
        println!(
            "{:<6} {:>10} {:>12.3} {:>11.1}% {:>12.3} {:>12.3}",
            enc.name(),
            byte_len,
            mv_ms,
            decode_pct,
            mm_ms,
            mm_ms / 32.0
        );
    }
    println!("* decode % = standalone matrix block-decode time / matvec time (for M=1).");
}
