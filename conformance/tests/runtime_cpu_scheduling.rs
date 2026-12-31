//! Runtime Milestone 5E.1 conformance suite: dynamic CPU workload scheduling,
//! cost-weighted grouped projection balancing, uneven dimensions, mixed dense
//! and quantized encodings, QKV biases, MoE expert workload imbalance, worker
//! error/cancellation recovery, and single- vs multi-thread bit-exactness.
#![forbid(unsafe_code)]

use engine_backend::{Backend, BatchLinearOp, BlockEncoding, LinearProjection, WeightEncoding};
use engine_backend_cpu::{
    choose_grouped_strategy, estimate_row_compute_cost, CpuBackend, CpuBackendConfig,
    CpuExecutionMode, CpuReferenceBackend, CpuTensor, CpuThreadPool, GroupedScheduleStrategy,
    SimdTier, ThreadCount,
};
use engine_tensor::{BlockFieldType, DType};

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    if exp < -14 {
        sign
    } else if exp > 15 {
        sign | 0x7bff
    } else {
        sign | (((exp + 15) as u16) << 10) | ((frac >> 13) as u16)
    }
}

fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let mut x = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add((i as u64).wrapping_mul(1442695040888963407))
                .wrapping_add(17);
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51afd7ed558ccd);
            x ^= x >> 33;
            (((x >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 2.0 * scale
        })
        .collect()
}

fn make_dense_bytes(dtype: DType, vals: &[f32]) -> Vec<u8> {
    match dtype {
        DType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        DType::BF16 => vals
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        DType::F16 => vals
            .iter()
            .flat_map(|v| f32_to_f16_bits(*v).to_le_bytes())
            .collect(),
        other => panic!("unsupported dense dtype {other}"),
    }
}

fn make_packed_bytes(enc: BlockEncoding, shape: &[usize], seed: u64) -> Vec<u8> {
    let spec = enc.spec();
    let total = enc.checked_payload_bytes(shape).unwrap();
    let blocks = total / spec.bytes;
    let mut out = vec![0u8; total];
    let scale = f32_to_f16_bits(0.03125).to_le_bytes();
    let mut s = seed ^ u64::from(enc.id());
    for b in 0..blocks {
        let blk = &mut out[b * spec.bytes..(b + 1) * spec.bytes];
        for byte in blk.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *byte = (s >> 56) as u8;
        }
        for f in spec.fields {
            if f.field_type == BlockFieldType::F16 {
                for i in 0..f.count {
                    let off = f.offset + i * 2;
                    blk[off..off + 2].copy_from_slice(&scale);
                }
            }
        }
    }
    out
}

#[test]
fn cost_aware_strategy_selects_serial_independent_and_grouped_dynamically() {
    // Tiny workload must choose DirectSerial (avoids dispatch overhead).
    let tiny = [
        (WeightEncoding::Dense(DType::F32), 8usize),
        (WeightEncoding::Dense(DType::F32), 8usize),
    ];
    assert_eq!(
        choose_grouped_strategy(&tiny, 1, 64, 4, SimdTier::X86Avx2FmaF16c, false, true),
        GroupedScheduleStrategy::DirectSerial
    );

    // Mixed QKV-style workload on 4T chooses GroupedDynamic.
    let qkv = [
        (WeightEncoding::Block(BlockEncoding::Q5_0), 896usize),
        (WeightEncoding::Block(BlockEncoding::Q5_0), 128usize),
        (WeightEncoding::Block(BlockEncoding::Q6_K), 128usize),
    ];
    assert_eq!(
        choose_grouped_strategy(&qkv, 1, 896, 4, SimdTier::X86Avx2FmaF16c, false, true),
        GroupedScheduleStrategy::GroupedDynamic
    );
    // When grouped is explicitly disabled, chooses IndependentParallel.
    assert_eq!(
        choose_grouped_strategy(&qkv, 1, 896, 4, SimdTier::X86Avx2FmaF16c, false, false),
        GroupedScheduleStrategy::IndependentParallel
    );
    // Multiple vocab-scale projections in decode prefer IndependentParallel.
    let vocab_pair = [
        (WeightEncoding::Block(BlockEncoding::Q8_0), 32_768usize),
        (WeightEncoding::Block(BlockEncoding::Q8_0), 32_768usize),
    ];
    assert_eq!(
        choose_grouped_strategy(
            &vocab_pair,
            1,
            512,
            4,
            SimdTier::X86Avx2FmaF16c,
            false,
            true
        ),
        GroupedScheduleStrategy::IndependentParallel
    );

    // Bit-unpacked encodings must have higher estimated row cost than dense BF16 under ExactFp32Simd.
    let cost_bf16 = estimate_row_compute_cost(
        WeightEncoding::Dense(DType::BF16),
        1536,
        1,
        SimdTier::X86Avx2FmaF16c,
        false,
    );
    let cost_q5_0 = estimate_row_compute_cost(
        WeightEncoding::Block(BlockEncoding::Q5_0),
        1536,
        1,
        SimdTier::X86Avx2FmaF16c,
        false,
    );
    assert!(cost_q5_0 > cost_bf16);
}

#[test]
fn grouped_mixed_encodings_uneven_dims_and_biases_are_bit_exact_across_threads() {
    let k = 512usize;
    // Intentionally non-divisible, uneven projection widths with mixed encodings & optional biases!
    let specs: &[(WeightEncoding, usize, bool)] = &[
        (WeightEncoding::Block(BlockEncoding::Q4_K), 333, true),
        (WeightEncoding::Block(BlockEncoding::Q5_0), 67, true),
        (WeightEncoding::Block(BlockEncoding::Q6_K), 129, false),
        (WeightEncoding::Dense(DType::BF16), 95, true),
        (WeightEncoding::Block(BlockEncoding::Q8_0), 19, false),
    ];

    for m in [1usize, 7, 19] {
        let x_data = det_f32(m * k, 9001 + m as u64, 0.5);
        let x = CpuTensor::from_vec(vec![m, k], x_data).unwrap();

        let ref_backend = CpuReferenceBackend::new();
        let mut ref_outs = Vec::new();
        let mut raw_weights = Vec::new();
        let mut raw_biases = Vec::new();
        for (idx, &(enc, n, has_bias)) in specs.iter().enumerate() {
            let bytes = match enc {
                WeightEncoding::Dense(dt) => {
                    make_dense_bytes(dt, &det_f32(n * k, 100 + idx as u64, 0.25))
                }
                WeightEncoding::Block(be) => make_packed_bytes(be, &[n, k], 200 + idx as u64),
            };
            let w_ref = ref_backend
                .upload_weight(enc, vec![n, k], bytes.clone())
                .unwrap();
            let bias_bytes =
                has_bias.then(|| make_dense_bytes(DType::F32, &det_f32(n, 300 + idx as u64, 0.4)));
            let b_ref = bias_bytes.as_ref().map(|bb| {
                ref_backend
                    .upload_dense_weight(DType::F32, vec![n], bb.clone())
                    .unwrap()
            });
            ref_outs.push(ref_backend.linear(&x, &w_ref, b_ref.as_ref()).unwrap());
            raw_weights.push((enc, n, bytes));
            raw_biases.push(bias_bytes);
        }

        let mut baseline_1t: Option<Vec<Vec<f32>>> = None;
        for (threads, grouped) in [(1, true), (2, true), (4, true), (8, true), (4, false)] {
            let cfg = CpuBackendConfig::default()
                .with_mode(CpuExecutionMode::Optimized)
                .with_thread_count(ThreadCount::Fixed(threads))
                .with_grouped_projections(grouped);
            let backend = CpuBackend::with_config(cfg);

            let weights: Vec<_> = raw_weights
                .iter()
                .map(|(enc, n, bytes)| {
                    backend
                        .upload_weight(*enc, vec![*n, k], bytes.clone())
                        .unwrap()
                })
                .collect();
            let biases: Vec<_> = raw_biases
                .iter()
                .zip(raw_weights.iter())
                .map(|(bb, (_, n, _))| {
                    bb.as_ref().map(|b| {
                        backend
                            .upload_dense_weight(DType::F32, vec![*n], b.clone())
                            .unwrap()
                    })
                })
                .collect();
            let projs: Vec<_> = weights
                .iter()
                .zip(biases.iter())
                .map(|(w, b)| LinearProjection::new(w, b.as_ref()))
                .collect();

            let outs = backend.linear_grouped(&x, &projs).unwrap();
            assert_eq!(outs.len(), specs.len());
            let vecs: Vec<Vec<f32>> = outs.iter().map(|t| t.as_slice().to_vec()).collect();

            // Check parity vs ScalarReference (scale-aware FP32 FMA vs scalar accumulation bound).
            for (p_idx, (actual, expected)) in vecs.iter().zip(ref_outs.iter()).enumerate() {
                assert_eq!(actual.len(), expected.as_slice().len());
                let max_mag = expected
                    .as_slice()
                    .iter()
                    .map(|v| v.abs())
                    .fold(1.0f32, f32::max);
                let max_err = actual
                    .iter()
                    .zip(expected.as_slice().iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let tol = 1e-4f32.max(max_mag * 1e-5);
                assert!(
                    max_err <= tol,
                    "m={m} proj={p_idx} threads={threads} grouped={grouped} max_err={max_err} max_mag={max_mag} tol={tol}"
                );
            }

            // Bit-exact across all thread counts AND grouped vs ungrouped!
            if let Some(ref base) = baseline_1t {
                assert_eq!(
                    vecs, *base,
                    "m={m} threads={threads} grouped={grouped} must be bit-exact vs 1T"
                );
            } else {
                baseline_1t = Some(vecs);
            }
        }
    }
}

#[test]
fn linear_batch_handles_imbalanced_moe_expert_workloads_bit_identically() {
    // Simulate severe MoE expert workload imbalance: 6 selected experts with
    // vastly different token batch sizes (1, 17, 2, 1, 9, 3) and mixed encodings.
    let k = 256usize;
    let expert_specs: &[(usize, usize, WeightEncoding)] = &[
        (1, 256, WeightEncoding::Block(BlockEncoding::Q4_K)),
        (17, 256, WeightEncoding::Block(BlockEncoding::Q4_K)),
        (2, 256, WeightEncoding::Block(BlockEncoding::Q6_K)),
        (1, 256, WeightEncoding::Block(BlockEncoding::Q8_0)),
        (9, 256, WeightEncoding::Block(BlockEncoding::Q5_0)),
        (3, 256, WeightEncoding::Dense(DType::F16)),
    ];

    let inputs: Vec<CpuTensor> = expert_specs
        .iter()
        .enumerate()
        .map(|(i, &(m, _, _))| {
            CpuTensor::from_vec(vec![m, k], det_f32(m * k, 500 + i as u64, 0.5)).unwrap()
        })
        .collect();
    let raw_w: Vec<(WeightEncoding, usize, Vec<u8>)> = expert_specs
        .iter()
        .enumerate()
        .map(|(i, &(_, n, enc))| {
            let bytes = match enc {
                WeightEncoding::Dense(dt) => {
                    make_dense_bytes(dt, &det_f32(n * k, 700 + i as u64, 0.25))
                }
                WeightEncoding::Block(be) => make_packed_bytes(be, &[n, k], 700 + i as u64),
            };
            (enc, n, bytes)
        })
        .collect();

    let mut base_1t: Option<Vec<Vec<f32>>> = None;
    for threads in [1usize, 2, 4, 8] {
        let backend = CpuBackend::with_config(
            CpuBackendConfig::default()
                .with_mode(CpuExecutionMode::Optimized)
                .with_thread_count(ThreadCount::Fixed(threads)),
        );
        let weights: Vec<_> = raw_w
            .iter()
            .map(|(enc, n, bytes)| {
                backend
                    .upload_weight(*enc, vec![*n, k], bytes.clone())
                    .unwrap()
            })
            .collect();
        let ops: Vec<_> = inputs
            .iter()
            .zip(weights.iter())
            .map(|(inp, w)| BatchLinearOp::new(inp, w, None))
            .collect();

        // Repeated execution to verify scratch reuse and determinism.
        let out_a = backend.linear_batch(&ops).unwrap();
        let out_b = backend.linear_batch(&ops).unwrap();
        let vecs_a: Vec<Vec<f32>> = out_a.iter().map(|t| t.as_slice().to_vec()).collect();
        let vecs_b: Vec<Vec<f32>> = out_b.iter().map(|t| t.as_slice().to_vec()).collect();
        assert_eq!(
            vecs_a, vecs_b,
            "repeated linear_batch must be bit-identical"
        );

        // Compare against sequential individual `linear` on the same backend.
        let seq: Vec<Vec<f32>> = ops
            .iter()
            .map(|op| {
                backend
                    .linear(op.input, op.weight, op.bias)
                    .unwrap()
                    .as_slice()
                    .to_vec()
            })
            .collect();
        assert_eq!(
            vecs_a, seq,
            "linear_batch ({threads}T) must match sequential linear bit-for-bit"
        );

        if let Some(ref base) = base_1t {
            assert_eq!(
                vecs_a, *base,
                "linear_batch must be bit-exact 1T vs {threads}T"
            );
        } else {
            base_1t = Some(vecs_a);
        }
    }
}

#[test]
fn large_vocab_projection_and_worker_error_cancellation_recover_cleanly() {
    // Large vocab-scale projection (`N = 16,389`, intentionally non-divisible by 16/64)
    let k = 256usize;
    let vocab = 16_389usize;
    let w_bytes = make_packed_bytes(BlockEncoding::Q8_0, &[vocab, k], 4242);
    let x = CpuTensor::from_vec(vec![1, k], det_f32(k, 4243, 0.4)).unwrap();

    let b1 = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_thread_count(ThreadCount::Fixed(1)),
    );
    let b4 = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_thread_count(ThreadCount::Fixed(4)),
    );
    let w1 = b1
        .upload_quantized_weight(BlockEncoding::Q8_0, vec![vocab, k], w_bytes.clone())
        .unwrap();
    let w4 = b4
        .upload_quantized_weight(BlockEncoding::Q8_0, vec![vocab, k], w_bytes)
        .unwrap();
    let y1 = b1.matvec(&x, &w1).unwrap();
    let y4 = b4.matvec(&x, &w4).unwrap();
    assert_eq!(
        y1.as_slice(),
        y4.as_slice(),
        "vocab matvec 1T vs 4T must be bit-exact"
    );

    // Atomic validation failure in linear_grouped / linear_batch leaves backend healthy.
    let bad_w = b4
        .upload_dense_weight(DType::F32, vec![16, 128], vec![0u8; 16 * 128 * 4])
        .unwrap();
    assert!(b4
        .linear_grouped(
            &x,
            &[
                LinearProjection::new(&w4, None),
                LinearProjection::new(&bad_w, None)
            ]
        )
        .is_err());
    assert!(b4
        .linear_batch(&[
            BatchLinearOp::new(&x, &w4, None),
            BatchLinearOp::new(&x, &bad_w, None)
        ])
        .is_err());
    // Subsequent valid call succeeds identically.
    let y4_after = b4.matvec(&x, &w4).unwrap();
    assert_eq!(y4.as_slice(), y4_after.as_slice());

    // Thread-pool imbalance telemetry records valid samples when measure_sync is true.
    let pool = CpuThreadPool::try_new(4).unwrap();
    let mut unit = ();
    let _ = pool
        .execute_split(
            4,
            true,
            &mut unit,
            |_, _, _| Ok(()),
            |_, _, _| Ok(()),
            |_, _, _, _| Ok(()),
        )
        .unwrap();
    let stats = pool.stats();
    assert_eq!(stats.imbalance_samples, 1);
    assert!(stats.worker_imbalance_ratio() >= 0.0 && stats.worker_imbalance_ratio() <= 1.0);
}
