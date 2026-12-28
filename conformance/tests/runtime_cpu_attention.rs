//! Runtime Milestone 5D conformance tests: SIMD transformer elementwise kernels,
//! CPU-private head-major KV cache, native SIMD & tiled online softmax GQA
//! attention, and grouped independent linear projections.
//!
//! Verifies:
//! - SIMD RMSNorm (2D & Dhir 3D per-head, F32/F16/BF16), SwiGLU (including
//!   extreme/boundary/exceptional floats), split-half RoPE (with bounded lazy
//!   trig table cache and out-of-cache fallback), and residual add vs scalar
//!   reference across odd/unaligned shapes, scalar fallback, and 1/2/4/8 threads.
//! - MHA, GQA, and MQA attention across single-token decode, multi-token
//!   prefill, chunked/nonzero `start_pos`, short & long contexts, causal masking,
//!   large score ranges, `SimdStandard` vs `SimdTiled` across tiles `16/32/64/128`
//!   and irregular tile boundaries, and bit-exact 1/2/4/8-thread determinism.
//! - Head-major vs token-major KV cache payload parity, memory accounting,
//!   multi-step bounded capacity growth, budget/overflow rejections, reset,
//!   sequence isolation, and atomic rollback after mid-layer fault injection.
//! - Grouped Q/K/V and Gate/Up linear projections (all 3 dense dtypes, all 10
//!   RIF 1.1 block encodings, unequal/unaligned widths, optional biases, atomic
//!   error propagation, bounded scratch, sequential fallback, nested fallback,
//!   and bit-exact 1/2/4/8T parity vs independent execution).
//! - Full-model `LlamaV1`, `LlamaV2`, and `DhirV1` dense & mixed-quantized
//!   (tied & untied) cached/uncached parity, greedy & seeded stochastic parity,
//!   and thread-count bit-exact invariance.
#![forbid(unsafe_code)]

use engine_backend::{
    Backend, BackendError, BlockEncoding, ExecutionCapabilities, KvCache, KvCacheConfig,
    KvCacheError, KvCacheSpec, LinearProjection, Result as BackendResult, SequenceId,
    WeightEncoding,
};
use engine_backend_cpu::{
    CpuAttentionAlgorithm, CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuKvCache,
    CpuKvCacheLayout, CpuReferenceBackend, CpuTensor, CpuThreadPool, SimdTier,
    MAX_ROPE_CACHE_BYTES,
};
use engine_format::{
    write, BlockFieldType, DType, Limits, ModelMetadata, Provenance, SectionInput, TensorEncoding,
    TensorInput, TensorSource,
};
use engine_models::{DecoderModel, ModelError};
use engine_sampler::{Sampler, SamplingConfig};
use serde_json::{json, Map};
use std::cell::Cell;

// ============================================================================
// Deterministic generators & assertion helpers
// ============================================================================

fn next_u64(state: &mut u64) -> u64 {
    *state ^= *state >> 33;
    *state = state.wrapping_mul(0xff51afd7ed558ccd);
    *state ^= *state >> 33;
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    *state
}

fn det_f32_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(1);
    (0..len)
        .map(|_| {
            let unit = ((next_u64(&mut s) >> 40) as f32) / ((1u64 << 24) as f32);
            (unit - 0.5) * 2.0 * scale
        })
        .collect()
}

fn det_dense_bytes(dtype: DType, count: usize, seed: u64, norm_gain: bool) -> Vec<u8> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next_f = || {
        let unit = ((next_u64(&mut s) >> 40) as f32) / ((1u64 << 24) as f32);
        if norm_gain {
            0.75 + unit * 0.5
        } else {
            (unit - 0.5) * 0.4
        }
    };
    match dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(count * 4);
            for _ in 0..count {
                out.extend_from_slice(&next_f().to_le_bytes());
            }
            out
        }
        DType::BF16 => {
            let mut out = Vec::with_capacity(count * 2);
            for _ in 0..count {
                let bits = (next_f().to_bits() >> 16) as u16;
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        }
        DType::F16 => {
            let mut out = Vec::with_capacity(count * 2);
            for _ in 0..count {
                let v = next_f();
                let bits = v.to_bits();
                let sign = ((bits >> 16) & 0x8000) as u16;
                let exp = ((bits >> 23) & 0xff) as i32 - 127;
                let frac = bits & 0x007f_ffff;
                let f16 = if exp < -14 {
                    sign
                } else {
                    sign | (((exp + 15) as u16) << 10) | ((frac >> 13) as u16)
                };
                out.extend_from_slice(&f16.to_le_bytes());
            }
            out
        }
        other => panic!("unsupported dense test dtype {other}"),
    }
}

fn det_packed_blocks(encoding: BlockEncoding, num_blocks: usize, seed: u64) -> Vec<u8> {
    let spec = encoding.spec();
    let mut out = vec![0u8; num_blocks * spec.bytes];
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(u64::from(encoding.id()).wrapping_mul(1442695040888963407))
        .wrapping_add(1);
    const SCALES: &[u16] = &[
        0x2000, 0xa000, 0x1c00, 0x9c00, 0x2400, 0xa400, 0x1800, 0x0010, 0x8010, 0x0000, 0x8000,
    ];
    for blk in 0..num_blocks {
        let slice = &mut out[blk * spec.bytes..(blk + 1) * spec.bytes];
        for b in slice.iter_mut() {
            *b = (next_u64(&mut s) & 0xff) as u8;
        }
        for field in spec.fields {
            if field.field_type == BlockFieldType::F16 {
                let bits = SCALES[(next_u64(&mut s) as usize) % SCALES.len()];
                slice[field.offset..field.offset + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
    }
    out
}

fn assert_bits_equal(actual: &[f32], expected: &[f32], ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{ctx}: bit mismatch at {i}: actual={a} ({:#010x}) vs expected={e} ({:#010x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

fn assert_within_tol(actual: &[f32], expected: &[f32], max_abs: f32, max_rel: f32, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            a.is_finite() && e.is_finite(),
            "{ctx}: non-finite at {i}: actual={a}, expected={e}"
        );
        let abs = (a - e).abs();
        let allowed = max_abs + max_rel * e.abs();
        assert!(
            abs <= allowed,
            "{ctx}: idx {i} exceeded tol: actual={a}, expected={e}, abs={abs} > allowed={allowed}"
        );
    }
}

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .map(|(i, _)| i as u32)
        .unwrap()
}

// ============================================================================
// 15.1 Elementwise Operator Tests (RMSNorm, SwiGLU, RoPE, Residual Add)
// ============================================================================

#[test]
fn simd_rms_norm_swiglu_rope_and_add_match_scalar_across_shapes_edge_cases_and_threads() {
    let scalar_ref = CpuReferenceBackend::new();
    let scalar_fallback = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_tier_override(SimdTier::Scalar)
            .with_threads(4),
    );
    let opt_1t = CpuBackend::with_threads(1).unwrap();
    let opt_2t = CpuBackend::with_threads(2).unwrap();
    let opt_4t = CpuBackend::with_threads(4).unwrap();
    let opt_8t = CpuBackend::with_threads(8).unwrap();

    // 1. RMSNorm: 2D and 3D per-head (Dhir Q/K norm), F32/F16/BF16, odd & large parallel shapes.
    let norm_shapes: &[Vec<usize>] = &[
        vec![1, 1],
        vec![1, 7],
        vec![3, 15],
        vec![5, 17],
        vec![2, 9, 64], // Dhir 3D per-head Q norm
        vec![4, 3, 65], // Odd per-head dim
        vec![34, 576],  // SmolLM2-135M prefill
        vec![36, 1024], // Triggers parallel prefill RMSNorm (>= 16 rows & >= 32,768 elems)
    ];
    for (s_idx, shape) in norm_shapes.iter().enumerate() {
        let last_dim = *shape.last().unwrap();
        let numel: usize = shape.iter().product();
        let x_data = det_f32_vec(numel, 100 + s_idx as u64, 3.0);
        let x = CpuTensor::from_vec(shape.clone(), x_data).unwrap();

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let w_bytes = det_dense_bytes(dtype, last_dim, 200 + s_idx as u64, true);
            let w_ref = scalar_ref
                .upload_dense_weight(dtype, vec![last_dim], w_bytes.clone())
                .unwrap();
            let y_ref = scalar_ref.rms_norm(&x, &w_ref, 1e-5).unwrap();

            let w_fb = scalar_fallback
                .upload_dense_weight(dtype, vec![last_dim], w_bytes.clone())
                .unwrap();
            let y_fb = scalar_fallback.rms_norm(&x, &w_fb, 1e-5).unwrap();
            assert_bits_equal(
                y_fb.as_slice(),
                y_ref.as_slice(),
                &format!("rms_norm fallback {shape:?} {dtype}"),
            );

            let w_1t = opt_1t
                .upload_dense_weight(dtype, vec![last_dim], w_bytes.clone())
                .unwrap();
            let y_1t = opt_1t.rms_norm(&x, &w_1t, 1e-5).unwrap();
            assert_within_tol(
                y_1t.as_slice(),
                y_ref.as_slice(),
                2e-5,
                2e-5,
                &format!("rms_norm 1T {shape:?} {dtype}"),
            );

            for (t, b) in [(2, &opt_2t), (4, &opt_4t), (8, &opt_8t)] {
                let w_t = b
                    .upload_dense_weight(dtype, vec![last_dim], w_bytes.clone())
                    .unwrap();
                let y_t = b.rms_norm(&x, &w_t, 1e-5).unwrap();
                assert_bits_equal(
                    y_t.as_slice(),
                    y_1t.as_slice(),
                    &format!("rms_norm {t}T vs 1T {shape:?} {dtype}"),
                );
            }
        }
    }

    // Large and tiny finite RMSNorm values (no overflow/underflow/NaN).
    let w_one = opt_4t
        .upload_dense_weight(
            DType::F32,
            vec![13],
            det_dense_bytes(DType::F32, 13, 9, true),
        )
        .unwrap();
    let w_one_ref = scalar_ref
        .upload_dense_weight(
            DType::F32,
            vec![13],
            det_dense_bytes(DType::F32, 13, 9, true),
        )
        .unwrap();
    let extreme_norm =
        CpuTensor::from_vec(vec![2, 13], [vec![1e-10f32; 13], vec![1e5f32; 13]].concat()).unwrap();
    let yn_opt = opt_4t.rms_norm(&extreme_norm, &w_one, 1e-6).unwrap();
    let yn_ref = scalar_ref
        .rms_norm(&extreme_norm, &w_one_ref, 1e-6)
        .unwrap();
    assert_within_tol(
        yn_opt.as_slice(),
        yn_ref.as_slice(),
        1e-4,
        1e-5,
        "rms_norm extremes",
    );

    // 2. SwiGLU: odd/unaligned sizes, parallel prefill sizes, boundaries & special values.
    let swiglu_shapes: &[Vec<usize>] = &[
        vec![1, 1],
        vec![1, 7],
        vec![1, 9],
        vec![1, 1536],
        vec![34, 1536], // SmolLM2-135M parallel prefill SwiGLU
        vec![20, 1537], // Odd width parallel SwiGLU
    ];
    for (idx, shape) in swiglu_shapes.iter().enumerate() {
        let numel: usize = shape.iter().product();
        let g =
            CpuTensor::from_vec(shape.clone(), det_f32_vec(numel, 300 + idx as u64, 12.0)).unwrap();
        let u =
            CpuTensor::from_vec(shape.clone(), det_f32_vec(numel, 400 + idx as u64, 4.0)).unwrap();
        let y_ref = scalar_ref.swiglu(&g, &u).unwrap();
        let y_fb = scalar_fallback.swiglu(&g, &u).unwrap();
        assert_bits_equal(
            y_fb.as_slice(),
            y_ref.as_slice(),
            &format!("swiglu fallback {shape:?}"),
        );
        let y_1t = opt_1t.swiglu(&g, &u).unwrap();
        assert_within_tol(
            y_1t.as_slice(),
            y_ref.as_slice(),
            2e-5,
            2e-6,
            &format!("swiglu 1T {shape:?}"),
        );
        for (t, b) in [(2, &opt_2t), (4, &opt_4t), (8, &opt_8t)] {
            let y_t = b.swiglu(&g, &u).unwrap();
            assert_bits_equal(
                y_t.as_slice(),
                y_1t.as_slice(),
                &format!("swiglu {t}T vs 1T {shape:?}"),
            );
        }
    }

    // SwiGLU boundary & exceptional floating-point behavior.
    let special_g = vec![
        0.0f32,
        -0.0,
        1e-7,
        -1e-7,
        1.0,
        -1.0,
        20.0,
        -20.0,
        88.72283,
        -88.72283,
        89.0,
        -89.0,
        104.0,
        -104.0,
        1000.0,
        -1000.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let special_u = vec![2.5f32; special_g.len()];
    let sg = CpuTensor::from_vec(vec![1, special_g.len()], special_g.clone()).unwrap();
    let su = CpuTensor::from_vec(vec![1, special_u.len()], special_u).unwrap();
    let sy_ref = scalar_ref.swiglu(&sg, &su).unwrap();
    let sy_opt = opt_4t.swiglu(&sg, &su).unwrap();
    for (i, (&a, &e)) in sy_opt
        .as_slice()
        .iter()
        .zip(sy_ref.as_slice().iter())
        .enumerate()
    {
        if e.is_nan() {
            assert!(
                a.is_nan(),
                "swiglu special[{i}] g={} expected NaN, got {a}",
                special_g[i]
            );
        } else if e.is_infinite() {
            assert_eq!(a.to_bits(), e.to_bits(), "swiglu special[{i}] inf mismatch");
        } else if e == 0.0 {
            assert_eq!(
                a, 0.0,
                "swiglu special[{i}] g={} expected 0, got {a}",
                special_g[i]
            );
            // Signed zero preserved for g = ±0.0.
            if special_g[i] == 0.0 {
                assert_eq!(a.is_sign_negative(), e.is_sign_negative());
            }
        } else {
            let rel = (a - e).abs() / e.abs();
            assert!(
                rel <= 2e-6,
                "swiglu special[{i}] g={}: got {a} vs {e} (rel={rel:.3e})",
                special_g[i]
            );
        }
    }

    // 3. Split-half RoPE: odd half-dim, nonzero start_pos, bounded trig table, out-of-cache fallback.
    let rope_cases: &[(usize, usize, usize, usize)] = &[
        (1, 3, 2, 0),
        (2, 4, 6, 5),
        (3, 5, 18, 17),
        (1, 9, 64, 127),
        (34, 9, 64, 0),
        (64, 9, 64, 33), // Triggers parallel prefill RoPE (>= 16 tokens & >= 32,768 elems)
        (2, 2, 64, 20_000), // Exceeds default max_context_len (16,384) -> clean out-of-cache fallback!
    ];
    for (idx, &(seq, heads, dim, start_pos)) in rope_cases.iter().enumerate() {
        let x = CpuTensor::from_vec(
            vec![seq, heads, dim],
            det_f32_vec(seq * heads * dim, 500 + idx as u64, 2.0),
        )
        .unwrap();
        let y_ref = scalar_ref
            .rope_split_half(&x, 100_000.0, start_pos)
            .unwrap();
        let y_fb = scalar_fallback
            .rope_split_half(&x, 100_000.0, start_pos)
            .unwrap();
        assert_bits_equal(
            y_fb.as_slice(),
            y_ref.as_slice(),
            &format!("rope fallback ({seq},{heads},{dim}) pos={start_pos}"),
        );
        let y_1t = opt_1t.rope_split_half(&x, 100_000.0, start_pos).unwrap();
        assert_within_tol(
            y_1t.as_slice(),
            y_ref.as_slice(),
            2e-6,
            2e-6,
            &format!("rope 1T ({seq},{heads},{dim}) pos={start_pos}"),
        );
        for (t, b) in [(2, &opt_2t), (4, &opt_4t), (8, &opt_8t)] {
            let y_t = b.rope_split_half(&x, 100_000.0, start_pos).unwrap();
            assert_bits_equal(
                y_t.as_slice(),
                y_1t.as_slice(),
                &format!("rope {t}T vs 1T ({seq},{heads},{dim}) pos={start_pos}"),
            );
        }
    }
    assert!(opt_4t.rope_table_bytes() > 0);
    assert!(opt_4t.rope_table_bytes() <= MAX_ROPE_CACHE_BYTES as u64);

    // 4. Residual add across odd and parallel-eligible shapes.
    for (idx, len) in [1usize, 7, 17, 576, 70_003].into_iter().enumerate() {
        let a = CpuTensor::from_vec(vec![1, len], det_f32_vec(len, 600 + idx as u64, 5.0)).unwrap();
        let b = CpuTensor::from_vec(vec![1, len], det_f32_vec(len, 700 + idx as u64, 5.0)).unwrap();
        let r_ref = scalar_ref.add(&a, &b).unwrap();
        let r_1t = opt_1t.add(&a, &b).unwrap();
        let r_4t = opt_4t.add(&a, &b).unwrap();
        assert_bits_equal(
            r_1t.as_slice(),
            r_ref.as_slice(),
            &format!("add 1T len={len}"),
        );
        assert_bits_equal(
            r_4t.as_slice(),
            r_1t.as_slice(),
            &format!("add 4T len={len}"),
        );
    }
}

// ============================================================================
// 15.2 Attention Tests (MHA/GQA/MQA, Causal Masking, Standard vs Tiled, Tiles)
// ============================================================================

#[test]
fn simd_and_tiled_attention_match_scalar_across_geometries_tiles_masking_and_threads() {
    let scalar_ref = CpuReferenceBackend::new();

    // Test MHA (4/4), GQA (9/3), MQA (4/1), odd head_dim (13, 64, 72), irregular tile lengths.
    let geometries: &[(usize, usize, usize, usize, usize)] = &[
        // (q_heads, kv_heads, head_dim, prefill_len, decode_steps)
        (4, 4, 13, 17, 5),  // MHA, odd head_dim, irregular tile boundary
        (9, 3, 64, 34, 6),  // SmolLM2-135M GQA
        (4, 1, 64, 131, 5), // MQA crossing multiple 16/32/64/128 tiles
        (6, 2, 72, 65, 4),  // Non-power-of-two head_dim (64 + 8)
    ];

    for (g_idx, &(q_heads, kv_heads, head_dim, pre_len, dec_steps)) in geometries.iter().enumerate()
    {
        let total_len = pre_len + dec_steps;
        let q_full = CpuTensor::from_vec(
            vec![total_len, q_heads, head_dim],
            det_f32_vec(total_len * q_heads * head_dim, 1000 + g_idx as u64, 1.5),
        )
        .unwrap();
        let k_full = CpuTensor::from_vec(
            vec![total_len, kv_heads, head_dim],
            det_f32_vec(total_len * kv_heads * head_dim, 2000 + g_idx as u64, 1.5),
        )
        .unwrap();
        let v_full = CpuTensor::from_vec(
            vec![total_len, kv_heads, head_dim],
            det_f32_vec(total_len * kv_heads * head_dim, 3000 + g_idx as u64, 1.5),
        )
        .unwrap();
        let scale = (head_dim as f32).powf(-0.5);

        let expected = scalar_ref
            .causal_gqa(&q_full, &k_full, &v_full, scale)
            .unwrap();
        let q_stride = q_heads * head_dim;
        let kv_stride = kv_heads * head_dim;

        // Verify both SimdStandard and SimdTiled across tile sizes 16, 32, 64, 128!
        let configs: &[(CpuAttentionAlgorithm, usize, &str)] = &[
            (CpuAttentionAlgorithm::SimdStandard, 64, "simd-std"),
            (CpuAttentionAlgorithm::SimdTiled, 16, "tiled-16"),
            (CpuAttentionAlgorithm::SimdTiled, 32, "tiled-32"),
            (CpuAttentionAlgorithm::SimdTiled, 64, "tiled-64"),
            (CpuAttentionAlgorithm::SimdTiled, 128, "tiled-128"),
        ];

        for &(algo, tile, label) in configs {
            let b_1t = CpuBackend::with_config(
                CpuBackendConfig::default()
                    .with_mode(CpuExecutionMode::Optimized)
                    .with_threads(1)
                    .with_kv_cache_layout(CpuKvCacheLayout::HeadMajor)
                    .with_attention_algorithm(algo)
                    .with_attention_tile_size(tile),
            );
            let b_4t = CpuBackend::with_config(
                CpuBackendConfig::default()
                    .with_mode(CpuExecutionMode::Optimized)
                    .with_threads(4)
                    .with_kv_cache_layout(CpuKvCacheLayout::HeadMajor)
                    .with_attention_algorithm(algo)
                    .with_attention_tile_size(tile),
            );

            // Uncached causal_gqa check
            let unc_1t = b_1t.causal_gqa(&q_full, &k_full, &v_full, scale).unwrap();
            let unc_4t = b_4t.causal_gqa(&q_full, &k_full, &v_full, scale).unwrap();
            assert_bits_equal(
                unc_4t.as_slice(),
                unc_1t.as_slice(),
                &format!("uncached {label} 4T vs 1T geom={g_idx}"),
            );
            assert_within_tol(
                unc_1t.as_slice(),
                expected.as_slice(),
                3e-5,
                2e-5,
                &format!("uncached {label} vs scalar geom={g_idx}"),
            );

            // Cached prefill + incremental decode across nonzero start_pos!
            let spec = KvCacheSpec::f32(1, kv_heads, head_dim, total_len + 8);
            let cfg = KvCacheConfig::default()
                .with_initial_capacity(8)
                .with_growth_chunk(16);
            let mut c_1t = b_1t.create_kv_cache(spec, cfg).unwrap();
            let mut c_4t = b_4t.create_kv_cache(spec, cfg).unwrap();

            let q_pre = CpuTensor::from_vec(
                vec![pre_len, q_heads, head_dim],
                q_full.as_slice()[..pre_len * q_stride].to_vec(),
            )
            .unwrap();
            let k_pre = CpuTensor::from_vec(
                vec![pre_len, kv_heads, head_dim],
                k_full.as_slice()[..pre_len * kv_stride].to_vec(),
            )
            .unwrap();
            let v_pre = CpuTensor::from_vec(
                vec![pre_len, kv_heads, head_dim],
                v_full.as_slice()[..pre_len * kv_stride].to_vec(),
            )
            .unwrap();

            let pre_1t = b_1t
                .cached_causal_gqa(&mut c_1t, 0, &q_pre, &k_pre, &v_pre, 0, scale)
                .unwrap();
            let pre_4t = b_4t
                .cached_causal_gqa(&mut c_4t, 0, &q_pre, &k_pre, &v_pre, 0, scale)
                .unwrap();
            b_1t.commit_kv_cache(&mut c_1t, pre_len).unwrap();
            b_4t.commit_kv_cache(&mut c_4t, pre_len).unwrap();

            assert_bits_equal(
                pre_4t.as_slice(),
                pre_1t.as_slice(),
                &format!("cached prefill {label} 4T vs 1T geom={g_idx}"),
            );
            assert_within_tol(
                pre_1t.as_slice(),
                &expected.as_slice()[..pre_len * q_stride],
                3e-5,
                2e-5,
                &format!("cached prefill {label} vs scalar geom={g_idx}"),
            );

            for step in 0..dec_steps {
                let pos = pre_len + step;
                let q_d = CpuTensor::from_vec(
                    vec![1, q_heads, head_dim],
                    q_full.as_slice()[pos * q_stride..(pos + 1) * q_stride].to_vec(),
                )
                .unwrap();
                let k_d = CpuTensor::from_vec(
                    vec![1, kv_heads, head_dim],
                    k_full.as_slice()[pos * kv_stride..(pos + 1) * kv_stride].to_vec(),
                )
                .unwrap();
                let v_d = CpuTensor::from_vec(
                    vec![1, kv_heads, head_dim],
                    v_full.as_slice()[pos * kv_stride..(pos + 1) * kv_stride].to_vec(),
                )
                .unwrap();

                let d_1t = b_1t
                    .cached_causal_gqa(&mut c_1t, 0, &q_d, &k_d, &v_d, pos, scale)
                    .unwrap();
                let d_4t = b_4t
                    .cached_causal_gqa(&mut c_4t, 0, &q_d, &k_d, &v_d, pos, scale)
                    .unwrap();
                b_1t.commit_kv_cache(&mut c_1t, pos + 1).unwrap();
                b_4t.commit_kv_cache(&mut c_4t, pos + 1).unwrap();

                assert_bits_equal(
                    d_4t.as_slice(),
                    d_1t.as_slice(),
                    &format!("cached decode {label} pos={pos} 4T vs 1T geom={g_idx}"),
                );
                assert_within_tol(
                    d_1t.as_slice(),
                    &expected.as_slice()[pos * q_stride..(pos + 1) * q_stride],
                    3e-5,
                    2e-5,
                    &format!("cached decode {label} pos={pos} vs scalar geom={g_idx}"),
                );
            }
        }
    }

    // Causal masking strictness: mutating future tokens t >= 35 must NOT alter outputs for t < 35.
    let seq_len = 80usize;
    let q_base = det_f32_vec(seq_len * 4 * 32, 888, 1.0);
    let k_base = det_f32_vec(seq_len * 2 * 32, 889, 1.0);
    let mut v_mut = det_f32_vec(seq_len * 2 * 32, 890, 1.0);
    let qt = CpuTensor::from_vec(vec![seq_len, 4, 32], q_base).unwrap();
    let kt = CpuTensor::from_vec(vec![seq_len, 2, 32], k_base).unwrap();
    let vt1 = CpuTensor::from_vec(vec![seq_len, 2, 32], v_mut.clone()).unwrap();
    for x in &mut v_mut[35 * 64..] {
        *x = 1234.5;
    }
    let vt2 = CpuTensor::from_vec(vec![seq_len, 2, 32], v_mut).unwrap();
    let b_tiled = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(4)
            .with_attention_algorithm(CpuAttentionAlgorithm::SimdTiled)
            .with_attention_tile_size(32),
    );
    let o1 = b_tiled.causal_gqa(&qt, &kt, &vt1, 0.125).unwrap();
    let o2 = b_tiled.causal_gqa(&qt, &kt, &vt2, 0.125).unwrap();
    assert_bits_equal(
        &o1.as_slice()[..35 * 4 * 32],
        &o2.as_slice()[..35 * 4 * 32],
        "tiled causal masking: zero future token leakage",
    );

    // Extreme score range stability (large scores +-40 -> softmax must stay finite and match scalar).
    let q_big = CpuTensor::from_vec(vec![40, 2, 64], det_f32_vec(40 * 2 * 64, 901, 5.0)).unwrap();
    let k_big = CpuTensor::from_vec(vec![40, 2, 64], det_f32_vec(40 * 2 * 64, 902, 5.0)).unwrap();
    let v_big = CpuTensor::from_vec(vec![40, 2, 64], det_f32_vec(40 * 2 * 64, 903, 1.0)).unwrap();
    let big_ref = scalar_ref.causal_gqa(&q_big, &k_big, &v_big, 1.0).unwrap();
    let big_tiled = b_tiled.causal_gqa(&q_big, &k_big, &v_big, 1.0).unwrap();
    assert_within_tol(
        big_tiled.as_slice(),
        big_ref.as_slice(),
        5e-5,
        5e-5,
        "large score range online tiled softmax stability",
    );

    // Chunked prefill (nonzero start_pos with multi-token chunks) & long-context (260 tokens)
    // across tile=16 so many intermediate KV tiles are fully masked for early query tokens.
    let long_len = 260usize;
    let q_long = CpuTensor::from_vec(
        vec![long_len, 4, 32],
        det_f32_vec(long_len * 4 * 32, 950, 1.0),
    )
    .unwrap();
    let k_long = CpuTensor::from_vec(
        vec![long_len, 2, 32],
        det_f32_vec(long_len * 2 * 32, 951, 1.0),
    )
    .unwrap();
    let v_long = CpuTensor::from_vec(
        vec![long_len, 2, 32],
        det_f32_vec(long_len * 2 * 32, 952, 1.0),
    )
    .unwrap();
    let long_scale = (32.0f32).powf(-0.5);
    let long_ref = scalar_ref
        .causal_gqa(&q_long, &k_long, &v_long, long_scale)
        .unwrap();

    let b_tile16 = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(4)
            .with_kv_cache_layout(CpuKvCacheLayout::HeadMajor)
            .with_attention_algorithm(CpuAttentionAlgorithm::SimdTiled)
            .with_attention_tile_size(16),
    );
    let mut c_chunk = b_tile16
        .create_kv_cache(
            KvCacheSpec::f32(1, 2, 32, 300),
            KvCacheConfig::default()
                .with_initial_capacity(32)
                .with_growth_chunk(64),
        )
        .unwrap();
    // Prefill in 3 chunks: 70 + 95 + 95 = 260 tokens.
    let mut pos = 0usize;
    for chunk in [70usize, 95, 95] {
        let qc = CpuTensor::from_vec(
            vec![chunk, 4, 32],
            q_long.as_slice()[pos * 128..(pos + chunk) * 128].to_vec(),
        )
        .unwrap();
        let kc = CpuTensor::from_vec(
            vec![chunk, 2, 32],
            k_long.as_slice()[pos * 64..(pos + chunk) * 64].to_vec(),
        )
        .unwrap();
        let vc = CpuTensor::from_vec(
            vec![chunk, 2, 32],
            v_long.as_slice()[pos * 64..(pos + chunk) * 64].to_vec(),
        )
        .unwrap();
        let oc = b_tile16
            .cached_causal_gqa(&mut c_chunk, 0, &qc, &kc, &vc, pos, long_scale)
            .unwrap();
        b_tile16.commit_kv_cache(&mut c_chunk, pos + chunk).unwrap();
        assert_within_tol(
            oc.as_slice(),
            &long_ref.as_slice()[pos * 128..(pos + chunk) * 128],
            4e-5,
            3e-5,
            &format!("chunked prefill pos={pos} chunk={chunk} tile=16"),
        );
        pos += chunk;
    }
    // Context capacity limit rejection when appending beyond max_context_len (260 + 41 > 300).
    let q_over = CpuTensor::from_vec(vec![41, 4, 32], vec![0.1; 41 * 128]).unwrap();
    let k_over = CpuTensor::from_vec(vec![41, 2, 32], vec![0.1; 41 * 64]).unwrap();
    let v_over = CpuTensor::from_vec(vec![41, 2, 32], vec![0.1; 41 * 64]).unwrap();
    assert!(matches!(
        b_tile16.cached_causal_gqa(&mut c_chunk, 0, &q_over, &k_over, &v_over, 260, long_scale),
        Err(BackendError::KvCache(
            KvCacheError::ContextLimitExceeded { .. }
        ))
    ));
}

// ============================================================================
// 15.3 Head-Major KV Cache Tests (Layout, Accounting, Growth, Rollback, Isolation)
// ============================================================================

#[test]
fn head_major_kv_cache_payload_growth_accounting_isolation_and_rollback() {
    let b_head = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(4)
            .with_kv_cache_layout(CpuKvCacheLayout::HeadMajor),
    );
    let b_tok = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(4)
            .with_kv_cache_layout(CpuKvCacheLayout::TokenMajor),
    );

    let layers = 3usize;
    let q_heads = 6usize;
    let kv_heads = 2usize;
    let head_dim = 16usize;
    let spec = KvCacheSpec::f32(layers, kv_heads, head_dim, 64);
    // Strict budget: 40 tokens max = 3 * 2 * 40 * 2 * 16 * 4 = 30,720 bytes.
    let budget = spec.required_bytes(40).unwrap();
    let cfg = KvCacheConfig::with_budget(budget)
        .with_initial_capacity(4)
        .with_growth_chunk(8);

    let mut c_head = b_head.create_kv_cache(spec, cfg).unwrap();
    let mut c_tok = b_tok.create_kv_cache(spec, cfg).unwrap();
    assert_eq!(c_head.layout(), CpuKvCacheLayout::HeadMajor);
    assert_eq!(c_tok.layout(), CpuKvCacheLayout::TokenMajor);
    assert_eq!(c_head.max_capacity_tokens(), 40);

    // Step across multiple growth boundaries (4 -> 12 -> 24 -> 40).
    let scale = (head_dim as f32).powf(-0.5);
    for step in 0..30usize {
        let q = CpuTensor::from_vec(
            vec![1, q_heads, head_dim],
            det_f32_vec(q_heads * head_dim, 10 + step as u64, 1.0),
        )
        .unwrap();
        let k = CpuTensor::from_vec(
            vec![1, kv_heads, head_dim],
            det_f32_vec(kv_heads * head_dim, 100 + step as u64, 1.0),
        )
        .unwrap();
        let v = CpuTensor::from_vec(
            vec![1, kv_heads, head_dim],
            det_f32_vec(kv_heads * head_dim, 200 + step as u64, 1.0),
        )
        .unwrap();
        for layer in 0..layers {
            let o_h = b_head
                .cached_causal_gqa(&mut c_head, layer, &q, &k, &v, step, scale)
                .unwrap();
            let o_t = b_tok
                .cached_causal_gqa(&mut c_tok, layer, &q, &k, &v, step, scale)
                .unwrap();
            assert_within_tol(
                o_h.as_slice(),
                o_t.as_slice(),
                2e-5,
                2e-5,
                &format!("layout parity step={step} layer={layer}"),
            );
        }
        b_head.commit_kv_cache(&mut c_head, step + 1).unwrap();
        b_tok.commit_kv_cache(&mut c_tok, step + 1).unwrap();
    }

    // Exact bit-for-bit K/V payload preservation between HeadMajor and TokenMajor!
    for layer in 0..layers {
        let k_head_logical = c_head.layer_keys(layer).unwrap();
        let k_tok_logical = c_tok.layer_keys(layer).unwrap();
        assert_bits_equal(
            &k_head_logical,
            &k_tok_logical,
            &format!("K logical layer {layer}"),
        );

        let v_head_logical = c_head.layer_values(layer).unwrap();
        let v_tok_logical = c_tok.layer_values(layer).unwrap();
        assert_bits_equal(
            &v_head_logical,
            &v_tok_logical,
            &format!("V logical layer {layer}"),
        );

        // Verify contiguous per-head slices match token-major slices element-by-element.
        for kvh in 0..kv_heads {
            let hk = c_head.layer_head_keys(layer, kvh).unwrap();
            let hv = c_head.layer_head_values(layer, kvh).unwrap();
            assert_eq!(hk.len(), 30 * head_dim);
            assert_eq!(hv.len(), 30 * head_dim);
            for t in 0..30 {
                let off = t * kv_heads * head_dim + kvh * head_dim;
                assert_bits_equal(
                    &hk[t * head_dim..(t + 1) * head_dim],
                    &k_tok_logical[off..off + head_dim],
                    "contiguous head K slice",
                );
                assert_bits_equal(
                    &hv[t * head_dim..(t + 1) * head_dim],
                    &v_tok_logical[off..off + head_dim],
                    "contiguous head V slice",
                );
            }
        }
    }

    // Memory details accounting & zero physical padding.
    let details = c_head.memory_details();
    let stats = c_head.memory_stats();
    assert_eq!(details.layout, CpuKvCacheLayout::HeadMajor);
    assert_eq!(details.committed_tokens, 30);
    assert_eq!(details.physical_padding_bytes, 0);
    assert_eq!(
        details.key_allocated_bytes + details.value_allocated_bytes,
        stats.allocated_bytes
    );
    assert_eq!(details.total_logical_allocated_bytes, stats.allocated_bytes);
    assert!(details.growth_count >= 2);
    assert!(details.actual_vec_capacity_bytes >= details.total_logical_allocated_bytes);

    // Budget rejection beyond 40 tokens.
    assert!(matches!(
        b_head.reserve_kv_cache(&mut c_head, 41),
        Err(BackendError::KvCache(KvCacheError::BudgetExceeded { .. }))
    ));
    // Context limit rejection beyond 64 tokens.
    assert!(matches!(
        b_head.reserve_kv_cache(&mut c_head, 65),
        Err(BackendError::KvCache(
            KvCacheError::ContextLimitExceeded { .. }
        ))
    ));

    // Rollback after partial layer writes: layer 0 appended, layer 1/2 untouched -> rollback truncates layer 0!
    let q_new =
        CpuTensor::from_vec(vec![1, q_heads, head_dim], vec![0.5; q_heads * head_dim]).unwrap();
    let k_new =
        CpuTensor::from_vec(vec![1, kv_heads, head_dim], vec![9.0; kv_heads * head_dim]).unwrap();
    let v_new =
        CpuTensor::from_vec(vec![1, kv_heads, head_dim], vec![-9.0; kv_heads * head_dim]).unwrap();
    let _ = b_head
        .cached_causal_gqa(&mut c_head, 0, &q_new, &k_new, &v_new, 30, scale)
        .unwrap();
    assert_eq!(c_head.layer_lens(), vec![31, 30, 30]);
    assert!(matches!(
        b_head.commit_kv_cache(&mut c_head, 31),
        Err(BackendError::KvCache(KvCacheError::InconsistentState {
            layer: 1,
            ..
        }))
    ));
    b_head.rollback_kv_cache(&mut c_head);
    assert_eq!(c_head.seq_len(), 30);
    assert_eq!(c_head.layer_lens(), vec![30, 30, 30]);
    assert_eq!(c_head.layer_head_keys(0, 0).unwrap().len(), 30 * head_dim);

    // Reset & reuse preserves allocated capacity and updates SequenceId.
    let cap_before = c_head.capacity_tokens();
    c_head.reset_for_sequence(SequenceId(42));
    assert_eq!(c_head.sequence_id(), SequenceId(42));
    assert_eq!(c_head.seq_len(), 0);
    assert_eq!(c_head.capacity_tokens(), cap_before);
    assert_eq!(c_head.layer_head_keys(0, 0).unwrap().len(), 0);

    // Checked arithmetic overflow & allocation failure rejections.
    let overflow_spec = KvCacheSpec::f32(usize::MAX, 32, 64, 1024);
    assert!(matches!(
        b_head.create_kv_cache(overflow_spec, KvCacheConfig::default()),
        Err(BackendError::KvCache(KvCacheError::Overflow(_)))
    ));
    assert!(matches!(
        spec.required_bytes(usize::MAX),
        Err(KvCacheError::Overflow(_))
    ));
    let huge_spec = KvCacheSpec::f32(16, 8, 128, usize::MAX / 64);
    let huge_cfg = KvCacheConfig::with_budget(u64::MAX).with_initial_capacity(usize::MAX / 64);
    let alloc_err = b_head.create_kv_cache(huge_spec, huge_cfg).unwrap_err();
    assert!(
        matches!(
            alloc_err,
            BackendError::ResourceLimit(_)
                | BackendError::KvCache(
                    KvCacheError::Overflow(_) | KvCacheError::BudgetExceeded { .. }
                )
        ),
        "unexpected error for impossible initial allocation: {alloc_err:?}"
    );

    // Independent sequence isolation on HeadMajor caches.
    let mut seq_a = b_head
        .create_kv_cache(spec, KvCacheConfig::for_sequence(SequenceId(101), budget))
        .unwrap();
    let mut seq_b = b_head
        .create_kv_cache(spec, KvCacheConfig::for_sequence(SequenceId(202), budget))
        .unwrap();
    let qa =
        CpuTensor::from_vec(vec![1, q_heads, head_dim], vec![0.25; q_heads * head_dim]).unwrap();
    let ka =
        CpuTensor::from_vec(vec![1, kv_heads, head_dim], vec![0.5; kv_heads * head_dim]).unwrap();
    let va =
        CpuTensor::from_vec(vec![1, kv_heads, head_dim], vec![1.0; kv_heads * head_dim]).unwrap();
    let kb =
        CpuTensor::from_vec(vec![1, kv_heads, head_dim], vec![-0.5; kv_heads * head_dim]).unwrap();
    let vb =
        CpuTensor::from_vec(vec![1, kv_heads, head_dim], vec![-2.0; kv_heads * head_dim]).unwrap();
    for l in 0..layers {
        let oa = b_head
            .cached_causal_gqa(&mut seq_a, l, &qa, &ka, &va, 0, scale)
            .unwrap();
        let ob = b_head
            .cached_causal_gqa(&mut seq_b, l, &qa, &kb, &vb, 0, scale)
            .unwrap();
        assert_ne!(oa.as_slice(), ob.as_slice());
    }
    b_head.commit_kv_cache(&mut seq_a, 1).unwrap();
    b_head.commit_kv_cache(&mut seq_b, 1).unwrap();
    assert_eq!(seq_a.sequence_id(), SequenceId(101));
    assert_eq!(seq_b.sequence_id(), SequenceId(202));
    assert_eq!(seq_a.layer_head_values(0, 0).unwrap()[0], 1.0);
    assert_eq!(seq_b.layer_head_values(0, 0).unwrap()[0], -2.0);
}

// ============================================================================
// 15.4 Grouped Linear Projection Tests (Dense, All 10 Quants, Errors, Threads)
// ============================================================================

#[test]
fn grouped_projections_match_independent_bit_for_bit_across_dtypes_quants_and_threads() {
    let scalar_ref = CpuReferenceBackend::new();
    let opt_1t = CpuBackend::with_threads(1).unwrap();
    let opt_2t = CpuBackend::with_threads(2).unwrap();
    let opt_4t = CpuBackend::with_threads(4).unwrap();
    let opt_8t = CpuBackend::with_threads(8).unwrap();
    let ungrouped_4t = CpuBackend::with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::Optimized)
            .with_threads(4)
            .with_grouped_projections(false),
    );

    // 1. Mixed dense Q/K/V with unequal/unaligned widths + optional biases across M=1 and M=34 and M=67.
    let k_dim = 256usize;
    for m in [1usize, 7, 34, 67] {
        let x = CpuTensor::from_vec(vec![m, k_dim], det_f32_vec(m * k_dim, 4000 + m as u64, 1.0))
            .unwrap();
        let wq_raw = det_dense_bytes(DType::F16, 193 * k_dim, 4010, false);
        let wk_raw = det_dense_bytes(DType::BF16, 65 * k_dim, 4011, false);
        let wv_raw = det_dense_bytes(DType::F32, 17 * k_dim, 4012, false);
        let bq_raw = det_dense_bytes(DType::F32, 193, 4013, false);
        let bv_raw = det_dense_bytes(DType::F16, 17, 4014, false);

        let run_on = |b: &CpuBackend| -> Vec<CpuTensor> {
            let wq = b
                .upload_dense_weight(DType::F16, vec![193, k_dim], wq_raw.clone())
                .unwrap();
            let wk = b
                .upload_dense_weight(DType::BF16, vec![65, k_dim], wk_raw.clone())
                .unwrap();
            let wv = b
                .upload_dense_weight(DType::F32, vec![17, k_dim], wv_raw.clone())
                .unwrap();
            let bq = b
                .upload_dense_weight(DType::F32, vec![193], bq_raw.clone())
                .unwrap();
            let bv = b
                .upload_dense_weight(DType::F16, vec![17], bv_raw.clone())
                .unwrap();
            b.linear_grouped(
                &x,
                &[
                    LinearProjection::new(&wq, Some(&bq)),
                    LinearProjection::new(&wk, None),
                    LinearProjection::new(&wv, Some(&bv)),
                ],
            )
            .unwrap()
        };

        let ind = run_on(&ungrouped_4t);
        let g1 = run_on(&opt_1t);
        let g2 = run_on(&opt_2t);
        let g4 = run_on(&opt_4t);
        let g8 = run_on(&opt_8t);

        for p in 0..3 {
            assert_eq!(g4[p].shape(), ind[p].shape());
            assert_bits_equal(
                g1[p].as_slice(),
                ind[p].as_slice(),
                &format!("grouped dense m={m} proj={p} 1T vs independent"),
            );
            assert_bits_equal(
                g2[p].as_slice(),
                g1[p].as_slice(),
                &format!("grouped dense m={m} proj={p} 2T vs 1T"),
            );
            assert_bits_equal(
                g4[p].as_slice(),
                g1[p].as_slice(),
                &format!("grouped dense m={m} proj={p} 4T vs 1T"),
            );
            assert_bits_equal(
                g8[p].as_slice(),
                g1[p].as_slice(),
                &format!("grouped dense m={m} proj={p} 8T vs 1T"),
            );
        }
    }

    // 2. All 10 RIF 1.1 block encodings in mixed Gate/Up grouped projections (M=1 & M=19).
    for (idx, enc_a) in BlockEncoding::ALL.into_iter().enumerate() {
        let enc_b = BlockEncoding::ALL[(idx + 3) % BlockEncoding::ALL.len()];
        let k_q = 256usize;
        let na = 131usize;
        let nb = 67usize;
        let pa = det_packed_blocks(
            enc_a,
            (na * k_q) / enc_a.block_elements(),
            5000 + idx as u64,
        );
        let pb = det_packed_blocks(
            enc_b,
            (nb * k_q) / enc_b.block_elements(),
            6000 + idx as u64,
        );

        for m in [1usize, 19] {
            let x = CpuTensor::from_vec(vec![m, k_q], det_f32_vec(m * k_q, 7000 + m as u64, 0.75))
                .unwrap();
            let wa_ref = scalar_ref
                .upload_quantized_weight(enc_a, vec![na, k_q], pa.clone())
                .unwrap();
            let wb_ref = scalar_ref
                .upload_quantized_weight(enc_b, vec![nb, k_q], pb.clone())
                .unwrap();
            let ref_out = scalar_ref
                .linear_grouped(
                    &x,
                    &[
                        LinearProjection::new(&wa_ref, None),
                        LinearProjection::new(&wb_ref, None),
                    ],
                )
                .unwrap();

            let wa_4t = opt_4t
                .upload_quantized_weight(enc_a, vec![na, k_q], pa.clone())
                .unwrap();
            let wb_4t = opt_4t
                .upload_quantized_weight(enc_b, vec![nb, k_q], pb.clone())
                .unwrap();
            let g_4t = opt_4t
                .linear_grouped(
                    &x,
                    &[
                        LinearProjection::new(&wa_4t, None),
                        LinearProjection::new(&wb_4t, None),
                    ],
                )
                .unwrap();
            let ind_a = opt_4t.linear(&x, &wa_4t, None).unwrap();
            let ind_b = opt_4t.linear(&x, &wb_4t, None).unwrap();

            assert_bits_equal(
                g_4t[0].as_slice(),
                ind_a.as_slice(),
                &format!("grouped {enc_a}+{enc_b} m={m} proj 0 vs independent"),
            );
            assert_bits_equal(
                g_4t[1].as_slice(),
                ind_b.as_slice(),
                &format!("grouped {enc_a}+{enc_b} m={m} proj 1 vs independent"),
            );
            assert_within_tol(
                g_4t[0].as_slice(),
                ref_out[0].as_slice(),
                5e-5,
                5e-5,
                &format!("grouped {enc_a} m={m} vs scalar"),
            );
            assert_within_tol(
                g_4t[1].as_slice(),
                ref_out[1].as_slice(),
                5e-5,
                5e-5,
                &format!("grouped {enc_b} m={m} vs scalar"),
            );
        }
    }

    // 3. Atomic error propagation: valid projection #0 + invalid projection #1 -> Err!
    let x = CpuTensor::from_vec(vec![2, 64], vec![0.1; 128]).unwrap();
    let w_ok = opt_4t
        .upload_dense_weight(
            DType::F32,
            vec![32, 64],
            det_dense_bytes(DType::F32, 32 * 64, 1, false),
        )
        .unwrap();
    let w_bad_k = opt_4t
        .upload_dense_weight(
            DType::F32,
            vec![16, 32],
            det_dense_bytes(DType::F32, 16 * 32, 2, false),
        )
        .unwrap();
    let b_bad = opt_4t
        .upload_dense_weight(
            DType::F32,
            vec![8],
            det_dense_bytes(DType::F32, 8, 3, false),
        )
        .unwrap();
    assert!(matches!(
        opt_4t.linear_grouped(
            &x,
            &[
                LinearProjection::new(&w_ok, None),
                LinearProjection::new(&w_bad_k, None)
            ]
        ),
        Err(BackendError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        opt_4t.linear_grouped(
            &x,
            &[
                LinearProjection::new(&w_ok, None),
                LinearProjection::new(&w_ok, Some(&b_bad))
            ]
        ),
        Err(BackendError::ShapeMismatch { .. })
    ));
    assert_eq!(opt_4t.kernel_report().transformed_weight_bytes, 0);

    // 4. Nested execution fallback: calling linear_grouped inside an active CpuThreadPool
    // worker must fall back serially via the re-entrancy guard without deadlock and stay bit-exact.
    let x_nest = std::sync::Arc::new(
        CpuTensor::from_vec(vec![8, 64], det_f32_vec(8 * 64, 8001, 1.0)).unwrap(),
    );
    let w1_nest = std::sync::Arc::new(
        opt_4t
            .upload_dense_weight(
                DType::F16,
                vec![64, 64],
                det_dense_bytes(DType::F16, 64 * 64, 8002, false),
            )
            .unwrap(),
    );
    let w2_nest = std::sync::Arc::new(
        opt_4t
            .upload_dense_weight(
                DType::BF16,
                vec![48, 64],
                det_dense_bytes(DType::BF16, 48 * 64, 8003, false),
            )
            .unwrap(),
    );
    let expected_nest = opt_4t
        .linear_grouped(
            &x_nest,
            &[
                LinearProjection::new(&w1_nest, None),
                LinearProjection::new(&w2_nest, None),
            ],
        )
        .unwrap();
    let nested_backend = std::sync::Arc::new(CpuBackend::with_threads(4).unwrap());
    let nested_pool = CpuThreadPool::try_new(2).unwrap();
    let mut nested_results: Vec<Option<Vec<CpuTensor>>> = vec![None, None];
    let shared_nest = std::sync::Arc::new(std::sync::Mutex::new(vec![None, None]));
    let shared_nest_worker = std::sync::Arc::clone(&shared_nest);
    let nb_worker = std::sync::Arc::clone(&nested_backend);
    let xn_worker = std::sync::Arc::clone(&x_nest);
    let w1_worker = std::sync::Arc::clone(&w1_nest);
    let w2_worker = std::sync::Arc::clone(&w2_nest);
    nested_pool
        .execute_split(
            2,
            false,
            &mut nested_results,
            |out, _, _| {
                let res = nested_backend.linear_grouped(
                    &x_nest,
                    &[
                        LinearProjection::new(&w1_nest, None),
                        LinearProjection::new(&w2_nest, None),
                    ],
                )?;
                out[0] = Some(res);
                Ok(())
            },
            move |wid, _, _| {
                let res = nb_worker.linear_grouped(
                    &xn_worker,
                    &[
                        LinearProjection::new(&w1_worker, None),
                        LinearProjection::new(&w2_worker, None),
                    ],
                )?;
                shared_nest_worker.lock().unwrap()[wid] = Some(res);
                Ok(())
            },
            |out, wid, _, _| {
                out[wid] = shared_nest.lock().unwrap()[wid].take();
                Ok(())
            },
        )
        .unwrap();
    for (wid, res) in nested_results.iter().enumerate() {
        let tensors = res.as_ref().unwrap();
        assert_bits_equal(
            tensors[0].as_slice(),
            expected_nest[0].as_slice(),
            &format!("nested grouped proj 0 worker {wid}"),
        );
        assert_bits_equal(
            tensors[1].as_slice(),
            expected_nest[1].as_slice(),
            &format!("nested grouped proj 1 worker {wid}"),
        );
    }

    // 5. Worker panic recovery: a panic inside a worker returns an error without deadlocking
    // or breaking subsequent pool executions.
    let mut dummy = ();
    let panic_err = nested_pool
        .execute_split(
            2,
            false,
            &mut dummy,
            |_, _, _| Ok(()),
            |wid, _, _| {
                if wid == 1 {
                    panic!("simulated grouped worker panic");
                }
                Ok(())
            },
            |_, _, _, _| Ok(()),
        )
        .unwrap_err();
    assert!(matches!(panic_err, BackendError::Execution { .. }));
    // Pool remains usable after panic recovery.
    let mut ok_flags = [false; 2];
    nested_pool
        .execute_split(
            2,
            false,
            &mut ok_flags,
            |out, _, _| {
                out[0] = true;
                Ok(())
            },
            |_, _, _| Ok(()),
            |out, wid, _, _| {
                out[wid] = true;
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(ok_flags, [true, true]);
}

// ============================================================================
// 15.5 Full-Model Tests (LlamaV1, LlamaV2, DhirV1, Tied/Untied, Cached/Uncached)
// ============================================================================

#[derive(Clone, Copy)]
enum FixtureFamily {
    LlamaV1,
    LlamaV2,
    DhirV1,
}

#[derive(Clone, Copy)]
enum RoleStorage {
    Dense(DType),
    Block(BlockEncoding),
}

fn build_decoder_rif(
    family: FixtureFamily,
    quantized: bool,
    tied_embeddings: bool,
    seed: u64,
) -> Vec<u8> {
    let vocab = 32usize;
    let hidden = 64usize;
    let inter = 128usize;
    let layers = 2usize;
    let q_heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 16usize;
    let max_pos = 256usize;
    let q_width = q_heads * head_dim;
    let kv_width = kv_heads * head_dim;

    let (arch, cfg_ver, qk_norm, norm_dtype) = match family {
        FixtureFamily::LlamaV1 => ("org.rif.llama", 1u32, false, DType::F32),
        FixtureFamily::LlamaV2 => ("org.rif.llama", 2u32, false, DType::F16),
        FixtureFamily::DhirV1 => ("org.rif.dhir", 1u32, true, DType::BF16),
    };

    let lin_store = |cols: usize, enc: BlockEncoding| -> RoleStorage {
        if quantized && cols % enc.block_elements() == 0 {
            RoleStorage::Block(enc)
        } else {
            RoleStorage::Dense(DType::F16)
        }
    };
    let emb_store = lin_store(hidden, BlockEncoding::Q8_0);
    let out_store = if tied_embeddings {
        emb_store
    } else {
        lin_store(hidden, BlockEncoding::Q8_0)
    };

    // (name, shape, storage, is_alias, is_norm_gain)
    let mut roles: Vec<(String, Vec<u64>, RoleStorage, bool, bool)> = vec![
        (
            "token_embedding.weight".into(),
            vec![vocab as u64, hidden as u64],
            emb_store,
            false,
            false,
        ),
        (
            "output.weight".into(),
            vec![vocab as u64, hidden as u64],
            out_store,
            tied_embeddings,
            false,
        ),
        (
            "output_norm.weight".into(),
            vec![hidden as u64],
            RoleStorage::Dense(norm_dtype),
            false,
            true,
        ),
    ];

    for l in 0..layers {
        roles.push((
            format!("layers.{l}.attention_norm.weight"),
            vec![hidden as u64],
            RoleStorage::Dense(norm_dtype),
            false,
            true,
        ));
        roles.push((
            format!("layers.{l}.attention.query.weight"),
            vec![q_width as u64, hidden as u64],
            lin_store(hidden, BlockEncoding::Q8_0),
            false,
            false,
        ));
        roles.push((
            format!("layers.{l}.attention.key.weight"),
            vec![kv_width as u64, hidden as u64],
            lin_store(hidden, BlockEncoding::Q5_0),
            false,
            false,
        ));
        roles.push((
            format!("layers.{l}.attention.value.weight"),
            vec![kv_width as u64, hidden as u64],
            lin_store(hidden, BlockEncoding::Q4_0),
            false,
            false,
        ));
        roles.push((
            format!("layers.{l}.attention.output.weight"),
            vec![hidden as u64, q_width as u64],
            lin_store(q_width, BlockEncoding::Q8_0),
            false,
            false,
        ));
        if qk_norm {
            roles.push((
                format!("layers.{l}.attention.query_norm.weight"),
                vec![head_dim as u64],
                RoleStorage::Dense(norm_dtype),
                false,
                true,
            ));
            roles.push((
                format!("layers.{l}.attention.key_norm.weight"),
                vec![head_dim as u64],
                RoleStorage::Dense(norm_dtype),
                false,
                true,
            ));
        }
        roles.push((
            format!("layers.{l}.ffn_norm.weight"),
            vec![hidden as u64],
            RoleStorage::Dense(norm_dtype),
            false,
            true,
        ));
        roles.push((
            format!("layers.{l}.ffn.gate.weight"),
            vec![inter as u64, hidden as u64],
            lin_store(hidden, BlockEncoding::Q5_0),
            false,
            false,
        ));
        roles.push((
            format!("layers.{l}.ffn.up.weight"),
            vec![inter as u64, hidden as u64],
            lin_store(hidden, BlockEncoding::Q8_0),
            false,
            false,
        ));
        roles.push((
            format!("layers.{l}.ffn.down.weight"),
            vec![hidden as u64, inter as u64],
            lin_store(inter, BlockEncoding::Q4_1),
            false,
            false,
        ));
    }
    roles.sort_by(|a, b| a.0.cmp(&b.0));

    let emb_id = roles
        .iter()
        .position(|(name, _, _, _, _)| name == "token_embedding.weight")
        .unwrap() as u32
        + 1;

    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(roles.len());
    for (idx, (_, shape, st, is_alias, is_norm)) in roles.iter().enumerate() {
        if *is_alias {
            payloads.push(Vec::new());
            continue;
        }
        let shape_u: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        let bytes = match *st {
            RoleStorage::Dense(dt) => {
                let n: usize = shape_u.iter().product();
                det_dense_bytes(dt, n, seed * 100 + idx as u64, *is_norm)
            }
            RoleStorage::Block(enc) => {
                let nb = enc.checked_payload_bytes(&shape_u).unwrap() / enc.block_bytes();
                det_packed_blocks(enc, nb, seed * 200 + idx as u64)
            }
        };
        payloads.push(bytes);
    }

    let mut slices: Vec<&[u8]> = payloads.iter().map(Vec::as_slice).collect();
    let mut inputs: Vec<TensorInput<'_>> = roles
        .iter()
        .enumerate()
        .zip(slices.iter_mut())
        .map(|((idx, (name, shape, st, is_alias, _)), sl)| {
            let (dtype, encoding) = match *st {
                RoleStorage::Dense(d) => (d, TensorEncoding::Raw),
                RoleStorage::Block(b) => (DType::F32, TensorEncoding::Block(b)),
            };
            TensorInput {
                id: idx as u32 + 1,
                name,
                dtype,
                encoding,
                shape,
                source: if *is_alias {
                    TensorSource::Shared(emb_id)
                } else {
                    TensorSource::Data(sl)
                },
            }
        })
        .collect();

    let mut cfg = Map::new();
    cfg.insert("vocab_size".into(), json!(vocab));
    cfg.insert("hidden_size".into(), json!(hidden));
    cfg.insert("intermediate_size".into(), json!(inter));
    cfg.insert("layer_count".into(), json!(layers));
    cfg.insert("max_position_embeddings".into(), json!(max_pos));
    cfg.insert(
        "attention".into(),
        json!({
            "causal": true,
            "query_heads": q_heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "bias": false,
            "dropout": 0.0,
            "qk_norm": if qk_norm { "per_head_rms_before_rope" } else { "none" }
        }),
    );
    cfg.insert(
        "rope".into(),
        json!({
            "theta": if qk_norm { 1_000_000.0 } else { 10_000.0 },
            "layout": "split_half",
            "type": "default",
            "parameters": null
        }),
    );
    cfg.insert(
        "normalization".into(),
        json!({ "kind": "rms", "epsilon": 1e-5, "placement": "pre_sublayer" }),
    );
    cfg.insert(
        "mlp".into(),
        json!({ "kind": "gated", "activation": "silu", "bias": false }),
    );
    cfg.insert("tied_embeddings".into(), json!(tied_embeddings));

    let metadata = ModelMetadata {
        architecture: arch.into(),
        configuration_version: cfg_ver,
        configuration: cfg,
        provenance: Provenance::default(),
    };
    let mut sections: Vec<SectionInput<'_>> = Vec::new();
    let mut out = Vec::new();
    write(
        &mut out,
        &metadata,
        &mut inputs,
        &mut sections,
        Limits::default(),
    )
    .unwrap();
    out
}

#[test]
fn full_model_llama_v1_v2_and_dhir_v1_parity_cached_uncached_tiled_and_thread_invariance() {
    let cases = [
        (
            "llama-v1-dense-tied",
            FixtureFamily::LlamaV1,
            false,
            true,
            11u64,
        ),
        (
            "llama-v2-quant-untied",
            FixtureFamily::LlamaV2,
            true,
            false,
            22u64,
        ),
        (
            "dhir-v1-dense-tied",
            FixtureFamily::DhirV1,
            false,
            true,
            33u64,
        ),
        (
            "dhir-v1-quant-tied",
            FixtureFamily::DhirV1,
            true,
            true,
            44u64,
        ),
    ];

    // 140-token prompt forces Auto -> SimdTiled during prefill (>= 16 tokens & >= 128 KV)!
    let prompt: Vec<u32> = (0..140).map(|i| ((i * 7 + 3) % 32) as u32).collect();

    for (name, family, quantized, tied, seed) in cases {
        let rif = build_decoder_rif(family, quantized, tied, seed);
        let scalar_model = DecoderModel::load_from_bytes(&rif, CpuReferenceBackend::new()).unwrap();

        let mut c_scalar = scalar_model
            .create_kv_cache(
                Some(200),
                KvCacheConfig::default().with_initial_capacity(16),
            )
            .unwrap();
        let ref_pre = scalar_model.prefill(&prompt, &mut c_scalar).unwrap();
        let ref_unc = scalar_model.forward_last_logits(&prompt).unwrap();
        assert_within_tol(
            &ref_pre,
            &ref_unc,
            2e-6,
            1e-6,
            &format!("{name}: scalar cached vs uncached"),
        );

        let mut ref_tokens = vec![argmax(&ref_pre)];
        let mut ref_seq = prompt.clone();
        ref_seq.push(ref_tokens[0]);
        for _ in 0..4 {
            let logits = scalar_model
                .decode_token(*ref_tokens.last().unwrap(), &mut c_scalar)
                .unwrap();
            let t = argmax(&logits);
            ref_tokens.push(t);
            ref_seq.push(t);
        }

        // Verify Auto (Tiled prefill + Standard decode), SimdStandard, and SimdTiled across 1/2/4/8T!
        for algo in [
            CpuAttentionAlgorithm::Auto,
            CpuAttentionAlgorithm::SimdStandard,
            CpuAttentionAlgorithm::SimdTiled,
        ] {
            let m_1t = DecoderModel::load_from_bytes(
                &rif,
                CpuBackend::with_config(
                    CpuBackendConfig::default()
                        .with_mode(CpuExecutionMode::Optimized)
                        .with_threads(1)
                        .with_attention_algorithm(algo),
                ),
            )
            .unwrap();
            if tied {
                assert!(m_1t.token_embedding().ptr_eq(m_1t.output_weight()));
            }
            assert_eq!(m_1t.backend().kernel_report().transformed_weight_bytes, 0);

            let mut c_1t = m_1t
                .create_kv_cache(
                    Some(200),
                    KvCacheConfig::default().with_initial_capacity(16),
                )
                .unwrap();
            let pre_1t = m_1t.prefill(&prompt, &mut c_1t).unwrap();
            let unc_1t = m_1t.forward_last_logits(&prompt).unwrap();
            assert_within_tol(
                &pre_1t,
                &unc_1t,
                3e-5,
                2e-5,
                &format!("{name} {algo}: cached vs uncached 1T"),
            );
            assert_within_tol(
                &pre_1t,
                &ref_pre,
                2e-4,
                2e-4,
                &format!("{name} {algo}: 1T prefill vs scalar"),
            );

            let mut toks_1t = vec![argmax(&pre_1t)];
            let mut dec_logits_1t = Vec::new();
            for _ in 0..4 {
                let l = m_1t
                    .decode_token(*toks_1t.last().unwrap(), &mut c_1t)
                    .unwrap();
                toks_1t.push(argmax(&l));
                dec_logits_1t.push(l);
            }
            assert_eq!(
                toks_1t, ref_tokens,
                "{name} {algo}: greedy token parity vs scalar"
            );

            // Thread-count invariance across 2T, 4T, 8T for the SAME algorithm (bit-exact!).
            for t_cnt in [2usize, 4, 8] {
                let m_t = DecoderModel::load_from_bytes(
                    &rif,
                    CpuBackend::with_config(
                        CpuBackendConfig::default()
                            .with_mode(CpuExecutionMode::Optimized)
                            .with_threads(t_cnt)
                            .with_attention_algorithm(algo),
                    ),
                )
                .unwrap();
                let mut c_t = m_t
                    .create_kv_cache(
                        Some(200),
                        KvCacheConfig::default().with_initial_capacity(16),
                    )
                    .unwrap();
                let pre_t = m_t.prefill(&prompt, &mut c_t).unwrap();
                assert_bits_equal(
                    &pre_t,
                    &pre_1t,
                    &format!("{name} {algo} {t_cnt}T vs 1T prefill"),
                );
                let mut tok = argmax(&pre_t);
                for (step, expected_dec) in dec_logits_1t.iter().enumerate() {
                    let l = m_t.decode_token(tok, &mut c_t).unwrap();
                    assert_bits_equal(
                        &l,
                        expected_dec,
                        &format!("{name} {algo} {t_cnt}T vs 1T decode step {step}"),
                    );
                    tok = argmax(&l);
                }
            }

            // Repeated deterministic execution + seeded stochastic determinism on the same 4T model.
            let m_4t = DecoderModel::load_from_bytes(
                &rif,
                CpuBackend::with_config(
                    CpuBackendConfig::default()
                        .with_mode(CpuExecutionMode::Optimized)
                        .with_threads(4)
                        .with_attention_algorithm(algo),
                ),
            )
            .unwrap();
            let mut c_r = m_4t
                .create_kv_cache(
                    Some(200),
                    KvCacheConfig::default().with_initial_capacity(32),
                )
                .unwrap();
            let stoch_cfg = SamplingConfig {
                temperature: 0.7,
                top_k: Some(8),
                top_p: 0.9,
                repetition_penalty: 1.1,
                seed: 2026,
            };
            let mut run_stoch = || -> Vec<u32> {
                c_r.reset();
                let mut sampler = Sampler::new(stoch_cfg.clone()).unwrap();
                let mut seq = prompt.clone();
                let mut l = m_4t.prefill(&prompt, &mut c_r).unwrap();
                let mut out = Vec::new();
                for _ in 0..4 {
                    let t = sampler.sample(&l, &seq).unwrap();
                    out.push(t);
                    seq.push(t);
                    l = m_4t.decode_token(t, &mut c_r).unwrap();
                }
                out
            };
            let s1 = run_stoch();
            let s2 = run_stoch();
            assert_eq!(
                s1, s2,
                "{name} {algo}: repeated seeded stochastic determinism"
            );
        }
    }
}

// ============================================================================
// Mid-Layer Rollback Fault Injection on Head-Major + Grouped Projections
// ============================================================================

struct Faulty5dBackend {
    inner: CpuBackend,
    fail_on_gqa_call: usize,
    gqa_calls: Cell<usize>,
}

impl Backend for Faulty5dBackend {
    type Weight = <CpuBackend as Backend>::Weight;
    type Tensor = <CpuBackend as Backend>::Tensor;
    type KvCache = CpuKvCache;

    fn capabilities(&self) -> ExecutionCapabilities {
        self.inner.capabilities()
    }
    fn create_kv_cache(
        &self,
        spec: KvCacheSpec,
        config: KvCacheConfig,
    ) -> BackendResult<Self::KvCache> {
        self.inner.create_kv_cache(spec, config)
    }
    fn reserve_kv_cache(
        &self,
        cache: &mut Self::KvCache,
        target_tokens: usize,
    ) -> BackendResult<()> {
        self.inner.reserve_kv_cache(cache, target_tokens)
    }
    fn cached_causal_gqa(
        &self,
        cache: &mut Self::KvCache,
        layer: usize,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        start_pos: usize,
        scale: f32,
    ) -> BackendResult<Self::Tensor> {
        let n = self.gqa_calls.get();
        self.gqa_calls.set(n + 1);
        if n == self.fail_on_gqa_call {
            return Err(BackendError::Execution {
                op: "cached_causal_gqa",
                message: "injected 5D mid-layer fault".into(),
            });
        }
        self.inner
            .cached_causal_gqa(cache, layer, q, k, v, start_pos, scale)
    }
    fn commit_kv_cache(&self, cache: &mut Self::KvCache, new_seq_len: usize) -> BackendResult<()> {
        self.inner.commit_kv_cache(cache, new_seq_len)
    }
    fn rollback_kv_cache(&self, cache: &mut Self::KvCache) {
        self.inner.rollback_kv_cache(cache)
    }
    fn upload_dense_weight(
        &self,
        dtype: DType,
        shape: Vec<usize>,
        raw: Vec<u8>,
    ) -> BackendResult<Self::Weight> {
        self.inner.upload_dense_weight(dtype, shape, raw)
    }
    fn upload_quantized_weight(
        &self,
        enc: BlockEncoding,
        shape: Vec<usize>,
        packed: Vec<u8>,
    ) -> BackendResult<Self::Weight> {
        self.inner.upload_quantized_weight(enc, shape, packed)
    }
    fn weight_encoding(&self, w: &Self::Weight) -> WeightEncoding {
        self.inner.weight_encoding(w)
    }
    fn weight_shape<'a>(&self, w: &'a Self::Weight) -> &'a [usize] {
        self.inner.weight_shape(w)
    }
    fn weight_byte_len(&self, w: &Self::Weight) -> usize {
        self.inner.weight_byte_len(w)
    }
    fn tensor_shape<'a>(&self, t: &'a Self::Tensor) -> &'a [usize] {
        self.inner.tensor_shape(t)
    }
    fn tensor_to_f32_vec(&self, t: &Self::Tensor) -> BackendResult<Vec<f32>> {
        self.inner.tensor_to_f32_vec(t)
    }
    fn embedding_lookup(
        &self,
        table: &Self::Weight,
        token_ids: &[u32],
    ) -> BackendResult<Self::Tensor> {
        self.inner.embedding_lookup(table, token_ids)
    }
    fn rms_norm(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        eps: f32,
    ) -> BackendResult<Self::Tensor> {
        self.inner.rms_norm(input, weight, eps)
    }
    fn matvec(&self, input: &Self::Tensor, weight: &Self::Weight) -> BackendResult<Self::Tensor> {
        self.inner.matvec(input, weight)
    }
    fn matmul(&self, input: &Self::Tensor, weight: &Self::Weight) -> BackendResult<Self::Tensor> {
        self.inner.matmul(input, weight)
    }
    fn linear(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        bias: Option<&Self::Weight>,
    ) -> BackendResult<Self::Tensor> {
        self.inner.linear(input, weight, bias)
    }
    fn linear_grouped(
        &self,
        input: &Self::Tensor,
        projections: &[LinearProjection<'_, Self::Weight>],
    ) -> BackendResult<Vec<Self::Tensor>> {
        self.inner.linear_grouped(input, projections)
    }
    fn reshape(&self, input: &Self::Tensor, shape: Vec<usize>) -> BackendResult<Self::Tensor> {
        self.inner.reshape(input, shape)
    }
    fn rope_split_half(
        &self,
        input: &Self::Tensor,
        theta: f32,
        start_pos: usize,
    ) -> BackendResult<Self::Tensor> {
        self.inner.rope_split_half(input, theta, start_pos)
    }
    fn causal_gqa(
        &self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        scale: f32,
    ) -> BackendResult<Self::Tensor> {
        self.inner.causal_gqa(q, k, v, scale)
    }
    fn add(&self, a: &Self::Tensor, b: &Self::Tensor) -> BackendResult<Self::Tensor> {
        self.inner.add(a, b)
    }
    fn swiglu(&self, gate: &Self::Tensor, up: &Self::Tensor) -> BackendResult<Self::Tensor> {
        self.inner.swiglu(gate, up)
    }
    fn slice_last_row(&self, input: &Self::Tensor) -> BackendResult<Self::Tensor> {
        self.inner.slice_last_row(input)
    }
}

#[test]
fn mid_layer_failure_rolls_back_head_major_kv_cache_atomically_and_allows_recovery() {
    let rif = build_decoder_rif(FixtureFamily::DhirV1, true, true, 77);
    let backend = Faulty5dBackend {
        inner: CpuBackend::with_threads(4).unwrap(),
        fail_on_gqa_call: 3, // Succeeds prefill (calls 0, 1); fails decode step 1 at layer 1 (call 3)
        gqa_calls: Cell::new(0),
    };
    let model = DecoderModel::load_from_bytes(&rif, backend).unwrap();
    let mut cache = model
        .create_kv_cache(Some(64), KvCacheConfig::default().with_initial_capacity(4))
        .unwrap();
    assert_eq!(cache.layout(), CpuKvCacheLayout::HeadMajor);

    let prompt = [1u32, 4, 7, 2, 9];
    let pre_logits = model.prefill(&prompt, &mut cache).unwrap();
    assert_eq!(cache.seq_len(), 5);
    assert_eq!(cache.layer_lens(), vec![5, 5]);

    // Decode step fails at layer 1 after layer 0 already appended -> must roll back cleanly!
    let err = model
        .decode_token(argmax(&pre_logits), &mut cache)
        .unwrap_err();
    assert!(matches!(
        err,
        ModelError::Backend(BackendError::Execution { .. })
    ));
    assert_eq!(cache.seq_len(), 5);
    assert_eq!(cache.layer_lens(), vec![5, 5]);
    assert_eq!(cache.layer_head_keys(0, 0).unwrap().len(), 5 * 16);

    // Subsequent decode succeeds cleanly and matches a fresh unfailed model bit-for-bit!
    let recovered = model.decode_token(argmax(&pre_logits), &mut cache).unwrap();
    assert_eq!(cache.seq_len(), 6);
    assert_eq!(cache.layer_lens(), vec![6, 6]);

    let clean_model =
        DecoderModel::load_from_bytes(&rif, CpuBackend::with_threads(4).unwrap()).unwrap();
    let mut clean_cache = clean_model
        .create_kv_cache(Some(64), KvCacheConfig::default().with_initial_capacity(4))
        .unwrap();
    let clean_pre = clean_model.prefill(&prompt, &mut clean_cache).unwrap();
    let clean_dec = clean_model
        .decode_token(argmax(&clean_pre), &mut clean_cache)
        .unwrap();
    assert_bits_equal(
        &recovered,
        &clean_dec,
        "recovered decode after head-major rollback",
    );
}
