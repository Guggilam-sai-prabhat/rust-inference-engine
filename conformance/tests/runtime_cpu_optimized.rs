//! Runtime Milestone 5B conformance tests: CPU kernel dispatch, optimized dense
//! and quantized (`Q8_0`, `Q5_0`, `Q4_K`, `Q6_K`, plus all 10 encodings)
//! operators, scalar fallback, and end-to-end Llama & Dhir model parity.
//!
//! Every optimized kernel and execution tier (`Auto`, `X86Avx2Fma` non-F16C,
//! `Optimized + Scalar` fallback) is verified directly against the bit-exact
//! `#![forbid(unsafe_code)]` scalar reference (`CpuReferenceBackend`).
#![forbid(unsafe_code)]

use engine_backend::{
    Backend, BackendError, BlockEncoding, ExecutionCapabilities, KvCache, KvCacheConfig,
    KvCacheSpec, Result as BackendResult, SequenceId, WeightEncoding,
};
use engine_backend_cpu::{
    CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuKvCache, CpuReferenceBackend, CpuTensor,
    SimdTier,
};
use engine_format::checkpoint;
use engine_format::{
    write, BlockFieldType, DType, Limits, ModelMetadata, Provenance, SectionInput, TensorEncoding,
    TensorInput, TensorSource,
};
use engine_models::{DecoderModel, ModelError};
use serde_json::{json, Map};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::Path;

// ============================================================================
// Deterministic generators & tolerance helpers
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
            (unit - 0.5) * 0.5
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
            // Include subnormals, signed zeros, and normal values.
            const SPECIALS: &[u16] = &[0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x3c00, 0xbc00];
            for i in 0..count {
                let f16 = if !norm_gain {
                    if let Some(&sp) = SPECIALS.get(i) {
                        sp
                    } else {
                        let v = next_f();
                        let bits = v.to_bits();
                        let sign = ((bits >> 16) & 0x8000) as u16;
                        let exp = ((bits >> 23) & 0xff) as i32 - 127;
                        let frac = bits & 0x007f_ffff;
                        if exp < -14 {
                            sign
                        } else {
                            sign | (((exp + 15) as u16) << 10) | ((frac >> 13) as u16)
                        }
                    }
                } else {
                    let v = next_f();
                    let bits = v.to_bits();
                    let sign = ((bits >> 16) & 0x8000) as u16;
                    let exp = ((bits >> 23) & 0xff) as i32 - 127;
                    let frac = bits & 0x007f_ffff;
                    if exp < -14 {
                        sign
                    } else {
                        sign | (((exp + 15) as u16) << 10) | ((frac >> 13) as u16)
                    }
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
        0x2000, // 0.0078125
        0xa000, // -0.0078125
        0x1c00, // 0.00390625
        0x9c00, // -0.00390625
        0x2400, // 0.015625
        0xa400, // -0.015625
        0x1800, // 0.001953125
        0x0010, // positive subnormal
        0x8010, // negative subnormal
        0x0000, // +0.0
        0x8000, // -0.0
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
            "{ctx}: index {i} exceeded tolerance: actual={a}, expected={e}, abs={abs} > allowed={allowed}"
        );
    }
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

fn test_backends() -> Vec<(&'static str, CpuBackend)> {
    let mut list = vec![
        ("auto", CpuBackend::new()),
        ("optimized", CpuBackend::optimized()),
        (
            "opt-scalar-fallback",
            CpuBackend::with_config(
                CpuBackendConfig::default()
                    .with_mode(CpuExecutionMode::Optimized)
                    .with_tier_override(SimdTier::Scalar),
            ),
        ),
    ];
    if CpuBackend::new()
        .cpu_capabilities()
        .supports_tier(SimdTier::X86Avx2Fma)
    {
        list.push((
            "avx2-fma-no-f16c",
            CpuBackend::with_config(
                CpuBackendConfig::default()
                    .with_mode(CpuExecutionMode::Optimized)
                    .with_tier_override(SimdTier::X86Avx2Fma),
            ),
        ));
    }
    list
}

// ============================================================================
// 1. Operator-level tests: Dense (F32, F16, BF16) across vector/tile boundaries
// ============================================================================

#[test]
fn dense_matvec_and_matmul_match_scalar_reference_across_all_boundaries() {
    let scalar_ref = CpuReferenceBackend::new();
    let scalar_mode = CpuBackend::scalar();
    let optimized_backends = test_backends();

    // Cover vector-width tails (1..17), block/cache boundaries (32, 64, 256, 257),
    // and row/token panel tails (MR=6, NR=4, NR=2, MC=64, NC=64).
    let shapes: &[(usize, usize, usize)] = &[
        (1, 1, 1),
        (1, 3, 7),
        (2, 4, 8),
        (3, 5, 9),
        (5, 7, 15),
        (6, 8, 16),
        (7, 9, 17),
        (13, 17, 33),
        (34, 65, 257),
        (65, 67, 260),
    ];

    for dtype in [DType::F32, DType::F16, DType::BF16] {
        for &(m, n, k) in shapes {
            let w_bytes = det_dense_bytes(dtype, n * k, (m * 131 + n * 17 + k) as u64, false);
            let x1 = CpuTensor::from_vec(vec![1, k], det_f32_vec(k, (n + k) as u64, 1.0)).unwrap();
            let xm = CpuTensor::from_vec(vec![m, k], det_f32_vec(m * k, (m + n + k) as u64, 1.0))
                .unwrap();

            let w_ref = scalar_ref
                .upload_dense_weight(dtype, vec![n, k], w_bytes.clone())
                .unwrap();
            let y1_ref = scalar_ref.matvec(&x1, &w_ref).unwrap();
            let ym_ref = scalar_ref.matmul(&xm, &w_ref).unwrap();

            // Explicit ScalarReference mode must be bit-for-bit identical to CpuReferenceBackend.
            let w_sm = scalar_mode
                .upload_dense_weight(dtype, vec![n, k], w_bytes.clone())
                .unwrap();
            assert_bits_equal(
                scalar_mode.matvec(&x1, &w_sm).unwrap().as_slice(),
                y1_ref.as_slice(),
                &format!("scalar-mode {dtype} matvec [{n},{k}]"),
            );
            assert_bits_equal(
                scalar_mode.matmul(&xm, &w_sm).unwrap().as_slice(),
                ym_ref.as_slice(),
                &format!("scalar-mode {dtype} matmul [{m},{n},{k}]"),
            );

            for (label, backend) in &optimized_backends {
                let w_opt = backend
                    .upload_dense_weight(dtype, vec![n, k], w_bytes.clone())
                    .unwrap();
                let y1_opt = backend.matvec(&x1, &w_opt).unwrap();
                let ym_opt = backend.matmul(&xm, &w_opt).unwrap();
                assert_eq!(y1_opt.shape(), &[1, n]);
                assert_eq!(ym_opt.shape(), &[m, n]);
                assert_within_tol(
                    y1_opt.as_slice(),
                    y1_ref.as_slice(),
                    5e-5,
                    1e-5,
                    &format!("{label} {dtype} matvec [{n},{k}]"),
                );
                assert_within_tol(
                    ym_opt.as_slice(),
                    ym_ref.as_slice(),
                    5e-5,
                    1e-5,
                    &format!("{label} {dtype} matmul [{m},{n},{k}]"),
                );
                assert_eq!(backend.kernel_report().transformed_weight_bytes, 0);
            }
        }
    }
}

// ============================================================================
// 2. Operator-level tests: All 10 Quantized Encodings + Power-of-Two K=2048
// ============================================================================

#[test]
fn all_ten_quantized_encodings_match_scalar_reference_including_k2048_prefill() {
    let scalar_ref = CpuReferenceBackend::new();
    let scalar_mode = CpuBackend::scalar();
    let optimized_backends = test_backends();

    for (enc_idx, encoding) in BlockEncoding::ALL.into_iter().enumerate() {
        let b = encoding.block_elements();
        let test_cases: Vec<(usize, usize, usize)> = vec![
            (1, 1, b),
            (2, 3, b * 2),
            (6, 4, b * 2),
            (7, 5, b * 3),
            (34, 9, b * 2),
            (65, 65, b),
        ];

        for (m, n, k) in test_cases {
            let num_blocks = n * (k / b);
            let packed = det_packed_blocks(
                encoding,
                num_blocks,
                (enc_idx * 97 + m * 13 + n * 7 + k) as u64,
            );
            let x1 = CpuTensor::from_vec(vec![1, k], det_f32_vec(k, (n + k) as u64, 1.0)).unwrap();
            let xm = CpuTensor::from_vec(vec![m, k], det_f32_vec(m * k, (m + n + k) as u64, 1.0))
                .unwrap();

            let w_ref = scalar_ref
                .upload_quantized_weight(encoding, vec![n, k], packed.clone())
                .unwrap();
            let y1_ref = scalar_ref.matvec(&x1, &w_ref).unwrap();
            let ym_ref = scalar_ref.matmul(&xm, &w_ref).unwrap();

            // ScalarReference mode is bit-exact.
            let w_sm = scalar_mode
                .upload_quantized_weight(encoding, vec![n, k], packed.clone())
                .unwrap();
            assert_bits_equal(
                scalar_mode.matvec(&x1, &w_sm).unwrap().as_slice(),
                y1_ref.as_slice(),
                &format!("scalar-mode {encoding} matvec [{n},{k}]"),
            );
            assert_bits_equal(
                scalar_mode.matmul(&xm, &w_sm).unwrap().as_slice(),
                ym_ref.as_slice(),
                &format!("scalar-mode {encoding} matmul [{m},{n},{k}]"),
            );

            for (label, backend) in &optimized_backends {
                let w_opt = backend
                    .upload_quantized_weight(encoding, vec![n, k], packed.clone())
                    .unwrap();
                let y1_opt = backend.matvec(&x1, &w_opt).unwrap();
                let ym_opt = backend.matmul(&xm, &w_opt).unwrap();
                // Q6_K/Q3_K synthetic random blocks have large signed int8 scales (up to +-128 * 32)
                // whose 256-term dot products can have L1 norm ~1000 cancelling to ~0.3; 1-2 ULPs of
                // FP32 FMA + 8-lane SIMD reduction is <= 2.5e-4 (<= 5e-5 for all other encodings).
                let abs_tol = match encoding {
                    BlockEncoding::Q6_K | BlockEncoding::Q3_K => 2.5e-4,
                    _ => 5e-5,
                };
                assert_within_tol(
                    y1_opt.as_slice(),
                    y1_ref.as_slice(),
                    abs_tol,
                    2e-5,
                    &format!("{label} {encoding} matvec [{n},{k}]"),
                );
                assert_within_tol(
                    ym_opt.as_slice(),
                    ym_ref.as_slice(),
                    abs_tol,
                    2e-5,
                    &format!("{label} {encoding} matmul [{m},{n},{k}]"),
                );
            }
        }
    }

    // Explicitly verify power-of-two K=2048 stride case (the Runtime 5A L1d
    // cache conflict geometry in SmolLM2-1.7B) across prioritized K-quants & legacy quants.
    for encoding in [
        BlockEncoding::Q8_0,
        BlockEncoding::Q5_0,
        BlockEncoding::Q4_K,
        BlockEncoding::Q6_K,
    ] {
        let m = 34usize;
        let n = 17usize;
        let k = 2048usize;
        let packed = det_packed_blocks(encoding, n * (k / encoding.block_elements()), 777);
        let xm = CpuTensor::from_vec(vec![m, k], det_f32_vec(m * k, 888, 0.5)).unwrap();
        let w_ref = scalar_ref
            .upload_quantized_weight(encoding, vec![n, k], packed.clone())
            .unwrap();
        let ym_ref = scalar_ref.matmul(&xm, &w_ref).unwrap();

        let opt = CpuBackend::new();
        let w_opt = opt
            .upload_quantized_weight(encoding, vec![n, k], packed)
            .unwrap();
        let ym_opt = opt.matmul(&xm, &w_opt).unwrap();
        let abs_tol = if encoding == BlockEncoding::Q6_K {
            5e-4
        } else {
            1e-4
        };
        assert_within_tol(
            ym_opt.as_slice(),
            ym_ref.as_slice(),
            abs_tol,
            2e-5,
            &format!("K=2048 power-of-two {encoding} matmul"),
        );
        // Temporary A_pack buffer should stay bounded (<= 128 KiB for MC=64, KC=256).
        let peak_temp = opt.peak_temp_buffer_bytes();
        assert!(
            peak_temp > 0 && peak_temp <= 128 * 1024,
            "unexpected temp buffer size {peak_temp} bytes"
        );
    }
}

// ============================================================================
// 3. End-to-End Mixed-Encoding, Tied Weights, Llama & Dhir, Cached/Uncached
// ============================================================================

#[derive(Clone, Copy)]
enum RoleStorage {
    Dense(DType),
    Block(BlockEncoding),
}

struct ModelFixture<'a> {
    architecture: &'a str,
    config_version: u32,
    dhir: bool,
    vocab: usize,
    hidden: usize,
    intermediate: usize,
    layers: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    max_pos: usize,
    tied: bool,
    role_storage: BTreeMap<String, RoleStorage>,
}

fn build_rif(spec: &ModelFixture<'_>) -> Vec<u8> {
    let q_width = spec.q_heads * spec.head_dim;
    let kv_width = spec.kv_heads * spec.head_dim;
    let get =
        |name: &str, default: RoleStorage| spec.role_storage.get(name).copied().unwrap_or(default);

    let emb_store = get(
        "token_embedding.weight",
        RoleStorage::Block(BlockEncoding::Q8_0),
    );
    let out_store = if spec.tied {
        emb_store
    } else {
        get("output.weight", RoleStorage::Block(BlockEncoding::Q6_K))
    };

    let mut roles: Vec<(String, Vec<u64>, RoleStorage, bool, bool)> = vec![
        (
            "token_embedding.weight".into(),
            vec![spec.vocab as u64, spec.hidden as u64],
            emb_store,
            false,
            false,
        ),
        (
            "output.weight".into(),
            vec![spec.vocab as u64, spec.hidden as u64],
            out_store,
            spec.tied,
            false,
        ),
        (
            "output_norm.weight".into(),
            vec![spec.hidden as u64],
            RoleStorage::Dense(DType::F32),
            false,
            true,
        ),
    ];

    for layer in 0..spec.layers {
        let mut add = |name: String, shape: Vec<u64>, def: RoleStorage, is_norm: bool| {
            let st = get(&name, def);
            roles.push((name, shape, st, false, is_norm));
        };
        add(
            format!("layers.{layer}.attention_norm.weight"),
            vec![spec.hidden as u64],
            RoleStorage::Dense(DType::F32),
            true,
        );
        add(
            format!("layers.{layer}.ffn_norm.weight"),
            vec![spec.hidden as u64],
            RoleStorage::Dense(DType::F16),
            true,
        );
        add(
            format!("layers.{layer}.attention.query.weight"),
            vec![q_width as u64, spec.hidden as u64],
            RoleStorage::Block(BlockEncoding::Q4_K),
            false,
        );
        add(
            format!("layers.{layer}.attention.key.weight"),
            vec![kv_width as u64, spec.hidden as u64],
            RoleStorage::Block(BlockEncoding::Q5_0),
            false,
        );
        add(
            format!("layers.{layer}.attention.value.weight"),
            vec![kv_width as u64, spec.hidden as u64],
            RoleStorage::Block(BlockEncoding::Q6_K),
            false,
        );
        add(
            format!("layers.{layer}.attention.output.weight"),
            vec![spec.hidden as u64, q_width as u64],
            RoleStorage::Block(BlockEncoding::Q8_0),
            false,
        );
        add(
            format!("layers.{layer}.ffn.gate.weight"),
            vec![spec.intermediate as u64, spec.hidden as u64],
            RoleStorage::Dense(DType::F16),
            false,
        );
        add(
            format!("layers.{layer}.ffn.up.weight"),
            vec![spec.intermediate as u64, spec.hidden as u64],
            RoleStorage::Dense(DType::BF16),
            false,
        );
        add(
            format!("layers.{layer}.ffn.down.weight"),
            vec![spec.hidden as u64, spec.intermediate as u64],
            RoleStorage::Block(BlockEncoding::Q4_K),
            false,
        );
        if spec.dhir {
            add(
                format!("layers.{layer}.attention.query_norm.weight"),
                vec![spec.head_dim as u64],
                RoleStorage::Dense(DType::F32),
                true,
            );
            add(
                format!("layers.{layer}.attention.key_norm.weight"),
                vec![spec.head_dim as u64],
                RoleStorage::Dense(DType::BF16),
                true,
            );
        }
    }
    roles.sort_by(|a, b| a.0.cmp(&b.0));

    let emb_id = roles
        .iter()
        .position(|(n, _, _, _, _)| n == "token_embedding.weight")
        .unwrap() as u32
        + 1;

    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(roles.len());
    for (idx, (_, shape, st, alias, is_norm)) in roles.iter().enumerate() {
        if *alias {
            payloads.push(Vec::new());
            continue;
        }
        let shape_u: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        let bytes = match *st {
            RoleStorage::Dense(dt) => {
                let n: usize = shape_u.iter().product();
                det_dense_bytes(dt, n, 1000 + idx as u64, *is_norm)
            }
            RoleStorage::Block(enc) => {
                let nb = enc.checked_payload_bytes(&shape_u).unwrap() / enc.block_bytes();
                det_packed_blocks(enc, nb, 2000 + idx as u64)
            }
        };
        payloads.push(bytes);
    }

    let mut slices: Vec<&[u8]> = payloads.iter().map(Vec::as_slice).collect();
    let mut inputs: Vec<TensorInput<'_>> = roles
        .iter()
        .enumerate()
        .zip(slices.iter_mut())
        .map(|((idx, (name, shape, st, alias, _)), sl)| {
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
                source: if *alias {
                    TensorSource::Shared(emb_id)
                } else {
                    TensorSource::Data(sl)
                },
            }
        })
        .collect();

    let mut cfg = Map::new();
    cfg.insert("vocab_size".into(), json!(spec.vocab));
    cfg.insert("hidden_size".into(), json!(spec.hidden));
    cfg.insert("intermediate_size".into(), json!(spec.intermediate));
    cfg.insert("layer_count".into(), json!(spec.layers));
    cfg.insert("max_position_embeddings".into(), json!(spec.max_pos));
    cfg.insert(
        "attention".into(),
        json!({
            "causal": true,
            "query_heads": spec.q_heads,
            "kv_heads": spec.kv_heads,
            "head_dim": spec.head_dim,
            "bias": false,
            "dropout": 0.0,
            "qk_norm": if spec.dhir { "per_head_rms_before_rope" } else { "none" }
        }),
    );
    cfg.insert(
        "rope".into(),
        json!({
            "theta": if spec.dhir { 1_000_000.0 } else { 10_000.0 },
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
    cfg.insert("tied_embeddings".into(), json!(spec.tied));

    let metadata = ModelMetadata {
        architecture: spec.architecture.into(),
        configuration_version: spec.config_version,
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
fn end_to_end_mixed_llama_and_dhir_tied_and_untied_match_scalar_reference() {
    let mut mixed_roles = BTreeMap::new();
    // Exercise ALL 10 block encodings + F32/F16/BF16 dense in one 2-layer model!
    mixed_roles.insert(
        "token_embedding.weight".into(),
        RoleStorage::Block(BlockEncoding::Q8_0),
    );
    mixed_roles.insert(
        "output.weight".into(),
        RoleStorage::Block(BlockEncoding::Q6_K),
    );
    mixed_roles.insert(
        "layers.0.attention.query.weight".into(),
        RoleStorage::Block(BlockEncoding::Q4_0),
    );
    mixed_roles.insert(
        "layers.0.attention.key.weight".into(),
        RoleStorage::Block(BlockEncoding::Q4_1),
    );
    mixed_roles.insert(
        "layers.0.attention.value.weight".into(),
        RoleStorage::Block(BlockEncoding::Q5_0),
    );
    mixed_roles.insert(
        "layers.0.attention.output.weight".into(),
        RoleStorage::Block(BlockEncoding::Q5_1),
    );
    mixed_roles.insert(
        "layers.0.ffn.gate.weight".into(),
        RoleStorage::Block(BlockEncoding::Q2_K),
    );
    mixed_roles.insert(
        "layers.0.ffn.up.weight".into(),
        RoleStorage::Block(BlockEncoding::Q3_K),
    );
    mixed_roles.insert(
        "layers.0.ffn.down.weight".into(),
        RoleStorage::Dense(DType::BF16),
    );
    mixed_roles.insert(
        "layers.1.attention.query.weight".into(),
        RoleStorage::Block(BlockEncoding::Q4_K),
    );
    mixed_roles.insert(
        "layers.1.attention.key.weight".into(),
        RoleStorage::Block(BlockEncoding::Q5_K),
    );
    mixed_roles.insert(
        "layers.1.attention.value.weight".into(),
        RoleStorage::Block(BlockEncoding::Q6_K),
    );
    mixed_roles.insert(
        "layers.1.attention.output.weight".into(),
        RoleStorage::Block(BlockEncoding::Q8_0),
    );
    mixed_roles.insert(
        "layers.1.ffn.gate.weight".into(),
        RoleStorage::Dense(DType::F16),
    );
    mixed_roles.insert(
        "layers.1.ffn.up.weight".into(),
        RoleStorage::Dense(DType::F32),
    );
    mixed_roles.insert(
        "layers.1.ffn.down.weight".into(),
        RoleStorage::Block(BlockEncoding::Q4_K),
    );

    let configs = [
        (
            "llama-v2-untied-mixed",
            ModelFixture {
                architecture: "org.rif.llama",
                config_version: 2,
                dhir: false,
                vocab: 32,
                hidden: 256,
                intermediate: 256,
                layers: 2,
                q_heads: 4,
                kv_heads: 2,
                head_dim: 64,
                max_pos: 64,
                tied: false,
                role_storage: mixed_roles.clone(),
            },
        ),
        (
            "dhir-v1-tied-quantized",
            ModelFixture {
                architecture: "org.rif.dhir",
                config_version: 1,
                dhir: true,
                vocab: 32,
                hidden: 256,
                intermediate: 256,
                layers: 2,
                q_heads: 4,
                kv_heads: 2,
                head_dim: 64,
                max_pos: 64,
                tied: true,
                role_storage: mixed_roles,
            },
        ),
    ];

    let tokens = [3u32, 11, 0, 29, 7, 15, 4, 19, 2];

    for (name, fixture) in configs {
        let rif = build_rif(&fixture);
        let ref_model = DecoderModel::load_from_bytes(&rif, CpuReferenceBackend::new()).unwrap();
        let opt_model = DecoderModel::load_from_bytes(&rif, CpuBackend::new()).unwrap();

        // Preserve tied quantized weight ownership & packed residency (zero FP32 expansion).
        assert_eq!(
            opt_model
                .token_embedding()
                .ptr_eq(opt_model.output_weight()),
            fixture.tied,
            "{name}: tied ownership mismatch"
        );
        assert_eq!(
            opt_model.unique_weight_bytes(),
            ref_model.unique_weight_bytes()
        );
        assert_eq!(
            opt_model.backend().kernel_report().transformed_weight_bytes,
            0
        );

        // 1. Uncached full forward parity (multi-token prefill + vocab projection).
        let ref_uncached = ref_model.forward_logits(&tokens).unwrap();
        let opt_uncached = opt_model.forward_logits(&tokens).unwrap();
        assert_within_tol(
            &opt_uncached,
            &ref_uncached,
            2e-4,
            1e-4,
            &format!("{name} uncached forward"),
        );

        // 2. Cached prefill + incremental decode vs scalar reference AND vs opt uncached.
        let mut opt_cache = opt_model
            .create_kv_cache(None, KvCacheConfig::default().with_initial_capacity(16))
            .unwrap();
        let opt_pre = opt_model.prefill(&tokens[..6], &mut opt_cache).unwrap();
        let ref_pre = ref_model.forward_last_logits(&tokens[..6]).unwrap();
        assert_within_tol(
            &opt_pre,
            &ref_pre,
            2e-4,
            1e-4,
            &format!("{name} cached prefill vs ref"),
        );

        for idx in 6..tokens.len() {
            let opt_dec = opt_model.decode_token(tokens[idx], &mut opt_cache).unwrap();
            let ref_step = ref_model.forward_last_logits(&tokens[..=idx]).unwrap();
            let opt_uncached_step = opt_model.forward_last_logits(&tokens[..=idx]).unwrap();
            assert_within_tol(
                &opt_dec,
                &ref_step,
                2e-4,
                1e-4,
                &format!("{name} cached decode step {idx} vs scalar ref"),
            );
            assert_within_tol(
                &opt_dec,
                &opt_uncached_step,
                2e-4,
                1e-4,
                &format!("{name} cached vs uncached step {idx}"),
            );
        }

        // 3. Sequence isolation: independent caches for SequenceId(1) vs SequenceId(2)
        //    and reset reuse must produce identical logits.
        let mut seq_a = opt_model
            .create_kv_cache(None, KvCacheConfig::for_sequence(SequenceId(1), 4 << 20))
            .unwrap();
        let mut seq_b = opt_model
            .create_kv_cache(None, KvCacheConfig::for_sequence(SequenceId(2), 4 << 20))
            .unwrap();
        let _ = opt_model.prefill(&[1, 2, 3], &mut seq_a).unwrap();
        let _ = opt_model.prefill(&[20, 21, 22, 23], &mut seq_b).unwrap();
        let a_next = opt_model.decode_token(4, &mut seq_a).unwrap();
        let b_next = opt_model.decode_token(24, &mut seq_b).unwrap();
        assert_eq!(seq_a.seq_len(), 4);
        assert_eq!(seq_b.seq_len(), 5);
        assert_ne!(a_next, b_next);

        seq_b.reset_for_sequence(SequenceId(3));
        let _ = opt_model.prefill(&[1, 2, 3], &mut seq_b).unwrap();
        let b_replay = opt_model.decode_token(4, &mut seq_b).unwrap();
        assert_bits_equal(
            &b_replay,
            &a_next,
            &format!("{name} sequence isolation & reset replay"),
        );
    }
}

// ============================================================================
// 4. Real GGUF-Converted Fixture (`llama-mixed.gguf`) Parity
// ============================================================================

#[test]
fn real_gguf_mixed_fixture_optimized_matches_scalar_reference() {
    let gguf_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/gguf/llama-mixed.gguf");
    let dir = tempfile::tempdir().unwrap();
    let rif_path = dir.path().join("llama-mixed.rif");
    checkpoint::convert(&gguf_path, &rif_path, &checkpoint::Options::default()).unwrap();

    let ref_model = DecoderModel::load_from_path(&rif_path, CpuReferenceBackend::new()).unwrap();
    let opt_model = DecoderModel::load_from_path(&rif_path, CpuBackend::new()).unwrap();

    let tokens = [0u32, 1, 2, 1];
    let ref_logits = ref_model.forward_logits(&tokens).unwrap();
    let opt_logits = opt_model.forward_logits(&tokens).unwrap();
    assert_within_tol(
        &opt_logits,
        &ref_logits,
        2e-4,
        1e-4,
        "llama-mixed.gguf optimized vs scalar reference",
    );

    let mut cache = opt_model
        .create_kv_cache(None, KvCacheConfig::default().with_initial_capacity(8))
        .unwrap();
    let pre = opt_model.prefill(&tokens[..3], &mut cache).unwrap();
    let ref_pre = ref_model.forward_last_logits(&tokens[..3]).unwrap();
    assert_within_tol(&pre, &ref_pre, 2e-4, 1e-4, "llama-mixed.gguf prefill");
    let dec = opt_model.decode_token(tokens[3], &mut cache).unwrap();
    let ref_dec = ref_model.forward_last_logits(&tokens).unwrap();
    assert_within_tol(&dec, &ref_dec, 2e-4, 1e-4, "llama-mixed.gguf decode");
}

// ============================================================================
// 5. KV Cache Transactional Rollback on Optimized CpuBackend
// ============================================================================

struct FaultyOptimizedBackend {
    inner: CpuBackend,
    fail_on_layer: Cell<Option<usize>>,
}

impl Backend for FaultyOptimizedBackend {
    type Weight = <CpuBackend as Backend>::Weight;
    type Tensor = <CpuBackend as Backend>::Tensor;
    type KvCache = CpuKvCache;

    fn capabilities(&self) -> ExecutionCapabilities {
        self.inner.capabilities()
    }
    fn create_kv_cache(&self, spec: KvCacheSpec, cfg: KvCacheConfig) -> BackendResult<CpuKvCache> {
        self.inner.create_kv_cache(spec, cfg)
    }
    fn reserve_kv_cache(&self, cache: &mut CpuKvCache, target_tokens: usize) -> BackendResult<()> {
        self.inner.reserve_kv_cache(cache, target_tokens)
    }
    fn cached_causal_gqa(
        &self,
        cache: &mut CpuKvCache,
        layer: usize,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        start_pos: usize,
        scale: f32,
    ) -> BackendResult<Self::Tensor> {
        if self.fail_on_layer.get() == Some(layer) {
            return Err(BackendError::ResourceLimit("injected fault".into()));
        }
        self.inner
            .cached_causal_gqa(cache, layer, q, k, v, start_pos, scale)
    }
    fn commit_kv_cache(&self, cache: &mut CpuKvCache, new_seq_len: usize) -> BackendResult<()> {
        self.inner.commit_kv_cache(cache, new_seq_len)
    }
    fn rollback_kv_cache(&self, cache: &mut CpuKvCache) {
        self.inner.rollback_kv_cache(cache);
    }
    fn upload_dense_weight(
        &self,
        dtype: DType,
        shape: Vec<usize>,
        raw_le_bytes: Vec<u8>,
    ) -> BackendResult<Self::Weight> {
        self.inner.upload_dense_weight(dtype, shape, raw_le_bytes)
    }
    fn upload_quantized_weight(
        &self,
        encoding: BlockEncoding,
        shape: Vec<usize>,
        packed_bytes: Vec<u8>,
    ) -> BackendResult<Self::Weight> {
        self.inner
            .upload_quantized_weight(encoding, shape, packed_bytes)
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
    fn embedding_lookup(&self, table: &Self::Weight, ids: &[u32]) -> BackendResult<Self::Tensor> {
        self.inner.embedding_lookup(table, ids)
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
fn optimized_backend_kv_cache_rollback_leaves_state_consistent() {
    let fixture = ModelFixture {
        architecture: "org.rif.llama",
        config_version: 2,
        dhir: false,
        vocab: 16,
        hidden: 256,
        intermediate: 256,
        layers: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 64,
        max_pos: 32,
        tied: true,
        role_storage: BTreeMap::new(),
    };
    let rif = build_rif(&fixture);
    let backend = FaultyOptimizedBackend {
        inner: CpuBackend::new(),
        fail_on_layer: Cell::new(None),
    };
    let model = DecoderModel::load_from_bytes(&rif, backend).unwrap();
    let mut cache = model
        .create_kv_cache(None, KvCacheConfig::default().with_initial_capacity(16))
        .unwrap();

    let _ = model.prefill(&[1, 2, 3], &mut cache).unwrap();
    assert_eq!(cache.seq_len(), 3);
    assert_eq!(cache.layer_lens(), vec![3, 3]);

    // Inject fault at layer 1 (after layer 0 has already appended!).
    model.backend().fail_on_layer.set(Some(1));
    let err = model.decode_token(4, &mut cache).unwrap_err();
    assert!(matches!(
        err,
        ModelError::Backend(BackendError::ResourceLimit(_))
    ));
    // Rollback must restore ALL layers to length 3.
    assert_eq!(cache.seq_len(), 3);
    assert_eq!(cache.layer_lens(), vec![3, 3]);

    // Clearing fault allows clean recovery matching an uncached forward pass.
    model.backend().fail_on_layer.set(None);
    let recovered = model.decode_token(4, &mut cache).unwrap();
    let expected = model.forward_last_logits(&[1, 2, 3, 4]).unwrap();
    assert_eq!(cache.seq_len(), 4);
    assert_within_tol(&recovered, &expected, 2e-4, 1e-4, "post-rollback recovery");
}
