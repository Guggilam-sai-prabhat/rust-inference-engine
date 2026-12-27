//! Runtime Milestone 5C conformance tests: native multithreaded CPU inference.
//!
//! Verifies parallel execution (2, 4, and 8 threads) bit-for-bit against Runtime
//! 5B single-threaded optimized execution (`threads = 1`) and within documented
//! tolerances against the `#![forbid(unsafe_code)]` scalar reference
//! (`CpuReferenceBackend`) across:
//! - All 3 dense dtypes (`F32`, `F16`, `BF16`) and all 10 RIF 1.1 block encodings
//! - Uneven matrix dimensions, narrow-N/tall-M fallback, and large vocab heads
//! - Dense and mixed-quantized Llama (`LlamaV2`) and Dhir (`DhirV1`) models
//! - Tied and untied embeddings/output projections (zero weight duplication)
//! - Cached (`prefill` + `decode_token`) and uncached (`forward_logits`) execution
//! - Repeated deterministic execution with persistent worker & buffer pool reuse
//! - Thread-pool error/panic handling, KV cache rollback, and sequence isolation
#![forbid(unsafe_code)]

use engine_backend::{
    Backend, BackendError, BlockEncoding, ExecutionCapabilities, KvCache, KvCacheConfig,
    KvCacheSpec, Result as BackendResult, SequenceId, WeightEncoding,
};
use engine_backend_cpu::{
    CpuBackend, CpuBackendConfig, CpuExecutionMode, CpuKvCache, CpuReferenceBackend, CpuTensor,
    CpuThreadPool, ThreadCount, MAX_CPU_THREADS,
};
use engine_format::{
    write, BlockFieldType, DType, Limits, ModelMetadata, Provenance, SectionInput, TensorEncoding,
    TensorInput, TensorSource,
};
use engine_models::{DecoderModel, ModelError};
use serde_json::{json, Map};
use std::cell::Cell;
use std::collections::BTreeMap;

// ============================================================================
// Deterministic generators & verification helpers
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
            "{ctx}: index {i} exceeded tolerance: actual={a}, expected={e}, abs={abs} > allowed={allowed}"
        );
    }
}

// ============================================================================
// 1. Dense Parallel Matvec, Matmul & Large Vocab Projection (Uneven Boundaries)
// ============================================================================

#[test]
fn dense_parallel_matvec_matmul_and_vocab_are_bit_identical_across_threads() {
    let scalar_ref = CpuReferenceBackend::new();
    let opt_1t = CpuBackend::with_threads(1).unwrap();
    let thread_backends = [
        (2usize, CpuBackend::with_threads(2).unwrap()),
        (4usize, CpuBackend::with_threads(4).unwrap()),
        (8usize, CpuBackend::with_threads(8).unwrap()),
    ];

    // Shapes covering:
    // - Below parallel threshold (tiny matrices)
    // - Uneven N above parallel threshold (193, 257, 577, 1025)
    // - Narrow-N, tall-M triggering PartitionM fallback (m=65, n=5, k=512)
    // - Strip-mined or multi-tile M > GEMM_MC (m=67, n=131, k=260)
    let shapes: &[(usize, usize, usize)] = &[
        (1, 17, 64),
        (7, 257, 260),
        (19, 577, 256),
        (65, 5, 512),
        (67, 131, 260),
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

            let w_1t = opt_1t
                .upload_dense_weight(dtype, vec![n, k], w_bytes.clone())
                .unwrap();
            let y1_1t = opt_1t.matvec(&x1, &w_1t).unwrap();
            let ym_1t = opt_1t.matmul(&xm, &w_1t).unwrap();

            for (threads, backend) in &thread_backends {
                let w_nt = backend
                    .upload_dense_weight(dtype, vec![n, k], w_bytes.clone())
                    .unwrap();
                let y1_nt = backend.matvec(&x1, &w_nt).unwrap();
                let ym_nt = backend.matmul(&xm, &w_nt).unwrap();

                assert_bits_equal(
                    y1_nt.as_slice(),
                    y1_1t.as_slice(),
                    &format!("dense {dtype} matvec [{n},{k}] {threads}T vs 1T"),
                );
                assert_bits_equal(
                    ym_nt.as_slice(),
                    ym_1t.as_slice(),
                    &format!("dense {dtype} matmul [{m},{n},{k}] {threads}T vs 1T"),
                );
                assert_within_tol(
                    y1_nt.as_slice(),
                    y1_ref.as_slice(),
                    5e-5,
                    1e-5,
                    &format!("dense {dtype} matvec [{n},{k}] {threads}T vs scalar"),
                );
                assert_within_tol(
                    ym_nt.as_slice(),
                    ym_ref.as_slice(),
                    5e-5,
                    1e-5,
                    &format!("dense {dtype} matmul [{m},{n},{k}] {threads}T vs scalar"),
                );
            }
        }
    }

    // Large vocabulary output projection (uneven N = 16,401 >= VOCAB_PROJ_MIN_ROWS).
    let vocab_n = 16_401usize;
    let vocab_k = 64usize;
    let w_vocab_bytes = det_dense_bytes(DType::F16, vocab_n * vocab_k, 9001, false);
    let xv = CpuTensor::from_vec(vec![1, vocab_k], det_f32_vec(vocab_k, 9002, 0.75)).unwrap();
    let w_ref = scalar_ref
        .upload_dense_weight(DType::F16, vec![vocab_n, vocab_k], w_vocab_bytes.clone())
        .unwrap();
    let y_ref = scalar_ref.matvec(&xv, &w_ref).unwrap();
    let w_1t = opt_1t
        .upload_dense_weight(DType::F16, vec![vocab_n, vocab_k], w_vocab_bytes.clone())
        .unwrap();
    let y_1t = opt_1t.matvec(&xv, &w_1t).unwrap();

    for (threads, backend) in &thread_backends {
        let w_nt = backend
            .upload_dense_weight(DType::F16, vec![vocab_n, vocab_k], w_vocab_bytes.clone())
            .unwrap();
        let before_dispatches = backend.thread_pool_stats().parallel_dispatches;
        let y_nt = backend.matvec(&xv, &w_nt).unwrap();
        assert!(
            backend.thread_pool_stats().parallel_dispatches > before_dispatches,
            "large vocab projection must dispatch in parallel on {threads}T"
        );
        assert_bits_equal(
            y_nt.as_slice(),
            y_1t.as_slice(),
            &format!("F16 vocab [{vocab_n},{vocab_k}] {threads}T vs 1T"),
        );
        assert_within_tol(
            y_nt.as_slice(),
            y_ref.as_slice(),
            5e-5,
            1e-5,
            &format!("F16 vocab [{vocab_n},{vocab_k}] {threads}T vs scalar"),
        );
    }
}

// ============================================================================
// 2. All 10 Quantized Encodings Parallel Matvec, Matmul & Large Vocab Parity
// ============================================================================

#[test]
fn all_ten_quantized_encodings_parallel_are_bit_identical_across_threads() {
    let scalar_ref = CpuReferenceBackend::new();
    let opt_1t = CpuBackend::with_threads(1).unwrap();
    let thread_backends = [
        (2usize, CpuBackend::with_threads(2).unwrap()),
        (4usize, CpuBackend::with_threads(4).unwrap()),
        (8usize, CpuBackend::with_threads(8).unwrap()),
    ];

    for (enc_idx, encoding) in BlockEncoding::ALL.into_iter().enumerate() {
        let b = encoding.block_elements();
        // Choose uneven N and K large enough (`273 * 512 = 139,776 >= 2 * 49,152`)
        // to trigger parallel matvec and parallel matmul for every encoding including Q8_0.
        let k = 512usize;
        let n = 273usize; // Uneven: not divisible by 2, 4, 8, or 16!
        let m = 11usize;
        let num_blocks = n * (k / b);
        let packed = det_packed_blocks(encoding, num_blocks, (enc_idx * 131 + 17) as u64);
        let x1 =
            CpuTensor::from_vec(vec![1, k], det_f32_vec(k, (enc_idx + 1) as u64, 0.75)).unwrap();
        let xm = CpuTensor::from_vec(vec![m, k], det_f32_vec(m * k, (enc_idx + 101) as u64, 0.75))
            .unwrap();

        let w_ref = scalar_ref
            .upload_quantized_weight(encoding, vec![n, k], packed.clone())
            .unwrap();
        let y1_ref = scalar_ref.matvec(&x1, &w_ref).unwrap();
        let ym_ref = scalar_ref.matmul(&xm, &w_ref).unwrap();

        let w_1t = opt_1t
            .upload_quantized_weight(encoding, vec![n, k], packed.clone())
            .unwrap();
        let y1_1t = opt_1t.matvec(&x1, &w_1t).unwrap();
        let ym_1t = opt_1t.matmul(&xm, &w_1t).unwrap();

        let abs_tol = match encoding {
            BlockEncoding::Q6_K | BlockEncoding::Q3_K => 3e-4,
            _ => 5e-5,
        };

        for (threads, backend) in &thread_backends {
            let w_nt = backend
                .upload_quantized_weight(encoding, vec![n, k], packed.clone())
                .unwrap();
            let before = backend.thread_pool_stats().parallel_dispatches;
            let y1_nt = backend.matvec(&x1, &w_nt).unwrap();
            let ym_nt = backend.matmul(&xm, &w_nt).unwrap();
            assert!(
                backend.thread_pool_stats().parallel_dispatches >= before + 2,
                "{encoding} must dispatch both matvec and matmul in parallel on {threads}T"
            );
            assert_bits_equal(
                y1_nt.as_slice(),
                y1_1t.as_slice(),
                &format!("{encoding} matvec [{n},{k}] {threads}T vs 1T"),
            );
            assert_bits_equal(
                ym_nt.as_slice(),
                ym_1t.as_slice(),
                &format!("{encoding} matmul [{m},{n},{k}] {threads}T vs 1T"),
            );
            assert_within_tol(
                y1_nt.as_slice(),
                y1_ref.as_slice(),
                abs_tol,
                2e-5,
                &format!("{encoding} matvec [{n},{k}] {threads}T vs scalar"),
            );
            assert_within_tol(
                ym_nt.as_slice(),
                ym_ref.as_slice(),
                abs_tol,
                2e-5,
                &format!("{encoding} matmul [{m},{n},{k}] {threads}T vs scalar"),
            );
        }
    }

    // Quantized large vocabulary head (Q8_0, uneven N = 16,401).
    let vocab_n = 16_401usize;
    let vocab_k = 64usize;
    let packed_v = det_packed_blocks(BlockEncoding::Q8_0, vocab_n * (vocab_k / 32), 5555);
    let xv = CpuTensor::from_vec(vec![1, vocab_k], det_f32_vec(vocab_k, 5556, 0.5)).unwrap();
    let w_1t = opt_1t
        .upload_quantized_weight(
            BlockEncoding::Q8_0,
            vec![vocab_n, vocab_k],
            packed_v.clone(),
        )
        .unwrap();
    let y_1t = opt_1t.matvec(&xv, &w_1t).unwrap();
    for (threads, backend) in &thread_backends {
        let w_nt = backend
            .upload_quantized_weight(
                BlockEncoding::Q8_0,
                vec![vocab_n, vocab_k],
                packed_v.clone(),
            )
            .unwrap();
        let y_nt = backend.matvec(&xv, &w_nt).unwrap();
        assert_bits_equal(
            y_nt.as_slice(),
            y_1t.as_slice(),
            &format!("Q8_0 vocab [{vocab_n},{vocab_k}] {threads}T vs 1T"),
        );
    }
}

// ============================================================================
// 3. End-to-End Dense & Mixed Quantized Models (Llama & Dhir, Tied & Untied)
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
fn dense_and_mixed_llama_and_dhir_models_are_bit_identical_across_1_2_4_8_threads() {
    let mut dense_roles = BTreeMap::new();
    dense_roles.insert(
        "token_embedding.weight".into(),
        RoleStorage::Dense(DType::F16),
    );
    for l in 0..2 {
        dense_roles.insert(
            format!("layers.{l}.attention.query.weight"),
            RoleStorage::Dense(DType::F16),
        );
        dense_roles.insert(
            format!("layers.{l}.attention.key.weight"),
            RoleStorage::Dense(DType::BF16),
        );
        dense_roles.insert(
            format!("layers.{l}.attention.value.weight"),
            RoleStorage::Dense(DType::F32),
        );
        dense_roles.insert(
            format!("layers.{l}.attention.output.weight"),
            RoleStorage::Dense(DType::F16),
        );
        dense_roles.insert(
            format!("layers.{l}.ffn.gate.weight"),
            RoleStorage::Dense(DType::F16),
        );
        dense_roles.insert(
            format!("layers.{l}.ffn.up.weight"),
            RoleStorage::Dense(DType::BF16),
        );
        dense_roles.insert(
            format!("layers.{l}.ffn.down.weight"),
            RoleStorage::Dense(DType::F32),
        );
    }

    let mut mixed_roles = BTreeMap::new();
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

    // Dimensions >= 256/512/1024 ensure all matvec, matmul, vocab, and GQA ops
    // actively cross parallel thresholds on 2/4/8 threads!
    let fixtures = [
        (
            "llama-v2-dense-tied",
            ModelFixture {
                architecture: "org.rif.llama",
                config_version: 2,
                dhir: false,
                vocab: 320,
                hidden: 256,
                intermediate: 512,
                layers: 2,
                q_heads: 4,
                kv_heads: 2,
                head_dim: 64,
                max_pos: 64,
                tied: true,
                role_storage: dense_roles,
            },
        ),
        (
            "llama-v2-mixed-untied",
            ModelFixture {
                architecture: "org.rif.llama",
                config_version: 2,
                dhir: false,
                vocab: 320,
                hidden: 256,
                intermediate: 512,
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
            "dhir-v1-mixed-tied",
            ModelFixture {
                architecture: "org.rif.dhir",
                config_version: 1,
                dhir: true,
                vocab: 320,
                hidden: 256,
                intermediate: 512,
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

    let prompt: Vec<u32> = (0..18u32).map(|i| (i * 13 + 5) % 320).collect();
    let decode_tokens = [41u32, 7, 199, 250];

    for (name, fixture) in fixtures {
        let rif = build_rif(&fixture);
        let ref_model = DecoderModel::load_from_bytes(&rif, CpuReferenceBackend::new()).unwrap();
        let opt_1t_model =
            DecoderModel::load_from_bytes(&rif, CpuBackend::with_threads(1).unwrap()).unwrap();

        let ref_uncached = ref_model.forward_last_logits(&prompt).unwrap();
        let opt1_uncached = opt_1t_model.forward_last_logits(&prompt).unwrap();

        let mut cache_1t = opt_1t_model
            .create_kv_cache(None, KvCacheConfig::default().with_initial_capacity(32))
            .unwrap();
        let opt1_pre = opt_1t_model.prefill(&prompt, &mut cache_1t).unwrap();
        let mut opt1_dec_steps = Vec::new();
        for &tok in &decode_tokens {
            opt1_dec_steps.push(opt_1t_model.decode_token(tok, &mut cache_1t).unwrap());
        }

        for threads in [2usize, 4, 8] {
            let backend = CpuBackend::with_threads(threads).unwrap();
            let model = DecoderModel::load_from_bytes(&rif, backend).unwrap();

            // Verify tied ownership and zero weight duplication.
            assert_eq!(
                model.token_embedding().ptr_eq(model.output_weight()),
                fixture.tied,
                "{name} {threads}T: tied weight ownership mismatch"
            );
            assert_eq!(
                model.unique_weight_bytes(),
                ref_model.unique_weight_bytes(),
                "{name} {threads}T: weight bytes diverged"
            );
            let krep_init = model.backend().kernel_report();
            assert_eq!(krep_init.worker_count, threads);
            assert_eq!(krep_init.background_threads, threads - 1);
            assert_eq!(krep_init.transformed_weight_bytes, 0);

            // Uncached forward must be bit-for-bit identical to 1T optimized and close to scalar ref.
            let uncached_nt = model.forward_last_logits(&prompt).unwrap();
            assert_bits_equal(
                &uncached_nt,
                &opt1_uncached,
                &format!("{name} {threads}T uncached vs 1T"),
            );
            assert_within_tol(
                &uncached_nt,
                &ref_uncached,
                5e-4,
                1e-4,
                &format!("{name} {threads}T uncached vs scalar"),
            );

            // Cached prefill + multi-token decode must be bit-for-bit identical to 1T optimized.
            let mut cache_nt = model
                .create_kv_cache(None, KvCacheConfig::default().with_initial_capacity(32))
                .unwrap();
            let pre_nt = model.prefill(&prompt, &mut cache_nt).unwrap();
            assert_bits_equal(
                &pre_nt,
                &opt1_pre,
                &format!("{name} {threads}T cached prefill vs 1T"),
            );
            assert_within_tol(
                &pre_nt,
                &ref_uncached,
                5e-4,
                1e-4,
                &format!("{name} {threads}T cached prefill vs scalar"),
            );

            for (step_idx, &tok) in decode_tokens.iter().enumerate() {
                let dec_nt = model.decode_token(tok, &mut cache_nt).unwrap();
                assert_bits_equal(
                    &dec_nt,
                    &opt1_dec_steps[step_idx],
                    &format!("{name} {threads}T decode step {step_idx} vs 1T"),
                );
            }

            // Confirm parallel dispatches actually occurred on this model.
            let krep_done = model.backend().kernel_report();
            assert!(
                krep_done.parallel_dispatches > 0,
                "{name} {threads}T expected parallel_dispatches > 0"
            );
        }
    }
}

// ============================================================================
// 4. Repeated Deterministic Execution, Worker Reuse & Buffer Pool Reuse
// ============================================================================

#[test]
fn repeated_deterministic_execution_reuses_workers_and_buffers() {
    let fixture = ModelFixture {
        architecture: "org.rif.llama",
        config_version: 2,
        dhir: false,
        vocab: 256,
        hidden: 256,
        intermediate: 512,
        layers: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 64,
        max_pos: 64,
        tied: true,
        role_storage: BTreeMap::new(),
    };
    let rif = build_rif(&fixture);
    let model = DecoderModel::load_from_bytes(&rif, CpuBackend::with_threads(4).unwrap()).unwrap();
    let prompt = [1u32, 9, 17, 25, 33, 41, 49, 57, 65, 73, 81, 89];

    let mut cache = model
        .create_kv_cache(None, KvCacheConfig::default().with_initial_capacity(32))
        .unwrap();

    let mut baseline_pre: Option<Vec<f32>> = None;
    let mut baseline_dec: Option<Vec<f32>> = None;
    let mut prev_dispatches = 0u64;

    for run in 0..5 {
        cache.reset();
        let pre = model.prefill(&prompt, &mut cache).unwrap();
        let dec1 = model.decode_token(100, &mut cache).unwrap();
        let dec2 = model.decode_token(101, &mut cache).unwrap();

        let dispatches = model.backend().thread_pool_stats().parallel_dispatches;
        assert!(
            dispatches > prev_dispatches,
            "run {run}: expected persistent pool dispatches to increase"
        );
        prev_dispatches = dispatches;

        if let Some(ref exp_pre) = baseline_pre {
            assert_bits_equal(&pre, exp_pre, &format!("repeat run {run} prefill"));
        } else {
            baseline_pre = Some(pre);
        }
        let combined = [dec1, dec2].concat();
        if let Some(ref exp_dec) = baseline_dec {
            assert_bits_equal(&combined, exp_dec, &format!("repeat run {run} decode"));
        } else {
            baseline_dec = Some(combined);
        }
    }

    let buf_stats = model.backend().buffer_pool_stats();
    assert!(
        buf_stats.reuse_hits > 0,
        "expected steady-state activation buffer pool reuse hits"
    );
    let krep = model.backend().kernel_report();
    assert!(krep.peak_worker_scratch_bytes > 0);
    assert!(krep.peak_worker_scratch_bytes <= 8 * 1024 * 1024);
}

// ============================================================================
// 5. Thread-Pool Error Handling, KV Cache Rollback & Sequence Isolation
// ============================================================================

struct FaultyParallelBackend {
    inner: CpuBackend,
    fail_on_layer: Cell<Option<usize>>,
}

impl Backend for FaultyParallelBackend {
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
            return Err(BackendError::ResourceLimit(
                "injected parallel fault".into(),
            ));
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
fn thread_pool_errors_scalar_pinning_kv_rollback_and_sequence_isolation() {
    // 1. Thread config validation errors.
    assert!(CpuBackend::with_threads(0).is_err());
    assert!(CpuBackend::with_threads(MAX_CPU_THREADS + 1).is_err());
    assert!(
        CpuBackend::try_with_config(CpuBackendConfig::default().with_decode_threads(0)).is_err()
    );
    assert!(
        CpuBackend::try_with_config(CpuBackendConfig::default().with_prefill_threads(0)).is_err()
    );

    // ScalarReference forces 1 worker (0 background threads) even if threads=Fixed(4) was set.
    let scalar_forced = CpuBackend::try_with_config(
        CpuBackendConfig::default()
            .with_mode(CpuExecutionMode::ScalarReference)
            .with_thread_count(ThreadCount::Fixed(4)),
    )
    .unwrap();
    assert_eq!(scalar_forced.worker_count(), 1);
    assert_eq!(scalar_forced.kernel_report().background_threads, 0);

    // Explicit pool error & panic propagation.
    let pool = CpuThreadPool::try_new(4).unwrap();
    let mut unit = ();
    let err = pool
        .execute_split(
            4,
            false,
            &mut unit,
            |_, _, _| Ok(()),
            |wid, _, _| {
                if wid == 1 {
                    Err(BackendError::Execution {
                        op: "test",
                        message: "worker error".into(),
                    })
                } else {
                    Ok(())
                }
            },
            |_, _, _, _| Ok(()),
        )
        .unwrap_err();
    assert!(matches!(err, BackendError::Execution { .. }));

    // 2. KV cache rollback and sequence isolation under 4-thread parallel execution.
    let fixture = ModelFixture {
        architecture: "org.rif.llama",
        config_version: 2,
        dhir: false,
        vocab: 256,
        hidden: 256,
        intermediate: 512,
        layers: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 64,
        max_pos: 64,
        tied: true,
        role_storage: BTreeMap::new(),
    };
    let rif = build_rif(&fixture);
    let backend = FaultyParallelBackend {
        inner: CpuBackend::with_threads(4).unwrap(),
        fail_on_layer: Cell::new(None),
    };
    let model = DecoderModel::load_from_bytes(&rif, backend).unwrap();
    let mut cache = model
        .create_kv_cache(None, KvCacheConfig::default().with_initial_capacity(32))
        .unwrap();

    let _ = model.prefill(&[1, 2, 3, 4, 5, 6], &mut cache).unwrap();
    assert_eq!(cache.seq_len(), 6);
    assert_eq!(cache.layer_lens(), vec![6, 6]);

    // Inject fault at layer 1 after layer 0 appended under 4T execution.
    model.backend().fail_on_layer.set(Some(1));
    let err = model.decode_token(7, &mut cache).unwrap_err();
    assert!(matches!(
        err,
        ModelError::Backend(BackendError::ResourceLimit(_))
    ));
    assert_eq!(cache.seq_len(), 6);
    assert_eq!(cache.layer_lens(), vec![6, 6]);

    // Clear fault and verify exact recovery against uncached 4T forward.
    model.backend().fail_on_layer.set(None);
    let recovered = model.decode_token(7, &mut cache).unwrap();
    let uncached = model.forward_last_logits(&[1, 2, 3, 4, 5, 6, 7]).unwrap();
    assert_eq!(cache.seq_len(), 7);
    assert_within_tol(
        &recovered,
        &uncached,
        1e-4,
        1e-4,
        "4T post-rollback recovery",
    );

    // Sequence isolation under 4T execution: two interleaved independent caches
    // plus reset_for_sequence replay must match bit-for-bit.
    let mut seq_a = model
        .create_kv_cache(None, KvCacheConfig::for_sequence(SequenceId(10), 8 << 20))
        .unwrap();
    let mut seq_b = model
        .create_kv_cache(None, KvCacheConfig::for_sequence(SequenceId(20), 8 << 20))
        .unwrap();
    let _ = model.prefill(&[10, 11, 12, 13], &mut seq_a).unwrap();
    let _ = model.prefill(&[50, 51, 52, 53, 54], &mut seq_b).unwrap();
    let a_step = model.decode_token(14, &mut seq_a).unwrap();
    let b_step = model.decode_token(55, &mut seq_b).unwrap();
    assert_eq!(seq_a.seq_len(), 5);
    assert_eq!(seq_b.seq_len(), 6);
    assert_ne!(a_step, b_step);

    seq_b.reset_for_sequence(SequenceId(30));
    let _ = model.prefill(&[10, 11, 12, 13], &mut seq_b).unwrap();
    let b_replay = model.decode_token(14, &mut seq_b).unwrap();
    assert_bits_equal(&b_replay, &a_step, "4T sequence isolation & reset replay");
}
