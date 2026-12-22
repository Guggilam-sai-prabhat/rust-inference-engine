use engine_backend::{Backend, BackendError};
use engine_backend_cpu::{CpuReferenceBackend, CpuReferenceConfig};
use engine_format::checkpoint;
use engine_format::runtime::{AdmissionError, Profile};
use engine_format::{
    write, DType, Limits, ModelMetadata, Provenance, TensorEncoding, TensorInput, TensorSource,
};
use engine_models::{DecoderModel, ModelError};
use engine_tensor::{bf16_bits_to_f32, f16_bits_to_f32};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone)]
struct SyntheticSpec {
    architecture: &'static str,
    config_version: u32,
    vocab: usize,
    hidden: usize,
    intermediate: usize,
    layers: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    max_pos: usize,
    rope_theta: f64,
    rms_eps: f64,
    tied: bool,
    dhir: bool,
}

fn det_val(seed: u64, idx: usize) -> f32 {
    // Deterministic pseudo-random value in [-0.5, 0.5] that is exact in BF16/F16 when quantized.
    let mut x = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add((idx as u64).wrapping_mul(1442695040888963407))
        .wrapping_add(1);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    let unit = ((x >> 40) as f32) / ((1u64 << 24) as f32);
    (unit - 0.5) * 0.8
}

fn encode_values(dtype: DType, vals: &[f32]) -> (Vec<u8>, Vec<f64>) {
    let mut bytes = Vec::new();
    let mut decoded = Vec::with_capacity(vals.len());
    match dtype {
        DType::F32 => {
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
                decoded.push(f64::from(v));
            }
        }
        DType::BF16 => {
            for &v in vals {
                let bits = (v.to_bits() >> 16) as u16;
                bytes.extend_from_slice(&bits.to_le_bytes());
                decoded.push(f64::from(bf16_bits_to_f32(bits)));
            }
        }
        DType::F16 => {
            for &v in vals {
                let bits = f32_to_f16_bits(v);
                bytes.extend_from_slice(&bits.to_le_bytes());
                decoded.push(f64::from(f16_bits_to_f32(bits)));
            }
        }
        _ => unreachable!(),
    }
    (bytes, decoded)
}

fn f32_to_f16_bits(val: f32) -> u16 {
    // Sufficient for finite moderate test values in [-2, 2].
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    if exp < -14 {
        return sign;
    }
    let f16_exp = ((exp + 15) as u16) << 10;
    let f16_frac = (frac >> 13) as u16;
    sign | f16_exp | f16_frac
}

fn build_rif(
    spec: &SyntheticSpec,
    override_cfg: Option<Map<String, Value>>,
) -> (Vec<u8>, BTreeMap<String, Vec<f64>>) {
    let q_width = spec.q_heads * spec.head_dim;
    let kv_width = spec.kv_heads * spec.head_dim;

    let mut role_defs: Vec<(String, Vec<u64>, DType, bool)> = vec![
        (
            "token_embedding.weight".into(),
            vec![spec.vocab as u64, spec.hidden as u64],
            DType::BF16,
            false,
        ),
        (
            "output.weight".into(),
            vec![spec.vocab as u64, spec.hidden as u64],
            DType::BF16,
            spec.tied,
        ),
        (
            "output_norm.weight".into(),
            vec![spec.hidden as u64],
            DType::F32,
            false,
        ),
    ];

    for l in 0..spec.layers {
        role_defs.push((
            format!("layers.{l}.attention_norm.weight"),
            vec![spec.hidden as u64],
            DType::F32,
            false,
        ));
        role_defs.push((
            format!("layers.{l}.ffn_norm.weight"),
            vec![spec.hidden as u64],
            DType::F16,
            false,
        ));
        role_defs.push((
            format!("layers.{l}.attention.query.weight"),
            vec![q_width as u64, spec.hidden as u64],
            DType::F16,
            false,
        ));
        role_defs.push((
            format!("layers.{l}.attention.key.weight"),
            vec![kv_width as u64, spec.hidden as u64],
            DType::BF16,
            false,
        ));
        role_defs.push((
            format!("layers.{l}.attention.value.weight"),
            vec![kv_width as u64, spec.hidden as u64],
            DType::F32,
            false,
        ));
        role_defs.push((
            format!("layers.{l}.attention.output.weight"),
            vec![spec.hidden as u64, q_width as u64],
            DType::BF16,
            false,
        ));
        role_defs.push((
            format!("layers.{l}.ffn.gate.weight"),
            vec![spec.intermediate as u64, spec.hidden as u64],
            DType::F16,
            false,
        ));
        role_defs.push((
            format!("layers.{l}.ffn.up.weight"),
            vec![spec.intermediate as u64, spec.hidden as u64],
            DType::BF16,
            false,
        ));
        role_defs.push((
            format!("layers.{l}.ffn.down.weight"),
            vec![spec.hidden as u64, spec.intermediate as u64],
            DType::F32,
            false,
        ));
        if spec.dhir {
            role_defs.push((
                format!("layers.{l}.attention.query_norm.weight"),
                vec![spec.head_dim as u64],
                DType::F32,
                false,
            ));
            role_defs.push((
                format!("layers.{l}.attention.key_norm.weight"),
                vec![spec.head_dim as u64],
                DType::BF16,
                false,
            ));
        }
    }
    role_defs.sort_by(|a, b| a.0.cmp(&b.0));

    let emb_id = role_defs
        .iter()
        .position(|(name, _, _, _)| name == "token_embedding.weight")
        .unwrap() as u32
        + 1;

    let mut decoded_weights: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut owned_bytes: Vec<(usize, Vec<u8>)> = Vec::new();
    for (idx, (name, shape, dtype, is_alias)) in role_defs.iter().enumerate() {
        if *is_alias {
            continue;
        }
        let numel: usize = shape.iter().map(|&d| d as usize).product();
        let is_norm = name.ends_with("norm.weight");
        let vals: Vec<f32> = (0..numel)
            .map(|i| {
                let v = det_val((idx as u64) + 17, i);
                if is_norm {
                    1.0 + v
                } else {
                    v
                }
            })
            .collect();
        let (bytes, dec) = encode_values(*dtype, &vals);
        decoded_weights.insert(name.clone(), dec);
        owned_bytes.push((idx, bytes));
    }
    if spec.tied {
        let emb = decoded_weights["token_embedding.weight"].clone();
        decoded_weights.insert("output.weight".into(), emb);
    }

    let mut owned_slices: Vec<Option<&[u8]>> = vec![None; role_defs.len()];
    for (idx, bytes) in &owned_bytes {
        owned_slices[*idx] = Some(bytes.as_slice());
    }
    let mut inputs = Vec::with_capacity(role_defs.len());
    for ((idx, (name, shape, dtype, is_alias)), slice_slot) in
        role_defs.iter().enumerate().zip(owned_slices.iter_mut())
    {
        let id = (idx as u32) + 1;
        let source = if *is_alias {
            TensorSource::Shared(emb_id)
        } else {
            TensorSource::Data(slice_slot.as_mut().unwrap())
        };
        inputs.push(TensorInput {
            id,
            name: name.as_str(),
            dtype: *dtype,
            encoding: TensorEncoding::Raw,
            shape: shape.as_slice(),
            source,
        });
    }

    let configuration = override_cfg.unwrap_or_else(|| {
        let Value::Object(map) = json!({
            "vocab_size": spec.vocab,
            "hidden_size": spec.hidden,
            "intermediate_size": spec.intermediate,
            "layer_count": spec.layers,
            "max_position_embeddings": spec.max_pos,
            "attention": {
                "causal": true,
                "query_heads": spec.q_heads,
                "kv_heads": spec.kv_heads,
                "head_dim": spec.head_dim,
                "bias": false,
                "dropout": 0.0,
                "qk_norm": if spec.dhir { "per_head_rms_before_rope" } else { "none" },
            },
            "rope": {
                "theta": spec.rope_theta,
                "layout": "split_half",
                "type": "default",
                "parameters": null,
            },
            "normalization": {
                "kind": "rms",
                "epsilon": spec.rms_eps,
                "placement": "pre_sublayer",
            },
            "mlp": {
                "kind": "gated",
                "activation": "silu",
                "bias": false,
            },
            "tied_embeddings": spec.tied,
        }) else {
            unreachable!()
        };
        map
    });

    let metadata = ModelMetadata {
        architecture: spec.architecture.into(),
        configuration_version: spec.config_version,
        configuration,
        provenance: Provenance::default(),
    };
    let mut out = Vec::new();
    write(&mut out, &metadata, &mut inputs, &mut [], Limits::default()).unwrap();
    (out, decoded_weights)
}

/// Independent f64 reference implementation of the Llama/Dhir decoder forward pass.
fn reference_forward_f64(
    spec: &SyntheticSpec,
    weights: &BTreeMap<String, Vec<f64>>,
    tokens: &[u32],
) -> Vec<f64> {
    let s = tokens.len();
    let h = spec.hidden;
    let i_dim = spec.intermediate;
    let qh = spec.q_heads;
    let kvh = spec.kv_heads;
    let d = spec.head_dim;
    let q_w = qh * d;
    let kv_w = kvh * d;

    let rms = |x: &[f64], w: &[f64], dim: usize| -> Vec<f64> {
        let mut out = vec![0.0; x.len()];
        for (src, dst) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
            let mean_sq = src.iter().map(|v| v * v).sum::<f64>() / (dim as f64);
            let inv = 1.0 / (mean_sq + spec.rms_eps).sqrt();
            for j in 0..dim {
                dst[j] = src[j] * inv * w[j];
            }
        }
        out
    };

    let matmul = |x: &[f64], m: usize, k: usize, w: &[f64], n: usize| -> Vec<f64> {
        let mut out = vec![0.0; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0;
                for p in 0..k {
                    acc += x[r * k + p] * w[c * k + p];
                }
                out[r * n + c] = acc;
            }
        }
        out
    };

    let rope = |x: &[f64], heads: usize| -> Vec<f64> {
        let mut out = vec![0.0; x.len()];
        let half = d / 2;
        for t in 0..s {
            for head in 0..heads {
                let base = t * heads * d + head * d;
                for j in 0..half {
                    let inv_freq = 1.0 / spec.rope_theta.powf((2 * j) as f64 / (d as f64));
                    let angle = (t as f64) * inv_freq;
                    let (c, sn) = (angle.cos(), angle.sin());
                    let x0 = x[base + j];
                    let x1 = x[base + j + half];
                    out[base + j] = x0 * c - x1 * sn;
                    out[base + j + half] = x1 * c + x0 * sn;
                }
            }
        }
        out
    };

    let emb = &weights["token_embedding.weight"];
    let mut hidden = vec![0.0; s * h];
    for (t, &tok) in tokens.iter().enumerate() {
        let row = tok as usize;
        hidden[t * h..(t + 1) * h].copy_from_slice(&emb[row * h..(row + 1) * h]);
    }

    for l in 0..spec.layers {
        let norm = rms(
            &hidden,
            &weights[&format!("layers.{l}.attention_norm.weight")],
            h,
        );
        let mut q = matmul(
            &norm,
            s,
            h,
            &weights[&format!("layers.{l}.attention.query.weight")],
            q_w,
        );
        let mut k = matmul(
            &norm,
            s,
            h,
            &weights[&format!("layers.{l}.attention.key.weight")],
            kv_w,
        );
        let v = matmul(
            &norm,
            s,
            h,
            &weights[&format!("layers.{l}.attention.value.weight")],
            kv_w,
        );
        if spec.dhir {
            q = rms(
                &q,
                &weights[&format!("layers.{l}.attention.query_norm.weight")],
                d,
            );
            k = rms(
                &k,
                &weights[&format!("layers.{l}.attention.key_norm.weight")],
                d,
            );
        }
        q = rope(&q, qh);
        k = rope(&k, kvh);

        let scale = (d as f64).powf(-0.5);
        let group = qh / kvh;
        let mut attn = vec![0.0; s * q_w];
        for head in 0..qh {
            let kv_head = head / group;
            for t in 0..s {
                let mut scores = Vec::with_capacity(t + 1);
                let mut max_s = f64::NEG_INFINITY;
                for kp in 0..=t {
                    let mut dot = 0.0;
                    for j in 0..d {
                        dot += q[t * q_w + head * d + j] * k[kp * kv_w + kv_head * d + j];
                    }
                    let sc = dot * scale;
                    if sc > max_s {
                        max_s = sc;
                    }
                    scores.push(sc);
                }
                let exps: Vec<f64> = scores.iter().map(|sc| (sc - max_s).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for kp in 0..=t {
                    let p = exps[kp] / sum;
                    for j in 0..d {
                        attn[t * q_w + head * d + j] += p * v[kp * kv_w + kv_head * d + j];
                    }
                }
            }
        }
        let attn_out = matmul(
            &attn,
            s,
            q_w,
            &weights[&format!("layers.{l}.attention.output.weight")],
            h,
        );
        for j in 0..hidden.len() {
            hidden[j] += attn_out[j];
        }

        let norm = rms(&hidden, &weights[&format!("layers.{l}.ffn_norm.weight")], h);
        let gate = matmul(
            &norm,
            s,
            h,
            &weights[&format!("layers.{l}.ffn.gate.weight")],
            i_dim,
        );
        let up = matmul(
            &norm,
            s,
            h,
            &weights[&format!("layers.{l}.ffn.up.weight")],
            i_dim,
        );
        let gated: Vec<f64> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let mlp_out = matmul(
            &gated,
            s,
            i_dim,
            &weights[&format!("layers.{l}.ffn.down.weight")],
            h,
        );
        for j in 0..hidden.len() {
            hidden[j] += mlp_out[j];
        }
    }

    let hidden = rms(&hidden, &weights["output_norm.weight"], h);
    matmul(&hidden, s, h, &weights["output.weight"], spec.vocab)
}

fn max_abs_diff(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected.iter())
        .map(|(&a, &e)| (f64::from(a) - e).abs())
        .fold(0.0f64, f64::max)
}

#[test]
fn llama_v1_tied_gqa_forward_matches_reference_and_preserves_causality() {
    let spec = SyntheticSpec {
        architecture: "org.rif.llama",
        config_version: 1,
        vocab: 11,
        hidden: 8,
        intermediate: 12,
        layers: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 2,
        max_pos: 16,
        rope_theta: 10_000.0,
        rms_eps: 1e-5,
        tied: true,
        dhir: false,
    };
    let (rif_bytes, ref_weights) = build_rif(&spec, None);
    let model = DecoderModel::load_from_bytes(&rif_bytes, CpuReferenceBackend::new()).unwrap();
    assert_eq!(model.profile(), Profile::LlamaV1);
    assert!(model.token_embedding().ptr_eq(model.output_weight()));
    // 2 layers * 9 + 3 roles = 21 logical roles, 20 unique owners (output aliases embedding).
    assert_eq!(model.unique_owner_count(), 20);

    // Single token (exercises matvec)
    let logits_1 = model.forward_logits(&[3]).unwrap();
    let expected_1 = reference_forward_f64(&spec, &ref_weights, &[3]);
    assert!(max_abs_diff(&logits_1, &expected_1) < 1e-5);

    // Multi-token (exercises matmul + causal GQA + RoPE)
    let tokens = [3, 7, 1, 9];
    let logits_4 = model.forward_logits(&tokens).unwrap();
    let expected_4 = reference_forward_f64(&spec, &ref_weights, &tokens);
    assert!(max_abs_diff(&logits_4, &expected_4) < 1e-5);

    // Causal prefix invariance: position 0 of [3, 7, 1, 9] equals [3].
    let prefix_diff = logits_1
        .iter()
        .zip(&logits_4[..spec.vocab])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(prefix_diff < 1e-6, "causal prefix drift: {prefix_diff}");
}

#[test]
fn dhir_v1_qk_norm_forward_matches_reference_and_shares_tied_weights() {
    let spec = SyntheticSpec {
        architecture: "org.rif.dhir",
        config_version: 1,
        vocab: 13,
        hidden: 8,
        intermediate: 10,
        layers: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 2,
        max_pos: 32,
        rope_theta: 1_000_000.0,
        rms_eps: 1e-6,
        tied: true,
        dhir: true,
    };
    let (rif_bytes, ref_weights) = build_rif(&spec, None);
    let model = DecoderModel::load_from_bytes(&rif_bytes, CpuReferenceBackend::new()).unwrap();
    assert_eq!(model.profile(), Profile::DhirV1);
    assert!(model.token_embedding().ptr_eq(model.output_weight()));
    // 2 layers * 11 + 3 = 25 logical roles, 24 unique owners.
    assert_eq!(model.unique_owner_count(), 24);

    let tokens = [0, 5, 12];
    let logits = model.forward_logits(&tokens).unwrap();
    let expected = reference_forward_f64(&spec, &ref_weights, &tokens);
    let diff = max_abs_diff(&logits, &expected);
    assert!(diff < 1e-5, "Dhir forward max abs diff {diff}");
}

#[test]
fn llama_v2_untied_and_dense_gguf_converted_rif_execute() {
    let spec = SyntheticSpec {
        architecture: "org.rif.llama",
        config_version: 2,
        vocab: 9,
        hidden: 6,
        intermediate: 8,
        layers: 1,
        q_heads: 3,
        kv_heads: 1,
        head_dim: 2,
        max_pos: 16,
        rope_theta: 10_000.0,
        rms_eps: 1e-5,
        tied: false,
        dhir: false,
    };
    let (rif_bytes, ref_weights) = build_rif(&spec, None);
    let model = DecoderModel::load_from_bytes(&rif_bytes, CpuReferenceBackend::new()).unwrap();
    assert_eq!(model.profile(), Profile::LlamaV2);
    assert!(!model.token_embedding().ptr_eq(model.output_weight()));
    assert_eq!(model.unique_owner_count(), 12);
    let logits = model.forward_logits(&[2, 8]).unwrap();
    let expected = reference_forward_f64(&spec, &ref_weights, &[2, 8]);
    assert!(max_abs_diff(&logits, &expected) < 1e-5);

    // Also verify a real GGUF-converted dense RIF 1.1 fixture!
    let dir = tempfile::tempdir().unwrap();
    let dense_gguf = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/gguf/llama-dense.gguf"
    ));
    let dense_rif = dir.path().join("dense.rif");
    checkpoint::convert(dense_gguf, &dense_rif, &checkpoint::Options::default()).unwrap();
    let model = DecoderModel::load_from_path(&dense_rif, CpuReferenceBackend::new()).unwrap();
    assert_eq!(model.profile(), Profile::LlamaV2);
    let logits = model.forward_logits(&[0, 1]).unwrap();
    assert_eq!(logits.len(), 2 * model.config().vocab_size);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn rejects_unsupported_features_quantized_role_mismatch_and_execution_bounds() {
    // 1. Packed quantized GGUF RIF now executes on CpuReferenceBackend (Milestone 4),
    //    while a dense-only capability declaration still rejects it explicitly at preflight.
    let dir = tempfile::tempdir().unwrap();
    let mixed_gguf = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/gguf/llama-mixed.gguf"
    ));
    let mixed_rif = dir.path().join("mixed.rif");
    checkpoint::convert(mixed_gguf, &mixed_rif, &checkpoint::Options::default()).unwrap();

    // Verify native quantized execution succeeds on the default CPU backend.
    let q_model = DecoderModel::load_from_path(&mixed_rif, CpuReferenceBackend::new()).unwrap();
    assert_eq!(q_model.profile(), Profile::LlamaV2);
    assert!(q_model.quantized_weight_bytes() > 0);
    let q_logits = q_model.forward_logits(&[0, 1]).unwrap();
    assert_eq!(q_logits.len(), 2 * q_model.config().vocab_size);
    assert!(q_logits.iter().all(|v| v.is_finite()));

    // Verify preflight explicitly rejects packed encodings when a backend declares dense-only support.
    let mut dense_only_caps = CpuReferenceBackend::new().capabilities();
    dense_only_caps.supported_embedding_block_encodings = &[];
    dense_only_caps.supported_linear_block_encodings = &[];
    let preflight = engine_models::DecoderPreflight::new(dense_only_caps);
    let reader = engine_format::RifReader::open(&mixed_rif).unwrap();
    let err = engine_format::runtime::AdmittedModel::admit(reader, &preflight)
        .expect_err("dense-only preflight must reject quantized RIF");
    assert!(
        matches!(err, AdmissionError::Tensor { .. }),
        "unexpected error: {err}"
    );
    assert!(err.to_string().contains("packed block encoding"));

    // 2. Unknown configuration revision rejected before backend.
    let mut bad_rev = SyntheticSpec {
        architecture: "org.rif.llama",
        config_version: 99,
        vocab: 8,
        hidden: 4,
        intermediate: 6,
        layers: 1,
        q_heads: 2,
        kv_heads: 1,
        head_dim: 2,
        max_pos: 16,
        rope_theta: 10_000.0,
        rms_eps: 1e-5,
        tied: true,
        dhir: false,
    };
    let (rif_bytes, _) = build_rif(&bad_rev, None);
    let err = DecoderModel::load_from_bytes(&rif_bytes, CpuReferenceBackend::new())
        .err()
        .unwrap();
    assert!(matches!(
        err,
        ModelError::Admission(AdmissionError::Profile { revision: 99, .. })
    ));

    // 3. Unsupported RoPE scaling, MLP activation, bias, and mismatched QK norm.
    bad_rev.config_version = 1;
    for (patch_key, patch_val, expected_substr) in [
        (
            "rope",
            json!({"theta": 10000.0, "layout": "split_half", "type": "yarn", "parameters": null}),
            "rope.type",
        ),
        (
            "mlp",
            json!({"kind": "gated", "activation": "gelu", "bias": false}),
            "mlp.activation",
        ),
        (
            "mlp",
            json!({"kind": "gated", "activation": "silu", "bias": true}),
            "MLP projection biases",
        ),
        (
            "attention",
            json!({"causal": true, "query_heads": 2, "kv_heads": 1, "head_dim": 2, "bias": false, "dropout": 0.0, "qk_norm": "per_head_rms_before_rope"}),
            "qk_norm",
        ),
    ] {
        let mut cfg = json!({
            "vocab_size": 8, "hidden_size": 4, "intermediate_size": 6,
            "layer_count": 1, "max_position_embeddings": 16,
            "attention": {"causal": true, "query_heads": 2, "kv_heads": 1, "head_dim": 2, "bias": false, "dropout": 0.0, "qk_norm": "none"},
            "rope": {"theta": 10000.0, "layout": "split_half", "type": "default", "parameters": null},
            "normalization": {"kind": "rms", "epsilon": 1e-5, "placement": "pre_sublayer"},
            "mlp": {"kind": "gated", "activation": "silu", "bias": false},
            "tied_embeddings": true,
        });
        cfg[patch_key] = patch_val;
        let Value::Object(map) = cfg else {
            unreachable!()
        };
        let (rif_bytes, _) = build_rif(&bad_rev, Some(map));
        let err = DecoderModel::load_from_bytes(&rif_bytes, CpuReferenceBackend::new())
            .err()
            .unwrap();
        assert!(
            err.to_string().contains(expected_substr),
            "expected {expected_substr:?} in {err}"
        );
    }

    // 4. Weight memory budget enforcement (unique owner bytes) and runtime input bounds.
    let (rif_bytes, _) = build_rif(&bad_rev, None);
    let tiny_budget = CpuReferenceBackend::with_config(CpuReferenceConfig {
        max_weight_bytes: 16,
        max_context_len: 16,
        ..CpuReferenceConfig::default()
    });
    let err = DecoderModel::load_from_bytes(&rif_bytes, tiny_budget)
        .err()
        .unwrap();
    assert!(err.to_string().contains("exceeds backend budget"));

    let short_ctx = CpuReferenceBackend::with_config(CpuReferenceConfig {
        max_weight_bytes: 1 << 20,
        max_context_len: 2,
        ..CpuReferenceConfig::default()
    });
    let model = DecoderModel::load_from_bytes(&rif_bytes, short_ctx).unwrap();
    assert!(matches!(
        model.forward_logits(&[]),
        Err(ModelError::InvalidInput(_))
    ));
    assert!(matches!(
        model.forward_logits(&[0, 1, 2]),
        Err(ModelError::InvalidInput(_))
    ));
    assert!(matches!(
        model.forward_logits(&[99]),
        Err(ModelError::Backend(BackendError::TokenOutOfBounds {
            token_id: 99,
            vocab_size: 8
        }))
    ));
}
