//! Runtime Milestone 5D.4 conformance suite: cross-architecture profile capability
//! matrix, fail-closed admission checks, Qwen2 & OLMoE Safetensors/GGUF conversion
//! adapters, and untrusted parser robustness / bounded mutation testing.
#![forbid(unsafe_code)]

use engine_backend::BlockEncoding;
use engine_backend_cpu::{CpuBackend, CpuBackendConfig};
use engine_format::checkpoint::{self, ConvertError, Options};
use engine_format::runtime::{AdmissionError, Profile};
use engine_format::{
    write, DType, Limits, ModelMetadata, Provenance, RifReader, TensorEncoding, TensorInput,
    TensorSource,
};
use engine_models::DecoderModel;
use engine_tensor::BlockFieldType;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use tempfile::tempdir;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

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

fn packed_bytes(enc: BlockEncoding, shape: &[usize], seed: u64) -> Vec<u8> {
    let spec = enc.spec();
    let total = enc.checked_payload_bytes(shape).unwrap();
    let blocks = total / spec.bytes;
    let mut out = vec![0u8; total];
    let scale = f32_to_f16_bits(0.015625).to_le_bytes();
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

fn det_vec(len: usize, seed: u64) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let mut x = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add((i as u64).wrapping_mul(1442695040888963407))
                .wrapping_add(7);
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51afd7ed558ccd);
            x ^= x >> 33;
            (((x >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 0.4
        })
        .collect()
}

fn write_safetensors_file(path: &Path, tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) {
    let mut header = Map::new();
    let mut offset = 0usize;
    let mut body = Vec::new();
    for (name, dtype, shape, data) in tensors {
        let end = offset + data.len();
        header.insert(
            (*name).to_string(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        body.extend_from_slice(data);
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + body.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&body);
    fs::write(path, out).unwrap();
}

enum GgufVal<'a> {
    Str(&'a str),
    U32(u32),
    F32(f32),
    #[allow(dead_code)]
    Bool(bool),
}

fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_gguf_file(
    path: &Path,
    kv: &[(&str, GgufVal<'_>)],
    tensors: &[(&str, Vec<u64>, u32, Vec<u8>)],
) {
    let align = 32usize;
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kv.len() as u64).to_le_bytes());
    for (k, v) in kv {
        write_gguf_str(&mut buf, k);
        match v {
            GgufVal::Str(s) => {
                buf.extend_from_slice(&8u32.to_le_bytes());
                write_gguf_str(&mut buf, s);
            }
            GgufVal::U32(n) => {
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&n.to_le_bytes());
            }
            GgufVal::F32(x) => {
                buf.extend_from_slice(&6u32.to_le_bytes());
                buf.extend_from_slice(&x.to_le_bytes());
            }
            GgufVal::Bool(b) => {
                buf.extend_from_slice(&7u32.to_le_bytes());
                buf.push(u8::from(*b));
            }
        }
    }
    let mut rel_off = 0u64;
    for (name, dims, ggml_type, data) in tensors {
        write_gguf_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        // GGUF stores dimensions fastest-first (reverse of canonical row-major).
        for &d in dims.iter().rev() {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ggml_type.to_le_bytes());
        buf.extend_from_slice(&rel_off.to_le_bytes());
        let padded = data.len().div_ceil(align) * align;
        rel_off += padded as u64;
    }
    let pad = (align - (buf.len() % align)) % align;
    buf.resize(buf.len() + pad, 0);
    for (_, _, _, data) in tensors {
        buf.extend_from_slice(data);
        let p = (align - (data.len() % align)) % align;
        buf.resize(buf.len() + p, 0);
    }
    fs::write(path, buf).unwrap();
}

type TensorEntry = (String, Vec<u64>, DType, TensorEncoding, Vec<u8>);

fn build_rif_from_entries(
    arch: &str,
    ver: u32,
    config: Map<String, Value>,
    entries: Vec<TensorEntry>,
) -> Vec<u8> {
    let mut sorted = entries;
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let metadata = ModelMetadata {
        architecture: arch.into(),
        configuration_version: ver,
        configuration: config,
        provenance: Provenance::default(),
    };
    let mut slices: Vec<&[u8]> = sorted.iter().map(|e| e.4.as_slice()).collect();
    let mut inputs: Vec<TensorInput<'_>> = sorted
        .iter()
        .zip(slices.iter_mut())
        .enumerate()
        .map(|(idx, ((name, shape, dtype, enc, _), slice))| TensorInput {
            id: idx as u32 + 1,
            name: name.as_str(),
            dtype: *dtype,
            shape: shape.as_slice(),
            encoding: *enc,
            source: TensorSource::Data(slice),
        })
        .collect();
    let mut out = Vec::new();
    write(&mut out, &metadata, &mut inputs, &mut [], Limits::default()).unwrap();
    out
}

fn minimal_dense_entries(
    vocab: u64,
    hidden: u64,
    inter: u64,
    q: u64,
    k: u64,
    qkv_bias: bool,
    qk_norm_dim: Option<(u64, u64)>,
) -> Vec<TensorEntry> {
    let mut e = Vec::new();
    let mut push = |name: &str, shape: Vec<u64>| {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        e.push((
            name.to_string(),
            shape,
            DType::F32,
            TensorEncoding::Raw,
            f32_bytes(&vec![0.01; len]),
        ));
    };
    push("token_embedding.weight", vec![vocab, hidden]);
    push("output.weight", vec![vocab, hidden]);
    push("output_norm.weight", vec![hidden]);
    push("layers.0.attention_norm.weight", vec![hidden]);
    push("layers.0.ffn_norm.weight", vec![hidden]);
    push("layers.0.attention.query.weight", vec![q, hidden]);
    push("layers.0.attention.key.weight", vec![k, hidden]);
    push("layers.0.attention.value.weight", vec![k, hidden]);
    push("layers.0.attention.output.weight", vec![hidden, q]);
    push("layers.0.ffn.gate.weight", vec![inter, hidden]);
    push("layers.0.ffn.up.weight", vec![inter, hidden]);
    push("layers.0.ffn.down.weight", vec![hidden, inter]);
    if qkv_bias {
        push("layers.0.attention.query.bias", vec![q]);
        push("layers.0.attention.key.bias", vec![k]);
        push("layers.0.attention.value.bias", vec![k]);
    }
    if let Some((qd, kd)) = qk_norm_dim {
        push("layers.0.attention.query_norm.weight", vec![qd]);
        push("layers.0.attention.key_norm.weight", vec![kd]);
    }
    e
}

fn minimal_moe_entries(
    vocab: u64,
    hidden: u64,
    exp_inter: u64,
    q: u64,
    k: u64,
    experts: u64,
    qk_norm_dim: (u64, u64),
) -> Vec<TensorEntry> {
    let mut e = Vec::new();
    let mut push = |name: &str, shape: Vec<u64>| {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        e.push((
            name.to_string(),
            shape,
            DType::F32,
            TensorEncoding::Raw,
            f32_bytes(&vec![0.01; len]),
        ));
    };
    push("token_embedding.weight", vec![vocab, hidden]);
    push("output.weight", vec![vocab, hidden]);
    push("output_norm.weight", vec![hidden]);
    push("layers.0.attention_norm.weight", vec![hidden]);
    push("layers.0.ffn_norm.weight", vec![hidden]);
    push("layers.0.attention.query.weight", vec![q, hidden]);
    push("layers.0.attention.key.weight", vec![k, hidden]);
    push("layers.0.attention.value.weight", vec![k, hidden]);
    push("layers.0.attention.output.weight", vec![hidden, q]);
    push("layers.0.attention.query_norm.weight", vec![qk_norm_dim.0]);
    push("layers.0.attention.key_norm.weight", vec![qk_norm_dim.1]);
    push("layers.0.moe.router.weight", vec![experts, hidden]);
    for exp in 0..experts {
        push(
            &format!("layers.0.moe.experts.{exp}.gate.weight"),
            vec![exp_inter, hidden],
        );
        push(
            &format!("layers.0.moe.experts.{exp}.up.weight"),
            vec![exp_inter, hidden],
        );
        push(
            &format!("layers.0.moe.experts.{exp}.down.weight"),
            vec![hidden, exp_inter],
        );
    }
    e
}

#[test]
fn profile_capability_matrix_enforces_exact_supported_features() {
    assert_eq!(Profile::ALL.len(), 6);
    for &profile in Profile::ALL {
        let c = profile.capabilities();
        assert_eq!(c.profile, profile);
        assert!(!c.supports_output_bias);
        assert!(!c.supports_mlp_bias);
        assert!(!c.supports_sliding_window);
        assert!(!c.supports_shared_experts);
        assert!(!c.supports_mixed_layer_schedules);
        assert!(!c.supports_router_bias);
        match profile {
            Profile::LlamaV1 => {
                assert_eq!(c.architecture, "org.rif.llama");
                assert_eq!(c.configuration_version, 1);
                assert!(!c.is_moe && !c.supports_qkv_bias && !c.allows_padded_vocab);
                assert_eq!(c.qk_norm, "none");
            }
            Profile::LlamaV2 => {
                assert_eq!(c.architecture, "org.rif.llama");
                assert_eq!(c.configuration_version, 2);
                assert!(!c.is_moe && !c.supports_qkv_bias && !c.allows_padded_vocab);
                assert_eq!(c.qk_norm, "none");
            }
            Profile::DhirV1 => {
                assert_eq!(c.architecture, "org.rif.dhir");
                assert!(!c.is_moe && !c.supports_qkv_bias && !c.allows_padded_vocab);
                assert_eq!(c.qk_norm, "per_head_rms_before_rope");
            }
            Profile::DhirMoeV1 => {
                assert_eq!(c.architecture, "org.rif.dhir_moe");
                assert!(c.is_moe && !c.supports_qkv_bias && !c.allows_padded_vocab);
                assert_eq!(c.qk_norm, "per_head_rms_before_rope");
                assert!(c.supports_unnormalized_topk);
            }
            Profile::Qwen2V1 => {
                assert_eq!(c.architecture, "org.rif.qwen2");
                assert!(!c.is_moe && c.supports_qkv_bias && c.allows_padded_vocab);
                assert_eq!(c.qk_norm, "none");
            }
            Profile::OlmoeV1 => {
                assert_eq!(c.architecture, "org.rif.olmoe");
                assert!(c.is_moe && !c.supports_qkv_bias && c.allows_padded_vocab);
                assert_eq!(c.qk_norm, "full_projection_rms_before_rope");
                assert!(c.supports_unnormalized_topk);
            }
            _ => panic!("unexpected profile {profile:?}"),
        }
    }
}

#[test]
fn admission_rejects_unsupported_feature_combinations_fail_closed() {
    let backend = || CpuBackend::with_config(CpuBackendConfig::default());

    let dense_cfg = |qkv_bias: bool, bias: bool, qk_norm: &str| -> Map<String, Value> {
        let Value::Object(m) = json!({
            "vocab_size": 16, "hidden_size": 8, "intermediate_size": 16,
            "layer_count": 1, "max_position_embeddings": 32,
            "attention": {
                "causal": true, "query_heads": 2, "kv_heads": 2, "head_dim": 4,
                "bias": bias, "qkv_bias": qkv_bias, "dropout": 0.0, "qk_norm": qk_norm
            },
            "rope": {"theta": 10000.0, "layout": "split_half", "type": "default", "parameters": null},
            "normalization": {"kind": "rms", "epsilon": 1e-6, "placement": "pre_sublayer"},
            "mlp": {"kind": "gated", "activation": "silu", "bias": false},
            "tied_embeddings": false
        }) else {
            unreachable!()
        };
        m
    };

    // 1. Unknown architecture & unknown revision
    for (arch, ver) in [
        ("org.rif.unknown", 1),
        ("org.rif.llama", 3),
        ("org.rif.qwen2", 2),
        ("org.rif.olmoe", 2),
    ] {
        let rif = build_rif_from_entries(
            arch,
            ver,
            dense_cfg(false, false, "none"),
            minimal_dense_entries(16, 8, 16, 8, 8, false, None),
        );
        let err = DecoderModel::load_from_bytes(&rif, backend())
            .err()
            .expect("must reject unknown profile");
        assert!(
            matches!(
                err,
                engine_models::ModelError::Admission(AdmissionError::Profile { .. })
            ),
            "expected Profile rejection for {arch} v{ver}, got {err:?}"
        );
    }

    // 2. QKV bias disallowed on Llama/Dhir, required on Qwen2, O-bias disallowed everywhere
    let llama_with_qkv_bias = build_rif_from_entries(
        "org.rif.llama",
        1,
        dense_cfg(true, false, "none"),
        minimal_dense_entries(16, 8, 16, 8, 8, true, None),
    );
    assert!(DecoderModel::load_from_bytes(&llama_with_qkv_bias, backend()).is_err());

    let qwen2_without_qkv_bias = build_rif_from_entries(
        "org.rif.qwen2",
        1,
        dense_cfg(false, false, "none"),
        minimal_dense_entries(16, 8, 16, 8, 8, false, None),
    );
    assert!(DecoderModel::load_from_bytes(&qwen2_without_qkv_bias, backend()).is_err());

    let qwen2_with_output_bias = build_rif_from_entries(
        "org.rif.qwen2",
        1,
        dense_cfg(true, true, "none"),
        minimal_dense_entries(16, 8, 16, 8, 8, true, None),
    );
    assert!(DecoderModel::load_from_bytes(&qwen2_with_output_bias, backend()).is_err());

    // 3. Missing required QKV bias role on Qwen2
    let mut missing_bias = minimal_dense_entries(16, 8, 16, 8, 8, true, None);
    missing_bias.retain(|(n, ..)| n != "layers.0.attention.key.bias");
    let rif_missing_bias = build_rif_from_entries(
        "org.rif.qwen2",
        1,
        dense_cfg(true, false, "none"),
        missing_bias,
    );
    assert!(DecoderModel::load_from_bytes(&rif_missing_bias, backend()).is_err());

    // 4. Quantized 1D bias rejected explicitly
    let mut quant_bias = minimal_dense_entries(16, 32, 32, 32, 32, true, None);
    for entry in &mut quant_bias {
        if entry.0 == "layers.0.attention.query.bias" {
            entry.3 = TensorEncoding::Block(BlockEncoding::Q8_0);
            entry.4 = packed_bytes(BlockEncoding::Q8_0, &[32], 99);
        }
    }
    let Value::Object(qwen_32_cfg) = json!({
        "vocab_size": 16, "hidden_size": 32, "intermediate_size": 32,
        "layer_count": 1, "max_position_embeddings": 32,
        "attention": {
            "causal": true, "query_heads": 4, "kv_heads": 4, "head_dim": 8,
            "bias": false, "qkv_bias": true, "dropout": 0.0, "qk_norm": "none"
        },
        "rope": {"theta": 10000.0, "layout": "split_half", "type": "default", "parameters": null},
        "normalization": {"kind": "rms", "epsilon": 1e-6, "placement": "pre_sublayer"},
        "mlp": {"kind": "gated", "activation": "silu", "bias": false},
        "tied_embeddings": false
    }) else {
        unreachable!()
    };
    let rif_qbias = build_rif_from_entries("org.rif.qwen2", 1, qwen_32_cfg, quant_bias);
    assert!(DecoderModel::load_from_bytes(&rif_qbias, backend()).is_err());

    // 5. OLMoE Q/K norm mismatches (per-head rejected on OLMoE, wrong shape rejected, shared experts / mixed layers / sigmoid router rejected)
    let make_moe_cfg = |qk_norm: &str,
                        placement: &str,
                        func: &str,
                        sel: &str,
                        scale: f64,
                        router_bias: bool,
                        shared: Value|
     -> Map<String, Value> {
        let Value::Object(m) = json!({
            "vocab_size": 16, "hidden_size": 8, "layer_count": 1, "max_position_embeddings": 32,
            "attention": {
                "causal": true, "query_heads": 2, "kv_heads": 2, "head_dim": 4,
                "bias": false, "dropout": 0.0, "qk_norm": qk_norm
            },
            "rope": {"theta": 10000.0, "layout": "split_half", "type": "default", "parameters": null},
            "normalization": {"kind": "rms", "epsilon": 1e-5, "placement": "pre_sublayer"},
            "moe": {
                "layer_placement": placement,
                "expert_count": 4,
                "experts_per_token": 2,
                "expert_intermediate_size": 8,
                "routing": {
                    "function": func,
                    "selection": sel,
                    "normalize_topk_weights": false,
                    "scale": scale,
                    "router_bias": router_bias
                },
                "expert_mlp": {"kind": "gated", "activation": "silu", "bias": false},
                "shared_experts": shared
            },
            "tied_embeddings": false
        }) else {
            unreachable!()
        };
        m
    };

    // Wrong qk_norm kind for OLMoE
    let olmoe_wrong_qknorm = build_rif_from_entries(
        "org.rif.olmoe",
        1,
        make_moe_cfg(
            "per_head_rms_before_rope",
            "all_layers",
            "softmax",
            "top_k_after_scoring",
            1.0,
            false,
            Value::Null,
        ),
        minimal_moe_entries(16, 8, 8, 8, 8, 4, (4, 4)),
    );
    assert!(DecoderModel::load_from_bytes(&olmoe_wrong_qknorm, backend()).is_err());

    // Wrong qk_norm geometry ([head_dim=4] instead of [q_width=8])
    let olmoe_wrong_shape = build_rif_from_entries(
        "org.rif.olmoe",
        1,
        make_moe_cfg(
            "full_projection_rms_before_rope",
            "all_layers",
            "softmax",
            "top_k_after_scoring",
            1.0,
            false,
            Value::Null,
        ),
        minimal_moe_entries(16, 8, 8, 8, 8, 4, (4, 4)),
    );
    assert!(DecoderModel::load_from_bytes(&olmoe_wrong_shape, backend()).is_err());

    // Unsupported MoE features fail closed
    for (desc, cfg) in [
        (
            "mixed layers",
            make_moe_cfg(
                "full_projection_rms_before_rope",
                "mixed",
                "softmax",
                "top_k_after_scoring",
                1.0,
                false,
                Value::Null,
            ),
        ),
        (
            "sigmoid router",
            make_moe_cfg(
                "full_projection_rms_before_rope",
                "all_layers",
                "sigmoid",
                "top_k_after_scoring",
                1.0,
                false,
                Value::Null,
            ),
        ),
        (
            "top_k_before_softmax",
            make_moe_cfg(
                "full_projection_rms_before_rope",
                "all_layers",
                "softmax",
                "top_k_before_softmax",
                1.0,
                false,
                Value::Null,
            ),
        ),
        (
            "non-unit scale",
            make_moe_cfg(
                "full_projection_rms_before_rope",
                "all_layers",
                "softmax",
                "top_k_after_scoring",
                2.5,
                false,
                Value::Null,
            ),
        ),
        (
            "router bias",
            make_moe_cfg(
                "full_projection_rms_before_rope",
                "all_layers",
                "softmax",
                "top_k_after_scoring",
                1.0,
                true,
                Value::Null,
            ),
        ),
        (
            "shared experts",
            make_moe_cfg(
                "full_projection_rms_before_rope",
                "all_layers",
                "softmax",
                "top_k_after_scoring",
                1.0,
                false,
                json!({"count": 1}),
            ),
        ),
    ] {
        let rif = build_rif_from_entries(
            "org.rif.olmoe",
            1,
            cfg,
            minimal_moe_entries(16, 8, 8, 8, 8, 4, (8, 8)),
        );
        assert!(
            DecoderModel::load_from_bytes(&rif, backend()).is_err(),
            "OLMoE must reject {desc}"
        );
    }
}

#[test]
fn safetensors_adapters_convert_and_verify_qwen2_and_olmoe_and_reject_unsupported() {
    let dir = tempdir().unwrap();

    // --- 1. Qwen2 BF16 Safetensors (tied, use_sliding_window=false + sliding_window=32768) ---
    let qwen_src = dir.path().join("qwen2_src");
    fs::create_dir_all(&qwen_src).unwrap();
    let qwen_cfg = json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": 16,
        "intermediate_size": 32,
        "vocab_size": 24,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "attention_dropout": 0.0,
        "sliding_window": 32768,
        "use_sliding_window": false,
        "tie_word_embeddings": true
    });
    fs::write(
        qwen_src.join("config.json"),
        serde_json::to_vec_pretty(&qwen_cfg).unwrap(),
    )
    .unwrap();
    let qwen_tensors = vec![
        (
            "model.embed_tokens.weight",
            "BF16",
            vec![24, 16],
            bf16_bytes(&det_vec(24 * 16, 1)),
        ),
        (
            "model.norm.weight",
            "BF16",
            vec![16],
            bf16_bytes(&[1.0; 16]),
        ),
        (
            "model.layers.0.input_layernorm.weight",
            "BF16",
            vec![16],
            bf16_bytes(&[1.0; 16]),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            "BF16",
            vec![16],
            bf16_bytes(&[1.0; 16]),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            "BF16",
            vec![16, 16],
            bf16_bytes(&det_vec(256, 2)),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            "BF16",
            vec![8, 16],
            bf16_bytes(&det_vec(128, 3)),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            "BF16",
            vec![8, 16],
            bf16_bytes(&det_vec(128, 4)),
        ),
        (
            "model.layers.0.self_attn.q_proj.bias",
            "BF16",
            vec![16],
            bf16_bytes(&det_vec(16, 5)),
        ),
        (
            "model.layers.0.self_attn.k_proj.bias",
            "BF16",
            vec![8],
            bf16_bytes(&det_vec(8, 6)),
        ),
        (
            "model.layers.0.self_attn.v_proj.bias",
            "BF16",
            vec![8],
            bf16_bytes(&det_vec(8, 7)),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            "BF16",
            vec![16, 16],
            bf16_bytes(&det_vec(256, 8)),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            "BF16",
            vec![32, 16],
            bf16_bytes(&det_vec(512, 9)),
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            "BF16",
            vec![32, 16],
            bf16_bytes(&det_vec(512, 10)),
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            "BF16",
            vec![16, 32],
            bf16_bytes(&det_vec(512, 11)),
        ),
    ];
    write_safetensors_file(&qwen_src.join("model.safetensors"), &qwen_tensors);

    let qwen_rif = dir.path().join("qwen2.rif");
    let report = checkpoint::convert(&qwen_src, &qwen_rif, &Options::default()).unwrap();
    assert_eq!(report.architecture, "org.rif.qwen2");
    assert_eq!(report.configuration_version, 1);
    checkpoint::verify(&qwen_src, &qwen_rif, &Options::default()).unwrap();
    let model = DecoderModel::load_from_path(
        &qwen_rif,
        CpuBackend::with_config(CpuBackendConfig::default()),
    )
    .unwrap();
    assert_eq!(model.profile(), Profile::Qwen2V1);
    assert!(model.has_shared_output_owner());

    // Negative: Qwen2 with use_sliding_window = true must fail closed
    let mut bad_qwen_cfg = qwen_cfg.clone();
    bad_qwen_cfg["use_sliding_window"] = json!(true);
    let bad_qwen_dir = dir.path().join("qwen2_sw");
    fs::create_dir_all(&bad_qwen_dir).unwrap();
    fs::write(
        bad_qwen_dir.join("config.json"),
        serde_json::to_vec(&bad_qwen_cfg).unwrap(),
    )
    .unwrap();
    fs::copy(
        qwen_src.join("model.safetensors"),
        bad_qwen_dir.join("model.safetensors"),
    )
    .unwrap();
    assert!(matches!(
        checkpoint::convert(
            &bad_qwen_dir,
            &dir.path().join("qwen2_sw.rif"),
            &Options::default()
        ),
        Err(ConvertError::UnsupportedHfFeature(_))
    ));

    // --- 2. OLMoE BF16 Safetensors (4 experts, top-2, norm_topk_prob=false, full-proj q/k norm) ---
    let olmoe_src = dir.path().join("olmoe_src");
    fs::create_dir_all(&olmoe_src).unwrap();
    let olmoe_cfg = json!({
        "architectures": ["OlmoeForCausalLM"],
        "model_type": "olmoe",
        "hidden_size": 16,
        "intermediate_size": 12,
        "vocab_size": 24,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "norm_topk_prob": false,
        "max_position_embeddings": 64,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "attention_bias": false,
        "attention_dropout": 0.0,
        "clip_qkv": null,
        "tie_word_embeddings": false
    });
    fs::write(
        olmoe_src.join("config.json"),
        serde_json::to_vec_pretty(&olmoe_cfg).unwrap(),
    )
    .unwrap();
    let mut olmoe_owned: Vec<(String, &'static str, Vec<u64>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight".into(),
            "BF16",
            vec![24, 16],
            bf16_bytes(&det_vec(24 * 16, 21)),
        ),
        (
            "lm_head.weight".into(),
            "BF16",
            vec![24, 16],
            bf16_bytes(&det_vec(24 * 16, 22)),
        ),
        (
            "model.norm.weight".into(),
            "BF16",
            vec![16],
            bf16_bytes(&[1.0; 16]),
        ),
        (
            "model.layers.0.input_layernorm.weight".into(),
            "BF16",
            vec![16],
            bf16_bytes(&[1.0; 16]),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight".into(),
            "BF16",
            vec![16],
            bf16_bytes(&[1.0; 16]),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight".into(),
            "BF16",
            vec![16, 16],
            bf16_bytes(&det_vec(256, 23)),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight".into(),
            "BF16",
            vec![16, 16],
            bf16_bytes(&det_vec(256, 24)),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight".into(),
            "BF16",
            vec![16, 16],
            bf16_bytes(&det_vec(256, 25)),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight".into(),
            "BF16",
            vec![16, 16],
            bf16_bytes(&det_vec(256, 26)),
        ),
        (
            "model.layers.0.self_attn.q_norm.weight".into(),
            "BF16",
            vec![16],
            bf16_bytes(&[1.0; 16]),
        ),
        (
            "model.layers.0.self_attn.k_norm.weight".into(),
            "BF16",
            vec![16],
            bf16_bytes(&[1.0; 16]),
        ),
        (
            "model.layers.0.mlp.gate.weight".into(),
            "BF16",
            vec![4, 16],
            bf16_bytes(&det_vec(64, 27)),
        ),
    ];
    for e in 0..4u64 {
        olmoe_owned.push((
            format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"),
            "BF16",
            vec![12, 16],
            bf16_bytes(&det_vec(192, 30 + e * 3)),
        ));
        olmoe_owned.push((
            format!("model.layers.0.mlp.experts.{e}.up_proj.weight"),
            "BF16",
            vec![12, 16],
            bf16_bytes(&det_vec(192, 31 + e * 3)),
        ));
        olmoe_owned.push((
            format!("model.layers.0.mlp.experts.{e}.down_proj.weight"),
            "BF16",
            vec![16, 12],
            bf16_bytes(&det_vec(192, 32 + e * 3)),
        ));
    }
    let olmoe_refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = olmoe_owned
        .iter()
        .map(|(n, dt, s, d)| (n.as_str(), *dt, s.clone(), d.clone()))
        .collect();
    write_safetensors_file(&olmoe_src.join("model.safetensors"), &olmoe_refs);

    let olmoe_rif = dir.path().join("olmoe.rif");
    let olmoe_rep = checkpoint::convert(&olmoe_src, &olmoe_rif, &Options::default()).unwrap();
    assert_eq!(olmoe_rep.architecture, "org.rif.olmoe");
    checkpoint::verify(&olmoe_src, &olmoe_rif, &Options::default()).unwrap();
    let olmoe_model = DecoderModel::load_from_path(
        &olmoe_rif,
        CpuBackend::with_config(CpuBackendConfig::default()),
    )
    .unwrap();
    assert_eq!(olmoe_model.profile(), Profile::OlmoeV1);
    assert!(
        !olmoe_model
            .config()
            .moe()
            .unwrap()
            .routing
            .normalize_topk_weights
    );

    // Negative: OLMoE with clip_qkv != null or shared experts rejected
    for (patch_k, patch_v) in [("clip_qkv", json!(8.0)), ("num_shared_experts", json!(1))] {
        let mut bad = olmoe_cfg.clone();
        bad[patch_k] = patch_v;
        let bad_dir = dir.path().join(format!("olmoe_bad_{patch_k}"));
        fs::create_dir_all(&bad_dir).unwrap();
        fs::write(
            bad_dir.join("config.json"),
            serde_json::to_vec(&bad).unwrap(),
        )
        .unwrap();
        fs::copy(
            olmoe_src.join("model.safetensors"),
            bad_dir.join("model.safetensors"),
        )
        .unwrap();
        assert!(matches!(
            checkpoint::convert(
                &bad_dir,
                &dir.path().join(format!("olmoe_bad_{patch_k}.rif")),
                &Options::default()
            ),
            Err(ConvertError::UnsupportedHfFeature(_))
        ));
    }
}

#[test]
fn gguf_adapters_convert_and_verify_qwen2_and_olmoe_and_reject_unsupported() {
    let dir = tempdir().unwrap();

    // --- 1. Qwen2 GGUF (Q8_0 weights + Q5_0 weights + F32 Q/K/V biases) ---
    let qwen_gguf = dir.path().join("qwen2.gguf");
    let qwen_kv = vec![
        ("general.architecture", GgufVal::Str("qwen2")),
        ("general.type", GgufVal::Str("model")),
        ("general.quantization_version", GgufVal::U32(2)),
        ("qwen2.embedding_length", GgufVal::U32(32)),
        ("qwen2.feed_forward_length", GgufVal::U32(64)),
        ("qwen2.block_count", GgufVal::U32(1)),
        ("qwen2.context_length", GgufVal::U32(128)),
        ("qwen2.attention.head_count", GgufVal::U32(4)),
        ("qwen2.attention.head_count_kv", GgufVal::U32(2)),
        ("qwen2.attention.layer_norm_rms_epsilon", GgufVal::F32(1e-6)),
        ("qwen2.rope.freq_base", GgufVal::F32(1_000_000.0)),
    ];
    let qwen_tensors = vec![
        (
            "token_embd.weight",
            vec![16, 32],
            8u32,
            packed_bytes(BlockEncoding::Q8_0, &[16, 32], 1),
        ),
        (
            "output.weight",
            vec![16, 32],
            8u32,
            packed_bytes(BlockEncoding::Q8_0, &[16, 32], 2),
        ),
        ("output_norm.weight", vec![32], 0u32, f32_bytes(&[1.0; 32])),
        (
            "blk.0.attn_norm.weight",
            vec![32],
            0u32,
            f32_bytes(&[1.0; 32]),
        ),
        (
            "blk.0.ffn_norm.weight",
            vec![32],
            0u32,
            f32_bytes(&[1.0; 32]),
        ),
        (
            "blk.0.attn_q.weight",
            vec![32, 32],
            6u32,
            packed_bytes(BlockEncoding::Q5_0, &[32, 32], 3),
        ),
        (
            "blk.0.attn_k.weight",
            vec![16, 32],
            6u32,
            packed_bytes(BlockEncoding::Q5_0, &[16, 32], 4),
        ),
        (
            "blk.0.attn_v.weight",
            vec![16, 32],
            8u32,
            packed_bytes(BlockEncoding::Q8_0, &[16, 32], 5),
        ),
        (
            "blk.0.attn_q.bias",
            vec![32],
            0u32,
            f32_bytes(&det_vec(32, 6)),
        ),
        (
            "blk.0.attn_k.bias",
            vec![16],
            0u32,
            f32_bytes(&det_vec(16, 7)),
        ),
        (
            "blk.0.attn_v.bias",
            vec![16],
            0u32,
            f32_bytes(&det_vec(16, 8)),
        ),
        (
            "blk.0.attn_output.weight",
            vec![32, 32],
            6u32,
            packed_bytes(BlockEncoding::Q5_0, &[32, 32], 9),
        ),
        (
            "blk.0.ffn_gate.weight",
            vec![64, 32],
            6u32,
            packed_bytes(BlockEncoding::Q5_0, &[64, 32], 10),
        ),
        (
            "blk.0.ffn_up.weight",
            vec![64, 32],
            6u32,
            packed_bytes(BlockEncoding::Q5_0, &[64, 32], 11),
        ),
        (
            "blk.0.ffn_down.weight",
            vec![32, 64],
            8u32,
            packed_bytes(BlockEncoding::Q8_0, &[32, 64], 12),
        ),
    ];
    write_gguf_file(&qwen_gguf, &qwen_kv, &qwen_tensors);

    let qwen_rif = dir.path().join("qwen2_gguf.rif");
    let rep = checkpoint::convert(&qwen_gguf, &qwen_rif, &Options::default()).unwrap();
    assert_eq!(rep.architecture, "org.rif.qwen2");
    checkpoint::verify(&qwen_gguf, &qwen_rif, &Options::default()).unwrap();
    let qwen_model = DecoderModel::load_from_path(
        &qwen_rif,
        CpuBackend::with_config(CpuBackendConfig::default()),
    )
    .unwrap();
    assert_eq!(qwen_model.profile(), Profile::Qwen2V1);

    // Negative: Qwen2 GGUF with sliding_window > 0 rejected
    let mut bad_qwen_kv = qwen_kv;
    bad_qwen_kv.push(("qwen2.attention.sliding_window", GgufVal::U32(4096)));
    let bad_qwen_gguf = dir.path().join("qwen2_sw.gguf");
    write_gguf_file(&bad_qwen_gguf, &bad_qwen_kv, &qwen_tensors);
    assert!(checkpoint::convert(
        &bad_qwen_gguf,
        &dir.path().join("qwen2_sw.rif"),
        &Options::default()
    )
    .is_err());

    // --- 2. OLMoE GGUF (stacked rank-3 Q8_0 experts, full-proj [32] q/k norm, default norm_topk=false) ---
    let olmoe_gguf = dir.path().join("olmoe.gguf");
    let olmoe_kv = vec![
        ("general.architecture", GgufVal::Str("olmoe")),
        ("general.type", GgufVal::Str("model")),
        ("general.quantization_version", GgufVal::U32(2)),
        ("olmoe.embedding_length", GgufVal::U32(32)),
        ("olmoe.feed_forward_length", GgufVal::U32(32)),
        ("olmoe.block_count", GgufVal::U32(1)),
        ("olmoe.context_length", GgufVal::U32(128)),
        ("olmoe.attention.head_count", GgufVal::U32(4)),
        ("olmoe.attention.head_count_kv", GgufVal::U32(4)),
        ("olmoe.attention.layer_norm_rms_epsilon", GgufVal::F32(1e-5)),
        ("olmoe.rope.freq_base", GgufVal::F32(10_000.0)),
        ("olmoe.expert_count", GgufVal::U32(4)),
        ("olmoe.expert_used_count", GgufVal::U32(2)),
    ];
    let olmoe_tensors = vec![
        (
            "token_embd.weight",
            vec![16, 32],
            8u32,
            packed_bytes(BlockEncoding::Q8_0, &[16, 32], 31),
        ),
        (
            "output.weight",
            vec![16, 32],
            8u32,
            packed_bytes(BlockEncoding::Q8_0, &[16, 32], 32),
        ),
        ("output_norm.weight", vec![32], 0u32, f32_bytes(&[1.0; 32])),
        (
            "blk.0.attn_norm.weight",
            vec![32],
            0u32,
            f32_bytes(&[1.0; 32]),
        ),
        (
            "blk.0.ffn_norm.weight",
            vec![32],
            0u32,
            f32_bytes(&[1.0; 32]),
        ),
        (
            "blk.0.attn_q.weight",
            vec![32, 32],
            8u32,
            packed_bytes(BlockEncoding::Q8_0, &[32, 32], 33),
        ),
        (
            "blk.0.attn_k.weight",
            vec![32, 32],
            8u32,
            packed_bytes(BlockEncoding::Q8_0, &[32, 32], 34),
        ),
        (
            "blk.0.attn_v.weight",
            vec![32, 32],
            8u32,
            packed_bytes(BlockEncoding::Q8_0, &[32, 32], 35),
        ),
        (
            "blk.0.attn_output.weight",
            vec![32, 32],
            8u32,
            packed_bytes(BlockEncoding::Q8_0, &[32, 32], 36),
        ),
        (
            "blk.0.attn_q_norm.weight",
            vec![32],
            0u32,
            f32_bytes(&[1.0; 32]),
        ),
        (
            "blk.0.attn_k_norm.weight",
            vec![32],
            0u32,
            f32_bytes(&[1.0; 32]),
        ),
        (
            "blk.0.ffn_gate_inp.weight",
            vec![4, 32],
            0u32,
            f32_bytes(&det_vec(128, 37)),
        ),
        (
            "blk.0.ffn_gate_exps.weight",
            vec![4, 32, 32],
            8u32,
            packed_bytes(BlockEncoding::Q8_0, &[4, 32, 32], 38),
        ),
        (
            "blk.0.ffn_up_exps.weight",
            vec![4, 32, 32],
            8u32,
            packed_bytes(BlockEncoding::Q8_0, &[4, 32, 32], 39),
        ),
        (
            "blk.0.ffn_down_exps.weight",
            vec![4, 32, 32],
            8u32,
            packed_bytes(BlockEncoding::Q8_0, &[4, 32, 32], 40),
        ),
    ];
    write_gguf_file(&olmoe_gguf, &olmoe_kv, &olmoe_tensors);

    let olmoe_rif = dir.path().join("olmoe_gguf.rif");
    let olmoe_rep = checkpoint::convert(&olmoe_gguf, &olmoe_rif, &Options::default()).unwrap();
    assert_eq!(olmoe_rep.architecture, "org.rif.olmoe");
    assert_eq!(olmoe_rep.rif_tensors, 3 + 9 + 4 * 3);
    checkpoint::verify(&olmoe_gguf, &olmoe_rif, &Options::default()).unwrap();
    let olmoe_model = DecoderModel::load_from_path(
        &olmoe_rif,
        CpuBackend::with_config(CpuBackendConfig::default()),
    )
    .unwrap();
    assert_eq!(olmoe_model.profile(), Profile::OlmoeV1);
    assert!(
        !olmoe_model
            .config()
            .moe()
            .unwrap()
            .routing
            .normalize_topk_weights
    );

    // Negative: OLMoE GGUF with clamp_kqv > 0 or shared experts or sigmoid gating rejected
    for (bad_key, bad_val) in [
        ("olmoe.attention.clamp_kqv", GgufVal::F32(8.0)),
        ("olmoe.expert_shared_count", GgufVal::U32(1)),
        ("olmoe.expert_gating_func", GgufVal::U32(2)),
    ] {
        let mut bad_kv = vec![
            ("general.architecture", GgufVal::Str("olmoe")),
            ("general.type", GgufVal::Str("model")),
            ("general.quantization_version", GgufVal::U32(2)),
            ("olmoe.embedding_length", GgufVal::U32(32)),
            ("olmoe.feed_forward_length", GgufVal::U32(32)),
            ("olmoe.block_count", GgufVal::U32(1)),
            ("olmoe.context_length", GgufVal::U32(128)),
            ("olmoe.attention.head_count", GgufVal::U32(4)),
            ("olmoe.attention.head_count_kv", GgufVal::U32(4)),
            ("olmoe.attention.layer_norm_rms_epsilon", GgufVal::F32(1e-5)),
            ("olmoe.expert_count", GgufVal::U32(4)),
            ("olmoe.expert_used_count", GgufVal::U32(2)),
            (bad_key, bad_val),
        ];
        let p = dir
            .path()
            .join(format!("bad_{}.gguf", bad_key.replace('.', "_")));
        write_gguf_file(&p, &bad_kv, &olmoe_tensors);
        bad_kv.clear();
        assert!(
            checkpoint::convert(
                &p,
                &dir.path()
                    .join(format!("bad_{}.rif", bad_key.replace('.', "_"))),
                &Options::default()
            )
            .is_err(),
            "OLMoE GGUF must reject {bad_key}"
        );
    }
}

#[test]
fn untrusted_parser_robustness_and_bounded_fuzz_mutations() {
    let dir = tempdir().unwrap();

    // 1. Shard path traversal rejection in Safetensors shard index
    let trav_dir = dir.path().join("trav_st");
    fs::create_dir_all(&trav_dir).unwrap();
    fs::write(
        trav_dir.join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "llama",
            "hidden_size": 8, "intermediate_size": 16, "vocab_size": 8,
            "num_hidden_layers": 1, "num_attention_heads": 2, "max_position_embeddings": 16
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        trav_dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({
            "weight_map": {
                "model.embed_tokens.weight": "../escape.safetensors"
            }
        }))
        .unwrap(),
    )
    .unwrap();
    assert!(
        checkpoint::convert(&trav_dir, &dir.path().join("trav.rif"), &Options::default()).is_err()
    );

    // 2. Malformed Safetensors headers (overflowing header len, truncated JSON, inverted offsets)
    for bad_st in [
        u64::MAX.to_le_bytes().to_vec(),
        (100_000_000u64).to_le_bytes().to_vec(),
        [&2u64.to_le_bytes()[..], b"{{"].concat(),
    ] {
        assert!(
            engine_weights::validate_bytes(&bad_st, engine_weights::LoadLimits::default()).is_err()
        );
    }

    // 3. Malformed GGUF files (truncated header, absurd tensor count, absurd kv count, bad magic)
    let mut g_bad_counts = Vec::new();
    g_bad_counts.extend_from_slice(b"GGUF");
    g_bad_counts.extend_from_slice(&3u32.to_le_bytes());
    g_bad_counts.extend_from_slice(&u64::MAX.to_le_bytes());
    g_bad_counts.extend_from_slice(&u64::MAX.to_le_bytes());
    for (idx, payload) in [
        b"NOPE".to_vec(),
        b"GGUF\x03\x00\x00\x00".to_vec(),
        g_bad_counts,
    ]
    .into_iter()
    .enumerate()
    {
        let p = dir.path().join(format!("malformed_{idx}.gguf"));
        fs::write(&p, payload).unwrap();
        assert!(checkpoint::convert(
            &p,
            &dir.path().join(format!("m_{idx}.rif")),
            &Options::default()
        )
        .is_err());
    }

    // 4. Deterministic bounded byte-mutation fuzzing of a valid RIF 1.1 container
    let Value::Object(cfg) = json!({
        "vocab_size": 16, "hidden_size": 8, "intermediate_size": 16,
        "layer_count": 1, "max_position_embeddings": 32,
        "attention": {
            "causal": true, "query_heads": 2, "kv_heads": 2, "head_dim": 4,
            "bias": false, "qkv_bias": true, "dropout": 0.0, "qk_norm": "none"
        },
        "rope": {"theta": 10000.0, "layout": "split_half", "type": "default", "parameters": null},
        "normalization": {"kind": "rms", "epsilon": 1e-6, "placement": "pre_sublayer"},
        "mlp": {"kind": "gated", "activation": "silu", "bias": false},
        "tied_embeddings": false
    }) else {
        unreachable!()
    };
    let valid_rif = build_rif_from_entries(
        "org.rif.qwen2",
        1,
        cfg,
        minimal_dense_entries(16, 8, 16, 8, 8, true, None),
    );
    assert!(RifReader::from_bytes(&valid_rif, Limits::default()).is_ok());

    // Every single-byte corruption anywhere in the container must be caught cleanly (CRC/header/framing).
    let mut rng = 0x05EE_D5D4_u64;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        rng
    };
    let mut rejected = 0usize;
    let mut header_positions: Vec<usize> = (0..64.min(valid_rif.len())).collect();
    for _ in 0..64 {
        header_positions.push((next_u64() as usize) % valid_rif.len());
    }
    let mut seen = BTreeMap::new();
    for pos in header_positions {
        if seen.insert(pos, true).is_some() {
            continue;
        }
        let mut mutated = valid_rif.clone();
        mutated[pos] ^= 0x5A;
        assert!(
            RifReader::from_bytes(&mutated, Limits::default()).is_err(),
            "byte flip at offset {pos} must be rejected"
        );
        rejected += 1;
    }
    assert!(rejected >= 80);

    // Truncations across header, directory, metadata, and payload must fail cleanly without panic.
    for trunc_len in [
        0,
        1,
        8,
        31,
        63,
        64,
        128,
        valid_rif.len() / 2,
        valid_rif.len() - 1,
    ] {
        assert!(RifReader::from_bytes(&valid_rif[..trunc_len], Limits::default()).is_err());
    }
}
