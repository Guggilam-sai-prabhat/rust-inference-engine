//! Shared deterministic generators, numerical parity metrics, and physical GPU
//! discovery helpers for Runtime 6B Vulkan dense conformance suites.
#![forbid(unsafe_code)]
#![allow(dead_code)]

use engine_backend_vk::{
    VkBackend, VkBackendConfig, VkDeviceSelector, VkInstanceContext, VkValidationConfig,
};
use engine_tensor::DType;

/// Detailed numerical comparison between GPU output and independent CPU reference.
#[derive(Debug, Clone, Copy)]
pub struct ParityMetrics {
    pub count: usize,
    pub max_abs: f32,
    pub mean_abs: f64,
    pub max_rel: f32,
    pub rmse: f64,
    pub exact_match_count: usize,
    pub non_finite_count: usize,
    pub cosine_similarity: f64,
}

pub fn compare_f32(reference: &[f32], actual: &[f32]) -> ParityMetrics {
    assert_eq!(
        reference.len(),
        actual.len(),
        "length mismatch: ref={} vs actual={}",
        reference.len(),
        actual.len()
    );
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut max_rel = 0.0f32;
    let mut exact = 0usize;
    let mut non_finite = 0usize;
    let mut dot = 0.0f64;
    let mut ref_norm2 = 0.0f64;
    let mut act_norm2 = 0.0f64;

    for (&r, &a) in reference.iter().zip(actual.iter()) {
        if !a.is_finite() {
            non_finite += 1;
            continue;
        }
        if r.to_bits() == a.to_bits() {
            exact += 1;
        }
        let abs_err = (a - r).abs();
        if abs_err > max_abs {
            max_abs = abs_err;
        }
        sum_abs += f64::from(abs_err);
        sum_sq += f64::from(abs_err) * f64::from(abs_err);
        let denom = r.abs().max(1e-6);
        let rel = abs_err / denom;
        if rel > max_rel {
            max_rel = rel;
        }
        dot += f64::from(r) * f64::from(a);
        ref_norm2 += f64::from(r) * f64::from(r);
        act_norm2 += f64::from(a) * f64::from(a);
    }

    let n = reference.len().max(1) as f64;
    let cos = if ref_norm2 > 0.0 && act_norm2 > 0.0 {
        dot / (ref_norm2.sqrt() * act_norm2.sqrt())
    } else if ref_norm2 == 0.0 && act_norm2 == 0.0 {
        1.0
    } else {
        0.0
    };

    ParityMetrics {
        count: reference.len(),
        max_abs,
        mean_abs: sum_abs / n,
        max_rel,
        rmse: (sum_sq / n).sqrt(),
        exact_match_count: exact,
        non_finite_count: non_finite,
        cosine_similarity: cos,
    }
}

pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn det_f32_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..len)
        .map(|_| {
            let u = ((splitmix64(&mut s) >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

pub fn det_positive_f32_vec(len: usize, seed: u64) -> Vec<f32> {
    det_f32_vec(len, seed, 0.25)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect()
}

pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let unb = exp - 127 + 15;
    if unb >= 31 {
        return sign | 0x7C00;
    }
    if unb <= 0 {
        if unb < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - unb) as u32;
        return sign | ((m >> shift) as u16);
    }
    sign | ((unb as u16) << 10) | ((frac >> 13) as u16)
}

pub fn encode_dense_bytes(dtype: DType, values: &[f32]) -> Vec<u8> {
    match dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        DType::F16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            out
        }
        DType::BF16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                let b = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&b.to_le_bytes());
            }
            out
        }
        other => panic!("unsupported dense dtype {other}"),
    }
}

pub fn det_dense_weight_bytes(dtype: DType, len: usize, seed: u64, scale: f32) -> Vec<u8> {
    let vals = det_f32_vec(len, seed, scale);
    encode_dense_bytes(dtype, &vals)
}

pub fn det_dense_norm_bytes(dtype: DType, len: usize, seed: u64) -> Vec<u8> {
    let vals = det_positive_f32_vec(len, seed);
    encode_dense_bytes(dtype, &vals)
}

/// Enumerate all eligible physical Vulkan 1.2+ GPUs on the current host.
/// Panics (FAIL) if no physical GPU is available during an explicit hardware test run.
pub fn physical_gpu_indices() -> Vec<(usize, String)> {
    let instance = VkInstanceContext::new(&VkValidationConfig::default())
        .expect("physical Vulkan loader required for hardware qualification");
    let devices = instance
        .enumerate_devices()
        .expect("enumerate physical Vulkan devices");
    let found: Vec<(usize, String)> = devices
        .into_iter()
        .filter(|d| d.kind.is_physical_gpu() && d.meets_compute_baseline())
        .map(|d| (d.index, d.name))
        .collect();
    assert!(
        !found.is_empty(),
        "BLOCKED/FAIL: explicit physical GPU qualification requested, but zero Vulkan 1.2+ physical GPUs were found"
    );
    found
}

/// Create a [`VkBackend`] on `device_idx`, enabling Khronos Validation + Synchronization
/// Validation whenever installed on the host.
pub fn create_validated_vk_backend(device_idx: usize, enable_subgroup: bool) -> VkBackend {
    let mut cfg = VkBackendConfig::default()
        .with_device(VkDeviceSelector::Index(device_idx))
        .with_subgroup_ops(enable_subgroup);
    if VkInstanceContext::is_validation_layer_available() {
        cfg.validation = VkValidationConfig::enabled_with_sync();
    }
    VkBackend::try_new(cfg).expect("initialize physical VkBackend")
}

/// Assert zero Khronos Validation errors and zero live allocations after teardown.
pub fn assert_clean_teardown(backend: &VkBackend) {
    backend.reclaim_idle_memory();
    let stats = backend.context().memory_stats();
    assert_eq!(
        stats.live_allocation_bytes,
        0,
        "expected 0 live allocation bytes after teardown on {}",
        backend.context().device_info().name
    );
    assert_eq!(stats.recorded_unsubmitted_bytes, 0);
    assert_eq!(stats.in_flight_bytes, 0);
    if backend.context().enabled_features().validation_layers {
        backend
            .context()
            .check_validation_errors()
            .expect("zero Khronos Validation / Sync Validation errors");
    }
}

/// Synthetic decoder profile kinds for general dense/MoE/quantized RIF 1.1 qualification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyntheticArch {
    /// Standard dense LlamaV2 (RMSNorm, GQA, split-half RoPE, SwiGLU).
    LlamaV2,
    /// Dense DhirV1 (per-head Q/K RMSNorm before RoPE, GQA, SwiGLU).
    DhirV1QkNorm,
    /// Dense Qwen2V1 (Q/K/V additive projection biases, bias-free O & SwiGLU).
    Qwen2V1Bias,
}

#[derive(Debug, Clone, Copy)]
pub struct SyntheticDenseSpec {
    pub arch: SyntheticArch,
    pub layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub max_pos: usize,
    pub weight_dtype: DType,
    pub norm_dtype: DType,
    pub tied_embeddings: bool,
    pub include_tokenizer: bool,
    pub seed: u64,
}

fn byte_level_char(b: u8) -> char {
    let direct =
        (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
    if direct {
        char::from(b)
    } else {
        let mut idx = 0u32;
        for c in 0..b {
            let d = (b'!'..=b'~').contains(&c)
                || (0xA1..=0xAC).contains(&c)
                || (0xAE..=0xFF).contains(&c);
            if !d {
                idx += 1;
            }
        }
        char::from_u32(256 + idx).unwrap()
    }
}

fn build_hfas(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut sorted: Vec<(&str, &[u8])> = entries.to_vec();
    sorted.sort_by_key(|(name, _)| *name);
    let mut out = b"HFAS\x01\0\0\0".to_vec();
    out[6..8].copy_from_slice(&(sorted.len() as u16).to_le_bytes());
    for (name, payload) in sorted {
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(payload);
    }
    out
}

/// Build HFAS tokenizer + chat template + generation defaults matching `vocab_size >= 272`.
pub fn synthetic_tokenizer_sections(vocab_size: usize) -> Vec<(u32, Vec<u8>)> {
    use serde_json::{json, Map, Value};
    assert!(
        vocab_size >= 272,
        "synthetic BPE tokenizer needs vocab >= 272"
    );
    let mut tokens = vec![
        "<pad>".to_string(),
        "<eos>".to_string(),
        "<bos>".to_string(),
        "<|user|>".to_string(),
        "<|assistant|>".to_string(),
        "<|end_of_turn|>".to_string(),
        "<|system|>".to_string(),
        "sin".to_string(),
    ];
    for b in 0..=255u8 {
        tokens.push(byte_level_char(b).to_string());
    }
    let merges = vec![
        ("h", "e"),
        ("he", "l"),
        ("hel", "l"),
        ("hell", "o"),
        ("Ġ", "w"),
        ("Ġw", "o"),
        ("Ġwo", "r"),
        ("Ġwor", "l"),
    ];
    for (a, b) in &merges {
        tokens.push(format!("{a}{b}"));
    }
    while tokens.len() < vocab_size {
        tokens.push(format!("<extra_{}>", tokens.len()));
    }
    let mut vocab = Map::new();
    for (idx, tok) in tokens.iter().enumerate() {
        vocab.insert(tok.clone(), json!(idx));
    }
    let merge_pairs: Vec<Value> = merges.iter().map(|(a, b)| json!([a, b])).collect();
    let tok_json = serde_json::to_vec(&json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 3, "content": "<|user|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 4, "content": "<|assistant|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 5, "content": "<|end_of_turn|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 6, "content": "<|system|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 7, "content": "sin", "single_word": true, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
        ],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": merge_pairs
        }
    }))
    .unwrap();
    let tok_cfg_json = serde_json::to_vec(&json!({
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "pad_token": "<pad>",
        "add_bos_token": true,
        "vocab_size": vocab_size
    }))
    .unwrap();
    let chat_jinja = b"{% if messages[0]['role'] == 'system' %}{{ '<bos><|system|>' + messages[0]['content'] + '<|end_of_turn|>' }}{% set msgs = messages[1:] %}{% else %}{{ '<bos>' }}{% set msgs = messages %}{% endif %}{% for m in msgs %}{% if m['role'] == 'user' %}{{ '<|user|>' + m['content'] + '<|end_of_turn|>' }}{% elif m['role'] == 'assistant' %}{{ '<|assistant|>' + m['content'] + '<|end_of_turn|>' }}{% else %}{{ raise_exception('Unknown role: ' + m['role']) }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}";
    let hfas_tok = build_hfas(&[
        ("tokenizer.json", &tok_json),
        ("tokenizer_config.json", &tok_cfg_json),
    ]);
    let chat_tmpl = build_hfas(&[("chat_template.jinja", chat_jinja)]);
    let gen_cfg = serde_json::to_vec(&json!({
        "bos_token_id": 2,
        "eos_token_id": [1, 5],
        "pad_token_id": 0
    }))
    .unwrap();
    vec![
        (engine_format::TOKENIZER, hfas_tok),
        (engine_format::CHAT_TEMPLATES, chat_tmpl),
        (engine_format::GENERATION_DEFAULTS, gen_cfg),
    ]
}

/// Build an independently reproducible synthetic dense RIF 1.1 model artifact in memory.
pub fn build_synthetic_dense_rif(spec: &SyntheticDenseSpec) -> Vec<u8> {
    use engine_format::{
        write, Limits, ModelMetadata, Provenance, SectionInput, TensorEncoding, TensorInput,
        TensorSource,
    };
    use serde_json::{json, Map, Value};

    let (arch_name, cfg_ver, qk_norm, qkv_bias) = match spec.arch {
        SyntheticArch::LlamaV2 => ("org.rif.llama", 2u32, false, false),
        SyntheticArch::DhirV1QkNorm => ("org.rif.dhir", 1u32, true, false),
        SyntheticArch::Qwen2V1Bias => ("org.rif.qwen2", 1u32, false, true),
    };

    let mut cfg = Map::new();
    cfg.insert("vocab_size".into(), json!(spec.vocab));
    cfg.insert("hidden_size".into(), json!(spec.hidden));
    cfg.insert("intermediate_size".into(), json!(spec.intermediate));
    cfg.insert("layer_count".into(), json!(spec.layers));
    cfg.insert("max_position_embeddings".into(), json!(spec.max_pos));
    let mut attn = Map::new();
    attn.insert("query_heads".into(), json!(spec.q_heads));
    attn.insert("kv_heads".into(), json!(spec.kv_heads));
    attn.insert("head_dim".into(), json!(spec.head_dim));
    attn.insert("causal".into(), json!(true));
    attn.insert("bias".into(), json!(false));
    attn.insert("dropout".into(), json!(0.0));
    attn.insert(
        "qk_norm".into(),
        json!(if qk_norm {
            "per_head_rms_before_rope"
        } else {
            "none"
        }),
    );
    if qkv_bias {
        attn.insert("qkv_bias".into(), json!(true));
    }
    cfg.insert("attention".into(), Value::Object(attn));
    cfg.insert(
        "rope".into(),
        json!({ "theta": 10000.0, "layout": "split_half", "type": "default", "parameters": null }),
    );
    cfg.insert(
        "normalization".into(),
        json!({ "kind": "rms", "epsilon": 1e-5, "placement": "pre_sublayer" }),
    );
    cfg.insert(
        "mlp".into(),
        json!({ "kind": "gated", "activation": "silu", "bias": false }),
    );
    cfg.insert("tied_embeddings".into(), json!(spec.tied_embeddings));

    let metadata = ModelMetadata {
        architecture: arch_name.into(),
        configuration_version: cfg_ver,
        configuration: cfg,
        provenance: Provenance::default(),
    };

    let q_w = spec.q_heads * spec.head_dim;
    let kv_w = spec.kv_heads * spec.head_dim;
    let mut s = spec.seed.wrapping_add(17);
    let mut next_seed = || {
        s = s.wrapping_add(1);
        s
    };

    type OwnedTensorRow = (String, DType, Vec<u64>, bool, Vec<u8>);
    let mut owned_payloads: Vec<OwnedTensorRow> = Vec::new();
    let emb_bytes = det_dense_weight_bytes(
        spec.weight_dtype,
        spec.vocab * spec.hidden,
        next_seed(),
        0.25,
    );
    owned_payloads.push((
        "token_embedding.weight".into(),
        spec.weight_dtype,
        vec![spec.vocab as u64, spec.hidden as u64],
        false,
        emb_bytes,
    ));

    for l in 0..spec.layers {
        let p = format!("layers.{l}");
        owned_payloads.push((
            format!("{p}.attention_norm.weight"),
            spec.norm_dtype,
            vec![spec.hidden as u64],
            false,
            det_dense_norm_bytes(spec.norm_dtype, spec.hidden, next_seed()),
        ));
        owned_payloads.push((
            format!("{p}.attention.query.weight"),
            spec.weight_dtype,
            vec![q_w as u64, spec.hidden as u64],
            false,
            det_dense_weight_bytes(spec.weight_dtype, q_w * spec.hidden, next_seed(), 0.2),
        ));
        owned_payloads.push((
            format!("{p}.attention.key.weight"),
            spec.weight_dtype,
            vec![kv_w as u64, spec.hidden as u64],
            false,
            det_dense_weight_bytes(spec.weight_dtype, kv_w * spec.hidden, next_seed(), 0.2),
        ));
        owned_payloads.push((
            format!("{p}.attention.value.weight"),
            spec.weight_dtype,
            vec![kv_w as u64, spec.hidden as u64],
            false,
            det_dense_weight_bytes(spec.weight_dtype, kv_w * spec.hidden, next_seed(), 0.2),
        ));
        if qkv_bias {
            owned_payloads.push((
                format!("{p}.attention.query.bias"),
                spec.norm_dtype,
                vec![q_w as u64],
                false,
                det_dense_weight_bytes(spec.norm_dtype, q_w, next_seed(), 0.1),
            ));
            owned_payloads.push((
                format!("{p}.attention.key.bias"),
                spec.norm_dtype,
                vec![kv_w as u64],
                false,
                det_dense_weight_bytes(spec.norm_dtype, kv_w, next_seed(), 0.1),
            ));
            owned_payloads.push((
                format!("{p}.attention.value.bias"),
                spec.norm_dtype,
                vec![kv_w as u64],
                false,
                det_dense_weight_bytes(spec.norm_dtype, kv_w, next_seed(), 0.1),
            ));
        }
        if qk_norm {
            owned_payloads.push((
                format!("{p}.attention.query_norm.weight"),
                spec.norm_dtype,
                vec![spec.head_dim as u64],
                false,
                det_dense_norm_bytes(spec.norm_dtype, spec.head_dim, next_seed()),
            ));
            owned_payloads.push((
                format!("{p}.attention.key_norm.weight"),
                spec.norm_dtype,
                vec![spec.head_dim as u64],
                false,
                det_dense_norm_bytes(spec.norm_dtype, spec.head_dim, next_seed()),
            ));
        }
        owned_payloads.push((
            format!("{p}.attention.output.weight"),
            spec.weight_dtype,
            vec![spec.hidden as u64, q_w as u64],
            false,
            det_dense_weight_bytes(spec.weight_dtype, spec.hidden * q_w, next_seed(), 0.2),
        ));
        owned_payloads.push((
            format!("{p}.ffn_norm.weight"),
            spec.norm_dtype,
            vec![spec.hidden as u64],
            false,
            det_dense_norm_bytes(spec.norm_dtype, spec.hidden, next_seed()),
        ));
        owned_payloads.push((
            format!("{p}.ffn.gate.weight"),
            spec.weight_dtype,
            vec![spec.intermediate as u64, spec.hidden as u64],
            false,
            det_dense_weight_bytes(
                spec.weight_dtype,
                spec.intermediate * spec.hidden,
                next_seed(),
                0.2,
            ),
        ));
        owned_payloads.push((
            format!("{p}.ffn.up.weight"),
            spec.weight_dtype,
            vec![spec.intermediate as u64, spec.hidden as u64],
            false,
            det_dense_weight_bytes(
                spec.weight_dtype,
                spec.intermediate * spec.hidden,
                next_seed(),
                0.2,
            ),
        ));
        owned_payloads.push((
            format!("{p}.ffn.down.weight"),
            spec.weight_dtype,
            vec![spec.hidden as u64, spec.intermediate as u64],
            false,
            det_dense_weight_bytes(
                spec.weight_dtype,
                spec.hidden * spec.intermediate,
                next_seed(),
                0.2,
            ),
        ));
    }

    owned_payloads.push((
        "output_norm.weight".into(),
        spec.norm_dtype,
        vec![spec.hidden as u64],
        false,
        det_dense_norm_bytes(spec.norm_dtype, spec.hidden, next_seed()),
    ));

    if spec.tied_embeddings {
        owned_payloads.push((
            "output.weight".into(),
            spec.weight_dtype,
            vec![spec.vocab as u64, spec.hidden as u64],
            true,
            Vec::new(),
        ));
    } else {
        owned_payloads.push((
            "output.weight".into(),
            spec.weight_dtype,
            vec![spec.vocab as u64, spec.hidden as u64],
            false,
            det_dense_weight_bytes(
                spec.weight_dtype,
                spec.vocab * spec.hidden,
                next_seed(),
                0.25,
            ),
        ));
    }

    owned_payloads.sort_by(|a, b| a.0.cmp(&b.0));
    let emb_id = owned_payloads
        .iter()
        .position(|(name, _, _, _, _)| name == "token_embedding.weight")
        .unwrap() as u32
        + 1;

    let mut slices: Vec<&[u8]> = owned_payloads.iter().map(|t| t.4.as_slice()).collect();
    let mut tensors: Vec<TensorInput<'_>> = owned_payloads
        .iter()
        .enumerate()
        .zip(slices.iter_mut())
        .map(
            |((idx, (name, dtype, shape, is_alias, _)), slice)| TensorInput {
                id: idx as u32 + 1,
                name: name.as_str(),
                dtype: *dtype,
                encoding: TensorEncoding::Raw,
                shape: shape.as_slice(),
                source: if *is_alias {
                    TensorSource::Shared(emb_id)
                } else {
                    TensorSource::Data(slice)
                },
            },
        )
        .collect();

    let raw_sections = if spec.include_tokenizer {
        synthetic_tokenizer_sections(spec.vocab)
    } else {
        Vec::new()
    };
    let mut sec_slices: Vec<(u32, &[u8])> = raw_sections
        .iter()
        .map(|(id, b)| (*id, b.as_slice()))
        .collect();
    let mut sections: Vec<SectionInput<'_>> = sec_slices
        .iter_mut()
        .map(|(id, s)| SectionInput {
            id: *id,
            len: s.len() as u64,
            source: s,
        })
        .collect();

    let mut out = Vec::new();
    write(
        &mut out,
        &metadata,
        &mut tensors,
        &mut sections,
        Limits::default(),
    )
    .expect("write synthetic dense RIF 1.1");
    out
}
