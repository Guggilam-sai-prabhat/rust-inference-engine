//! Standard bias-free Llama normalization for the GGUF v3 producer convention.

use super::{
    parse::{Parsed, Value},
    unsupported, Tensor, Transform,
};
use crate::checkpoint::{invalid, Options, Plan, Result};
use crate::{Conversion, Error, ModelMetadata, Provenance, TensorEncoding};
use serde_json::json;
use std::collections::BTreeMap;

const PROFILE: &str = "gguf-v3-llama-interleaved";
const EMBEDDING: &str = "token_embd.weight";
const OUTPUT: &str = "output.weight";

const LLAMA_KEYS: &[&str] = &[
    "llama.embedding_length",
    "llama.feed_forward_length",
    "llama.block_count",
    "llama.context_length",
    "llama.attention.head_count",
    "llama.attention.head_count_kv",
    "llama.attention.key_length",
    "llama.attention.value_length",
    "llama.attention.layer_norm_rms_epsilon",
    "llama.vocab_size",
    "llama.rope.dimension_count",
    "llama.rope.freq_base",
    "llama.rope.scaling.type",
];

const DESCRIPTIVE_KEYS: &[&str] = &[
    "general.name",
    "general.basename",
    "general.finetune",
    "general.organization",
    "general.author",
    "general.version",
    "general.size_label",
    "general.description",
    "general.license",
    "general.license.name",
    "general.license.link",
    "general.url",
    "general.doi",
    "general.uuid",
    "general.repo_url",
    "general.file_type",
    "general.tags",
    "general.languages",
    "general.datasets",
    "general.quantized_by",
];

fn descriptive_key(key: &str) -> bool {
    DESCRIPTIVE_KEYS.contains(&key)
        || [
            "general.source.",
            "general.base_model.",
            "general.dataset.",
            "quantize.imatrix.",
        ]
        .iter()
        .any(|prefix| key.starts_with(prefix))
}

pub(super) struct Llama {
    pub configuration: serde_json::Map<String, serde_json::Value>,
    pub plan: Vec<Plan>,
    pub head_dim: u64,
}

pub(super) fn plan(parsed: &Parsed, options: &Options) -> Result<Llama> {
    let meta = &parsed.metadata;
    for key in meta.keys() {
        if key == "llama.tensor_data_layout" {
            return Err(unsupported(
                "explicit llama.tensor_data_layout; this adapter requires the untagged interleaved Q/K producer convention",
            ));
        }
        if LLAMA_KEYS.contains(&key.as_str())
            || descriptive_key(key)
            || matches!(
                key.as_str(),
                "general.architecture"
                    | "general.alignment"
                    | "general.quantization_version"
                    | "general.type"
            )
            || key.starts_with("tokenizer.")
        {
            continue;
        }
        return Err(unsupported(format!(
            "metadata key {key:?} in Llama profile"
        )));
    }
    if let Some(value) = meta.get("general.type") {
        if !matches!(value, Value::String(kind) if kind == "model") {
            return Err(unsupported("general.type must describe a model"));
        }
    }
    if let Some(value) = meta.get("llama.rope.scaling.type") {
        if !matches!(value, Value::String(kind) if kind == "none") {
            return Err(unsupported("llama.rope.scaling.type must be none"));
        }
    }
    let size = |key, default| size(meta, key, default);
    let h = size("llama.embedding_length", None)?;
    let i = size("llama.feed_forward_length", None)?;
    let layers = size("llama.block_count", None)?;
    let context = size("llama.context_length", None)?;
    let heads = size("llama.attention.head_count", None)?;
    let kv = size("llama.attention.head_count_kv", Some(heads))?;
    let default_width = (h % heads == 0 && h >= heads).then_some(h / heads);
    let width = size("llama.attention.key_length", default_width)?;
    let value_width = size("llama.attention.value_length", default_width)?;
    if width != value_width {
        return Err(unsupported(format!(
            "different K/V head widths ({width}/{value_width}); expected equal widths"
        )));
    }
    if heads % kv != 0 || width % 2 != 0 {
        return Err(invalid(
            "GGUF Llama requires grouped heads and equal positive even K/V head widths",
        ));
    }
    if size("llama.rope.dimension_count", Some(width))? != width {
        return Err(unsupported("partial Llama RoPE"));
    }
    let theta = positive_float(meta, "llama.rope.freq_base", Some(10_000.0))?;
    let epsilon = positive_float(meta, "llama.attention.layer_norm_rms_epsilon", None)?;
    let q = heads.checked_mul(width).ok_or(Error::Overflow)?;
    let k = kv.checked_mul(width).ok_or(Error::Overflow)?;
    let [v, _] = tensor(parsed, EMBEDDING)?.shape.as_slice() else {
        return Err(invalid("GGUF token_embd.weight must be rank two"));
    };
    let v = *v;
    if size("llama.vocab_size", Some(v))? != v {
        return Err(invalid(
            "GGUF vocabulary size differs from token_embd.weight",
        ));
    }
    if let Some(tokens) = meta.get("tokenizer.ggml.tokens") {
        if !matches!(tokens, Value::Array { tag: 8, count } if *count == v) {
            return Err(invalid(
                "GGUF tokenizer.ggml.tokens must be a string array matching vocabulary size",
            ));
        }
    }
    let tied = !parsed.tensors.contains_key(OUTPUT);
    let count = 9 * layers + 3; // layers comes from a u32.
    if count > u64::from(options.limits.max_tensors) {
        return Err(Error::Limit("RIF Llama tensor count").into());
    }
    let mut plan = Vec::new();
    let mut add_tensor = |source: &str, name: String, shape: &[u64], transform| {
        let actual = tensor(parsed, source)?;
        if actual.shape != shape || (shape.len() == 1 && actual.encoding != TensorEncoding::Raw) {
            return Err(invalid(format!(
                "GGUF tensor {source:?} (GGML type {}) has shape {:?}; expected {shape:?}{}",
                actual.kind,
                actual.shape,
                if shape.len() == 1 {
                    " with raw storage"
                } else {
                    ""
                }
            )));
        }
        plan.push(Plan {
            id: 0,
            name,
            source: source.into(),
            shape: shape.to_vec(),
            dtype: actual.dtype,
            encoding: actual.encoding,
            transform,
            shared_with: None,
        });
        Ok(())
    };
    use Transform::{Identity, Qk};
    add_tensor(
        EMBEDDING,
        "token_embedding.weight".into(),
        &[v, h],
        Identity,
    )?;
    add_tensor(
        if tied { EMBEDDING } else { OUTPUT },
        "output.weight".into(),
        &[v, h],
        Identity,
    )?;
    add_tensor(
        "output_norm.weight",
        "output_norm.weight".into(),
        &[h],
        Identity,
    )?;
    for layer in 0..layers {
        for (external, canonical, shape, transform) in [
            ("attn_norm", "attention_norm", &[h][..], Identity),
            ("attn_q", "attention.query", &[q, h], Qk { head_dim: width }),
            ("attn_k", "attention.key", &[k, h], Qk { head_dim: width }),
            ("attn_v", "attention.value", &[k, h], Identity),
            ("attn_output", "attention.output", &[h, q], Identity),
            ("ffn_norm", "ffn_norm", &[h], Identity),
            ("ffn_gate", "ffn.gate", &[i, h], Identity),
            ("ffn_up", "ffn.up", &[i, h], Identity),
            ("ffn_down", "ffn.down", &[h, i], Identity),
        ] {
            add_tensor(
                &format!("blk.{layer}.{external}.weight"),
                format!("layers.{layer}.{canonical}.weight"),
                shape,
                transform,
            )?;
        }
    }
    if parsed.tensors.len() as u64 != count - u64::from(tied) {
        let used = plan
            .iter()
            .map(|plan| plan.source.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        let (name, descriptor) = parsed
            .tensors
            .iter()
            .find(|(name, _)| !used.contains(name.as_str()))
            .ok_or_else(|| invalid("GGUF Llama tensor count mismatch"))?;
        return Err(unsupported(format!(
            "Llama tensor role {name:?} (GGML type {})",
            descriptor.kind
        )));
    }
    plan.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    let mut owner = 0;
    for (index, entry) in plan.iter_mut().enumerate() {
        entry.id = index as u32 + 1;
        if entry.name == "token_embedding.weight" {
            owner = entry.id;
        }
    }
    if tied {
        plan.iter_mut()
            .find(|entry| entry.name == OUTPUT)
            .unwrap()
            .shared_with = Some(owner);
    }
    let serde_json::Value::Object(configuration) = json!({
        "vocab_size": v, "hidden_size": h, "intermediate_size": i,
        "layer_count": layers, "max_position_embeddings": context,
        "attention": {
            "causal": true, "query_heads": heads, "kv_heads": kv, "head_dim": width,
            "bias": false, "dropout": 0.0, "qk_norm": "none",
        },
        "rope": {"theta": theta, "layout": "split_half", "type": "default", "parameters": null},
        "normalization": {"kind": "rms", "epsilon": epsilon, "placement": "pre_sublayer"},
        "mlp": {"kind": "gated", "activation": "silu", "bias": false},
        "tied_embeddings": tied,
    }) else {
        unreachable!("literal object")
    };
    Ok(Llama {
        configuration,
        plan,
        head_dim: width,
    })
}

fn tensor<'a>(parsed: &'a Parsed, source: &str) -> Result<&'a Tensor> {
    parsed
        .tensors
        .get(source)
        .ok_or_else(|| invalid(format!("required GGUF tensor {source:?} is missing")))
}

fn size(meta: &BTreeMap<String, Value>, key: &str, default: Option<u64>) -> Result<u64> {
    match meta.get(key) {
        Some(Value::U32(value)) if *value > 0 => Ok(u64::from(*value)),
        None if default.is_some() => Ok(default.unwrap()),
        _ => Err(invalid(format!("GGUF Llama requires a positive u32 {key}"))),
    }
}

fn positive_float(meta: &BTreeMap<String, Value>, key: &str, default: Option<f32>) -> Result<f32> {
    match meta.get(key) {
        Some(Value::F32(value)) if value.is_finite() && *value > 0.0 => Ok(*value),
        None if default.is_some() => Ok(default.unwrap()),
        _ => Err(invalid(format!(
            "GGUF Llama requires a positive finite f32 {key}"
        ))),
    }
}

pub(super) fn provenance(
    parsed: &Parsed,
    plan: &[Plan],
    configuration: serde_json::Map<String, serde_json::Value>,
    options: &Options,
) -> ModelMetadata {
    let descriptive = parsed
        .metadata
        .iter()
        .filter_map(|(key, value)| {
            if !descriptive_key(key) {
                return None;
            }
            let value = match value {
                Value::String(value) => json!(value),
                Value::U32(value) => json!(value),
                Value::Strings(values) => json!(values),
                _ => return None,
            };
            Some((key, value))
        })
        .collect::<BTreeMap<_, _>>();
    let tensors = plan
        .iter()
        .map(|entry| {
            let operation = match entry.transform {
                Transform::Identity if entry.shared_with.is_some() => "embedding-alias",
                Transform::Identity => "identity",
                Transform::Qk { .. } => "interleaved-to-split-half",
            };
            (
                &entry.name,
                (&entry.source, parsed.tensors[&entry.source].kind, operation),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let serde_json::Value::Object(parameters) = json!({
        "source_format": "gguf-v3-le",
        "source_profile": PROFILE,
        "source_qk_layout": "interleaved",
        "precision": "preserved",
        "description": descriptive,
        "tensors": tensors,
    }) else {
        unreachable!("literal object")
    };
    ModelMetadata {
        architecture: "org.rif.llama".into(),
        configuration_version: 2,
        configuration,
        provenance: Provenance {
            source: options
                .source
                .clone()
                .or_else(|| match parsed.metadata.get("general.name") {
                    Some(Value::String(name)) if !name.is_empty() => Some(name.clone()),
                    _ => Some("gguf".into()),
                }),
            source_revision: options.source_revision.clone(),
            source_sha256: None,
            conversion: Some(Conversion {
                tool: "engine convert".into(),
                version: env!("CARGO_PKG_VERSION").into(),
                parameters,
            }),
        },
    }
}
