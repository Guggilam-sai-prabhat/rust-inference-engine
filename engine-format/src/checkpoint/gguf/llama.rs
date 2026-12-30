//! Standard bias-free Llama normalization for the GGUF v3 producer convention.

use super::mapping::{
    descriptive_key, tensor, tensor_plan, Adapter, DenseRoleOptions, Dimensions, TargetProfile,
    EMBEDDING, OUTPUT,
};
use super::{
    parse::{Parsed, Value},
    unsupported, Layout,
};
use crate::checkpoint::{invalid, Options, Result};
use crate::Error;
use serde_json::json;
use std::collections::BTreeMap;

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

pub(super) fn plan(parsed: &Parsed, options: &Options) -> Result<Adapter> {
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
    let dimensions = Dimensions {
        h,
        i,
        layers,
        q,
        k,
        v,
        width,
    };
    let layout = Layout::Interleaved { head_dim: width };
    let plan = tensor_plan(
        parsed,
        options,
        dimensions,
        layout,
        tied,
        DenseRoleOptions {
            qk_norm_per_head: false,
            qkv_bias: false,
        },
    )?;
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
    Ok(Adapter {
        target: TargetProfile::Llama,
        configuration,
        plan,
        layout,
    })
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
