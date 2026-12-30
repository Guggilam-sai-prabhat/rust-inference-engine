//! Dense Qwen2 GGUF v3 producer contract (`general.architecture = "qwen2"`).
//!
//! Qwen2 uses split-half (NeoX) RoPE with zero Q/K row permutation and
//! requires additive biases on Q, K, and V attention projections (with
//! bias-free attention output and SwiGLU MLP projections).

use super::dhir::sampling_key;
use super::mapping::{
    descriptive_key, tensor, tensor_plan, Adapter, DenseRoleOptions, Dimensions, TargetProfile,
    EMBEDDING, OUTPUT,
};
use super::parse::{Parsed, Value};
use super::{unsupported, Layout};
use crate::checkpoint::{invalid, Options, Result};
use crate::Error;
use serde_json::json;
use std::collections::BTreeMap;

const QWEN2_KEYS: &[&str] = &[
    "qwen2.embedding_length",
    "qwen2.feed_forward_length",
    "qwen2.block_count",
    "qwen2.context_length",
    "qwen2.attention.head_count",
    "qwen2.attention.head_count_kv",
    "qwen2.attention.key_length",
    "qwen2.attention.value_length",
    "qwen2.attention.layer_norm_rms_epsilon",
    "qwen2.vocab_size",
    "qwen2.rope.dimension_count",
    "qwen2.rope.freq_base",
    "qwen2.rope.scaling.type",
    "qwen2.attention.sliding_window",
];

pub(super) fn plan(parsed: &Parsed, options: &Options) -> Result<Adapter> {
    let meta = &parsed.metadata;
    for key in meta.keys() {
        if key == "qwen2.tensor_data_layout" {
            return Err(unsupported(
                "explicit qwen2.tensor_data_layout is unsupported; expected canonical split-half Qwen2 layout",
            ));
        }
        if QWEN2_KEYS.contains(&key.as_str())
            || descriptive_key(key)
            || sampling_key(key)
            || key.starts_with("tokenizer.")
            || matches!(
                key.as_str(),
                "general.architecture"
                    | "general.type"
                    | "general.alignment"
                    | "general.quantization_version"
            )
        {
            continue;
        }
        return Err(unsupported(format!(
            "metadata key {key:?} in dense Qwen2 GGUF profile"
        )));
    }
    if meta
        .get("general.type")
        .is_some_and(|value| !matches!(value, Value::String(kind) if kind == "model"))
    {
        return Err(unsupported("general.type must describe a model"));
    }
    if meta
        .get("qwen2.rope.scaling.type")
        .is_some_and(|value| !matches!(value, Value::String(kind) if kind == "none"))
    {
        return Err(unsupported("qwen2.rope.scaling.type must be none"));
    }
    if let Some(value) = meta.get("qwen2.attention.sliding_window") {
        if !matches!(value, Value::U32(0)) {
            return Err(unsupported(
                "qwen2.attention.sliding_window; sliding-window attention is not supported in org.rif.qwen2 rev 1",
            ));
        }
    }

    let size = |key, default| size(meta, key, default);
    let h = size("qwen2.embedding_length", None)?;
    let i = size("qwen2.feed_forward_length", None)?;
    let layers = size("qwen2.block_count", None)?;
    let context = size("qwen2.context_length", None)?;
    let heads = size("qwen2.attention.head_count", None)?;
    let kv = size("qwen2.attention.head_count_kv", Some(heads))?;
    let default_width = (h % heads == 0 && h >= heads).then_some(h / heads);
    let width = size("qwen2.attention.key_length", default_width)?;
    let value_width = size("qwen2.attention.value_length", default_width)?;
    if width != value_width {
        return Err(unsupported(format!(
            "different K/V head widths ({width}/{value_width}); expected equal widths"
        )));
    }
    if heads % kv != 0 || width % 2 != 0 {
        return Err(invalid(
            "GGUF Qwen2 requires grouped heads and equal positive even K/V head widths",
        ));
    }
    if size("qwen2.rope.dimension_count", Some(width))? != width {
        return Err(unsupported("partial Qwen2 RoPE"));
    }
    let theta = positive_float(meta, "qwen2.rope.freq_base", Some(10_000.0))?;
    let epsilon = positive_float(meta, "qwen2.attention.layer_norm_rms_epsilon", None)?;
    let q = heads.checked_mul(width).ok_or(Error::Overflow)?;
    let k = kv.checked_mul(width).ok_or(Error::Overflow)?;
    let [v, emb_h] = tensor(parsed, EMBEDDING)?.shape.as_slice() else {
        return Err(invalid("GGUF token_embd.weight must be rank two"));
    };
    let v = *v;
    if *emb_h != h {
        return Err(invalid(format!(
            "GGUF token_embd.weight width {emb_h} differs from qwen2.embedding_length {h}"
        )));
    }
    if size("qwen2.vocab_size", Some(v))? != v {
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
    let layout = Layout::SplitHalf;
    let plan = tensor_plan(
        parsed,
        options,
        dimensions,
        layout,
        tied,
        DenseRoleOptions {
            qk_norm_per_head: false,
            qkv_bias: true,
        },
    )?;

    let serde_json::Value::Object(configuration) = json!({
        "vocab_size": v,
        "hidden_size": h,
        "intermediate_size": i,
        "layer_count": layers,
        "max_position_embeddings": context,
        "attention": {
            "causal": true,
            "query_heads": heads,
            "kv_heads": kv,
            "head_dim": width,
            "bias": false,
            "qkv_bias": true,
            "dropout": 0.0,
            "qk_norm": "none",
        },
        "rope": {"theta": theta, "layout": "split_half", "type": "default", "parameters": null},
        "normalization": {"kind": "rms", "epsilon": epsilon, "placement": "pre_sublayer"},
        "mlp": {"kind": "gated", "activation": "silu", "bias": false},
        "tied_embeddings": tied,
    }) else {
        unreachable!("literal object")
    };
    Ok(Adapter {
        target: TargetProfile::Qwen2,
        configuration,
        plan,
        layout,
    })
}

fn size(meta: &BTreeMap<String, Value>, key: &str, default: Option<u64>) -> Result<u64> {
    match meta.get(key) {
        Some(Value::U32(value)) if *value > 0 => Ok(u64::from(*value)),
        None if default.is_some() => Ok(default.unwrap()),
        _ => Err(invalid(format!("GGUF Qwen2 requires a positive u32 {key}"))),
    }
}

fn positive_float(meta: &BTreeMap<String, Value>, key: &str, default: Option<f32>) -> Result<f32> {
    match meta.get(key) {
        Some(Value::F32(value)) if value.is_finite() && *value > 0.0 => Ok(*value),
        None if default.is_some() => Ok(default.unwrap()),
        _ => Err(invalid(format!(
            "GGUF Qwen2 requires a positive finite f32 {key}"
        ))),
    }
}
