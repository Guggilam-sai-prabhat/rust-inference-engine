//! Dense Dhir GGUF producer contract. Q/K and their learned norms already use
//! the split-half channel order consumed by DhirV1.

use super::mapping::{
    descriptive_key, tensor, tensor_plan, Adapter, DenseRoleOptions, Dimensions, TargetProfile,
};
use super::parse::{Parsed, Value};
use super::{unsupported, Layout};
use crate::checkpoint::{invalid, Options, Result};
use crate::Error;
use serde_json::json;

const DIMENSIONS: &[&str] = &[
    "dhir.embedding_length",
    "dhir.feed_forward_length",
    "dhir.block_count",
    "dhir.context_length",
    "dhir.attention.head_count",
    "dhir.attention.head_count_kv",
    "dhir.attention.key_length",
    "dhir.attention.value_length",
    "dhir.vocab_size",
    "dhir.rope.dimension_count",
];

pub(super) fn sampling_key(key: &str) -> bool {
    matches!(
        key,
        "general.sampling.temp"
            | "general.sampling.top_p"
            | "general.sampling.top_k"
            | "general.sampling.min_p"
            | "general.sampling.penalty_repeat"
    )
}

pub(super) fn plan(parsed: &Parsed, options: &Options) -> Result<Adapter> {
    let meta = &parsed.metadata;
    for key in meta.keys() {
        if DIMENSIONS.contains(&key.as_str())
            || descriptive_key(key)
            || sampling_key(key)
            || key.starts_with("tokenizer.")
            || matches!(
                key.as_str(),
                "general.architecture"
                    | "general.type"
                    | "general.alignment"
                    | "general.quantization_version"
                    | "dhir.attention.layer_norm_rms_epsilon"
                    | "dhir.rope.freq_base"
                    | "dhir.rope.scaling.type"
            )
        {
            continue;
        }
        return Err(unsupported(format!(
            "metadata key {key:?} in dense Dhir profile"
        )));
    }
    if meta
        .get("general.type")
        .is_some_and(|value| !matches!(value, Value::String(kind) if kind == "model"))
    {
        return Err(unsupported("general.type must describe a model"));
    }
    if meta
        .get("dhir.rope.scaling.type")
        .is_some_and(|value| !matches!(value, Value::String(kind) if kind == "none"))
    {
        return Err(unsupported("dhir.rope.scaling.type must be none"));
    }
    let size = |key: &str| match meta.get(key) {
        Some(Value::U32(value)) if *value > 0 => Ok(u64::from(*value)),
        _ => Err(invalid(format!("GGUF Dhir requires a positive u32 {key}"))),
    };
    let float = |key: &str| match meta.get(key) {
        Some(Value::F32(value)) if value.is_finite() && *value > 0.0 => Ok(*value),
        _ => Err(invalid(format!(
            "GGUF Dhir requires a positive finite f32 {key}"
        ))),
    };
    let h = size("dhir.embedding_length")?;
    let i = size("dhir.feed_forward_length")?;
    let layers = size("dhir.block_count")?;
    let context = size("dhir.context_length")?;
    let heads = size("dhir.attention.head_count")?;
    let kv = size("dhir.attention.head_count_kv")?;
    let width = size("dhir.attention.key_length")?;
    if heads % kv != 0 || width % 2 != 0 || size("dhir.attention.value_length")? != width {
        return Err(invalid(
            "GGUF Dhir requires grouped heads and equal positive even K/V head widths",
        ));
    }
    if meta.contains_key("dhir.rope.dimension_count") && size("dhir.rope.dimension_count")? != width
    {
        return Err(unsupported("partial Dhir RoPE"));
    }
    let q = heads.checked_mul(width).ok_or(Error::Overflow)?;
    let k = kv.checked_mul(width).ok_or(Error::Overflow)?;
    let theta = float("dhir.rope.freq_base")?;
    let epsilon = float("dhir.attention.layer_norm_rms_epsilon")?;
    let [v, _] = tensor(parsed, "token_embd.weight")?.shape.as_slice() else {
        return Err(invalid("GGUF token_embd.weight must be rank two"));
    };
    let v = *v;
    if meta.contains_key("dhir.vocab_size") && size("dhir.vocab_size")? != v {
        return Err(invalid(
            "GGUF vocabulary size differs from token_embd.weight",
        ));
    }
    if !parsed.tokenizer.is_empty() {
        for (key, expected) in [
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.ggml.pre", "dhir"),
        ] {
            if !matches!(meta.get(key), Some(Value::String(value)) if value == expected) {
                return Err(unsupported(format!(
                    "dense Dhir requires {key} = {expected:?}"
                )));
            }
        }
        if !matches!(meta.get("tokenizer.ggml.tokens"), Some(Value::Array { tag: 8, count }) if *count == v)
        {
            return Err(invalid(
                "GGUF tokenizer.ggml.tokens must be a string array matching vocabulary size",
            ));
        }
    }
    let tied = !parsed.tensors.contains_key("output.weight");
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
            qk_norm_per_head: true,
            qkv_bias: false,
        },
    )?;
    let serde_json::Value::Object(configuration) = json!({
        "vocab_size": v, "hidden_size": h, "intermediate_size": i,
        "layer_count": layers, "max_position_embeddings": context,
        "attention": {
            "causal": true, "query_heads": heads, "kv_heads": kv, "head_dim": width,
            "bias": false, "dropout": 0.0, "qk_norm": "per_head_rms_before_rope",
        },
        "rope": {"theta": theta, "layout": "split_half", "type": "default", "parameters": null},
        "normalization": {"kind": "rms", "epsilon": epsilon, "placement": "pre_sublayer"},
        "mlp": {"kind": "gated", "activation": "silu", "bias": false},
        "tied_embeddings": tied,
    }) else {
        unreachable!("literal object")
    };
    Ok(Adapter {
        target: TargetProfile::Dhir,
        configuration,
        plan,
        layout,
    })
}
