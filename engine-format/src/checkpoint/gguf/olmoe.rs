//! Sparse OLMoE GGUF v3 producer contract (`general.architecture = "olmoe"`).
//!
//! OLMoE uses split-half (NeoX) RoPE with zero Q/K row permutation, full-projection
//! learned Q/K RMSNorm (`blk.L.attn_q_norm.weight` `[q]`, `blk.L.attn_k_norm.weight`
//! `[k]`) applied before head reshape and RoPE, softmax-then-top-k routing with
//! unnormalized top-k weights by default (`norm_topk_prob = false`), and rank-3
//! stacked expert tensors (`blk.L.ffn_{gate,up,down}_exps.weight`) sliced losslessly
//! along outermost axis 0 into independently addressable canonical RIF 1.1 owners.

use super::dhir::sampling_key;
use super::mapping::{descriptive_key, tensor, Adapter, TargetProfile, EMBEDDING, OUTPUT};
use super::parse::{Parsed, Value};
use super::{unsupported, Layout, Transform};
use crate::checkpoint::{invalid, Options, Plan, Result};
use crate::{Error, TensorEncoding};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

const OLMOE_KEYS: &[&str] = &[
    "olmoe.embedding_length",
    "olmoe.block_count",
    "olmoe.context_length",
    "olmoe.feed_forward_length",
    "olmoe.expert_feed_forward_length",
    "olmoe.attention.head_count",
    "olmoe.attention.head_count_kv",
    "olmoe.attention.key_length",
    "olmoe.attention.value_length",
    "olmoe.attention.layer_norm_rms_epsilon",
    "olmoe.attention.clamp_kqv",
    "olmoe.vocab_size",
    "olmoe.rope.dimension_count",
    "olmoe.rope.freq_base",
    "olmoe.rope.scaling.type",
    "olmoe.expert_count",
    "olmoe.expert_used_count",
    "olmoe.expert_gating_func",
    "olmoe.expert_weights_norm",
    "olmoe.expert_weights_scale",
    "olmoe.expert_shared_count",
];

pub(super) fn plan(parsed: &Parsed, options: &Options) -> Result<Adapter> {
    let meta = &parsed.metadata;
    for key in meta.keys() {
        if OLMOE_KEYS.contains(&key.as_str())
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
            "metadata key {key:?} in OLMoE GGUF profile"
        )));
    }
    if meta
        .get("general.type")
        .is_some_and(|value| !matches!(value, Value::String(kind) if kind == "model"))
    {
        return Err(unsupported("general.type must describe a model"));
    }
    if meta
        .get("olmoe.rope.scaling.type")
        .is_some_and(|value| !matches!(value, Value::String(kind) if kind == "none"))
    {
        return Err(unsupported("olmoe.rope.scaling.type must be none"));
    }
    if let Some(value) = meta.get("olmoe.attention.clamp_kqv") {
        if !matches!(value, Value::F32(c) if *c == 0.0) {
            return Err(unsupported(
                "olmoe.attention.clamp_kqv; QKV clipping is not supported in org.rif.olmoe rev 1",
            ));
        }
    }
    if let Some(value) = meta.get("olmoe.expert_gating_func") {
        if !matches!(value, Value::U32(1)) {
            return Err(unsupported(
                "olmoe.expert_gating_func; only softmax (u32(1)) routing is supported",
            ));
        }
    }
    if let Some(value) = meta.get("olmoe.expert_shared_count") {
        if !matches!(value, Value::U32(0)) {
            return Err(unsupported(
                "olmoe.expert_shared_count; shared experts are not supported in org.rif.olmoe rev 1",
            ));
        }
    }
    // Per official OlmoeConfig and llama.cpp `olmoe.cpp`, OLMoE defaults to
    // unnormalized top-k softmax weights (`norm_w = false`).
    let normalize_topk_weights = match meta.get("olmoe.expert_weights_norm") {
        None => false,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => {
            return Err(invalid("GGUF olmoe.expert_weights_norm must be a boolean"));
        }
    };
    if let Some(value) = meta.get("olmoe.expert_weights_scale") {
        match value {
            Value::F32(s) if s.is_finite() && (*s == 0.0 || *s == 1.0) => {}
            _ => {
                return Err(unsupported(
                    "olmoe.expert_weights_scale; only unit scaling (0.0 or 1.0) is supported",
                ));
            }
        }
    }

    let size = |key, default| size(meta, key, default);
    let h = size("olmoe.embedding_length", None)?;
    let layers = size("olmoe.block_count", None)?;
    let context = size("olmoe.context_length", None)?;
    let heads = size("olmoe.attention.head_count", None)?;
    let kv = size("olmoe.attention.head_count_kv", Some(heads))?;
    let default_width = (h % heads == 0 && h >= heads).then_some(h / heads);
    let width = size("olmoe.attention.key_length", default_width)?;
    let value_width = size("olmoe.attention.value_length", default_width)?;
    let expert_count = size("olmoe.expert_count", None)?;
    let experts_per_token = size("olmoe.expert_used_count", None)?;
    let expert_intermediate = match (
        meta.get("olmoe.expert_feed_forward_length"),
        meta.get("olmoe.feed_forward_length"),
    ) {
        (Some(Value::U32(a)), Some(Value::U32(b))) if *a > 0 && a == b => u64::from(*a),
        (Some(Value::U32(_)), Some(Value::U32(_))) => {
            return Err(invalid(
                "conflicting olmoe.feed_forward_length and olmoe.expert_feed_forward_length",
            ));
        }
        (Some(Value::U32(a)), None) if *a > 0 => u64::from(*a),
        (None, Some(Value::U32(b))) if *b > 0 => u64::from(*b),
        _ => {
            return Err(invalid(
                "GGUF OLMoE requires a positive u32 olmoe.feed_forward_length",
            ));
        }
    };

    if width != value_width || heads % kv != 0 || width % 2 != 0 {
        return Err(invalid(
            "GGUF OLMoE requires grouped heads and equal positive even K/V head widths",
        ));
    }
    if experts_per_token > expert_count {
        return Err(invalid(format!(
            "GGUF olmoe.expert_used_count ({experts_per_token}) exceeds olmoe.expert_count ({expert_count})"
        )));
    }
    if size("olmoe.rope.dimension_count", Some(width))? != width {
        return Err(unsupported("partial OLMoE RoPE"));
    }

    let q = heads.checked_mul(width).ok_or(Error::Overflow)?;
    let k = kv.checked_mul(width).ok_or(Error::Overflow)?;
    let theta = positive_float(meta, "olmoe.rope.freq_base", Some(10_000.0))?;
    let epsilon = positive_float(meta, "olmoe.attention.layer_norm_rms_epsilon", Some(1e-5))?;

    let [v, emb_h] = tensor(parsed, EMBEDDING)?.shape.as_slice() else {
        return Err(invalid("GGUF token_embd.weight must be rank two"));
    };
    let v = *v;
    if *emb_h != h {
        return Err(invalid(format!(
            "GGUF token_embd.weight width {emb_h} differs from olmoe.embedding_length {h}"
        )));
    }
    if size("olmoe.vocab_size", Some(v))? != v {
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

    let expert_roles_per_layer = expert_count.checked_mul(3).ok_or(Error::Overflow)?;
    let per_layer_rif = 9u64
        .checked_add(expert_roles_per_layer)
        .ok_or(Error::Overflow)?;
    let total_rif_tensors = layers
        .checked_mul(per_layer_rif)
        .and_then(|n| n.checked_add(3))
        .ok_or(Error::Overflow)?;
    if total_rif_tensors > u64::from(options.limits.max_tensors) {
        return Err(Error::Limit("RIF OLMoE tensor count").into());
    }

    let expected_source_count = layers
        .checked_mul(12)
        .and_then(|n| n.checked_add(3 - u64::from(tied)))
        .ok_or(Error::Overflow)?;

    let mut plan =
        Vec::with_capacity(usize::try_from(total_rif_tensors).map_err(|_| Error::Overflow)?);
    let mut used_sources = BTreeSet::new();

    let push_identity = |plan: &mut Vec<Plan>,
                         used_sources: &mut BTreeSet<String>,
                         source: &str,
                         name: String,
                         shape: &[u64]|
     -> Result<()> {
        let actual = tensor(parsed, source)?;
        if shape.len() == 1 && actual.encoding != TensorEncoding::Raw {
            return Err(unsupported(format!(
                "GGUF normalization tensor {source:?} requires raw F32, F16 or BF16 storage (GGML type {})",
                actual.kind
            )));
        }
        if actual.shape != shape {
            return Err(invalid(format!(
                "GGUF tensor {source:?} (GGML type {}) has shape {:?}; expected {shape:?}",
                actual.kind, actual.shape
            )));
        }
        used_sources.insert(source.to_string());
        plan.push(Plan {
            id: 0,
            name,
            source: source.into(),
            shape: shape.to_vec(),
            dtype: actual.dtype,
            encoding: actual.encoding,
            transform: Transform::Identity,
            shared_with: None,
        });
        Ok(())
    };

    push_identity(
        &mut plan,
        &mut used_sources,
        EMBEDDING,
        "token_embedding.weight".into(),
        &[v, h],
    )?;
    push_identity(
        &mut plan,
        &mut used_sources,
        if tied { EMBEDDING } else { OUTPUT },
        "output.weight".into(),
        &[v, h],
    )?;
    push_identity(
        &mut plan,
        &mut used_sources,
        "output_norm.weight",
        "output_norm.weight".into(),
        &[h],
    )?;

    for layer in 0..layers {
        for (external, canonical, shape) in [
            ("attn_norm", "attention_norm", &[h][..]),
            ("attn_q", "attention.query", &[q, h]),
            ("attn_k", "attention.key", &[k, h]),
            ("attn_v", "attention.value", &[k, h]),
            ("attn_q_norm", "attention.query_norm", &[q]),
            ("attn_k_norm", "attention.key_norm", &[k]),
            ("attn_output", "attention.output", &[h, q]),
            ("ffn_norm", "ffn_norm", &[h]),
            ("ffn_gate_inp", "moe.router", &[expert_count, h]),
        ] {
            push_identity(
                &mut plan,
                &mut used_sources,
                &format!("blk.{layer}.{external}.weight"),
                format!("layers.{layer}.{canonical}.weight"),
                shape,
            )?;
        }

        for (external_proj, canonical_proj, rows, cols) in [
            ("ffn_gate_exps", "gate", expert_intermediate, h),
            ("ffn_up_exps", "up", expert_intermediate, h),
            ("ffn_down_exps", "down", h, expert_intermediate),
        ] {
            let source_name = format!("blk.{layer}.{external_proj}.weight");
            let actual = tensor(parsed, &source_name)?;
            let expected_stacked_shape = [expert_count, rows, cols];
            if actual.shape != expected_stacked_shape {
                return Err(invalid(format!(
                    "GGUF stacked expert tensor {source_name:?} (GGML type {}) has shape {:?}; expected {expected_stacked_shape:?}",
                    actual.kind, actual.shape
                )));
            }
            let slice_shape = [rows, cols];
            let slice_bytes = actual
                .encoding
                .payload_len(actual.dtype, &slice_shape)
                .map_err(|error| {
                    invalid(format!(
                        "invalid packed geometry for expert slice of {source_name:?} (GGML type {}): {error}",
                        actual.kind
                    ))
                })?;
            let total_expected = slice_bytes
                .checked_mul(expert_count)
                .ok_or(Error::Overflow)?;
            if total_expected != actual.len {
                return Err(invalid(format!(
                    "GGUF stacked expert tensor {source_name:?} length {} does not equal {expert_count} * {slice_bytes}",
                    actual.len
                )));
            }
            used_sources.insert(source_name.clone());
            for expert in 0..expert_count {
                plan.push(Plan {
                    id: 0,
                    name: format!("layers.{layer}.moe.experts.{expert}.{canonical_proj}.weight"),
                    source: source_name.clone(),
                    shape: slice_shape.to_vec(),
                    dtype: actual.dtype,
                    encoding: actual.encoding,
                    transform: Transform::ExpertSlice {
                        expert_index: expert,
                        expert_count,
                        slice_bytes,
                    },
                    shared_with: None,
                });
            }
        }
    }

    if parsed.tensors.len() as u64 != expected_source_count
        || used_sources.len() != parsed.tensors.len()
    {
        let (name, descriptor) = parsed
            .tensors
            .iter()
            .find(|(name, _)| !used_sources.contains(name.as_str()))
            .ok_or_else(|| invalid("GGUF OLMoE tensor count mismatch"))?;
        return Err(unsupported(format!(
            "GGUF tensor role {name:?} (GGML type {}) in OLMoE profile",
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
            .expect("output.weight planned")
            .shared_with = Some(owner);
    }

    let serde_json::Value::Object(configuration) = json!({
        "vocab_size": v,
        "hidden_size": h,
        "layer_count": layers,
        "max_position_embeddings": context,
        "attention": {
            "causal": true,
            "query_heads": heads,
            "kv_heads": kv,
            "head_dim": width,
            "bias": false,
            "dropout": 0.0,
            "qk_norm": "full_projection_rms_before_rope",
        },
        "rope": {"theta": theta, "layout": "split_half", "type": "default", "parameters": null},
        "normalization": {"kind": "rms", "epsilon": epsilon, "placement": "pre_sublayer"},
        "moe": {
            "layer_placement": "all_layers",
            "expert_count": expert_count,
            "experts_per_token": experts_per_token,
            "expert_intermediate_size": expert_intermediate,
            "routing": {
                "function": "softmax",
                "selection": "top_k_after_scoring",
                "normalize_topk_weights": normalize_topk_weights,
                "scale": 1.0,
                "router_bias": false,
            },
            "expert_mlp": {
                "kind": "gated",
                "activation": "silu",
                "bias": false,
            },
            "shared_experts": null,
        },
        "tied_embeddings": tied,
    }) else {
        unreachable!("literal object")
    };

    Ok(Adapter {
        target: TargetProfile::Olmoe,
        configuration,
        plan,
        layout: Layout::SplitHalfMoe { expert_count },
    })
}

fn size(meta: &BTreeMap<String, Value>, key: &str, default: Option<u64>) -> Result<u64> {
    match meta.get(key) {
        Some(Value::U32(value)) if *value > 0 => Ok(u64::from(*value)),
        None if default.is_some() => Ok(default.unwrap()),
        _ => Err(invalid(format!("GGUF OLMoE requires a positive u32 {key}"))),
    }
}

fn positive_float(meta: &BTreeMap<String, Value>, key: &str, default: Option<f32>) -> Result<f32> {
    match meta.get(key) {
        Some(Value::F32(value)) if value.is_finite() && *value > 0.0 => Ok(*value),
        None if default.is_some() => Ok(default.unwrap()),
        _ => Err(invalid(format!(
            "GGUF OLMoE requires a positive finite f32 {key}"
        ))),
    }
}
