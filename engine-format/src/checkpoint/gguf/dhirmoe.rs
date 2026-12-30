//! Sparse MoE Dhir GGUF producer contract (`general.architecture = "dhirmoe"`).
//!
//! Q/K projections and learned per-head Q/K norms already use canonical
//! split-half channel order. Each layer's experts are stored in three rank-3
//! stacked tensors (`blk.L.ffn_{gate,up,down}_exps.weight`) with expert index
//! along the outermost physical axis (`[expert_count, rows, cols]` after
//! reversing GGUF's fastest-first descriptor list). This adapter splits those
//! stacked tensors losslessly into independently addressable canonical per-expert
//! RIF 1.1 owners without dequantization, requantization, or payload duplication.

use super::dhir::sampling_key;
use super::mapping::{descriptive_key, tensor, Adapter, TargetProfile, EMBEDDING, OUTPUT};
use super::parse::{Parsed, Value};
use super::{unsupported, Layout, Transform};
use crate::checkpoint::{invalid, Options, Plan, Result};
use crate::{Error, TensorEncoding};
use serde_json::json;
use std::collections::BTreeSet;

const DIMENSIONS: &[&str] = &[
    "dhirmoe.embedding_length",
    "dhirmoe.block_count",
    "dhirmoe.context_length",
    "dhirmoe.attention.head_count",
    "dhirmoe.attention.head_count_kv",
    "dhirmoe.attention.key_length",
    "dhirmoe.attention.value_length",
    "dhirmoe.expert_count",
    "dhirmoe.expert_used_count",
    "dhirmoe.expert_feed_forward_length",
    "dhirmoe.vocab_size",
    "dhirmoe.rope.dimension_count",
    "dhirmoe.expert_gating_func",
    "dhirmoe.expert_shared_count",
];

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
                    | "dhirmoe.attention.layer_norm_rms_epsilon"
                    | "dhirmoe.rope.freq_base"
                    | "dhirmoe.rope.scaling.type"
                    | "dhirmoe.expert_weights_norm"
                    | "dhirmoe.expert_weights_scale"
            )
        {
            continue;
        }
        return Err(unsupported(format!(
            "metadata key {key:?} in Dhir MoE GGUF profile"
        )));
    }
    if meta
        .get("general.type")
        .is_some_and(|value| !matches!(value, Value::String(kind) if kind == "model"))
    {
        return Err(unsupported("general.type must describe a model"));
    }
    if meta
        .get("dhirmoe.rope.scaling.type")
        .is_some_and(|value| !matches!(value, Value::String(kind) if kind == "none"))
    {
        return Err(unsupported("dhirmoe.rope.scaling.type must be none"));
    }
    if let Some(value) = meta.get("dhirmoe.expert_gating_func") {
        // GGML/llama.cpp LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX == 1.
        if !matches!(value, Value::U32(1)) {
            return Err(unsupported(
                "dhirmoe.expert_gating_func; only softmax (u32(1)) routing is supported",
            ));
        }
    }
    if let Some(value) = meta.get("dhirmoe.expert_shared_count") {
        if !matches!(value, Value::U32(0)) {
            return Err(unsupported(
                "dhirmoe.expert_shared_count; shared experts are not supported in org.rif.dhir_moe rev 1",
            ));
        }
    }
    let normalize_topk_weights = match meta.get("dhirmoe.expert_weights_norm") {
        None => true,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => {
            return Err(invalid(
                "GGUF dhirmoe.expert_weights_norm must be a boolean",
            ));
        }
    };
    if let Some(value) = meta.get("dhirmoe.expert_weights_scale") {
        match value {
            Value::F32(s) if s.is_finite() && (*s == 0.0 || *s == 1.0) => {}
            _ => {
                return Err(unsupported(
                    "dhirmoe.expert_weights_scale; only unit scaling (0.0 or 1.0) is supported",
                ));
            }
        }
    }

    let size = |key: &str| match meta.get(key) {
        Some(Value::U32(value)) if *value > 0 => Ok(u64::from(*value)),
        _ => Err(invalid(format!(
            "GGUF Dhir MoE requires a positive u32 {key}"
        ))),
    };
    let float = |key: &str| match meta.get(key) {
        Some(Value::F32(value)) if value.is_finite() && *value > 0.0 => Ok(*value),
        _ => Err(invalid(format!(
            "GGUF Dhir MoE requires a positive finite f32 {key}"
        ))),
    };

    let h = size("dhirmoe.embedding_length")?;
    let layers = size("dhirmoe.block_count")?;
    let context = size("dhirmoe.context_length")?;
    let heads = size("dhirmoe.attention.head_count")?;
    let kv = size("dhirmoe.attention.head_count_kv")?;
    let width = size("dhirmoe.attention.key_length")?;
    let expert_count = size("dhirmoe.expert_count")?;
    let experts_per_token = size("dhirmoe.expert_used_count")?;
    let expert_intermediate = size("dhirmoe.expert_feed_forward_length")?;

    if heads % kv != 0 || width % 2 != 0 || size("dhirmoe.attention.value_length")? != width {
        return Err(invalid(
            "GGUF Dhir MoE requires grouped heads and equal positive even K/V head widths",
        ));
    }
    if experts_per_token > expert_count {
        return Err(invalid(format!(
            "GGUF dhirmoe.expert_used_count ({experts_per_token}) exceeds dhirmoe.expert_count ({expert_count})"
        )));
    }
    if meta.contains_key("dhirmoe.rope.dimension_count")
        && size("dhirmoe.rope.dimension_count")? != width
    {
        return Err(unsupported("partial Dhir MoE RoPE"));
    }

    let q = heads.checked_mul(width).ok_or(Error::Overflow)?;
    let k = kv.checked_mul(width).ok_or(Error::Overflow)?;
    let theta = float("dhirmoe.rope.freq_base")?;
    let epsilon = float("dhirmoe.attention.layer_norm_rms_epsilon")?;

    let [v, emb_h] = tensor(parsed, EMBEDDING)?.shape.as_slice() else {
        return Err(invalid("GGUF token_embd.weight must be rank two"));
    };
    let v = *v;
    if *emb_h != h {
        return Err(invalid(format!(
            "GGUF token_embd.weight width {emb_h} differs from dhirmoe.embedding_length {h}"
        )));
    }
    if meta.contains_key("dhirmoe.vocab_size") && size("dhirmoe.vocab_size")? != v {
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
                    "Dhir MoE GGUF requires {key} = {expected:?}"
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

    let tied = !parsed.tensors.contains_key(OUTPUT);

    // Total canonical RIF tensors: 3 + layers * (9 + 3 * expert_count).
    let expert_roles_per_layer = expert_count.checked_mul(3).ok_or(Error::Overflow)?;
    let per_layer_rif = 9u64
        .checked_add(expert_roles_per_layer)
        .ok_or(Error::Overflow)?;
    let total_rif_tensors = layers
        .checked_mul(per_layer_rif)
        .and_then(|n| n.checked_add(3))
        .ok_or(Error::Overflow)?;
    if total_rif_tensors > u64::from(options.limits.max_tensors) {
        return Err(Error::Limit("RIF Dhir MoE tensor count").into());
    }

    // Expected unique GGUF source tensors: 3 - tied + layers * 12 (9 shared/router + 3 stacked *_exps).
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
            ("attn_q_norm", "attention.query_norm", &[width]),
            ("attn_k_norm", "attention.key_norm", &[width]),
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

        // Split stacked rank-3 [expert_count, rows, cols] expert tensors losslessly
        // along outermost axis 0 into independent per-expert canonical RIF owners.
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
            .ok_or_else(|| invalid("GGUF Dhir MoE tensor count mismatch"))?;
        return Err(unsupported(format!(
            "GGUF tensor role {name:?} (GGML type {}) in Dhir MoE profile",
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
            "qk_norm": "per_head_rms_before_rope",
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
        target: TargetProfile::DhirMoe,
        configuration,
        plan,
        layout: Layout::SplitHalfMoe { expert_count },
    })
}
