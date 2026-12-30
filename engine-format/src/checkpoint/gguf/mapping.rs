//! Canonical roles and provenance shared by GGUF adapters.

use super::{
    parse::{Parsed, Value},
    unsupported, Layout, Tensor, Transform,
};
use crate::checkpoint::{invalid, Options, Plan, Result};
use crate::{Conversion, Error, ModelMetadata, Provenance, TensorEncoding};
use serde_json::json;
use std::collections::BTreeMap;

pub(super) const EMBEDDING: &str = "token_embd.weight";
pub(super) const OUTPUT: &str = "output.weight";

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

pub(super) fn descriptive_key(key: &str) -> bool {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TargetProfile {
    Llama,
    Dhir,
    DhirMoe,
    Qwen2,
    Olmoe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DenseRoleOptions {
    pub qk_norm_per_head: bool,
    pub qkv_bias: bool,
}

pub(super) struct Adapter {
    pub target: TargetProfile,
    pub configuration: serde_json::Map<String, serde_json::Value>,
    pub plan: Vec<Plan>,
    pub layout: Layout,
}

pub(super) struct Dimensions {
    pub h: u64,
    pub i: u64,
    pub layers: u64,
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub width: u64,
}

pub(super) fn tensor_plan(
    parsed: &Parsed,
    options: &Options,
    dimensions: Dimensions,
    layout: Layout,
    tied: bool,
    roles: DenseRoleOptions,
) -> Result<Vec<Plan>> {
    let Dimensions {
        h,
        i,
        layers,
        q,
        k,
        v,
        width,
    } = dimensions;
    let transform_qk = match layout {
        Layout::Interleaved { head_dim } => Transform::Qk { head_dim },
        Layout::SplitHalf | Layout::SplitHalfMoe { .. } => Transform::Identity,
    };
    let count =
        (9 + 2 * u64::from(roles.qk_norm_per_head) + 3 * u64::from(roles.qkv_bias)) * layers + 3; // layers comes from a u32.
    if count > u64::from(options.limits.max_tensors) {
        return Err(Error::Limit(if roles.qkv_bias {
            "RIF Qwen2 tensor count"
        } else if roles.qk_norm_per_head {
            "RIF Dhir tensor count"
        } else {
            "RIF Llama tensor count"
        })
        .into());
    }
    let mut plan = Vec::new();
    let mut add_tensor = |source: &str, name: String, shape: &[u64], transform| {
        let actual = tensor(parsed, source)?;
        if shape.len() == 1 && actual.encoding != TensorEncoding::Raw {
            let role_label = if source.ends_with(".bias") {
                "bias"
            } else {
                "normalization"
            };
            return Err(unsupported(format!(
                "GGUF {role_label} tensor {source:?} requires raw F32, F16 or BF16 storage (GGML type {})",
                actual.kind
            )));
        }
        if actual.shape != shape {
            return Err(invalid(format!(
                "GGUF tensor {source:?} (GGML type {}) has shape {:?}; expected {shape:?}",
                actual.kind, actual.shape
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
    use Transform::Identity;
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
            ("attn_q", "attention.query", &[q, h], transform_qk),
            ("attn_k", "attention.key", &[k, h], transform_qk),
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
        if roles.qkv_bias {
            for (external, canonical, dim) in [
                ("attn_q", "attention.query", q),
                ("attn_k", "attention.key", k),
                ("attn_v", "attention.value", k),
            ] {
                add_tensor(
                    &format!("blk.{layer}.{external}.bias"),
                    format!("layers.{layer}.{canonical}.bias"),
                    &[dim],
                    Identity,
                )?;
            }
        }
        if roles.qk_norm_per_head {
            for (source, role) in [
                ("attn_q_norm", "attention.query_norm"),
                ("attn_k_norm", "attention.key_norm"),
            ] {
                add_tensor(
                    &format!("blk.{layer}.{source}.weight"),
                    format!("layers.{layer}.{role}.weight"),
                    &[width],
                    Identity,
                )?;
            }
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
            .ok_or_else(|| invalid("GGUF tensor count mismatch"))?;
        return Err(unsupported(format!(
            "GGUF tensor role {name:?} (GGML type {})",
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
    Ok(plan)
}

pub(super) fn tensor<'a>(parsed: &'a Parsed, source: &str) -> Result<&'a Tensor> {
    parsed
        .tensors
        .get(source)
        .ok_or_else(|| invalid(format!("required GGUF tensor {source:?} is missing")))
}

pub(super) fn provenance(parsed: &Parsed, adapter: &Adapter, options: &Options) -> ModelMetadata {
    let split_half = matches!(
        adapter.layout,
        Layout::SplitHalf | Layout::SplitHalfMoe { .. }
    );
    let moe = matches!(adapter.layout, Layout::SplitHalfMoe { .. });
    let descriptive = parsed
        .metadata
        .iter()
        .filter_map(|(key, value)| {
            if !descriptive_key(key) && !(split_half && super::dhir::sampling_key(key)) {
                return None;
            }
            let value = match value {
                Value::String(value) => json!(value),
                Value::U32(value) => json!(value),
                Value::I32(value) if split_half => json!(value),
                Value::F32(value) if split_half && value.is_finite() => json!(value),
                Value::Strings(values) => json!(values),
                _ => return None,
            };
            Some((key, value))
        })
        .collect::<BTreeMap<_, _>>();
    let tensors = adapter
        .plan
        .iter()
        .map(|entry| {
            let operation = match entry.transform {
                Transform::Identity if entry.shared_with.is_some() => "embedding-alias".to_string(),
                Transform::Identity => "identity".to_string(),
                Transform::Qk { .. } => "interleaved-to-split-half".to_string(),
                Transform::ExpertSlice { expert_index, .. } => {
                    format!("expert-slice-{expert_index}")
                }
            };
            (
                &entry.name,
                (&entry.source, parsed.tensors[&entry.source].kind, operation),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let (architecture, configuration_version, source_profile) = match adapter.target {
        TargetProfile::Llama => ("org.rif.llama", 2, "gguf-v3-llama-interleaved"),
        TargetProfile::Dhir => ("org.rif.dhir", 1, "gguf-v3-dhir-split-half"),
        TargetProfile::DhirMoe => ("org.rif.dhir_moe", 1, "gguf-v3-dhirmoe-split-half"),
        TargetProfile::Qwen2 => ("org.rif.qwen2", 1, "gguf-v3-qwen2-split-half"),
        TargetProfile::Olmoe => ("org.rif.olmoe", 1, "gguf-v3-olmoe-split-half"),
    };
    let mut parameters = match json!({
        "source_format": "gguf-v3-le",
        "source_profile": source_profile,
        "source_qk_layout": if split_half { "split_half" } else { "interleaved" },
        "precision": "preserved",
        "description": descriptive,
        "tensors": tensors,
    }) {
        serde_json::Value::Object(map) => map,
        _ => unreachable!("literal object"),
    };
    if moe {
        parameters.insert(
            "expert_axis_layout".into(),
            json!("outermost_dim0_contiguous"),
        );
    }
    ModelMetadata {
        architecture: architecture.into(),
        configuration_version,
        configuration: adapter.configuration.clone(),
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
