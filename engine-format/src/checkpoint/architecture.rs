use super::{invalid, ConvertError, Result};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

pub(super) const EMBEDDING: &str = "model.embed_tokens.weight";
pub(super) const LM_HEAD: &str = "lm_head.weight";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Architecture {
    Llama,
    Dhir,
    DhirMoe,
    Qwen2,
    Olmoe,
}

impl Architecture {
    fn detect(config: &Value) -> Result<Self> {
        let model_type = config.get("model_type").and_then(Value::as_str);
        let architectures = config.get("architectures");
        let named = match architectures {
            None | Some(Value::Null) => None,
            Some(Value::Array(names)) if names.len() == 1 => Some(names[0].as_str().unwrap_or("")),
            _ => {
                return Err(ConvertError::UnsupportedArchitecture(
                    architectures.unwrap().to_string(),
                ))
            }
        };
        match (model_type, named) {
            (Some("llama"), None | Some("LlamaForCausalLM")) | (None, Some("LlamaForCausalLM")) => {
                Ok(Self::Llama)
            }
            (Some("dhir"), None | Some("DhirForCausalLM")) | (None, Some("DhirForCausalLM")) => {
                Ok(Self::Dhir)
            }
            (Some("dhir_moe"), None | Some("DhirMoeForCausalLM"))
            | (None, Some("DhirMoeForCausalLM")) => Ok(Self::DhirMoe),
            (Some("qwen2"), None | Some("Qwen2ForCausalLM")) | (None, Some("Qwen2ForCausalLM")) => {
                Ok(Self::Qwen2)
            }
            (Some("olmoe"), None | Some("OlmoeForCausalLM")) | (None, Some("OlmoeForCausalLM")) => {
                Ok(Self::Olmoe)
            }
            _ => Err(ConvertError::UnsupportedArchitecture(format!(
                "model_type={model_type:?}, architecture={named:?}"
            ))),
        }
    }

    fn id(self) -> &'static str {
        match self {
            Self::Llama => "org.rif.llama",
            Self::Dhir => "org.rif.dhir",
            Self::DhirMoe => "org.rif.dhir_moe",
            Self::Qwen2 => "org.rif.qwen2",
            Self::Olmoe => "org.rif.olmoe",
        }
    }
}

#[derive(Deserialize)]
struct Config {
    hidden_size: u64,
    intermediate_size: u64,
    vocab_size: u64,
    num_hidden_layers: u32,
    num_attention_heads: u64,
    num_key_value_heads: Option<u64>,
    head_dim: Option<u64>,
    max_position_embeddings: u64,
    hidden_act: Option<String>,
    rms_norm_eps: Option<f64>,
    rope_theta: Option<f64>,
    attention_dropout: Option<f64>,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    tie_word_embeddings: Option<bool>,
}

#[derive(Deserialize)]
struct MoeSourceConfig {
    hidden_size: u64,
    moe_intermediate_size: Option<u64>,
    intermediate_size: Option<u64>,
    vocab_size: u64,
    num_hidden_layers: u32,
    num_attention_heads: u64,
    num_key_value_heads: Option<u64>,
    head_dim: Option<u64>,
    num_experts: u64,
    num_experts_per_tok: u64,
    norm_topk_prob: Option<bool>,
    max_position_embeddings: u64,
    hidden_act: Option<String>,
    rms_norm_eps: Option<f64>,
    rope_theta: Option<f64>,
    attention_dropout: Option<f64>,
    clip_qkv: Option<f64>,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    #[serde(default)]
    router_bias: bool,
    tie_word_embeddings: Option<bool>,
}

pub(super) struct Spec {
    pub name: String,
    pub shape: Vec<u64>,
}

pub(super) struct Profile {
    pub id: &'static str,
    pub configuration: Map<String, Value>,
    pub specs: BTreeMap<String, Spec>,
    pub tied: bool,
}

impl Profile {
    pub fn from_config(raw: Value, max_tensors: u32) -> Result<Self> {
        let architecture = Architecture::detect(&raw)?;
        if matches!(architecture, Architecture::DhirMoe | Architecture::Olmoe) {
            return Self::from_moe_config(raw, max_tensors, architecture);
        }
        let config: Config =
            serde_json::from_value(raw.clone()).map_err(|source| ConvertError::Json {
                path: "config.json".into(),
                source,
            })?;
        let Config {
            hidden_size: hidden,
            intermediate_size: intermediate,
            vocab_size: vocab,
            num_hidden_layers: layers,
            num_attention_heads: heads,
            num_key_value_heads,
            head_dim,
            max_position_embeddings,
            hidden_act,
            rms_norm_eps,
            rope_theta,
            attention_dropout,
            attention_bias,
            mlp_bias,
            tie_word_embeddings,
        } = config;
        let dhir = architecture == Architecture::Dhir;
        let qwen2 = architecture == Architecture::Qwen2;
        let qkv_bias = qwen2;
        let tied = tie_word_embeddings.unwrap_or(dhir);
        let kv_heads = num_key_value_heads.unwrap_or(if dhir { 8 } else { heads });
        if [
            hidden,
            intermediate,
            vocab,
            heads,
            kv_heads,
            max_position_embeddings,
        ]
        .contains(&0)
            || layers == 0
            || heads % kv_heads != 0
        {
            return Err(invalid(
                "invalid model dimensions or grouped-query head counts",
            ));
        }
        let head_dim = match head_dim {
            Some(dim) => dim,
            None if dhir => 128,
            None if hidden % heads == 0 => hidden / heads,
            None => {
                return Err(invalid(
                    "hidden_size is not divisible by num_attention_heads",
                ))
            }
        };
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(invalid("RoPE requires a positive even head_dim"));
        }
        let query = heads
            .checked_mul(head_dim)
            .ok_or_else(|| invalid("query width overflow"))?;
        let kv = kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| invalid("KV width overflow"))?;
        let eps = rms_norm_eps.unwrap_or(1e-6);
        let dropout = attention_dropout.unwrap_or(0.0);
        if !eps.is_finite() || eps <= 0.0 || !(0.0..1.0).contains(&dropout) {
            return Err(invalid("invalid RMSNorm epsilon or attention dropout"));
        }
        if qwen2 && dropout != 0.0 {
            return Err(unsupported(format!(
                "attention_dropout {dropout}; expected 0.0 for Qwen2"
            )));
        }
        if qwen2 && attention_bias {
            return Err(unsupported(
                "attention_bias (output projection bias); Qwen2 supports Q/K/V biases only",
            ));
        }
        let act = hidden_act.as_deref().unwrap_or("silu");
        if qwen2 {
            if act != "silu" {
                return Err(unsupported(format!(
                    "hidden_act {act:?}; expected \"silu\" for Qwen2"
                )));
            }
        } else if !matches!(act, "silu" | "gelu" | "gelu_new" | "relu") {
            return Err(unsupported(format!(
                "hidden_act {act:?}; expected silu, gelu, gelu_new, or relu"
            )));
        }
        check_features(&raw, architecture, mlp_bias)?;
        let rope = rope(&raw, rope_theta, architecture)?;
        let per_layer = 9
            + if dhir { 2 } else { 0 }
            + if qkv_bias { 3 } else { 0 }
            + if attention_bias { 4 } else { 0 }
            + if mlp_bias { 3 } else { 0 };
        if u64::from(layers) * per_layer + 3 > u64::from(max_tensors) {
            return Err(invalid(
                "configured layers exceed the RIF tensor count limit",
            ));
        }

        let mut specs = BTreeMap::new();
        insert(
            &mut specs,
            EMBEDDING,
            "token_embedding.weight",
            &[vocab, hidden],
        );
        insert(&mut specs, LM_HEAD, "output.weight", &[vocab, hidden]);
        insert(
            &mut specs,
            "model.norm.weight",
            "output_norm.weight",
            &[hidden],
        );
        for layer in 0..layers {
            let mut add = |external: &str, internal: &str, shape: &[u64]| {
                insert(
                    &mut specs,
                    &format!("model.layers.{layer}.{external}"),
                    &format!("layers.{layer}.{internal}"),
                    shape,
                );
            };
            add("input_layernorm.weight", "attention_norm.weight", &[hidden]);
            add(
                "post_attention_layernorm.weight",
                "ffn_norm.weight",
                &[hidden],
            );
            for (external, internal, output, input, bias) in [
                (
                    "self_attn.q_proj",
                    "attention.query",
                    query,
                    hidden,
                    attention_bias || qkv_bias,
                ),
                (
                    "self_attn.k_proj",
                    "attention.key",
                    kv,
                    hidden,
                    attention_bias || qkv_bias,
                ),
                (
                    "self_attn.v_proj",
                    "attention.value",
                    kv,
                    hidden,
                    attention_bias || qkv_bias,
                ),
                (
                    "self_attn.o_proj",
                    "attention.output",
                    hidden,
                    query,
                    attention_bias,
                ),
                ("mlp.gate_proj", "ffn.gate", intermediate, hidden, mlp_bias),
                ("mlp.up_proj", "ffn.up", intermediate, hidden, mlp_bias),
                ("mlp.down_proj", "ffn.down", hidden, intermediate, mlp_bias),
            ] {
                add(
                    &format!("{external}.weight"),
                    &format!("{internal}.weight"),
                    &[output, input],
                );
                if bias {
                    add(
                        &format!("{external}.bias"),
                        &format!("{internal}.bias"),
                        &[output],
                    );
                }
            }
            if dhir {
                add(
                    "self_attn.q_norm.weight",
                    "attention.query_norm.weight",
                    &[head_dim],
                );
                add(
                    "self_attn.k_norm.weight",
                    "attention.key_norm.weight",
                    &[head_dim],
                );
            }
        }
        let attention = if qwen2 {
            json!({
                "causal": true, "query_heads": heads, "kv_heads": kv_heads,
                "head_dim": head_dim, "bias": false, "qkv_bias": true, "dropout": dropout,
                "qk_norm": "none",
            })
        } else {
            json!({
                "causal": true, "query_heads": heads, "kv_heads": kv_heads,
                "head_dim": head_dim, "bias": attention_bias, "dropout": dropout,
                "qk_norm": if dhir { "per_head_rms_before_rope" } else { "none" },
            })
        };
        let configuration = json!({
            "vocab_size": vocab,
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "layer_count": layers,
            "max_position_embeddings": max_position_embeddings,
            "attention": attention,
            "rope": rope,
            "normalization": {"kind": "rms", "epsilon": eps, "placement": "pre_sublayer"},
            "mlp": {"kind": "gated", "activation": act, "bias": mlp_bias},
            "tied_embeddings": tied,
            "hugging_face_config": raw,
        });
        let Value::Object(configuration) = configuration else {
            unreachable!("literal object")
        };
        Ok(Self {
            id: architecture.id(),
            configuration,
            specs,
            tied,
        })
    }

    fn from_moe_config(raw: Value, max_tensors: u32, architecture: Architecture) -> Result<Self> {
        let olmoe = architecture == Architecture::Olmoe;
        let arch_label = if olmoe { "OLMoE" } else { "Dhir MoE" };
        let config: MoeSourceConfig =
            serde_json::from_value(raw.clone()).map_err(|source| ConvertError::Json {
                path: "config.json".into(),
                source,
            })?;
        let MoeSourceConfig {
            hidden_size: hidden,
            moe_intermediate_size,
            intermediate_size,
            vocab_size: vocab,
            num_hidden_layers: layers,
            num_attention_heads: heads,
            num_key_value_heads,
            head_dim,
            num_experts,
            num_experts_per_tok,
            norm_topk_prob,
            max_position_embeddings,
            hidden_act,
            rms_norm_eps,
            rope_theta,
            attention_dropout,
            clip_qkv,
            attention_bias,
            mlp_bias,
            router_bias,
            tie_word_embeddings,
        } = config;

        let expert_intermediate = if olmoe {
            match (intermediate_size, moe_intermediate_size) {
                (Some(a), Some(b)) if a == b => a,
                (Some(_), Some(_)) => {
                    return Err(invalid(
                        "conflicting intermediate_size and moe_intermediate_size for OLMoE",
                    ));
                }
                (Some(a), None) => a,
                (None, _) => {
                    return Err(invalid("OLMoE config requires intermediate_size"));
                }
            }
        } else {
            moe_intermediate_size
                .ok_or_else(|| invalid("Dhir MoE config requires moe_intermediate_size"))?
        };

        let tied = tie_word_embeddings.unwrap_or(false);
        let kv_heads = num_key_value_heads.unwrap_or(if olmoe { heads } else { 5 });
        if [
            hidden,
            expert_intermediate,
            vocab,
            heads,
            kv_heads,
            max_position_embeddings,
            num_experts,
            num_experts_per_tok,
        ]
        .contains(&0)
            || layers == 0
            || heads % kv_heads != 0
        {
            return Err(invalid(format!(
                "invalid {arch_label} dimensions, expert counts, or grouped-query head counts"
            )));
        }
        if num_experts_per_tok > num_experts {
            return Err(invalid(format!(
                "num_experts_per_tok ({num_experts_per_tok}) exceeds num_experts ({num_experts})"
            )));
        }
        let head_dim = match head_dim {
            Some(dim) => dim,
            None if !olmoe => 128,
            None if hidden % heads == 0 => hidden / heads,
            None => {
                return Err(invalid(
                    "hidden_size is not divisible by num_attention_heads",
                ));
            }
        };
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(invalid("RoPE requires a positive even head_dim"));
        }
        let query = heads
            .checked_mul(head_dim)
            .ok_or_else(|| invalid("query width overflow"))?;
        let kv = kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| invalid("KV width overflow"))?;
        let eps = rms_norm_eps.unwrap_or(if olmoe { 1e-5 } else { 1e-6 });
        let dropout = attention_dropout.unwrap_or(0.0);
        if !eps.is_finite() || eps <= 0.0 || !dropout.is_finite() {
            return Err(invalid("invalid RMSNorm epsilon or attention dropout"));
        }
        if dropout != 0.0 {
            return Err(unsupported(format!(
                "attention_dropout {dropout}; expected 0.0 for {arch_label}"
            )));
        }
        if let Some(clip) = clip_qkv {
            if !clip.is_finite() || clip != 0.0 {
                return Err(unsupported(format!(
                    "clip_qkv {clip}; QKV clipping is not supported for {arch_label}"
                )));
            }
        }
        if attention_bias {
            return Err(unsupported(format!(
                "attention_bias; expected false for {arch_label}"
            )));
        }
        if router_bias {
            return Err(unsupported(format!(
                "router_bias; expected false for {arch_label}"
            )));
        }
        let act = hidden_act.as_deref().unwrap_or("silu");
        if act != "silu" {
            return Err(unsupported(format!(
                "hidden_act {act:?}; expected \"silu\" for {arch_label}"
            )));
        }
        check_features(&raw, architecture, mlp_bias)?;
        check_moe_features(&raw, architecture)?;
        let rope = rope(&raw, rope_theta, architecture)?;
        let normalize_topk_weights = norm_topk_prob.unwrap_or(!olmoe);

        // Per layer: 2 norms + 4 attn projections + 2 q/k norms + 1 router + 3 * num_experts.
        let expert_tensors = num_experts
            .checked_mul(3)
            .ok_or_else(|| invalid("expert tensor count overflow"))?;
        let per_layer = 9u64
            .checked_add(expert_tensors)
            .ok_or_else(|| invalid("per-layer MoE tensor count overflow"))?;
        let total_tensors = u64::from(layers)
            .checked_mul(per_layer)
            .and_then(|v| v.checked_add(3))
            .ok_or_else(|| invalid("total MoE tensor count overflow"))?;
        if total_tensors > u64::from(max_tensors) {
            return Err(invalid(
                "configured MoE layers and experts exceed the RIF tensor count limit",
            ));
        }

        let (q_norm_dim, k_norm_dim, qk_norm_kind) = if olmoe {
            (query, kv, "full_projection_rms_before_rope")
        } else {
            (head_dim, head_dim, "per_head_rms_before_rope")
        };

        let mut specs = BTreeMap::new();
        insert(
            &mut specs,
            EMBEDDING,
            "token_embedding.weight",
            &[vocab, hidden],
        );
        insert(&mut specs, LM_HEAD, "output.weight", &[vocab, hidden]);
        insert(
            &mut specs,
            "model.norm.weight",
            "output_norm.weight",
            &[hidden],
        );
        for layer in 0..layers {
            let mut add = |external: &str, internal: &str, shape: &[u64]| {
                insert(
                    &mut specs,
                    &format!("model.layers.{layer}.{external}"),
                    &format!("layers.{layer}.{internal}"),
                    shape,
                );
            };
            add("input_layernorm.weight", "attention_norm.weight", &[hidden]);
            add(
                "post_attention_layernorm.weight",
                "ffn_norm.weight",
                &[hidden],
            );
            add(
                "self_attn.q_proj.weight",
                "attention.query.weight",
                &[query, hidden],
            );
            add(
                "self_attn.k_proj.weight",
                "attention.key.weight",
                &[kv, hidden],
            );
            add(
                "self_attn.v_proj.weight",
                "attention.value.weight",
                &[kv, hidden],
            );
            add(
                "self_attn.o_proj.weight",
                "attention.output.weight",
                &[hidden, query],
            );
            add(
                "self_attn.q_norm.weight",
                "attention.query_norm.weight",
                &[q_norm_dim],
            );
            add(
                "self_attn.k_norm.weight",
                "attention.key_norm.weight",
                &[k_norm_dim],
            );
            add(
                "mlp.gate.weight",
                "moe.router.weight",
                &[num_experts, hidden],
            );
            for expert in 0..num_experts {
                add(
                    &format!("mlp.experts.{expert}.gate_proj.weight"),
                    &format!("moe.experts.{expert}.gate.weight"),
                    &[expert_intermediate, hidden],
                );
                add(
                    &format!("mlp.experts.{expert}.up_proj.weight"),
                    &format!("moe.experts.{expert}.up.weight"),
                    &[expert_intermediate, hidden],
                );
                add(
                    &format!("mlp.experts.{expert}.down_proj.weight"),
                    &format!("moe.experts.{expert}.down.weight"),
                    &[hidden, expert_intermediate],
                );
            }
        }

        let configuration = json!({
            "vocab_size": vocab,
            "hidden_size": hidden,
            "layer_count": layers,
            "max_position_embeddings": max_position_embeddings,
            "attention": {
                "causal": true,
                "query_heads": heads,
                "kv_heads": kv_heads,
                "head_dim": head_dim,
                "bias": false,
                "dropout": 0.0,
                "qk_norm": qk_norm_kind,
            },
            "rope": rope,
            "normalization": {"kind": "rms", "epsilon": eps, "placement": "pre_sublayer"},
            "moe": {
                "layer_placement": "all_layers",
                "expert_count": num_experts,
                "experts_per_token": num_experts_per_tok,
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
            "hugging_face_config": raw,
        });
        let Value::Object(configuration) = configuration else {
            unreachable!("literal object")
        };
        Ok(Self {
            id: architecture.id(),
            configuration,
            specs,
            tied,
        })
    }
}

fn insert(specs: &mut BTreeMap<String, Spec>, external: &str, name: &str, shape: &[u64]) {
    specs.insert(
        external.into(),
        Spec {
            name: name.into(),
            shape: shape.to_vec(),
        },
    );
}

fn check_features(raw: &Value, architecture: Architecture, mlp_bias: bool) -> Result<()> {
    let qwen2 = architecture == Architecture::Qwen2;
    let disallow_mlp_bias = matches!(
        architecture,
        Architecture::Dhir | Architecture::DhirMoe | Architecture::Qwen2 | Architecture::Olmoe
    );
    let present = |key| raw.get(key).is_some_and(|value| !value.is_null());
    let use_sliding_window_active = raw
        .get("use_sliding_window")
        .is_some_and(|value| !value.is_null() && value != false);
    for (key, rejected, expected) in [
        (
            "quantization_config",
            present("quantization_config"),
            "use a dense checkpoint",
        ),
        (
            "sliding_window",
            !qwen2 && present("sliding_window"),
            "use full attention",
        ),
        (
            "use_sliding_window",
            use_sliding_window_active,
            "expected false",
        ),
        (
            "rope_interleaved",
            raw.get("rope_interleaved")
                .is_some_and(|value| !value.is_null() && value != false),
            "expected split-half RoPE",
        ),
        (
            "pretraining_tp",
            raw.get("pretraining_tp")
                .is_some_and(|value| !value.is_null() && value.as_u64() != Some(1)),
            "expected 1",
        ),
        (
            "mlp_bias",
            disallow_mlp_bias && mlp_bias,
            "expected false for this architecture profile",
        ),
    ] {
        if rejected {
            return Err(unsupported(format!("{key}; {expected}")));
        }
    }
    if present("auto_map") {
        let expected = match architecture {
            Architecture::Dhir => Some(json!({
                "AutoConfig": "configuration_dhir.DhirConfig",
                "AutoModel": "modeling_dhir.DhirModel",
                "AutoModelForCausalLM": "modeling_dhir.DhirForCausalLM",
            })),
            Architecture::DhirMoe => Some(json!({
                "AutoConfig": "configuration_dhir_moe.DhirMoeConfig",
                "AutoModel": "modeling_dhir_moe.DhirMoeModel",
                "AutoModelForCausalLM": "modeling_dhir_moe.DhirMoeForCausalLM",
            })),
            Architecture::Llama | Architecture::Qwen2 | Architecture::Olmoe => None,
        };
        let allowed = expected.as_ref().is_some_and(|exp| {
            raw["auto_map"]
                .as_object()
                .is_some_and(|map| map.iter().all(|(key, value)| exp.get(key) == Some(value)))
        });
        if !allowed {
            return Err(unsupported(
                "auto_map contains custom architecture declarations outside the supported allowlist",
            ));
        }
    }
    Ok(())
}

fn check_moe_features(raw: &Value, architecture: Architecture) -> Result<()> {
    let profile_id = architecture.id();
    let present = |key| raw.get(key).is_some_and(|value| !value.is_null());
    for key in [
        "num_shared_experts",
        "n_shared_experts",
        "shared_expert_intermediate_size",
    ] {
        if let Some(v) = raw.get(key) {
            if !v.is_null() && v.as_u64() != Some(0) {
                return Err(unsupported(format!(
                    "{key}; shared experts are not supported in {profile_id} rev 1"
                )));
            }
        }
    }
    if let Some(v) = raw.get("decoder_sparse_step") {
        if !v.is_null() && v.as_u64() != Some(1) {
            return Err(unsupported(
                "decoder_sparse_step; only all-MoE layer placement (step 1) is supported",
            ));
        }
    }
    if let Some(v) = raw.get("mlp_only_layers") {
        if !v.is_null() && !v.as_array().is_some_and(|a| a.is_empty()) {
            return Err(unsupported(
                "mlp_only_layers; mixed dense/MoE layer schedules are not supported",
            ));
        }
    }
    if let Some(v) = raw.get("scoring_func") {
        if !v.is_null() && v.as_str() != Some("softmax") {
            return Err(unsupported(format!(
                "scoring_func {v}; only \"softmax\" routing is supported"
            )));
        }
    }
    if let Some(v) = raw.get("routed_scaling_factor") {
        if !v.is_null() && v.as_f64() != Some(1.0) {
            return Err(unsupported(format!(
                "routed_scaling_factor {v}; only unit routing scale (1.0) is supported"
            )));
        }
    }
    for key in [
        "n_group",
        "topk_group",
        "router_jitter_noise",
        "capacity_factor",
        "expert_capacity",
        "shared_expert_gate",
    ] {
        if present(key) {
            let zero_or_false = raw.get(key).is_some_and(|v| {
                v.as_bool() == Some(false) || v.as_f64() == Some(0.0) || v.as_u64() == Some(0)
            });
            if !zero_or_false {
                return Err(unsupported(format!(
                    "{key}; unsupported MoE routing feature"
                )));
            }
        }
    }
    Ok(())
}

fn rope(raw: &Value, theta: Option<f64>, architecture: Architecture) -> Result<Value> {
    let default_only = matches!(
        architecture,
        Architecture::Dhir | Architecture::DhirMoe | Architecture::Qwen2 | Architecture::Olmoe
    );
    let legacy = raw.get("rope_scaling").filter(|value| !value.is_null());
    let current = raw.get("rope_parameters").filter(|value| !value.is_null());
    if legacy.is_some() && current.is_some() && legacy != current {
        return Err(invalid("conflicting RoPE parameter objects"));
    }
    let parameters = legacy.or(current);
    let mut kind = "default";
    let mut nested_theta = None;
    if let Some(value) = parameters {
        let params = value
            .as_object()
            .ok_or_else(|| invalid("RoPE parameters must be an object"))?;
        if let Some(value) = params.get("rope_type").or_else(|| params.get("type")) {
            kind = value.as_str().ok_or_else(|| invalid("invalid RoPE type"))?;
        }
        if let Some(value) = params.get("rope_theta") {
            nested_theta = Some(
                value
                    .as_f64()
                    .ok_or_else(|| invalid("invalid RoPE theta"))?,
            );
        }
        if !matches!(
            kind,
            "default" | "linear" | "dynamic" | "yarn" | "longrope" | "llama3"
        ) || (default_only && kind != "default")
        {
            return Err(unsupported(format!(
                "RoPE type {kind:?}; expected {}",
                if default_only {
                    "default for this architecture profile"
                } else {
                    "default, linear, dynamic, yarn, longrope, or llama3"
                }
            )));
        }
    }
    if let (Some(flat), Some(nested)) = (theta, nested_theta) {
        if flat != nested {
            return Err(invalid("conflicting RoPE theta values"));
        }
    }
    let default_theta = match architecture {
        Architecture::Llama | Architecture::Qwen2 | Architecture::Olmoe => 10_000.0,
        Architecture::Dhir => 1_000_000.0,
        Architecture::DhirMoe => 10_000_000.0,
    };
    let theta = theta.or(nested_theta).unwrap_or(default_theta);
    if !theta.is_finite() || theta <= 0.0 {
        return Err(invalid("invalid RoPE theta"));
    }
    Ok(json!({"theta": theta, "layout": "split_half", "type": kind, "parameters": parameters}))
}

fn unsupported(message: impl Into<String>) -> ConvertError {
    ConvertError::UnsupportedHfFeature(message.into())
}
