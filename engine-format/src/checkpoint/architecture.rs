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
            _ => Err(ConvertError::UnsupportedArchitecture(format!(
                "model_type={model_type:?}, architecture={named:?}"
            ))),
        }
    }

    fn id(self) -> &'static str {
        match self {
            Self::Llama => "org.rif.llama",
            Self::Dhir => "org.rif.dhir",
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
        let act = hidden_act.as_deref().unwrap_or("silu");
        if !matches!(act, "silu" | "gelu" | "gelu_new" | "relu") {
            return Err(unsupported(format!(
                "hidden_act {act:?}; expected silu, gelu, gelu_new, or relu"
            )));
        }
        check_features(&raw, dhir, mlp_bias)?;
        let rope = rope(&raw, rope_theta, dhir)?;
        let per_layer = 9
            + if dhir { 2 } else { 0 }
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
                    attention_bias,
                ),
                (
                    "self_attn.k_proj",
                    "attention.key",
                    kv,
                    hidden,
                    attention_bias,
                ),
                (
                    "self_attn.v_proj",
                    "attention.value",
                    kv,
                    hidden,
                    attention_bias,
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
        let configuration = json!({
            "vocab_size": vocab,
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "layer_count": layers,
            "max_position_embeddings": max_position_embeddings,
            "attention": {
                "causal": true, "query_heads": heads, "kv_heads": kv_heads,
                "head_dim": head_dim, "bias": attention_bias, "dropout": dropout,
                "qk_norm": if dhir { "per_head_rms_before_rope" } else { "none" },
            },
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

fn check_features(raw: &Value, dhir: bool, mlp_bias: bool) -> Result<()> {
    let present = |key| raw.get(key).is_some_and(|value| !value.is_null());
    for (key, rejected, expected) in [
        (
            "quantization_config",
            present("quantization_config"),
            "use a dense checkpoint",
        ),
        (
            "sliding_window",
            present("sliding_window"),
            "use full attention",
        ),
        (
            "use_sliding_window",
            raw.get("use_sliding_window")
                .is_some_and(|value| value != false),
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
        ("mlp_bias", dhir && mlp_bias, "expected false for Dhir"),
    ] {
        if rejected {
            return Err(unsupported(format!("{key}; {expected}")));
        }
    }
    if present("auto_map") {
        let expected = json!({
            "AutoConfig": "configuration_dhir.DhirConfig",
            "AutoModel": "modeling_dhir.DhirModel",
            "AutoModelForCausalLM": "modeling_dhir.DhirForCausalLM",
        });
        let allowed = raw["auto_map"].as_object().is_some_and(|map| {
            map.iter()
                .all(|(key, value)| dhir && expected.get(key) == Some(value))
        });
        if !allowed {
            return Err(unsupported(
                "auto_map contains custom architecture declarations outside the Dhir allowlist",
            ));
        }
    }
    Ok(())
}

fn rope(raw: &Value, theta: Option<f64>, dhir: bool) -> Result<Value> {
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
        ) || (dhir && kind != "default")
        {
            return Err(unsupported(format!(
                "RoPE type {kind:?}; expected {}",
                if dhir {
                    "default for Dhir"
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
    let theta = theta
        .or(nested_theta)
        .unwrap_or(if dhir { 1_000_000.0 } else { 10_000.0 });
    if !theta.is_finite() || theta <= 0.0 {
        return Err(invalid("invalid RoPE theta"));
    }
    Ok(json!({"theta": theta, "layout": "split_half", "type": kind, "parameters": parameters}))
}

fn unsupported(message: impl Into<String>) -> ConvertError {
    ConvertError::UnsupportedHfFeature(message.into())
}
