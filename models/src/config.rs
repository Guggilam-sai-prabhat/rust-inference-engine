use engine_backend::WeightOp;
use engine_format::runtime::Profile;
use engine_format::Index;
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

pub const TOKEN_EMBEDDING: &str = "token_embedding.weight";
pub const OUTPUT_WEIGHT: &str = "output.weight";
pub const OUTPUT_NORM: &str = "output_norm.weight";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QkNormKind {
    None,
    PerHeadRmsBeforeRope,
}

/// Validated, normalized decoder configuration resolved from RIF 1.1 metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct DecoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub layer_count: usize,
    pub max_position_embeddings: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub qk_norm: QkNormKind,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub tied_embeddings: bool,
}

#[derive(Deserialize)]
struct RawConfig {
    vocab_size: u64,
    hidden_size: u64,
    intermediate_size: u64,
    layer_count: u64,
    max_position_embeddings: u64,
    attention: RawAttention,
    rope: RawRope,
    normalization: RawNormalization,
    mlp: RawMlp,
    tied_embeddings: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawAttention {
    causal: bool,
    query_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    bias: bool,
    dropout: f64,
    qk_norm: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRope {
    theta: f64,
    layout: String,
    #[serde(rename = "type")]
    kind: String,
    parameters: Option<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawNormalization {
    kind: String,
    epsilon: f64,
    placement: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMlp {
    kind: String,
    activation: String,
    bias: bool,
}

impl DecoderConfig {
    pub fn from_index(profile: Profile, index: &Index) -> Result<Self, String> {
        let cfg_map = &index.metadata().configuration;
        for key in cfg_map.keys() {
            let allowed = matches!(
                key.as_str(),
                "vocab_size"
                    | "hidden_size"
                    | "intermediate_size"
                    | "layer_count"
                    | "max_position_embeddings"
                    | "attention"
                    | "rope"
                    | "normalization"
                    | "mlp"
                    | "tied_embeddings"
            ) || (matches!(profile, Profile::LlamaV1 | Profile::DhirV1)
                && key == "hugging_face_config");
            if !allowed {
                return Err(format!(
                    "unrecognized configuration key {key:?} for {profile:?}"
                ));
            }
        }
        let raw: RawConfig = serde_json::from_value(Value::Object(cfg_map.clone()))
            .map_err(|err| format!("invalid normalized configuration: {err}"))?;

        let vocab_size = positive_usize("vocab_size", raw.vocab_size)?;
        let hidden_size = positive_usize("hidden_size", raw.hidden_size)?;
        let intermediate_size = positive_usize("intermediate_size", raw.intermediate_size)?;
        let layer_count = positive_usize("layer_count", raw.layer_count)?;
        let max_position_embeddings =
            positive_usize("max_position_embeddings", raw.max_position_embeddings)?;
        let query_heads = positive_usize("attention.query_heads", raw.attention.query_heads)?;
        let kv_heads = positive_usize("attention.kv_heads", raw.attention.kv_heads)?;
        let head_dim = positive_usize("attention.head_dim", raw.attention.head_dim)?;

        if query_heads % kv_heads != 0 {
            return Err(format!(
                "attention.query_heads ({query_heads}) must be divisible by attention.kv_heads ({kv_heads})"
            ));
        }
        if head_dim % 2 != 0 {
            return Err(format!(
                "attention.head_dim ({head_dim}) must be even for split-half RoPE"
            ));
        }
        query_heads
            .checked_mul(head_dim)
            .ok_or_else(|| "query projection width overflow".to_string())?;
        kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| "KV projection width overflow".to_string())?;

        if !raw.attention.causal {
            return Err("non-causal attention is not supported".into());
        }
        if raw.attention.bias {
            return Err("attention projection biases are not supported in Runtime 1".into());
        }
        if !raw.attention.dropout.is_finite() || raw.attention.dropout != 0.0 {
            return Err(format!(
                "unsupported attention.dropout {}; expected 0.0",
                raw.attention.dropout
            ));
        }

        let qk_norm = match (profile, raw.attention.qk_norm.as_str()) {
            (Profile::LlamaV1 | Profile::LlamaV2, "none") => QkNormKind::None,
            (Profile::DhirV1, "per_head_rms_before_rope") => QkNormKind::PerHeadRmsBeforeRope,
            (_, other) => {
                return Err(format!(
                    "unsupported attention.qk_norm {other:?} for {profile:?}"
                ));
            }
        };

        if raw.rope.layout != "split_half" {
            return Err(format!(
                "unsupported rope.layout {:?}; expected \"split_half\"",
                raw.rope.layout
            ));
        }
        if raw.rope.kind != "default" {
            return Err(format!(
                "unsupported rope.type {:?}; only \"default\" RoPE is supported in Runtime 1",
                raw.rope.kind
            ));
        }
        if let Some(params) = &raw.rope.parameters {
            if !params.is_null() {
                return Err(format!(
                    "unsupported rope.parameters {params}; expected null for default RoPE"
                ));
            }
        }
        if !raw.rope.theta.is_finite() || raw.rope.theta <= 0.0 {
            return Err(format!("invalid rope.theta {}", raw.rope.theta));
        }
        let rope_theta = raw.rope.theta as f32;
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(format!(
                "rope.theta {} cannot be represented in f32",
                raw.rope.theta
            ));
        }

        if raw.normalization.kind != "rms" {
            return Err(format!(
                "unsupported normalization.kind {:?}; expected \"rms\"",
                raw.normalization.kind
            ));
        }
        if raw.normalization.placement != "pre_sublayer" {
            return Err(format!(
                "unsupported normalization.placement {:?}; expected \"pre_sublayer\"",
                raw.normalization.placement
            ));
        }
        if !raw.normalization.epsilon.is_finite() || raw.normalization.epsilon <= 0.0 {
            return Err(format!(
                "invalid normalization.epsilon {}",
                raw.normalization.epsilon
            ));
        }
        let rms_norm_eps = raw.normalization.epsilon as f32;
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(format!(
                "normalization.epsilon {} underflows or is invalid in f32",
                raw.normalization.epsilon
            ));
        }

        if raw.mlp.kind != "gated" {
            return Err(format!(
                "unsupported mlp.kind {:?}; expected \"gated\"",
                raw.mlp.kind
            ));
        }
        if raw.mlp.activation != "silu" {
            return Err(format!(
                "unsupported mlp.activation {:?}; only \"silu\" (SwiGLU) is supported in Runtime 1",
                raw.mlp.activation
            ));
        }
        if raw.mlp.bias {
            return Err("MLP projection biases are not supported in Runtime 1".into());
        }

        Ok(Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            layer_count,
            max_position_embeddings,
            query_heads,
            kv_heads,
            head_dim,
            qk_norm,
            rope_theta,
            rms_norm_eps,
            tied_embeddings: raw.tied_embeddings,
        })
    }

    pub fn query_width(&self) -> usize {
        self.query_heads * self.head_dim
    }

    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Map a canonical Llama/Dhir tensor role name to its hardware-neutral
    /// backend operation class for capability preflight validation.
    pub fn role_op(name: &str) -> Option<WeightOp> {
        match name {
            TOKEN_EMBEDDING => Some(WeightOp::EmbeddingLookup),
            OUTPUT_WEIGHT => Some(WeightOp::LinearProjection),
            OUTPUT_NORM => Some(WeightOp::RmsNorm),
            _ => {
                let rest = name.strip_prefix("layers.")?;
                let (layer_str, suffix) = rest.split_once('.')?;
                layer_str.parse::<usize>().ok()?;
                match suffix {
                    "attention_norm.weight"
                    | "ffn_norm.weight"
                    | "attention.query_norm.weight"
                    | "attention.key_norm.weight" => Some(WeightOp::RmsNorm),
                    "attention.query.weight"
                    | "attention.key.weight"
                    | "attention.value.weight"
                    | "attention.output.weight"
                    | "ffn.gate.weight"
                    | "ffn.up.weight"
                    | "ffn.down.weight" => Some(WeightOp::LinearProjection),
                    _ => None,
                }
            }
        }
    }

    /// Return the exact canonical RIF tensor roles and shapes required for this
    /// configuration.
    pub fn expected_roles(&self) -> BTreeMap<String, Vec<u64>> {
        let v = self.vocab_size as u64;
        let h = self.hidden_size as u64;
        let i = self.intermediate_size as u64;
        let q = self.query_width() as u64;
        let k = self.kv_width() as u64;
        let d = self.head_dim as u64;

        let mut roles = BTreeMap::new();
        roles.insert(TOKEN_EMBEDDING.into(), vec![v, h]);
        roles.insert(OUTPUT_WEIGHT.into(), vec![v, h]);
        roles.insert(OUTPUT_NORM.into(), vec![h]);
        for layer in 0..self.layer_count {
            roles.insert(format!("layers.{layer}.attention_norm.weight"), vec![h]);
            roles.insert(format!("layers.{layer}.ffn_norm.weight"), vec![h]);
            roles.insert(format!("layers.{layer}.attention.query.weight"), vec![q, h]);
            roles.insert(format!("layers.{layer}.attention.key.weight"), vec![k, h]);
            roles.insert(format!("layers.{layer}.attention.value.weight"), vec![k, h]);
            roles.insert(
                format!("layers.{layer}.attention.output.weight"),
                vec![h, q],
            );
            roles.insert(format!("layers.{layer}.ffn.gate.weight"), vec![i, h]);
            roles.insert(format!("layers.{layer}.ffn.up.weight"), vec![i, h]);
            roles.insert(format!("layers.{layer}.ffn.down.weight"), vec![h, i]);
            if self.qk_norm == QkNormKind::PerHeadRmsBeforeRope {
                roles.insert(
                    format!("layers.{layer}.attention.query_norm.weight"),
                    vec![d],
                );
                roles.insert(format!("layers.{layer}.attention.key_norm.weight"), vec![d]);
            }
        }
        roles
    }
}

fn positive_usize(field: &str, value: u64) -> Result<usize, String> {
    if value == 0 {
        return Err(format!("{field} must be positive"));
    }
    usize::try_from(value).map_err(|_| format!("{field} ({value}) exceeds platform usize"))
}
