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
    /// Learned per-head RMSNorm (`[head_dim]`) applied after reshaping into
    /// `[seq_len, heads, head_dim]` and before split-half RoPE (e.g. Dhir / DhirMoe).
    PerHeadRmsBeforeRope,
    /// Learned full-projection RMSNorm (`[query_width]` / `[kv_width]`) applied
    /// to 2D `[seq_len, width]` projections before head reshape and split-half
    /// RoPE (e.g. OLMoE).
    FullProjectionRmsBeforeRope,
}

/// Supported additive attention projection bias modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionBiasMode {
    /// All attention projections (`Q`, `K`, `V`, `O`) are bias-free.
    None,
    /// Additive biases on `Q`, `K`, and `V` projections only (`O` is bias-free, e.g. Qwen2).
    QkvOnly,
}

/// Supported MoE router scoring functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterScoreFunction {
    /// Numerically stable FP32 softmax across all experts.
    Softmax,
}

impl RouterScoreFunction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Softmax => "softmax",
        }
    }
}

/// Relative ordering of router scoring and top-k selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopKSelectionOrder {
    /// Apply scoring function across all experts first, then select top-k.
    AfterScoring,
}

impl TopKSelectionOrder {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AfterScoring => "top_k_after_scoring",
        }
    }
}

/// Hardware-neutral MoE routing semantics validated from RIF configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutingConfig {
    pub function: RouterScoreFunction,
    pub selection: TopKSelectionOrder,
    pub normalize_topk_weights: bool,
    pub scale: f32,
    pub router_bias: bool,
}

/// Reusable hardware-neutral Mixture of Experts configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeConfig {
    pub expert_count: usize,
    pub experts_per_token: usize,
    pub expert_intermediate_size: usize,
    pub routing: RoutingConfig,
}

/// Decoder feed-forward block architecture (dense SwiGLU or sparse routed MoE).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FeedForwardConfig {
    Dense { intermediate_size: usize },
    Moe(MoeConfig),
}

/// Validated, normalized decoder configuration resolved from RIF 1.1 metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct DecoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// Dense FFN width for dense profiles, or per-expert intermediate width for MoE profiles.
    pub intermediate_size: usize,
    pub ffn: FeedForwardConfig,
    pub layer_count: usize,
    pub max_position_embeddings: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub attention_bias: AttentionBiasMode,
    pub qk_norm: QkNormKind,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub tied_embeddings: bool,
}

#[derive(Deserialize)]
struct RawDenseConfig {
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
struct RawMoeDecoderConfig {
    vocab_size: u64,
    hidden_size: u64,
    layer_count: u64,
    max_position_embeddings: u64,
    attention: RawAttention,
    rope: RawRope,
    normalization: RawNormalization,
    moe: RawMoeBlock,
    tied_embeddings: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMoeBlock {
    layer_placement: String,
    expert_count: u64,
    experts_per_token: u64,
    expert_intermediate_size: u64,
    routing: RawRouting,
    expert_mlp: RawMlp,
    shared_experts: Option<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRouting {
    function: String,
    selection: String,
    normalize_topk_weights: bool,
    scale: f64,
    router_bias: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawAttention {
    causal: bool,
    query_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    bias: bool,
    #[serde(default)]
    qkv_bias: bool,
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
        let is_moe_profile = profile.capabilities().is_moe;

        for key in cfg_map.keys() {
            let allowed = if is_moe_profile {
                matches!(
                    key.as_str(),
                    "vocab_size"
                        | "hidden_size"
                        | "layer_count"
                        | "max_position_embeddings"
                        | "attention"
                        | "rope"
                        | "normalization"
                        | "moe"
                        | "tied_embeddings"
                        | "hugging_face_config"
                )
            } else {
                matches!(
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
                ) || (profile.capabilities().supports_safetensors_import
                    && key == "hugging_face_config")
            };
            if !allowed {
                return Err(format!(
                    "unrecognized configuration key {key:?} for {profile:?}"
                ));
            }
        }

        if is_moe_profile {
            let raw: RawMoeDecoderConfig =
                serde_json::from_value(Value::Object(cfg_map.clone()))
                    .map_err(|err| format!("invalid normalized MoE configuration: {err}"))?;
            Self::build_validated(
                profile,
                raw.vocab_size,
                raw.hidden_size,
                raw.layer_count,
                raw.max_position_embeddings,
                raw.attention,
                raw.rope,
                raw.normalization,
                raw.tied_embeddings,
                RawFfn::Moe(raw.moe),
            )
        } else {
            let raw: RawDenseConfig = serde_json::from_value(Value::Object(cfg_map.clone()))
                .map_err(|err| format!("invalid normalized configuration: {err}"))?;
            Self::build_validated(
                profile,
                raw.vocab_size,
                raw.hidden_size,
                raw.layer_count,
                raw.max_position_embeddings,
                raw.attention,
                raw.rope,
                raw.normalization,
                raw.tied_embeddings,
                RawFfn::Dense {
                    intermediate_size: raw.intermediate_size,
                    mlp: raw.mlp,
                },
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_validated(
        profile: Profile,
        raw_vocab: u64,
        raw_hidden: u64,
        raw_layers: u64,
        raw_max_pos: u64,
        raw_attn: RawAttention,
        raw_rope: RawRope,
        raw_norm: RawNormalization,
        tied_embeddings: bool,
        raw_ffn: RawFfn,
    ) -> Result<Self, String> {
        let vocab_size = positive_usize("vocab_size", raw_vocab)?;
        let hidden_size = positive_usize("hidden_size", raw_hidden)?;
        let layer_count = positive_usize("layer_count", raw_layers)?;
        let max_position_embeddings = positive_usize("max_position_embeddings", raw_max_pos)?;
        let query_heads = positive_usize("attention.query_heads", raw_attn.query_heads)?;
        let kv_heads = positive_usize("attention.kv_heads", raw_attn.kv_heads)?;
        let head_dim = positive_usize("attention.head_dim", raw_attn.head_dim)?;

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

        if !raw_attn.causal {
            return Err("non-causal attention is not supported".into());
        }
        if raw_attn.bias {
            return Err(
                "attention output projection biases (attention.bias = true) are not supported"
                    .into(),
            );
        }
        let caps = profile.capabilities();
        let attention_bias = match (caps.supports_qkv_bias, raw_attn.qkv_bias) {
            (true, true) => AttentionBiasMode::QkvOnly,
            (true, false) => {
                return Err(format!("{profile:?} requires attention.qkv_bias = true"));
            }
            (false, false) => AttentionBiasMode::None,
            (false, true) => {
                return Err(format!(
                    "attention.qkv_bias = true is not supported for {profile:?}"
                ));
            }
        };
        if !raw_attn.dropout.is_finite() || raw_attn.dropout != 0.0 {
            return Err(format!(
                "unsupported attention.dropout {}; expected 0.0",
                raw_attn.dropout
            ));
        }

        if raw_attn.qk_norm.as_str() != caps.qk_norm {
            return Err(format!(
                "unsupported attention.qk_norm {:?} for {profile:?}; expected {:?}",
                raw_attn.qk_norm, caps.qk_norm
            ));
        }
        let qk_norm = match raw_attn.qk_norm.as_str() {
            "none" => QkNormKind::None,
            "per_head_rms_before_rope" => QkNormKind::PerHeadRmsBeforeRope,
            "full_projection_rms_before_rope" => QkNormKind::FullProjectionRmsBeforeRope,
            other => {
                return Err(format!(
                    "unsupported attention.qk_norm {other:?} for {profile:?}"
                ));
            }
        };

        if raw_rope.layout != "split_half" {
            return Err(format!(
                "unsupported rope.layout {:?}; expected \"split_half\"",
                raw_rope.layout
            ));
        }
        if raw_rope.kind != "default" {
            return Err(format!(
                "unsupported rope.type {:?}; only \"default\" RoPE is supported",
                raw_rope.kind
            ));
        }
        if let Some(params) = &raw_rope.parameters {
            if !params.is_null() {
                return Err(format!(
                    "unsupported rope.parameters {params}; expected null for default RoPE"
                ));
            }
        }
        if !raw_rope.theta.is_finite() || raw_rope.theta <= 0.0 {
            return Err(format!("invalid rope.theta {}", raw_rope.theta));
        }
        let rope_theta = raw_rope.theta as f32;
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(format!(
                "rope.theta {} cannot be represented in f32",
                raw_rope.theta
            ));
        }

        if raw_norm.kind != "rms" {
            return Err(format!(
                "unsupported normalization.kind {:?}; expected \"rms\"",
                raw_norm.kind
            ));
        }
        if raw_norm.placement != "pre_sublayer" {
            return Err(format!(
                "unsupported normalization.placement {:?}; expected \"pre_sublayer\"",
                raw_norm.placement
            ));
        }
        if !raw_norm.epsilon.is_finite() || raw_norm.epsilon <= 0.0 {
            return Err(format!(
                "invalid normalization.epsilon {}",
                raw_norm.epsilon
            ));
        }
        let rms_norm_eps = raw_norm.epsilon as f32;
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(format!(
                "normalization.epsilon {} underflows or is invalid in f32",
                raw_norm.epsilon
            ));
        }

        let (intermediate_size, ffn) = match raw_ffn {
            RawFfn::Dense {
                intermediate_size: raw_inter,
                mlp,
            } => {
                let intermediate_size = positive_usize("intermediate_size", raw_inter)?;
                if mlp.kind != "gated" {
                    return Err(format!(
                        "unsupported mlp.kind {:?}; expected \"gated\"",
                        mlp.kind
                    ));
                }
                if mlp.activation != "silu" {
                    return Err(format!(
                        "unsupported mlp.activation {:?}; only \"silu\" (SwiGLU) is supported",
                        mlp.activation
                    ));
                }
                if mlp.bias {
                    return Err("MLP projection biases are not supported".into());
                }
                (
                    intermediate_size,
                    FeedForwardConfig::Dense { intermediate_size },
                )
            }
            RawFfn::Moe(raw_moe) => {
                if raw_moe.layer_placement != "all_layers" {
                    return Err(format!(
                        "unsupported moe.layer_placement {:?}; expected \"all_layers\"",
                        raw_moe.layer_placement
                    ));
                }
                let expert_count = positive_usize("moe.expert_count", raw_moe.expert_count)?;
                let experts_per_token =
                    positive_usize("moe.experts_per_token", raw_moe.experts_per_token)?;
                if experts_per_token > expert_count {
                    return Err(format!(
                        "moe.experts_per_token ({experts_per_token}) exceeds moe.expert_count ({expert_count})"
                    ));
                }
                let expert_intermediate_size = positive_usize(
                    "moe.expert_intermediate_size",
                    raw_moe.expert_intermediate_size,
                )?;
                let function = match raw_moe.routing.function.as_str() {
                    "softmax" => RouterScoreFunction::Softmax,
                    other => {
                        return Err(format!(
                            "unsupported moe.routing.function {other:?}; only \"softmax\" is supported"
                        ));
                    }
                };
                let selection = match raw_moe.routing.selection.as_str() {
                    "top_k_after_scoring" => TopKSelectionOrder::AfterScoring,
                    other => {
                        return Err(format!(
                            "unsupported moe.routing.selection {other:?}; only \"top_k_after_scoring\" is supported"
                        ));
                    }
                };
                if !raw_moe.routing.scale.is_finite() || raw_moe.routing.scale != 1.0 {
                    return Err(format!(
                        "unsupported moe.routing.scale {}; only unit scale 1.0 is supported",
                        raw_moe.routing.scale
                    ));
                }
                if raw_moe.routing.router_bias {
                    return Err("moe.routing.router_bias = true is not supported".into());
                }
                if raw_moe.expert_mlp.kind != "gated" {
                    return Err(format!(
                        "unsupported moe.expert_mlp.kind {:?}; expected \"gated\"",
                        raw_moe.expert_mlp.kind
                    ));
                }
                if raw_moe.expert_mlp.activation != "silu" {
                    return Err(format!(
                        "unsupported moe.expert_mlp.activation {:?}; only \"silu\" (SwiGLU) is supported",
                        raw_moe.expert_mlp.activation
                    ));
                }
                if raw_moe.expert_mlp.bias {
                    return Err("MoE expert projection biases are not supported".into());
                }
                if let Some(shared) = &raw_moe.shared_experts {
                    if !shared.is_null() {
                        return Err(format!(
                            "unsupported moe.shared_experts {shared}; shared experts are not implemented in this profile"
                        ));
                    }
                }
                // Checked arithmetic on total expert tensor counts and dimensions.
                layer_count
                    .checked_mul(expert_count)
                    .and_then(|v| v.checked_mul(3))
                    .ok_or_else(|| "MoE expert tensor count overflow".to_string())?;
                expert_count
                    .checked_mul(hidden_size)
                    .ok_or_else(|| "MoE router weight element count overflow".to_string())?;
                expert_intermediate_size
                    .checked_mul(hidden_size)
                    .ok_or_else(|| "MoE expert projection element count overflow".to_string())?;

                let moe = MoeConfig {
                    expert_count,
                    experts_per_token,
                    expert_intermediate_size,
                    routing: RoutingConfig {
                        function,
                        selection,
                        normalize_topk_weights: raw_moe.routing.normalize_topk_weights,
                        scale: raw_moe.routing.scale as f32,
                        router_bias: false,
                    },
                };
                (expert_intermediate_size, FeedForwardConfig::Moe(moe))
            }
        };

        Ok(Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            ffn,
            layer_count,
            max_position_embeddings,
            query_heads,
            kv_heads,
            head_dim,
            attention_bias,
            qk_norm,
            rope_theta,
            rms_norm_eps,
            tied_embeddings,
        })
    }

    pub fn query_width(&self) -> usize {
        self.query_heads * self.head_dim
    }

    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    pub fn moe(&self) -> Option<&MoeConfig> {
        match &self.ffn {
            FeedForwardConfig::Dense { .. } => None,
            FeedForwardConfig::Moe(moe) => Some(moe),
        }
    }

    pub fn is_moe(&self) -> bool {
        matches!(self.ffn, FeedForwardConfig::Moe(_))
    }

    /// Map a canonical Llama/Dhir/MoE tensor role name to its hardware-neutral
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
                    | "ffn.down.weight"
                    | "moe.router.weight" => Some(WeightOp::LinearProjection),
                    "attention.query.bias" | "attention.key.bias" | "attention.value.bias" => {
                        Some(WeightOp::LinearBias)
                    }
                    _ => {
                        let exp_rest = suffix.strip_prefix("moe.experts.")?;
                        let (exp_str, exp_suffix) = exp_rest.split_once('.')?;
                        exp_str.parse::<usize>().ok()?;
                        match exp_suffix {
                            "gate.weight" | "up.weight" | "down.weight" => {
                                Some(WeightOp::LinearProjection)
                            }
                            _ => None,
                        }
                    }
                }
            }
        }
    }

    /// Return the exact canonical RIF tensor roles and shapes required for this
    /// configuration.
    pub fn expected_roles(&self) -> BTreeMap<String, Vec<u64>> {
        let v = self.vocab_size as u64;
        let h = self.hidden_size as u64;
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
            if self.attention_bias == AttentionBiasMode::QkvOnly {
                roles.insert(format!("layers.{layer}.attention.query.bias"), vec![q]);
                roles.insert(format!("layers.{layer}.attention.key.bias"), vec![k]);
                roles.insert(format!("layers.{layer}.attention.value.bias"), vec![k]);
            }
            match self.qk_norm {
                QkNormKind::None => {}
                QkNormKind::PerHeadRmsBeforeRope => {
                    roles.insert(
                        format!("layers.{layer}.attention.query_norm.weight"),
                        vec![d],
                    );
                    roles.insert(format!("layers.{layer}.attention.key_norm.weight"), vec![d]);
                }
                QkNormKind::FullProjectionRmsBeforeRope => {
                    roles.insert(
                        format!("layers.{layer}.attention.query_norm.weight"),
                        vec![q],
                    );
                    roles.insert(format!("layers.{layer}.attention.key_norm.weight"), vec![k]);
                }
            }
            match &self.ffn {
                FeedForwardConfig::Dense { intermediate_size } => {
                    let i = *intermediate_size as u64;
                    roles.insert(format!("layers.{layer}.ffn.gate.weight"), vec![i, h]);
                    roles.insert(format!("layers.{layer}.ffn.up.weight"), vec![i, h]);
                    roles.insert(format!("layers.{layer}.ffn.down.weight"), vec![h, i]);
                }
                FeedForwardConfig::Moe(moe) => {
                    let e = moe.expert_count as u64;
                    let i_e = moe.expert_intermediate_size as u64;
                    roles.insert(format!("layers.{layer}.moe.router.weight"), vec![e, h]);
                    for expert in 0..moe.expert_count {
                        roles.insert(
                            format!("layers.{layer}.moe.experts.{expert}.gate.weight"),
                            vec![i_e, h],
                        );
                        roles.insert(
                            format!("layers.{layer}.moe.experts.{expert}.up.weight"),
                            vec![i_e, h],
                        );
                        roles.insert(
                            format!("layers.{layer}.moe.experts.{expert}.down.weight"),
                            vec![h, i_e],
                        );
                    }
                }
            }
        }
        roles
    }
}

enum RawFfn {
    Dense { intermediate_size: u64, mlp: RawMlp },
    Moe(RawMoeBlock),
}

fn positive_usize(field: &str, value: u64) -> Result<usize, String> {
    if value == 0 {
        return Err(format!("{field} must be positive"));
    }
    usize::try_from(value).map_err(|_| format!("{field} ({value}) exceeds platform usize"))
}
