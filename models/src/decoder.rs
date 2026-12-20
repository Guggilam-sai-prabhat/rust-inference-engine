use crate::config::{DecoderConfig, QkNormKind, OUTPUT_NORM, OUTPUT_WEIGHT, TOKEN_EMBEDDING};
use crate::preflight::DecoderPreflight;
use crate::{ModelError, Result};
use engine_backend::Backend;
use engine_format::runtime::{AdmittedModel, Profile};
use engine_format::{Limits, RifReader};
use std::collections::HashMap;
use std::io::{Read, Seek};
use std::path::Path;

struct DecoderLayer<B: Backend> {
    attention_norm: B::Weight,
    attn_q: B::Weight,
    attn_k: B::Weight,
    attn_v: B::Weight,
    attn_o: B::Weight,
    attn_q_norm: Option<B::Weight>,
    attn_k_norm: Option<B::Weight>,
    ffn_norm: B::Weight,
    ffn_gate: B::Weight,
    ffn_up: B::Weight,
    ffn_down: B::Weight,
}

/// Hardware-neutral Llama / Dhir causal decoder loaded from a validated RIF 1.1
/// artifact and executed purely through `B: Backend`.
pub struct DecoderModel<B: Backend> {
    backend: B,
    profile: Profile,
    config: DecoderConfig,
    token_embedding: B::Weight,
    output_weight: B::Weight,
    output_norm: B::Weight,
    layers: Vec<DecoderLayer<B>>,
    unique_weight_bytes: u64,
    unique_owner_count: usize,
}

impl<B: Backend> DecoderModel<B> {
    /// Open a RIF 1.1 file, run admission preflight, and prepare weights on `backend`.
    pub fn load_from_path(path: impl AsRef<Path>, backend: B) -> Result<Self> {
        let reader = RifReader::open(path)?;
        Self::load_from_reader(reader, backend)
    }

    /// Open a RIF 1.1 file with explicit container limits and snapshot directory.
    pub fn load_from_path_with_limits(
        path: impl AsRef<Path>,
        limits: Limits,
        snapshot_dir: Option<&Path>,
        backend: B,
    ) -> Result<Self> {
        let reader = RifReader::open_with_limits(path, limits, snapshot_dir)?;
        Self::load_from_reader(reader, backend)
    }

    /// Load a RIF 1.1 artifact from an in-memory immutable byte slice.
    pub fn load_from_bytes(bytes: &[u8], backend: B) -> Result<Self> {
        let reader = RifReader::from_bytes(bytes, Limits::default())?;
        Self::load_from_reader(reader, backend)
    }

    /// Admit a validated `RifReader` through `AdmittedModel::admit`, verify all
    /// profile/tensor capabilities, and upload each unique owner weight once.
    pub fn load_from_reader<S: Read + Seek>(reader: RifReader<S>, backend: B) -> Result<Self> {
        let preflight = DecoderPreflight::new(backend.capabilities());
        let mut admitted = AdmittedModel::admit(reader, &preflight)?;
        let profile = admitted.profile();
        let storage = admitted.storage();
        let config = DecoderConfig::from_index(profile, storage.index()).map_err(|reason| {
            ModelError::InvalidModel(format!("validated config re-parse failed: {reason}"))
        })?;
        let expected_roles = config.expected_roles();

        // Verify every tensor's exact shape against the expected role map.
        for tensor in storage.index().tensors() {
            let expected = expected_roles.get(&tensor.name).ok_or_else(|| {
                ModelError::InvalidModel(format!("unexpected role {:?}", tensor.name))
            })?;
            if &tensor.shape != expected {
                return Err(ModelError::InvalidModel(format!(
                    "tensor {:?} has shape {:?}, expected {expected:?}",
                    tensor.name, tensor.shape
                )));
            }
        }

        // Collect unique owner descriptors in deterministic index order.
        let mut owner_specs = Vec::new();
        let mut seen_owners = HashMap::new();
        for tensor in storage.index().tensors() {
            let owner_id = tensor.shared_with.unwrap_or(tensor.id);
            if seen_owners.contains_key(&owner_id) {
                continue;
            }
            let owner = storage
                .index()
                .tensor(owner_id)
                .ok_or(engine_format::Error::TensorNotFound(owner_id))?;
            let shape = owner
                .shape
                .iter()
                .map(|&d| {
                    usize::try_from(d).map_err(|_| {
                        ModelError::InvalidModel(format!(
                            "tensor {:?} dimension {d} exceeds usize",
                            owner.name
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let byte_len = owner.payload.end.saturating_sub(owner.payload.start);
            let byte_len_usize = usize::try_from(byte_len).map_err(|_| {
                ModelError::InvalidModel(format!(
                    "tensor {:?} payload length {byte_len} exceeds usize",
                    owner.name
                ))
            })?;
            seen_owners.insert(owner_id, ());
            owner_specs.push((owner_id, owner.dtype, shape, byte_len, byte_len_usize));
        }

        // Stream each unique owner payload once and upload it to the backend.
        let mut owner_weights: HashMap<u32, B::Weight> = HashMap::with_capacity(owner_specs.len());
        let mut unique_weight_bytes = 0u64;
        for (owner_id, dtype, shape, byte_len, byte_len_usize) in owner_specs {
            let mut raw = Vec::with_capacity(byte_len_usize);
            let copied = storage.copy_tensor(owner_id, &mut raw)?;
            if copied != byte_len || raw.len() != byte_len_usize {
                return Err(ModelError::InvalidModel(format!(
                    "short read for owner tensor ID {owner_id}: copied {copied} of {byte_len} bytes"
                )));
            }
            let weight = backend.upload_dense_weight(dtype, shape, raw)?;
            owner_weights.insert(owner_id, weight);
            unique_weight_bytes += byte_len;
        }
        let unique_owner_count = owner_weights.len();

        let role_weight = |name: &str| -> Result<B::Weight> {
            let info = storage.index().tensor_by_name(name).ok_or_else(|| {
                ModelError::InvalidModel(format!("missing validated tensor role {name:?}"))
            })?;
            let owner_id = info.shared_with.unwrap_or(info.id);
            owner_weights.get(&owner_id).cloned().ok_or_else(|| {
                ModelError::InvalidModel(format!("missing owner {owner_id} for {name:?}"))
            })
        };

        let token_embedding = role_weight(TOKEN_EMBEDDING)?;
        let output_weight = role_weight(OUTPUT_WEIGHT)?;
        let output_norm = role_weight(OUTPUT_NORM)?;

        let mut layers = Vec::with_capacity(config.layer_count);
        for layer in 0..config.layer_count {
            let (attn_q_norm, attn_k_norm) = if config.qk_norm == QkNormKind::PerHeadRmsBeforeRope {
                (
                    Some(role_weight(&format!(
                        "layers.{layer}.attention.query_norm.weight"
                    ))?),
                    Some(role_weight(&format!(
                        "layers.{layer}.attention.key_norm.weight"
                    ))?),
                )
            } else {
                (None, None)
            };
            layers.push(DecoderLayer {
                attention_norm: role_weight(&format!("layers.{layer}.attention_norm.weight"))?,
                attn_q: role_weight(&format!("layers.{layer}.attention.query.weight"))?,
                attn_k: role_weight(&format!("layers.{layer}.attention.key.weight"))?,
                attn_v: role_weight(&format!("layers.{layer}.attention.value.weight"))?,
                attn_o: role_weight(&format!("layers.{layer}.attention.output.weight"))?,
                attn_q_norm,
                attn_k_norm,
                ffn_norm: role_weight(&format!("layers.{layer}.ffn_norm.weight"))?,
                ffn_gate: role_weight(&format!("layers.{layer}.ffn.gate.weight"))?,
                ffn_up: role_weight(&format!("layers.{layer}.ffn.up.weight"))?,
                ffn_down: role_weight(&format!("layers.{layer}.ffn.down.weight"))?,
            });
        }

        Ok(Self {
            backend,
            profile,
            config,
            token_embedding,
            output_weight,
            output_norm,
            layers,
            unique_weight_bytes,
            unique_owner_count,
        })
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn profile(&self) -> Profile {
        self.profile
    }

    pub fn config(&self) -> &DecoderConfig {
        &self.config
    }

    pub fn unique_weight_bytes(&self) -> u64 {
        self.unique_weight_bytes
    }

    pub fn unique_owner_count(&self) -> usize {
        self.unique_owner_count
    }

    pub fn token_embedding(&self) -> &B::Weight {
        &self.token_embedding
    }

    pub fn output_weight(&self) -> &B::Weight {
        &self.output_weight
    }

    /// Execute an uncached full-sequence forward pass: `token_ids` (`[seq_len]`)
    /// -> vocabulary logits tensor of shape `[seq_len, vocab_size]`.
    pub fn forward(&self, token_ids: &[u32]) -> Result<B::Tensor> {
        if token_ids.is_empty() {
            return Err(ModelError::InvalidInput(
                "token_ids must contain at least one token".into(),
            ));
        }
        let max_ctx = self
            .config
            .max_position_embeddings
            .min(self.backend.capabilities().max_context_len);
        if token_ids.len() > max_ctx {
            return Err(ModelError::InvalidInput(format!(
                "sequence length {} exceeds maximum permitted context length {max_ctx}",
                token_ids.len()
            )));
        }

        let seq_len = token_ids.len();
        let q_heads = self.config.query_heads;
        let kv_heads = self.config.kv_heads;
        let head_dim = self.config.head_dim;
        let q_width = self.config.query_width();
        let eps = self.config.rms_norm_eps;
        let theta = self.config.rope_theta;
        let attn_scale = (head_dim as f32).powf(-0.5);

        let mut hidden = self
            .backend
            .embedding_lookup(&self.token_embedding, token_ids)?;

        for layer in &self.layers {
            let normed = self.backend.rms_norm(&hidden, &layer.attention_norm, eps)?;

            let q = self.backend.linear(&normed, &layer.attn_q, None)?;
            let k = self.backend.linear(&normed, &layer.attn_k, None)?;
            let v = self.backend.linear(&normed, &layer.attn_v, None)?;

            let mut q = self.backend.reshape(&q, vec![seq_len, q_heads, head_dim])?;
            let mut k = self
                .backend
                .reshape(&k, vec![seq_len, kv_heads, head_dim])?;
            let v = self
                .backend
                .reshape(&v, vec![seq_len, kv_heads, head_dim])?;

            if let (Some(q_norm), Some(k_norm)) = (&layer.attn_q_norm, &layer.attn_k_norm) {
                q = self.backend.rms_norm(&q, q_norm, eps)?;
                k = self.backend.rms_norm(&k, k_norm, eps)?;
            }

            q = self.backend.rope_split_half(&q, theta, 0)?;
            k = self.backend.rope_split_half(&k, theta, 0)?;

            let attn = self.backend.causal_gqa(&q, &k, &v, attn_scale)?;
            let attn = self.backend.reshape(&attn, vec![seq_len, q_width])?;
            let attn_out = self.backend.linear(&attn, &layer.attn_o, None)?;
            hidden = self.backend.add(&hidden, &attn_out)?;

            let normed = self.backend.rms_norm(&hidden, &layer.ffn_norm, eps)?;
            let gate = self.backend.linear(&normed, &layer.ffn_gate, None)?;
            let up = self.backend.linear(&normed, &layer.ffn_up, None)?;
            let gated = self.backend.swiglu(&gate, &up)?;
            let mlp_out = self.backend.linear(&gated, &layer.ffn_down, None)?;
            hidden = self.backend.add(&hidden, &mlp_out)?;
        }

        let hidden = self.backend.rms_norm(&hidden, &self.output_norm, eps)?;
        let logits = self.backend.linear(&hidden, &self.output_weight, None)?;
        Ok(logits)
    }

    /// Convenience wrapper returning flattened `[seq_len * vocab_size]` FP32 logits.
    pub fn forward_logits(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let logits = self.forward(token_ids)?;
        Ok(self.backend.tensor_to_f32_vec(&logits)?)
    }
}

/// Helper to load from an owned byte slice via `RifReader::from_bytes`.
pub fn load_from_slice<B: Backend>(bytes: &[u8], backend: B) -> Result<DecoderModel<B>> {
    let reader = RifReader::from_bytes(bytes, Limits::default())?;
    DecoderModel::load_from_reader(reader, backend)
}
