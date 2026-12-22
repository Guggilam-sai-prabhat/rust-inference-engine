use crate::config::{DecoderConfig, QkNormKind, OUTPUT_NORM, OUTPUT_WEIGHT, TOKEN_EMBEDDING};
use crate::preflight::DecoderPreflight;
use crate::{ModelError, Result};
use engine_backend::{
    Backend, BackendError, KvCache, KvCacheConfig, KvCacheError, KvCacheSpec, WeightEncoding,
};
use engine_format::runtime::{AdmittedModel, Profile};
use engine_format::{Limits, RifReader, TensorEncoding};
use engine_tensor::DType;
use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Seek};
use std::path::Path;

/// Per-encoding aggregate count and byte residency for a loaded model's unique
/// weight owners (aliases are counted once under their owner).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightEncodingSummary {
    pub encoding: WeightEncoding,
    pub owner_count: usize,
    pub byte_len: u64,
}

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
    weight_encodings: Vec<WeightEncodingSummary>,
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
            let weight_encoding = match owner.storage_encoding()? {
                TensorEncoding::Raw => WeightEncoding::Dense(owner.dtype),
                TensorEncoding::Block(block) => WeightEncoding::Block(block),
            };
            seen_owners.insert(owner_id, ());
            owner_specs.push((owner_id, weight_encoding, shape, byte_len, byte_len_usize));
        }

        // Stream each unique owner payload once and upload it to the backend.
        let mut owner_weights: HashMap<u32, B::Weight> = HashMap::with_capacity(owner_specs.len());
        let mut encoding_totals: BTreeMap<&'static str, WeightEncodingSummary> = BTreeMap::new();
        let mut unique_weight_bytes = 0u64;
        for (owner_id, weight_encoding, shape, byte_len, byte_len_usize) in owner_specs {
            let mut raw = Vec::with_capacity(byte_len_usize);
            let copied = storage.copy_tensor(owner_id, &mut raw)?;
            if copied != byte_len || raw.len() != byte_len_usize {
                return Err(ModelError::InvalidModel(format!(
                    "short read for owner tensor ID {owner_id}: copied {copied} of {byte_len} bytes"
                )));
            }
            let weight = backend.upload_weight(weight_encoding, shape, raw)?;
            owner_weights.insert(owner_id, weight);
            unique_weight_bytes = unique_weight_bytes.checked_add(byte_len).ok_or_else(|| {
                ModelError::InvalidModel("aggregate weight byte count overflow".into())
            })?;
            let entry =
                encoding_totals
                    .entry(weight_encoding.name())
                    .or_insert(WeightEncodingSummary {
                        encoding: weight_encoding,
                        owner_count: 0,
                        byte_len: 0,
                    });
            entry.owner_count += 1;
            entry.byte_len += byte_len;
        }
        let unique_owner_count = owner_weights.len();
        let weight_encodings: Vec<WeightEncodingSummary> = encoding_totals.into_values().collect();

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
            weight_encodings,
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

    /// Breakdown of unique model weight owners and bytes by canonical storage encoding.
    pub fn weight_encoding_summary(&self) -> &[WeightEncodingSummary] {
        &self.weight_encodings
    }

    /// Total unique owner bytes stored in canonical block-quantized encodings.
    pub fn quantized_weight_bytes(&self) -> u64 {
        self.weight_encodings
            .iter()
            .filter(|s| s.encoding.is_block())
            .map(|s| s.byte_len)
            .sum()
    }

    /// Total unique owner bytes stored in dense raw encodings.
    pub fn dense_weight_bytes(&self) -> u64 {
        self.weight_encodings
            .iter()
            .filter(|s| !s.encoding.is_block())
            .map(|s| s.byte_len)
            .sum()
    }

    pub fn token_embedding(&self) -> &B::Weight {
        &self.token_embedding
    }

    pub fn output_weight(&self) -> &B::Weight {
        &self.output_weight
    }

    /// Execute an uncached full-sequence forward pass up through the final
    /// transformer block, returning hidden states `[seq_len, hidden_size]`.
    fn forward_hidden(&self, token_ids: &[u32]) -> Result<B::Tensor> {
        if token_ids.is_empty() {
            return Err(ModelError::InvalidInput(
                "token_ids must contain at least one token".into(),
            ));
        }
        let max_ctx = self.effective_max_context();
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

        Ok(hidden)
    }

    /// Maximum sequence length permitted by both model metadata and backend limits.
    pub fn effective_max_context(&self) -> usize {
        self.config
            .max_position_embeddings
            .min(self.backend.capabilities().max_context_len)
    }

    /// Construct a validated FP32 KV cache specification sized from this model's
    /// actual `kv_heads`, `head_dim`, and `layer_count`.
    pub fn kv_cache_spec(&self, max_seq_len: Option<usize>) -> Result<KvCacheSpec> {
        let model_max = self.effective_max_context();
        let resolved_max = match max_seq_len {
            Some(0) => {
                return Err(BackendError::KvCache(KvCacheError::InvalidSpec(
                    "max_seq_len must be positive".into(),
                ))
                .into());
            }
            Some(requested) if requested > model_max => {
                return Err(BackendError::KvCache(KvCacheError::ContextLimitExceeded {
                    requested_tokens: requested,
                    max_seq_len: model_max,
                })
                .into());
            }
            Some(requested) => requested,
            None => model_max,
        };
        let spec = KvCacheSpec::f32(
            self.config.layer_count,
            self.config.kv_heads,
            self.config.head_dim,
            resolved_max,
        );
        spec.validate().map_err(BackendError::KvCache)?;
        Ok(spec)
    }

    /// Allocate a new backend-owned per-sequence KV cache compatible with this
    /// model, enforcing both model context limits and configured memory budgets.
    pub fn create_kv_cache(
        &self,
        max_seq_len: Option<usize>,
        config: KvCacheConfig,
    ) -> Result<B::KvCache> {
        let spec = self.kv_cache_spec(max_seq_len)?;
        Ok(self.backend.create_kv_cache(spec, config)?)
    }

    /// Execute prompt prefill over `prompt_tokens` starting at position `0`,
    /// populating every decoder layer's KV cache and returning `[vocab_size]`
    /// FP32 logits for the final prompt position.
    ///
    /// Requires `cache.seq_len() == 0` (fresh or reset cache). If execution
    /// fails at any layer, the cache is rolled back to length `0`.
    pub fn prefill(&self, prompt_tokens: &[u32], cache: &mut B::KvCache) -> Result<Vec<f32>> {
        self.forward_cached_step(prompt_tokens, 0, cache)
    }

    /// Execute one incremental autoregressive decode step for `token_id` at the
    /// cache's current absolute position (`cache.seq_len()`), appending its key
    /// and value to every decoder layer and returning `[vocab_size]` next-token
    /// FP32 logits.
    pub fn decode_token(&self, token_id: u32, cache: &mut B::KvCache) -> Result<Vec<f32>> {
        let pos = cache.seq_len();
        self.decode_token_at(token_id, pos, cache)
    }

    /// Execute one incremental decode step at an explicitly verified absolute
    /// `position` (which must equal `cache.seq_len()`), rejecting mismatched
    /// positions explicitly before modifying cache state.
    pub fn decode_token_at(
        &self,
        token_id: u32,
        position: usize,
        cache: &mut B::KvCache,
    ) -> Result<Vec<f32>> {
        self.forward_cached_step(&[token_id], position, cache)
    }

    fn validate_cache_compatibility(&self, cache: &B::KvCache) -> Result<()> {
        let spec = cache.spec();
        if spec.layer_count != self.config.layer_count {
            return Err(BackendError::KvCache(KvCacheError::CacheMismatch(format!(
                "cache layer_count ({}) does not match model layer_count ({})",
                spec.layer_count, self.config.layer_count
            )))
            .into());
        }
        if spec.kv_heads != self.config.kv_heads {
            return Err(BackendError::KvCache(KvCacheError::CacheMismatch(format!(
                "cache kv_heads ({}) does not match model kv_heads ({})",
                spec.kv_heads, self.config.kv_heads
            )))
            .into());
        }
        if spec.head_dim != self.config.head_dim {
            return Err(BackendError::KvCache(KvCacheError::CacheMismatch(format!(
                "cache head_dim ({}) does not match model head_dim ({})",
                spec.head_dim, self.config.head_dim
            )))
            .into());
        }
        if spec.dtype != DType::F32 {
            return Err(BackendError::KvCache(KvCacheError::CacheMismatch(format!(
                "cache dtype ({}) is unsupported; expected F32",
                spec.dtype
            )))
            .into());
        }
        let max_ctx = self.effective_max_context();
        if spec.max_seq_len > max_ctx {
            return Err(BackendError::KvCache(KvCacheError::ContextLimitExceeded {
                requested_tokens: spec.max_seq_len,
                max_seq_len: max_ctx,
            })
            .into());
        }
        Ok(())
    }

    fn forward_cached_step(
        &self,
        token_ids: &[u32],
        expected_start_pos: usize,
        cache: &mut B::KvCache,
    ) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(ModelError::InvalidInput(
                "token_ids must contain at least one token".into(),
            ));
        }
        self.validate_cache_compatibility(cache)?;

        let start_pos = cache.seq_len();
        if expected_start_pos != start_pos {
            return Err(BackendError::KvCache(KvCacheError::InvalidPosition {
                expected_pos: start_pos,
                actual_pos: expected_start_pos,
            })
            .into());
        }

        let new_len = start_pos
            .checked_add(token_ids.len())
            .ok_or(BackendError::KvCache(KvCacheError::Overflow(
                "sequence length addition",
            )))?;
        let spec = cache.spec();
        if new_len > spec.max_seq_len {
            return Err(BackendError::KvCache(KvCacheError::ContextLimitExceeded {
                requested_tokens: new_len,
                max_seq_len: spec.max_seq_len,
            })
            .into());
        }
        if new_len > cache.max_capacity_tokens() {
            let requested_bytes = spec
                .required_bytes(new_len)
                .map_err(BackendError::KvCache)?;
            return Err(BackendError::KvCache(KvCacheError::BudgetExceeded {
                requested_bytes,
                budget_bytes: cache.config().max_memory_bytes,
                capacity_tokens: new_len,
            })
            .into());
        }

        for &token_id in token_ids {
            if token_id as usize >= self.config.vocab_size {
                return Err(BackendError::TokenOutOfBounds {
                    token_id,
                    vocab_size: self.config.vocab_size,
                }
                .into());
            }
        }

        // Reserve storage across all layers before mutating any layer state.
        self.backend.reserve_kv_cache(cache, new_len)?;

        // Execute all layers and final projection; roll back cache on ANY error
        // so failed execution can never leave inconsistent layer lengths.
        match self.execute_cached_layers_and_logits(token_ids, start_pos, cache) {
            Ok(logits) => {
                if let Err(err) = self.backend.commit_kv_cache(cache, new_len) {
                    self.backend.rollback_kv_cache(cache);
                    return Err(err.into());
                }
                Ok(logits)
            }
            Err(err) => {
                self.backend.rollback_kv_cache(cache);
                Err(err)
            }
        }
    }

    fn execute_cached_layers_and_logits(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        cache: &mut B::KvCache,
    ) -> Result<Vec<f32>> {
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

        for (layer_idx, layer) in self.layers.iter().enumerate() {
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

            // Preserve Dhir-specific per-head Q/K RMSNorm before RoPE.
            if let (Some(q_norm), Some(k_norm)) = (&layer.attn_q_norm, &layer.attn_k_norm) {
                q = self.backend.rms_norm(&q, q_norm, eps)?;
                k = self.backend.rms_norm(&k, k_norm, eps)?;
            }

            // Apply split-half RoPE at the exact absolute position before caching K.
            q = self.backend.rope_split_half(&q, theta, start_pos)?;
            k = self.backend.rope_split_half(&k, theta, start_pos)?;

            let attn = self
                .backend
                .cached_causal_gqa(cache, layer_idx, &q, &k, &v, start_pos, attn_scale)?;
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

        let last_hidden = if seq_len == 1 {
            hidden
        } else {
            let sliced = self.backend.slice_last_row(&hidden)?;
            drop(hidden);
            sliced
        };
        let normed = self
            .backend
            .rms_norm(&last_hidden, &self.output_norm, eps)?;
        let logits = self.backend.linear(&normed, &self.output_weight, None)?;
        Ok(self.backend.tensor_to_f32_vec(&logits)?)
    }

    /// Execute an uncached full-sequence forward pass: `token_ids` (`[seq_len]`)
    /// -> vocabulary logits tensor of shape `[seq_len, vocab_size]`.
    pub fn forward(&self, token_ids: &[u32]) -> Result<B::Tensor> {
        let hidden = self.forward_hidden(token_ids)?;
        let hidden = self
            .backend
            .rms_norm(&hidden, &self.output_norm, self.config.rms_norm_eps)?;
        let logits = self.backend.linear(&hidden, &self.output_weight, None)?;
        Ok(logits)
    }

    /// Execute an uncached forward pass and project only the final sequence
    /// position through `output_norm` and `output.weight`, returning `[vocab_size]`
    /// FP32 next-token logits without allocating `[seq_len, vocab_size]` logits.
    pub fn forward_last_logits(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let hidden = self.forward_hidden(token_ids)?;
        let last_hidden = self.backend.slice_last_row(&hidden)?;
        drop(hidden);
        let normed =
            self.backend
                .rms_norm(&last_hidden, &self.output_norm, self.config.rms_norm_eps)?;
        let logits = self.backend.linear(&normed, &self.output_weight, None)?;
        Ok(self.backend.tensor_to_f32_vec(&logits)?)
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
