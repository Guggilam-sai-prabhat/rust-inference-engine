use crate::config::DecoderConfig;
use crate::preflight::DecoderPreflight;
use crate::residency::{
    ExecutionPlan, ExecutionStage, HybridCachePolicy, LayerRoleOwners, LayerStreamingGranularity,
    ResidencyStats, WeightResidencyConfig, WeightResidencyManager, WeightResidencyPolicy,
};
use crate::{ModelError, Result};
use engine_backend::{
    Backend, BackendError, KvCache, KvCacheConfig, KvCacheError, KvCacheSpec, LinearProjection,
    WeightEncoding,
};
use engine_format::runtime::{AdmittedModel, AdmittedWeightSource, Profile};
use engine_format::{
    Limits, PrivateSnapshot, RifOpenTimings, RifReader, SharedBytes, WeightSource, WeightSourceKind,
};
use engine_tensor::DType;
use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Seek};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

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

struct LayerWeightRefs<'a, B: Backend> {
    attention_norm: &'a B::Weight,
    attn_q: &'a B::Weight,
    attn_k: &'a B::Weight,
    attn_v: &'a B::Weight,
    attn_o: &'a B::Weight,
    attn_q_norm: Option<&'a B::Weight>,
    attn_k_norm: Option<&'a B::Weight>,
    ffn_norm: &'a B::Weight,
    ffn_gate: &'a B::Weight,
    ffn_up: &'a B::Weight,
    ffn_down: &'a B::Weight,
}

impl<B: Backend> DecoderLayer<B> {
    #[inline]
    fn as_refs(&self) -> LayerWeightRefs<'_, B> {
        LayerWeightRefs {
            attention_norm: &self.attention_norm,
            attn_q: &self.attn_q,
            attn_k: &self.attn_k,
            attn_v: &self.attn_v,
            attn_o: &self.attn_o,
            attn_q_norm: self.attn_q_norm.as_ref(),
            attn_k_norm: self.attn_k_norm.as_ref(),
            ffn_norm: &self.ffn_norm,
            ffn_gate: &self.ffn_gate,
            ffn_up: &self.ffn_up,
            ffn_down: &self.ffn_down,
        }
    }
}

struct ResidentWeights<B: Backend> {
    token_embedding: B::Weight,
    output_weight: B::Weight,
    output_norm: B::Weight,
    layers: Vec<DecoderLayer<B>>,
    stats: ResidencyStats,
}

enum ModelWeights<B: Backend> {
    /// Zero-overhead direct resident handles (default Runtime 1–5D.2 path).
    Resident(Box<ResidentWeights<B>>),
    /// Residency-managed storage for `Mapped`, `Streaming`, and `Hybrid` modes.
    Managed(Arc<WeightResidencyManager<B>>),
}

/// Hardware-neutral Llama / Dhir causal decoder loaded from a validated RIF 1.1
/// artifact and executed purely through `B: Backend`.
pub struct DecoderModel<B: Backend> {
    backend: B,
    profile: Profile,
    config: DecoderConfig,
    weights: ModelWeights<B>,
    unique_weight_bytes: u64,
    logical_weight_bytes: u64,
    unique_owner_count: usize,
    shared_output_owner: bool,
    weight_encodings: Vec<WeightEncodingSummary>,
}

impl<B: Backend> DecoderModel<B> {
    /// Open a RIF 1.1 file, run admission preflight, and prepare all weights
    /// fully resident on `backend` (default policy).
    pub fn load_from_path(path: impl AsRef<Path>, backend: B) -> Result<Self> {
        let reader = RifReader::open(path)?;
        Self::load_from_reader(reader, backend)
    }

    /// Open a RIF 1.1 file with explicit container limits and snapshot directory
    /// using the default fully resident policy.
    pub fn load_from_path_with_limits(
        path: impl AsRef<Path>,
        limits: Limits,
        snapshot_dir: Option<&Path>,
        backend: B,
    ) -> Result<Self> {
        let reader = RifReader::open_with_limits(path, limits, snapshot_dir)?;
        Self::load_from_reader(reader, backend)
    }

    /// Open a RIF 1.1 file with explicit container limits, snapshot directory,
    /// and [`WeightResidencyConfig`] (`Resident`, `Mapped`, `Streaming`, or `Hybrid`).
    pub fn load_from_path_with_residency(
        path: impl AsRef<Path>,
        limits: Limits,
        snapshot_dir: Option<&Path>,
        residency: &WeightResidencyConfig,
        backend: B,
    ) -> Result<Self> {
        let reader = RifReader::open_with_limits(path, limits, snapshot_dir)?;
        Self::load_from_reader_with_residency(reader, residency, backend)
    }

    /// Load a RIF 1.1 artifact from an in-memory immutable byte slice (fully resident).
    pub fn load_from_bytes(bytes: &[u8], backend: B) -> Result<Self> {
        let reader = RifReader::from_bytes(bytes, Limits::default())?;
        Self::load_from_reader(reader, backend)
    }

    /// Load a RIF 1.1 artifact from immutable owned shared bytes with an
    /// explicit [`WeightResidencyConfig`].
    pub fn load_from_owned_bytes_with_residency(
        bytes: SharedBytes,
        limits: Limits,
        residency: &WeightResidencyConfig,
        backend: B,
    ) -> Result<Self> {
        let reader = RifReader::from_owned_bytes(bytes, limits)?;
        match residency.policy {
            WeightResidencyPolicy::Resident => Self::load_resident_from_reader(
                reader,
                residency,
                WeightSourceKind::OwnedBytes,
                backend,
            ),
            WeightResidencyPolicy::Mapped => {
                let source: Arc<dyn WeightSource> = Arc::new(reader.into_mapped_weight_source()?);
                Self::load_from_weight_source(source, residency, backend)
            }
            WeightResidencyPolicy::Streaming | WeightResidencyPolicy::Hybrid => {
                let source: Arc<dyn WeightSource> =
                    Arc::new(reader.into_weight_source(WeightSourceKind::OwnedBytes));
                Self::load_from_weight_source(source, residency, backend)
            }
        }
    }

    /// Admit a validated `RifReader<PrivateSnapshot>` with an explicit
    /// [`WeightResidencyConfig`], retaining the private snapshot alive for
    /// `Mapped`, `Streaming`, and `Hybrid` execution.
    pub fn load_from_reader_with_residency(
        reader: RifReader<PrivateSnapshot>,
        residency: &WeightResidencyConfig,
        backend: B,
    ) -> Result<Self> {
        match residency.policy {
            WeightResidencyPolicy::Resident => Self::load_resident_from_reader(
                reader,
                residency,
                WeightSourceKind::PrivateSnapshotFile,
                backend,
            ),
            WeightResidencyPolicy::Mapped => {
                let source: Arc<dyn WeightSource> = Arc::new(reader.into_mapped_weight_source()?);
                Self::load_from_weight_source(source, residency, backend)
            }
            WeightResidencyPolicy::Streaming | WeightResidencyPolicy::Hybrid => {
                let source: Arc<dyn WeightSource> = Arc::new(reader.into_file_weight_source());
                Self::load_from_weight_source(source, residency, backend)
            }
        }
    }

    /// Admit any validated [`WeightSource`] (private snapshot file, mapped
    /// private snapshot, in-memory bytes, or custom/test source) under
    /// `residency` and prepare the decoder model.
    pub fn load_from_weight_source(
        source: Arc<dyn WeightSource>,
        residency: &WeightResidencyConfig,
        backend: B,
    ) -> Result<Self> {
        let preflight = DecoderPreflight::with_residency(backend.capabilities(), residency.clone());
        let admitted = AdmittedWeightSource::admit(source, &preflight)?;
        let (profile, source) = admitted.into_parts();
        let config = DecoderConfig::from_index(profile, source.index()).map_err(|reason| {
            ModelError::InvalidModel(format!("validated config re-parse failed: {reason}"))
        })?;
        let plan = Arc::new(ExecutionPlan::from_index(source.index(), &config)?);

        if residency.policy == WeightResidencyPolicy::Resident {
            return Self::prepare_resident_from_source(
                profile, config, &plan, &source, residency, backend,
            );
        }

        let manager =
            WeightResidencyManager::prepare(source, Arc::clone(&plan), &backend, residency)?;
        let weight_encodings = manager
            .encoding_summary()
            .into_iter()
            .map(|(encoding, owner_count, byte_len)| WeightEncodingSummary {
                encoding,
                owner_count,
                byte_len,
            })
            .collect();
        let unique_weight_bytes = plan.total_unique_weight_bytes;
        let logical_weight_bytes = plan.total_logical_weight_bytes;
        let unique_owner_count = plan.owners.len();
        let shared_output_owner = plan.token_embedding == plan.output_weight;

        Ok(Self {
            backend,
            profile,
            config,
            weights: ModelWeights::Managed(manager),
            unique_weight_bytes,
            logical_weight_bytes,
            unique_owner_count,
            shared_output_owner,
            weight_encodings,
        })
    }

    /// Admit a validated `RifReader` through `AdmittedModel::admit`, verify all
    /// profile/tensor capabilities, and upload each unique owner weight once
    /// under the default fully resident policy.
    pub fn load_from_reader<S: Read + Seek>(reader: RifReader<S>, backend: B) -> Result<Self> {
        let residency = WeightResidencyConfig::resident();
        Self::load_resident_from_reader(reader, &residency, WeightSourceKind::Custom, backend)
    }

    fn load_resident_from_reader<S: Read + Seek>(
        reader: RifReader<S>,
        residency: &WeightResidencyConfig,
        source_kind: WeightSourceKind,
        backend: B,
    ) -> Result<Self> {
        let t_prep = Instant::now();
        let open_timings = reader.open_timings();
        let preflight = DecoderPreflight::with_residency(backend.capabilities(), residency.clone());
        let mut admitted = AdmittedModel::admit(reader, &preflight)?;
        let profile = admitted.profile();
        let storage = admitted.storage();
        let config = DecoderConfig::from_index(profile, storage.index()).map_err(|reason| {
            ModelError::InvalidModel(format!("validated config re-parse failed: {reason}"))
        })?;
        let plan = ExecutionPlan::from_index(storage.index(), &config)?;

        let mut owner_weights: HashMap<u32, B::Weight> = HashMap::with_capacity(plan.owners.len());
        let mut ordered_owners: Vec<u32> = plan.owners.keys().copied().collect();
        ordered_owners.sort_unstable_by_key(|id| plan.owners[id].payload_offset);

        let mut encoding_totals: BTreeMap<&'static str, WeightEncodingSummary> = BTreeMap::new();
        for owner_id in ordered_owners {
            let spec = &plan.owners[&owner_id];
            let byte_len_usize = usize::try_from(spec.byte_len).map_err(|_| {
                ModelError::InvalidModel(format!(
                    "tensor {:?} payload length {} exceeds usize",
                    spec.name, spec.byte_len
                ))
            })?;
            let mut raw = Vec::new();
            raw.try_reserve_exact(byte_len_usize).map_err(|_| {
                ModelError::Backend(BackendError::ResourceLimit(format!(
                    "failed to allocate {byte_len_usize} bytes for resident tensor {:?}",
                    spec.name
                )))
            })?;
            let copied = storage.copy_tensor(owner_id, &mut raw)?;
            if copied != spec.byte_len || raw.len() != byte_len_usize {
                return Err(ModelError::InvalidModel(format!(
                    "short read for owner tensor ID {owner_id}: copied {copied} of {} bytes",
                    spec.byte_len
                )));
            }
            let weight = backend.upload_weight(spec.encoding, spec.shape.clone(), raw)?;
            owner_weights.insert(owner_id, weight);
            let entry =
                encoding_totals
                    .entry(spec.encoding.name())
                    .or_insert(WeightEncodingSummary {
                        encoding: spec.encoding,
                        owner_count: 0,
                        byte_len: 0,
                    });
            entry.owner_count += 1;
            entry.byte_len += spec.byte_len;
        }

        Self::finalize_resident_model(
            profile,
            config,
            &plan,
            owner_weights,
            encoding_totals.into_values().collect(),
            residency,
            source_kind,
            open_timings,
            t_prep.elapsed().as_nanos() as u64,
            backend,
        )
    }

    fn prepare_resident_from_source(
        profile: Profile,
        config: DecoderConfig,
        plan: &ExecutionPlan,
        source: &Arc<dyn WeightSource>,
        residency: &WeightResidencyConfig,
        backend: B,
    ) -> Result<Self> {
        let t_prep = Instant::now();
        let mut owner_weights: HashMap<u32, B::Weight> = HashMap::with_capacity(plan.owners.len());
        let mut ordered_owners: Vec<u32> = plan.owners.keys().copied().collect();
        ordered_owners.sort_unstable_by_key(|id| plan.owners[id].payload_offset);

        let mut encoding_totals: BTreeMap<&'static str, WeightEncodingSummary> = BTreeMap::new();
        for owner_id in ordered_owners {
            let spec = &plan.owners[&owner_id];
            let byte_len_usize = usize::try_from(spec.byte_len).map_err(|_| {
                ModelError::InvalidModel(format!(
                    "tensor {:?} payload length {} exceeds usize",
                    spec.name, spec.byte_len
                ))
            })?;
            let mut raw = Vec::new();
            raw.try_reserve_exact(byte_len_usize).map_err(|_| {
                ModelError::Backend(BackendError::ResourceLimit(format!(
                    "failed to allocate {byte_len_usize} bytes for resident tensor {:?}",
                    spec.name
                )))
            })?;
            raw.resize(byte_len_usize, 0);
            source.read_tensor_range_into(owner_id, 0..spec.byte_len, &mut raw)?;
            let weight = backend.upload_weight(spec.encoding, spec.shape.clone(), raw)?;
            owner_weights.insert(owner_id, weight);
            let entry =
                encoding_totals
                    .entry(spec.encoding.name())
                    .or_insert(WeightEncodingSummary {
                        encoding: spec.encoding,
                        owner_count: 0,
                        byte_len: 0,
                    });
            entry.owner_count += 1;
            entry.byte_len += spec.byte_len;
        }

        Self::finalize_resident_model(
            profile,
            config,
            plan,
            owner_weights,
            encoding_totals.into_values().collect(),
            residency,
            source.model_identity().backing_kind,
            source.open_timings(),
            t_prep.elapsed().as_nanos() as u64,
            backend,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_resident_model(
        profile: Profile,
        config: DecoderConfig,
        plan: &ExecutionPlan,
        owner_weights: HashMap<u32, B::Weight>,
        weight_encodings: Vec<WeightEncodingSummary>,
        residency: &WeightResidencyConfig,
        source_kind: WeightSourceKind,
        open_timings: RifOpenTimings,
        model_prepare_ns: u64,
        backend: B,
    ) -> Result<Self> {
        let get_owner = |owner_id: u32| -> Result<B::Weight> {
            owner_weights.get(&owner_id).cloned().ok_or_else(|| {
                ModelError::InvalidModel(format!("missing uploaded owner ID {owner_id}"))
            })
        };

        let token_embedding = get_owner(plan.token_embedding)?;
        let output_weight = get_owner(plan.output_weight)?;
        let output_norm = get_owner(plan.output_norm)?;

        let mut layers = Vec::with_capacity(plan.layers.len());
        for layer in &plan.layers {
            let attn_q_norm = match layer.attn_q_norm {
                Some(id) => Some(get_owner(id)?),
                None => None,
            };
            let attn_k_norm = match layer.attn_k_norm {
                Some(id) => Some(get_owner(id)?),
                None => None,
            };
            layers.push(DecoderLayer {
                attention_norm: get_owner(layer.attention_norm)?,
                attn_q: get_owner(layer.attn_q)?,
                attn_k: get_owner(layer.attn_k)?,
                attn_v: get_owner(layer.attn_v)?,
                attn_o: get_owner(layer.attn_o)?,
                attn_q_norm,
                attn_k_norm,
                ffn_norm: get_owner(layer.ffn_norm)?,
                ffn_gate: get_owner(layer.ffn_gate)?,
                ffn_up: get_owner(layer.ffn_up)?,
                ffn_down: get_owner(layer.ffn_down)?,
            });
        }

        let caps = backend.capabilities();
        let configured_budget = residency
            .weight_memory_budget
            .unwrap_or(caps.max_weight_bytes)
            .min(caps.max_weight_bytes);
        let unique_weight_bytes = plan.total_unique_weight_bytes;
        let logical_weight_bytes = plan.total_logical_weight_bytes;
        let unique_owner_count = plan.owners.len();
        let shared_output_owner = plan.token_embedding == plan.output_weight;

        let stats = ResidencyStats {
            requested_policy: residency.policy,
            selected_policy: WeightResidencyPolicy::Resident,
            hybrid_cache_policy: HybridCachePolicy::StablePinned,
            source_kind,
            layer_granularity: LayerStreamingGranularity::FullLayer,
            range_embedding_enabled: false,
            tiled_vocab_active: false,
            vocab_tile_rows: 0,
            requested_prefetch_depth: 0,
            effective_prefetch_depth: 0,
            total_model_weight_bytes: unique_weight_bytes,
            total_logical_weight_bytes: logical_weight_bytes,
            minimum_feasible_budget_bytes: unique_weight_bytes,
            configured_budget_bytes: configured_budget,
            permanently_resident_bytes: unique_weight_bytes,
            pinned_owner_count: unique_owner_count,
            pinned_layer_count: config.layer_count,
            active_leased_bytes: 0,
            prefetched_bytes: 0,
            evictable_cached_bytes: 0,
            in_flight_reserved_bytes: 0,
            temporary_io_buffer_bytes: 0,
            backend_owned_weight_bytes: unique_weight_bytes,
            mapped_virtual_bytes: 0,
            peak_explicitly_resident_bytes: unique_weight_bytes,
            peak_active_lease_bytes: 0,
            peak_in_flight_bytes: 0,
            peak_io_buffer_bytes: 64 * 1024,
            acquisitions: 0,
            cache_hits: 0,
            cache_hit_bytes: 0,
            cache_misses: unique_owner_count as u64,
            cache_miss_bytes: unique_weight_bytes,
            evictions: 0,
            evicted_bytes: 0,
            requested_weight_bytes: unique_weight_bytes,
            user_space_bytes_read: unique_weight_bytes,
            io_read_ops: unique_owner_count as u64,
            coalesced_read_runs: 0,
            prefetch_requests_scheduled: 0,
            prefetch_requests_completed: 0,
            prefetch_hits: 0,
            prefetch_misses: 0,
            prefetch_cancelled: 0,
            prefetch_wasted_bytes: 0,
            prefetch_max_queue_depth: 0,
            foreground_load_ns: model_prepare_ns,
            prefetch_wait_ns: 0,
            background_io_ns: 0,
            overlapped_io_ns: 0,
            open_timings,
            model_prepare_ns,
        };

        Ok(Self {
            backend,
            profile,
            config,
            weights: ModelWeights::Resident(Box::new(ResidentWeights {
                token_embedding,
                output_weight,
                output_norm,
                layers,
                stats,
            })),
            unique_weight_bytes,
            logical_weight_bytes,
            unique_owner_count,
            shared_output_owner,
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

    pub fn logical_weight_bytes(&self) -> u64 {
        self.logical_weight_bytes
    }

    pub fn unique_owner_count(&self) -> usize {
        self.unique_owner_count
    }

    /// Returns `true` when `token_embedding.weight` and `output.weight` resolve
    /// to the same canonical RIF owner (preserved across all residency modes).
    pub fn has_shared_output_owner(&self) -> bool {
        self.shared_output_owner
    }

    /// Active weight residency policy for this loaded model.
    pub fn residency_policy(&self) -> WeightResidencyPolicy {
        match &self.weights {
            ModelWeights::Resident(_) => WeightResidencyPolicy::Resident,
            ModelWeights::Managed(mgr) => mgr.policy(),
        }
    }

    /// Current weight residency accounting, I/O, caching, and prefetch diagnostics.
    pub fn residency_stats(&self) -> ResidencyStats {
        match &self.weights {
            ModelWeights::Resident(res) => res.stats.clone(),
            ModelWeights::Managed(mgr) => mgr.stats(),
        }
    }

    /// Reset cumulative runtime residency I/O and cache counters (preserving
    /// live resident weight balances; useful after benchmark warmup).
    pub fn reset_residency_counters(&self) {
        if let ModelWeights::Managed(mgr) = &self.weights {
            mgr.reset_runtime_counters();
        }
    }

    /// Access the underlying [`WeightResidencyManager`] when executing in
    /// `Mapped`, `Streaming`, or `Hybrid` mode.
    pub fn residency_manager(&self) -> Option<&Arc<WeightResidencyManager<B>>> {
        match &self.weights {
            ModelWeights::Resident(_) => None,
            ModelWeights::Managed(mgr) => Some(mgr),
        }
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

    /// Direct reference to the resident `token_embedding.weight` handle (only
    /// available in [`WeightResidencyPolicy::Resident`]).
    pub fn try_resident_token_embedding(&self) -> Option<&B::Weight> {
        match &self.weights {
            ModelWeights::Resident(res) => Some(&res.token_embedding),
            ModelWeights::Managed(_) => None,
        }
    }

    /// Direct reference to the resident `output.weight` handle (only available
    /// in [`WeightResidencyPolicy::Resident`]).
    pub fn try_resident_output_weight(&self) -> Option<&B::Weight> {
        match &self.weights {
            ModelWeights::Resident(res) => Some(&res.output_weight),
            ModelWeights::Managed(_) => None,
        }
    }

    /// Return the permanently resident `token_embedding.weight` handle.
    ///
    /// Panics if called on a non-resident (`Streaming`/`Hybrid`/`Mapped`) model;
    /// use [`Self::try_resident_token_embedding`] or [`Self::has_shared_output_owner`]
    /// for residency-agnostic callers.
    pub fn token_embedding(&self) -> &B::Weight {
        self.try_resident_token_embedding().expect(
            "token_embedding() requires Resident policy; use try_resident_token_embedding()",
        )
    }

    /// Return the permanently resident `output.weight` handle.
    ///
    /// Panics if called on a non-resident (`Streaming`/`Hybrid`/`Mapped`) model;
    /// use [`Self::try_resident_output_weight`] or [`Self::has_shared_output_owner`]
    /// for residency-agnostic callers.
    pub fn output_weight(&self) -> &B::Weight {
        self.try_resident_output_weight()
            .expect("output_weight() requires Resident policy; use try_resident_output_weight()")
    }

    fn cancel_pending_prefetch(&self) {
        if let ModelWeights::Managed(mgr) = &self.weights {
            mgr.cancel_pending_prefetch();
        }
    }

    /// Shared transformer-layer mathematical execution (used identically by
    /// `Resident`, `Mapped`, `Streaming`, and `Hybrid` modes for both uncached
    /// and cached forward passes).
    #[allow(clippy::too_many_arguments)]
    fn execute_layer_with_weights(
        &self,
        layer_idx: usize,
        seq_len: usize,
        start_pos: usize,
        hidden: B::Tensor,
        w: &LayerWeightRefs<'_, B>,
        cache: Option<&mut B::KvCache>,
        mut observe: impl FnMut(Option<usize>, &'static str, &B::Tensor),
    ) -> Result<B::Tensor> {
        let q_heads = self.config.query_heads;
        let kv_heads = self.config.kv_heads;
        let head_dim = self.config.head_dim;
        let q_width = self.config.query_width();
        let eps = self.config.rms_norm_eps;
        let theta = self.config.rope_theta;
        let attn_scale = (head_dim as f32).powf(-0.5);

        let mut trace = |name, tensor: &B::Tensor| observe(Some(layer_idx), name, tensor);
        let normed = self.backend.rms_norm(&hidden, w.attention_norm, eps)?;
        trace("input_norm", &normed);

        let mut qkv = self.backend.linear_grouped(
            &normed,
            &[
                LinearProjection::new(w.attn_q, None),
                LinearProjection::new(w.attn_k, None),
                LinearProjection::new(w.attn_v, None),
            ],
        )?;
        let v = qkv
            .pop()
            .expect("3 grouped Q/K/V projections return 3 tensors");
        let k = qkv
            .pop()
            .expect("3 grouped Q/K/V projections return 3 tensors");
        let q = qkv
            .pop()
            .expect("3 grouped Q/K/V projections return 3 tensors");

        let mut q = self.backend.reshape(&q, vec![seq_len, q_heads, head_dim])?;
        let mut k = self
            .backend
            .reshape(&k, vec![seq_len, kv_heads, head_dim])?;
        let v = self
            .backend
            .reshape(&v, vec![seq_len, kv_heads, head_dim])?;

        trace("query_projection", &q);
        trace("key_projection", &k);
        trace("value_projection", &v);

        // Preserve Dhir-specific per-head Q/K RMSNorm before RoPE.
        if let (Some(q_norm), Some(k_norm)) = (w.attn_q_norm, w.attn_k_norm) {
            q = self.backend.rms_norm(&q, q_norm, eps)?;
            k = self.backend.rms_norm(&k, k_norm, eps)?;
            trace("query_norm", &q);
            trace("key_norm", &k);
        }

        // Apply split-half RoPE at the exact absolute position before caching K.
        q = self.backend.rope_split_half(&q, theta, start_pos)?;
        k = self.backend.rope_split_half(&k, theta, start_pos)?;
        trace("query_rope", &q);
        trace("key_rope", &k);

        let attn = match cache {
            Some(kv) => self
                .backend
                .cached_causal_gqa(kv, layer_idx, &q, &k, &v, start_pos, attn_scale)?,
            None => self.backend.causal_gqa(&q, &k, &v, attn_scale)?,
        };
        let attn = self.backend.reshape(&attn, vec![seq_len, q_width])?;
        trace("attention", &attn);
        let attn_out = self.backend.linear(&attn, w.attn_o, None)?;
        trace("attention_projection", &attn_out);
        let hidden = self.backend.add(&hidden, &attn_out)?;
        trace("attention_residual", &hidden);

        let normed = self.backend.rms_norm(&hidden, w.ffn_norm, eps)?;
        trace("ffn_norm", &normed);

        let mut gate_up = self.backend.linear_grouped(
            &normed,
            &[
                LinearProjection::new(w.ffn_gate, None),
                LinearProjection::new(w.ffn_up, None),
            ],
        )?;
        let up = gate_up
            .pop()
            .expect("2 grouped Gate/Up projections return 2 tensors");
        let gate = gate_up
            .pop()
            .expect("2 grouped Gate/Up projections return 2 tensors");
        trace("gate", &gate);
        trace("up", &up);
        let gated = self.backend.swiglu(&gate, &up)?;
        trace("swiglu", &gated);
        let mlp_out = self.backend.linear(&gated, w.ffn_down, None)?;
        trace("down", &mlp_out);
        let hidden = self.backend.add(&hidden, &mlp_out)?;
        trace("output", &hidden);
        Ok(hidden)
    }

    /// Operator-group streaming execution for tight budgets smaller than one
    /// complete transformer layer. Uses grouped `Q/K/V` and `Gate/Up` when the
    /// combined group fits within the configured budget, and automatically
    /// selects the mathematically equivalent sequential fallback otherwise.
    #[allow(clippy::too_many_arguments)]
    fn execute_layer_operator_streaming(
        &self,
        mgr: &Arc<WeightResidencyManager<B>>,
        layer: &LayerRoleOwners,
        seq_len: usize,
        start_pos: usize,
        hidden: B::Tensor,
        cache: Option<&mut B::KvCache>,
        mut observe: impl FnMut(Option<usize>, &'static str, &B::Tensor),
    ) -> Result<B::Tensor> {
        let layer_idx = layer.layer_index;
        let q_heads = self.config.query_heads;
        let kv_heads = self.config.kv_heads;
        let head_dim = self.config.head_dim;
        let q_width = self.config.query_width();
        let eps = self.config.rms_norm_eps;
        let theta = self.config.rope_theta;
        let attn_scale = (head_dim as f32).powf(-0.5);
        let budget = mgr.configured_budget_bytes();

        let mut trace = |name, tensor: &B::Tensor| observe(Some(layer_idx), name, tensor);

        let normed = {
            let norm_lease = mgr.acquire_owner(layer.attention_norm, &self.backend)?;
            self.backend.rms_norm(&hidden, norm_lease.weight(), eps)?
        };
        trace("input_norm", &normed);

        let (q_lin, k_lin, v_lin) = if layer.qkv_group_bytes <= budget {
            let group =
                mgr.acquire_owners(&[layer.attn_q, layer.attn_k, layer.attn_v], &self.backend)?;
            let wq = group.get(layer.attn_q).expect("leased attn_q");
            let wk = group.get(layer.attn_k).expect("leased attn_k");
            let wv = group.get(layer.attn_v).expect("leased attn_v");
            let mut qkv = self.backend.linear_grouped(
                &normed,
                &[
                    LinearProjection::new(wq, None),
                    LinearProjection::new(wk, None),
                    LinearProjection::new(wv, None),
                ],
            )?;
            let v = qkv.pop().expect("3 grouped Q/K/V projections");
            let k = qkv.pop().expect("3 grouped Q/K/V projections");
            let q = qkv.pop().expect("3 grouped Q/K/V projections");
            (q, k, v)
        } else {
            let q = {
                let l = mgr.acquire_owner(layer.attn_q, &self.backend)?;
                self.backend.linear(&normed, l.weight(), None)?
            };
            let k = {
                let l = mgr.acquire_owner(layer.attn_k, &self.backend)?;
                self.backend.linear(&normed, l.weight(), None)?
            };
            let v = {
                let l = mgr.acquire_owner(layer.attn_v, &self.backend)?;
                self.backend.linear(&normed, l.weight(), None)?
            };
            (q, k, v)
        };
        drop(normed);

        let mut q = self
            .backend
            .reshape(&q_lin, vec![seq_len, q_heads, head_dim])?;
        let mut k = self
            .backend
            .reshape(&k_lin, vec![seq_len, kv_heads, head_dim])?;
        let v = self
            .backend
            .reshape(&v_lin, vec![seq_len, kv_heads, head_dim])?;
        trace("query_projection", &q);
        trace("key_projection", &k);
        trace("value_projection", &v);

        if let (Some(qn_id), Some(kn_id)) = (layer.attn_q_norm, layer.attn_k_norm) {
            let qn = mgr.acquire_owner(qn_id, &self.backend)?;
            q = self.backend.rms_norm(&q, qn.weight(), eps)?;
            drop(qn);
            let kn = mgr.acquire_owner(kn_id, &self.backend)?;
            k = self.backend.rms_norm(&k, kn.weight(), eps)?;
            drop(kn);
            trace("query_norm", &q);
            trace("key_norm", &k);
        }

        q = self.backend.rope_split_half(&q, theta, start_pos)?;
        k = self.backend.rope_split_half(&k, theta, start_pos)?;
        trace("query_rope", &q);
        trace("key_rope", &k);

        let attn = match cache {
            Some(kv) => self
                .backend
                .cached_causal_gqa(kv, layer_idx, &q, &k, &v, start_pos, attn_scale)?,
            None => self.backend.causal_gqa(&q, &k, &v, attn_scale)?,
        };
        let attn = self.backend.reshape(&attn, vec![seq_len, q_width])?;
        trace("attention", &attn);

        let attn_out = {
            let o_lease = mgr.acquire_owner(layer.attn_o, &self.backend)?;
            self.backend.linear(&attn, o_lease.weight(), None)?
        };
        trace("attention_projection", &attn_out);
        let hidden = self.backend.add(&hidden, &attn_out)?;
        trace("attention_residual", &hidden);

        let normed = {
            let fn_lease = mgr.acquire_owner(layer.ffn_norm, &self.backend)?;
            self.backend.rms_norm(&hidden, fn_lease.weight(), eps)?
        };
        trace("ffn_norm", &normed);

        let (gate, up) = if layer.gate_up_group_bytes <= budget {
            let group = mgr.acquire_owners(&[layer.ffn_gate, layer.ffn_up], &self.backend)?;
            let wg = group.get(layer.ffn_gate).expect("leased ffn_gate");
            let wu = group.get(layer.ffn_up).expect("leased ffn_up");
            let mut gu = self.backend.linear_grouped(
                &normed,
                &[
                    LinearProjection::new(wg, None),
                    LinearProjection::new(wu, None),
                ],
            )?;
            let up = gu.pop().expect("2 grouped Gate/Up projections");
            let gate = gu.pop().expect("2 grouped Gate/Up projections");
            (gate, up)
        } else {
            let gate = {
                let l = mgr.acquire_owner(layer.ffn_gate, &self.backend)?;
                self.backend.linear(&normed, l.weight(), None)?
            };
            let up = {
                let l = mgr.acquire_owner(layer.ffn_up, &self.backend)?;
                self.backend.linear(&normed, l.weight(), None)?
            };
            (gate, up)
        };
        drop(normed);
        trace("gate", &gate);
        trace("up", &up);

        let gated = self.backend.swiglu(&gate, &up)?;
        trace("swiglu", &gated);

        let mlp_out = {
            let d_lease = mgr.acquire_owner(layer.ffn_down, &self.backend)?;
            self.backend.linear(&gated, d_lease.weight(), None)?
        };
        trace("down", &mlp_out);
        let hidden = self.backend.add(&hidden, &mlp_out)?;
        trace("output", &hidden);
        Ok(hidden)
    }

    fn execute_managed_layers(
        &self,
        mgr: &Arc<WeightResidencyManager<B>>,
        token_ids: &[u32],
        start_pos: usize,
        mut cache: Option<&mut B::KvCache>,
        mut observe: impl FnMut(Option<usize>, &'static str, &B::Tensor),
    ) -> Result<B::Tensor> {
        let seq_len = token_ids.len();
        let mut hidden = mgr.embedding_lookup_ranged(token_ids, &self.backend)?;
        observe(None, "embedding", &hidden);

        mgr.schedule_next_stage_prefetch(ExecutionStage::Embedding);

        let plan = mgr.plan();
        match mgr.layer_granularity() {
            LayerStreamingGranularity::FullLayer => {
                for layer_roles in &plan.layers {
                    let layer_lease = mgr.acquire_layer(layer_roles, &self.backend)?;
                    mgr.schedule_next_stage_prefetch(ExecutionStage::Layer(
                        layer_roles.layer_index,
                    ));
                    let refs = LayerWeightRefs {
                        attention_norm: layer_lease
                            .get(layer_roles.attention_norm)
                            .expect("leased attention_norm"),
                        attn_q: layer_lease.get(layer_roles.attn_q).expect("leased attn_q"),
                        attn_k: layer_lease.get(layer_roles.attn_k).expect("leased attn_k"),
                        attn_v: layer_lease.get(layer_roles.attn_v).expect("leased attn_v"),
                        attn_o: layer_lease.get(layer_roles.attn_o).expect("leased attn_o"),
                        attn_q_norm: layer_roles
                            .attn_q_norm
                            .map(|id| layer_lease.get(id).expect("leased attn_q_norm")),
                        attn_k_norm: layer_roles
                            .attn_k_norm
                            .map(|id| layer_lease.get(id).expect("leased attn_k_norm")),
                        ffn_norm: layer_lease
                            .get(layer_roles.ffn_norm)
                            .expect("leased ffn_norm"),
                        ffn_gate: layer_lease
                            .get(layer_roles.ffn_gate)
                            .expect("leased ffn_gate"),
                        ffn_up: layer_lease.get(layer_roles.ffn_up).expect("leased ffn_up"),
                        ffn_down: layer_lease
                            .get(layer_roles.ffn_down)
                            .expect("leased ffn_down"),
                    };
                    hidden = self.execute_layer_with_weights(
                        layer_roles.layer_index,
                        seq_len,
                        start_pos,
                        hidden,
                        &refs,
                        cache.as_deref_mut(),
                        &mut observe,
                    )?;
                    drop(layer_lease);
                }
            }
            LayerStreamingGranularity::OperatorGroup => {
                for layer_roles in &plan.layers {
                    hidden = self.execute_layer_operator_streaming(
                        mgr,
                        layer_roles,
                        seq_len,
                        start_pos,
                        hidden,
                        cache.as_deref_mut(),
                        &mut observe,
                    )?;
                }
            }
        }
        Ok(hidden)
    }

    /// Execute an uncached full-sequence forward pass up through the final
    /// transformer block, returning hidden states `[seq_len, hidden_size]`.
    fn forward_hidden(
        &self,
        token_ids: &[u32],
        mut observe: impl FnMut(Option<usize>, &'static str, &B::Tensor),
    ) -> Result<B::Tensor> {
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

        match &self.weights {
            ModelWeights::Resident(res) => {
                let seq_len = token_ids.len();
                let mut hidden = self
                    .backend
                    .embedding_lookup(&res.token_embedding, token_ids)?;
                observe(None, "embedding", &hidden);
                for (index, layer) in res.layers.iter().enumerate() {
                    let refs = layer.as_refs();
                    hidden = self.execute_layer_with_weights(
                        index,
                        seq_len,
                        0,
                        hidden,
                        &refs,
                        None,
                        &mut observe,
                    )?;
                }
                Ok(hidden)
            }
            ModelWeights::Managed(mgr) => {
                match self.execute_managed_layers(mgr, token_ids, 0, None, observe) {
                    Ok(h) => Ok(h),
                    Err(err) => {
                        mgr.cancel_pending_prefetch();
                        Err(err)
                    }
                }
            }
        }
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
    /// fails at any layer, pending prefetch work is cancelled and the cache is
    /// rolled back to length `0`.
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

        // Execute all layers and final projection; cancel pending prefetch and
        // roll back cache atomically on ANY error so failed execution can never
        // leave inconsistent layer lengths.
        match self.execute_cached_layers_and_logits(token_ids, start_pos, cache) {
            Ok(logits) => {
                if let Err(err) = self.backend.commit_kv_cache(cache, new_len) {
                    self.cancel_pending_prefetch();
                    self.backend.rollback_kv_cache(cache);
                    return Err(err.into());
                }
                Ok(logits)
            }
            Err(err) => {
                self.cancel_pending_prefetch();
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
        let eps = self.config.rms_norm_eps;

        match &self.weights {
            ModelWeights::Resident(res) => {
                let mut hidden = self
                    .backend
                    .embedding_lookup(&res.token_embedding, token_ids)?;
                for (layer_idx, layer) in res.layers.iter().enumerate() {
                    let refs = layer.as_refs();
                    hidden = self.execute_layer_with_weights(
                        layer_idx,
                        seq_len,
                        start_pos,
                        hidden,
                        &refs,
                        Some(cache),
                        |_, _, _| {},
                    )?;
                }
                let last_hidden = if seq_len == 1 {
                    hidden
                } else {
                    let sliced = self.backend.slice_last_row(&hidden)?;
                    drop(hidden);
                    sliced
                };
                let normed = self.backend.rms_norm(&last_hidden, &res.output_norm, eps)?;
                let logits = self.backend.linear(&normed, &res.output_weight, None)?;
                Ok(self.backend.tensor_to_f32_vec(&logits)?)
            }
            ModelWeights::Managed(mgr) => {
                let hidden = self.execute_managed_layers(
                    mgr,
                    token_ids,
                    start_pos,
                    Some(cache),
                    |_, _, _| {},
                )?;
                let last_hidden = if seq_len == 1 {
                    hidden
                } else {
                    let sliced = self.backend.slice_last_row(&hidden)?;
                    drop(hidden);
                    sliced
                };
                let normed = {
                    let norm_lease = mgr.acquire_owner(mgr.plan().output_norm, &self.backend)?;
                    mgr.schedule_next_stage_prefetch(ExecutionStage::FinalNorm);
                    self.backend
                        .rms_norm(&last_hidden, norm_lease.weight(), eps)?
                };
                drop(last_hidden);
                mgr.project_vocab_logits(&normed, &self.backend)
            }
        }
    }

    /// Execute an uncached full-sequence forward pass: `token_ids` (`[seq_len]`)
    /// -> vocabulary logits tensor of shape `[seq_len, vocab_size]`.
    pub fn forward(&self, token_ids: &[u32]) -> Result<B::Tensor> {
        self.forward_observed(token_ids, |_, _, _| {})
    }

    /// Execute the uncached path and expose its intermediate tensors to a
    /// diagnostic observer. An absent layer index denotes a model-level tensor.
    pub fn forward_observed(
        &self,
        token_ids: &[u32],
        mut observe: impl FnMut(Option<usize>, &'static str, &B::Tensor),
    ) -> Result<B::Tensor> {
        let hidden = self.forward_hidden(token_ids, &mut observe)?;
        let eps = self.config.rms_norm_eps;
        match &self.weights {
            ModelWeights::Resident(res) => {
                let hidden = self.backend.rms_norm(&hidden, &res.output_norm, eps)?;
                observe(None, "final_norm", &hidden);
                let logits = self.backend.linear(&hidden, &res.output_weight, None)?;
                Ok(logits)
            }
            ModelWeights::Managed(mgr) => {
                let hidden = {
                    let norm_lease = mgr.acquire_owner(mgr.plan().output_norm, &self.backend)?;
                    mgr.schedule_next_stage_prefetch(ExecutionStage::FinalNorm);
                    self.backend.rms_norm(&hidden, norm_lease.weight(), eps)?
                };
                observe(None, "final_norm", &hidden);
                let out_lease = mgr.acquire_owner(mgr.plan().output_weight, &self.backend)?;
                let logits = self.backend.linear(&hidden, out_lease.weight(), None)?;
                Ok(logits)
            }
        }
    }

    /// Execute the uncached path with diagnostic observation and return flattened
    /// `[seq_len * vocab_size]` FP32 logits, supporting row-tiled vocabulary
    /// projection when the full output matrix exceeds the streaming budget.
    pub fn forward_observed_logits(
        &self,
        token_ids: &[u32],
        mut observe: impl FnMut(Option<usize>, &'static str, &B::Tensor),
    ) -> Result<Vec<f32>> {
        let hidden = self.forward_hidden(token_ids, &mut observe)?;
        let eps = self.config.rms_norm_eps;
        match &self.weights {
            ModelWeights::Resident(res) => {
                let hidden = self.backend.rms_norm(&hidden, &res.output_norm, eps)?;
                observe(None, "final_norm", &hidden);
                let logits = self.backend.linear(&hidden, &res.output_weight, None)?;
                Ok(self.backend.tensor_to_f32_vec(&logits)?)
            }
            ModelWeights::Managed(mgr) => {
                let hidden = {
                    let norm_lease = mgr.acquire_owner(mgr.plan().output_norm, &self.backend)?;
                    mgr.schedule_next_stage_prefetch(ExecutionStage::FinalNorm);
                    self.backend.rms_norm(&hidden, norm_lease.weight(), eps)?
                };
                observe(None, "final_norm", &hidden);
                match mgr.project_vocab_logits(&hidden, &self.backend) {
                    Ok(logits) => Ok(logits),
                    Err(err) => {
                        mgr.cancel_pending_prefetch();
                        Err(err)
                    }
                }
            }
        }
    }

    /// Execute an uncached forward pass and project only the final sequence
    /// position through `output_norm` and `output.weight`, returning `[vocab_size]`
    /// FP32 next-token logits without allocating `[seq_len, vocab_size]` logits.
    pub fn forward_last_logits(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let hidden = self.forward_hidden(token_ids, |_, _, _| {})?;
        let last_hidden = self.backend.slice_last_row(&hidden)?;
        drop(hidden);
        let eps = self.config.rms_norm_eps;
        match &self.weights {
            ModelWeights::Resident(res) => {
                let normed = self.backend.rms_norm(&last_hidden, &res.output_norm, eps)?;
                let logits = self.backend.linear(&normed, &res.output_weight, None)?;
                Ok(self.backend.tensor_to_f32_vec(&logits)?)
            }
            ModelWeights::Managed(mgr) => {
                let normed = {
                    let norm_lease = mgr.acquire_owner(mgr.plan().output_norm, &self.backend)?;
                    mgr.schedule_next_stage_prefetch(ExecutionStage::FinalNorm);
                    self.backend
                        .rms_norm(&last_hidden, norm_lease.weight(), eps)?
                };
                drop(last_hidden);
                match mgr.project_vocab_logits(&normed, &self.backend) {
                    Ok(logits) => Ok(logits),
                    Err(err) => {
                        mgr.cancel_pending_prefetch();
                        Err(err)
                    }
                }
            }
        }
    }

    /// Convenience wrapper returning flattened `[seq_len * vocab_size]` FP32 logits.
    pub fn forward_logits(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.forward_observed_logits(token_ids, |_, _, _| {})
    }
}

/// Helper to load from an owned byte slice via `RifReader::from_bytes`.
pub fn load_from_slice<B: Backend>(bytes: &[u8], backend: B) -> Result<DecoderModel<B>> {
    let reader = RifReader::from_bytes(bytes, Limits::default())?;
    DecoderModel::load_from_reader(reader, backend)
}
