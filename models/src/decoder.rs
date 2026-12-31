use crate::config::{DecoderConfig, QkNormKind};
use crate::moe::{compute_routing_plan, LayerRoutingTrace, MoeExecutionStats, MoeExecutionTracker};
use crate::preflight::DecoderPreflight;
use crate::residency::{
    ExecutionPlan, ExecutionStage, ExpertRoleOwners, HybridCachePolicy, LayerFfnOwners,
    LayerRoleOwners, LayerStreamingGranularity, ResidencyStats, WeightResidencyConfig,
    WeightResidencyManager, WeightResidencyPolicy,
};
use crate::{ModelError, Result};
use engine_backend::{
    Backend, BackendError, BatchLinearOp, KvCache, KvCacheConfig, KvCacheError, KvCacheSpec,
    LinearProjection, WeightEncoding,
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

/// Callback observing per-expert intermediate tensors (`layer_idx`, `expert_id`,
/// stage label `"gate"|"up"|"swiglu"|"down"`, tensor).
type ExpertTensorObserver<'a, T> = dyn FnMut(usize, usize, &'static str, &T) + 'a;

/// Per-encoding aggregate count and byte residency for a loaded model's unique
/// weight owners (aliases are counted once under their owner).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightEncodingSummary {
    pub encoding: WeightEncoding,
    pub owner_count: usize,
    pub byte_len: u64,
}

struct ExpertWeights<B: Backend> {
    gate: B::Weight,
    up: B::Weight,
    down: B::Weight,
    byte_len: u64,
}

enum DecoderLayerFfn<B: Backend> {
    Dense {
        ffn_gate: B::Weight,
        ffn_up: B::Weight,
        ffn_down: B::Weight,
    },
    Moe {
        router: B::Weight,
        experts: Vec<ExpertWeights<B>>,
    },
}

struct DecoderLayer<B: Backend> {
    attention_norm: B::Weight,
    attn_q: B::Weight,
    attn_k: B::Weight,
    attn_v: B::Weight,
    attn_q_bias: Option<B::Weight>,
    attn_k_bias: Option<B::Weight>,
    attn_v_bias: Option<B::Weight>,
    attn_o: B::Weight,
    attn_q_norm: Option<B::Weight>,
    attn_k_norm: Option<B::Weight>,
    ffn_norm: B::Weight,
    ffn: DecoderLayerFfn<B>,
}

enum LayerFfnRefs<'a, B: Backend> {
    Dense {
        ffn_gate: &'a B::Weight,
        ffn_up: &'a B::Weight,
        ffn_down: &'a B::Weight,
    },
    Moe {
        router: &'a B::Weight,
        experts: &'a [ExpertWeights<B>],
    },
}

struct LayerWeightRefs<'a, B: Backend> {
    attention_norm: &'a B::Weight,
    attn_q: &'a B::Weight,
    attn_k: &'a B::Weight,
    attn_v: &'a B::Weight,
    attn_q_bias: Option<&'a B::Weight>,
    attn_k_bias: Option<&'a B::Weight>,
    attn_v_bias: Option<&'a B::Weight>,
    attn_o: &'a B::Weight,
    attn_q_norm: Option<&'a B::Weight>,
    attn_k_norm: Option<&'a B::Weight>,
    ffn_norm: &'a B::Weight,
    ffn: LayerFfnRefs<'a, B>,
}

impl<B: Backend> DecoderLayer<B> {
    #[inline]
    fn as_refs(&self) -> LayerWeightRefs<'_, B> {
        let ffn = match &self.ffn {
            DecoderLayerFfn::Dense {
                ffn_gate,
                ffn_up,
                ffn_down,
            } => LayerFfnRefs::Dense {
                ffn_gate,
                ffn_up,
                ffn_down,
            },
            DecoderLayerFfn::Moe { router, experts } => LayerFfnRefs::Moe { router, experts },
        };
        LayerWeightRefs {
            attention_norm: &self.attention_norm,
            attn_q: &self.attn_q,
            attn_k: &self.attn_k,
            attn_v: &self.attn_v,
            attn_q_bias: self.attn_q_bias.as_ref(),
            attn_k_bias: self.attn_k_bias.as_ref(),
            attn_v_bias: self.attn_v_bias.as_ref(),
            attn_o: &self.attn_o,
            attn_q_norm: self.attn_q_norm.as_ref(),
            attn_k_norm: self.attn_k_norm.as_ref(),
            ffn_norm: &self.ffn_norm,
            ffn,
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

/// Hardware-neutral Llama / Dhir / MoE causal decoder loaded from a validated
/// RIF 1.1 artifact and executed purely through `B: Backend`.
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
    moe_tracker: Option<Arc<MoeExecutionTracker>>,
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
        let moe_tracker = config.moe().map(|moe| {
            Arc::new(MoeExecutionTracker::new(
                config.layer_count,
                moe.expert_count,
                moe.experts_per_token,
            ))
        });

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
            moe_tracker,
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
            let attn_q_bias = match layer.attn_q_bias {
                Some(id) => Some(get_owner(id)?),
                None => None,
            };
            let attn_k_bias = match layer.attn_k_bias {
                Some(id) => Some(get_owner(id)?),
                None => None,
            };
            let attn_v_bias = match layer.attn_v_bias {
                Some(id) => Some(get_owner(id)?),
                None => None,
            };
            let attn_q_norm = match layer.attn_q_norm {
                Some(id) => Some(get_owner(id)?),
                None => None,
            };
            let attn_k_norm = match layer.attn_k_norm {
                Some(id) => Some(get_owner(id)?),
                None => None,
            };
            let ffn = match &layer.ffn {
                LayerFfnOwners::Dense {
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                    ..
                } => DecoderLayerFfn::Dense {
                    ffn_gate: get_owner(*ffn_gate)?,
                    ffn_up: get_owner(*ffn_up)?,
                    ffn_down: get_owner(*ffn_down)?,
                },
                LayerFfnOwners::Moe {
                    router, experts, ..
                } => {
                    let mut expert_weights = Vec::with_capacity(experts.len());
                    for exp in experts {
                        expert_weights.push(ExpertWeights {
                            gate: get_owner(exp.gate)?,
                            up: get_owner(exp.up)?,
                            down: get_owner(exp.down)?,
                            byte_len: exp.unique_bytes,
                        });
                    }
                    DecoderLayerFfn::Moe {
                        router: get_owner(*router)?,
                        experts: expert_weights,
                    }
                }
            };
            layers.push(DecoderLayer {
                attention_norm: get_owner(layer.attention_norm)?,
                attn_q: get_owner(layer.attn_q)?,
                attn_k: get_owner(layer.attn_k)?,
                attn_v: get_owner(layer.attn_v)?,
                attn_q_bias,
                attn_k_bias,
                attn_v_bias,
                attn_o: get_owner(layer.attn_o)?,
                attn_q_norm,
                attn_k_norm,
                ffn_norm: get_owner(layer.ffn_norm)?,
                ffn,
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
            shared_model_weight_bytes: plan.shared_model_weight_bytes,
            router_weight_bytes: plan.router_weight_bytes,
            total_expert_weight_bytes: plan.total_expert_weight_bytes,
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
            currently_resident_expert_bytes: plan.total_expert_weight_bytes,
            actively_leased_expert_bytes: 0,
            prefetched_expert_bytes: 0,
            evictable_expert_cache_bytes: 0,
            peak_resident_expert_bytes: plan.total_expert_weight_bytes,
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
            expert_acquisitions: 0,
            expert_cache_hits: 0,
            expert_cache_hit_bytes: 0,
            expert_cache_misses: 0,
            expert_cache_miss_bytes: 0,
            expert_evictions: 0,
            expert_evicted_bytes: 0,
            expert_storage_bytes_read: plan.total_expert_weight_bytes,
            expert_acquisition_ns: 0,
            expert_prefetch_wait_ns: 0,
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
        let moe_tracker = config.moe().map(|moe| {
            Arc::new(MoeExecutionTracker::new(
                config.layer_count,
                moe.expert_count,
                moe.experts_per_token,
            ))
        });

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
            moe_tracker,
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

    /// Cumulative sparse MoE execution counters, timings, and routing buffer
    /// accounting (`None` for dense decoder models).
    pub fn moe_stats(&self) -> Option<MoeExecutionStats> {
        self.moe_tracker.as_ref().map(|t| t.snapshot())
    }

    /// Reset cumulative sparse MoE execution counters (no-op for dense models).
    pub fn reset_moe_stats(&self) {
        if let Some(tracker) = &self.moe_tracker {
            tracker.reset();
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

    /// Execute one MoE expert FFN on `exp_input` (`[m, hidden_size]`), optionally
    /// emitting per-expert diagnostic tensors (`gate`, `up`, `swiglu`, `down`).
    #[allow(clippy::too_many_arguments)]
    fn execute_expert_ffn_weights(
        &self,
        layer_idx: usize,
        expert_id: usize,
        exp_input: &B::Tensor,
        gate_w: &B::Weight,
        up_w: &B::Weight,
        down_w: &B::Weight,
        expert_observer: &mut Option<&mut ExpertTensorObserver<'_, B::Tensor>>,
    ) -> Result<B::Tensor> {
        let mut gate_up = self.backend.linear_grouped(
            exp_input,
            &[
                LinearProjection::new(gate_w, None),
                LinearProjection::new(up_w, None),
            ],
        )?;
        let up = gate_up
            .pop()
            .expect("2 grouped Gate/Up projections return 2 tensors");
        let gate = gate_up
            .pop()
            .expect("2 grouped Gate/Up projections return 2 tensors");
        if let Some(obs) = expert_observer.as_deref_mut() {
            obs(layer_idx, expert_id, "gate", &gate);
            obs(layer_idx, expert_id, "up", &up);
        }
        let gated = self.backend.swiglu(&gate, &up)?;
        if let Some(obs) = expert_observer.as_deref_mut() {
            obs(layer_idx, expert_id, "swiglu", &gated);
        }
        let exp_out = self.backend.linear(&gated, down_w, None)?;
        if let Some(obs) = expert_observer.as_deref_mut() {
            obs(layer_idx, expert_id, "down", &exp_out);
        }
        Ok(exp_out)
    }

    /// Execute the sparse MoE feed-forward block using resident expert handles.
    #[allow(clippy::too_many_arguments)]
    fn execute_moe_ffn_resident(
        &self,
        layer_idx: usize,
        seq_len: usize,
        normed: &B::Tensor,
        router: &B::Weight,
        experts: &[ExpertWeights<B>],
        group_moe_tokens: bool,
        observe: &mut impl FnMut(Option<usize>, &'static str, &B::Tensor),
        routing_observer: &mut Option<&mut dyn FnMut(LayerRoutingTrace)>,
        expert_observer: &mut Option<&mut ExpertTensorObserver<'_, B::Tensor>>,
    ) -> Result<B::Tensor> {
        let moe_cfg = self.config.moe().ok_or_else(|| {
            ModelError::InvalidModel("MoE layer weights loaded without MoeConfig".into())
        })?;
        let hidden_size = self.config.hidden_size;

        let t_router = Instant::now();
        let router_logits_tensor = self.backend.linear_exact(normed, router, None)?;
        let router_logits = self.backend.tensor_to_f32_vec(&router_logits_tensor)?;
        let router_projection_ns = t_router.elapsed().as_nanos() as u64;
        observe(Some(layer_idx), "router_logits", &router_logits_tensor);
        drop(router_logits_tensor);

        let t_topk = Instant::now();
        let capture_probs = routing_observer.is_some();
        let (plan, probs_opt) =
            compute_routing_plan(&router_logits, seq_len, moe_cfg, capture_probs)?;
        let topk_selection_ns = t_topk.elapsed().as_nanos() as u64;

        if let Some(obs) = routing_observer.as_deref_mut() {
            obs(LayerRoutingTrace {
                layer_index: layer_idx,
                num_tokens: seq_len,
                expert_count: plan.expert_count,
                experts_per_token: plan.experts_per_token,
                router_logits,
                routing_probs: probs_opt.unwrap_or_default(),
                selected_experts: plan.selected_experts.clone(),
                selected_weights: plan.selected_weights.clone(),
                weight_sums: plan.weight_sums.clone(),
                expert_token_counts: plan.expert_token_counts.clone(),
            });
        }

        let mut moe_accum = self.backend.zeros(vec![seq_len, hidden_size])?;
        let accum_bytes = (seq_len * hidden_size * std::mem::size_of::<f32>()) as u64;
        let routing_buf_bytes = plan.buffer_bytes();
        let mut token_dispatch_ns = 0u64;
        let mut expert_compute_ns = 0u64;
        let mut expert_aggregation_ns = 0u64;
        let mut peak_gather_scatter_bytes = 0u64;
        let mut expert_param_bytes = 0u64;

        if seq_len == 1 && plan.active_batches.len() > 1 {
            // Single-token decode optimization: every selected expert consumes
            // the identical `[1, hidden_size]` activation vector, so dispatch
            // all selected experts' Gate/Up projections in ONE grouped backend
            // call (halving thread-pool wakeups while preserving bit-exact outputs).
            let mut projs = Vec::with_capacity(plan.active_batches.len() * 2);
            for batch in &plan.active_batches {
                let exp = &experts[batch.expert_id];
                expert_param_bytes = expert_param_bytes.saturating_add(exp.byte_len);
                projs.push(LinearProjection::new(&exp.gate, None));
                projs.push(LinearProjection::new(&exp.up, None));
            }
            let t_comp = Instant::now();
            let mut gate_up_outs = self.backend.linear_grouped(normed, &projs)?;
            expert_compute_ns =
                expert_compute_ns.saturating_add(t_comp.elapsed().as_nanos() as u64);

            // Extract pairs in original ascending `expert_id` order.
            let mut pairs = Vec::with_capacity(plan.active_batches.len());
            for _ in 0..plan.active_batches.len() {
                let up = gate_up_outs
                    .pop()
                    .expect("grouped expert Gate/Up returns 2 tensors per expert");
                let gate = gate_up_outs
                    .pop()
                    .expect("grouped expert Gate/Up returns 2 tensors per expert");
                pairs.push((gate, up));
            }
            pairs.reverse();

            let row_bytes = (hidden_size * std::mem::size_of::<f32>()) as u64;
            peak_gather_scatter_bytes = peak_gather_scatter_bytes.max(row_bytes);

            let mut gated_list = Vec::with_capacity(plan.active_batches.len());
            let t_swiglu = Instant::now();
            for (batch, (gate, up)) in plan.active_batches.iter().zip(pairs) {
                if let Some(obs) = expert_observer.as_deref_mut() {
                    obs(layer_idx, batch.expert_id, "gate", &gate);
                    obs(layer_idx, batch.expert_id, "up", &up);
                }
                let gated = self.backend.swiglu(&gate, &up)?;
                if let Some(obs) = expert_observer.as_deref_mut() {
                    obs(layer_idx, batch.expert_id, "swiglu", &gated);
                }
                gated_list.push(gated);
            }
            let down_ops: Vec<BatchLinearOp<'_, B::Tensor, B::Weight>> = plan
                .active_batches
                .iter()
                .zip(gated_list.iter())
                .map(|(batch, gated)| {
                    BatchLinearOp::new(gated, &experts[batch.expert_id].down, None)
                })
                .collect();
            let down_outs = self.backend.linear_batch(&down_ops)?;
            expert_compute_ns =
                expert_compute_ns.saturating_add(t_swiglu.elapsed().as_nanos() as u64);

            for (batch, exp_out) in plan.active_batches.iter().zip(down_outs) {
                if let Some(obs) = expert_observer.as_deref_mut() {
                    obs(layer_idx, batch.expert_id, "down", &exp_out);
                }
                let t_agg = Instant::now();
                self.backend.scatter_add_weighted_rows(
                    &mut moe_accum,
                    &exp_out,
                    &batch.token_indices,
                    &batch.weights,
                )?;
                expert_aggregation_ns =
                    expert_aggregation_ns.saturating_add(t_agg.elapsed().as_nanos() as u64);
            }
        } else if group_moe_tokens && plan.active_batches.len() > 1 {
            // Concurrent expert-grouped prefill across active experts using
            // cost-weighted batch linear scheduling, preserving strictly
            // ascending `expert_id` output aggregation.
            let mut exp_inputs = Vec::with_capacity(plan.active_batches.len());
            let mut total_batch_io = 0u64;
            for batch in &plan.active_batches {
                expert_param_bytes =
                    expert_param_bytes.saturating_add(experts[batch.expert_id].byte_len);
                let t_disp = Instant::now();
                let exp_input = self.backend.gather_rows(normed, &batch.token_indices)?;
                token_dispatch_ns =
                    token_dispatch_ns.saturating_add(t_disp.elapsed().as_nanos() as u64);
                total_batch_io = total_batch_io.saturating_add(
                    (batch.token_indices.len() * hidden_size * std::mem::size_of::<f32>() * 2)
                        as u64,
                );
                exp_inputs.push(exp_input);
            }
            peak_gather_scatter_bytes = peak_gather_scatter_bytes.max(total_batch_io);

            let t_comp = Instant::now();
            let mut gu_ops = Vec::with_capacity(plan.active_batches.len() * 2);
            for (batch, inp) in plan.active_batches.iter().zip(exp_inputs.iter()) {
                let exp = &experts[batch.expert_id];
                gu_ops.push(BatchLinearOp::new(inp, &exp.gate, None));
                gu_ops.push(BatchLinearOp::new(inp, &exp.up, None));
            }
            let gu_outs = self.backend.linear_batch(&gu_ops)?;
            drop(exp_inputs);

            let mut gated_list = Vec::with_capacity(plan.active_batches.len());
            let mut gu_iter = gu_outs.into_iter();
            for batch in &plan.active_batches {
                let gate = gu_iter.next().expect("batch gate output");
                let up = gu_iter.next().expect("batch up output");
                if let Some(obs) = expert_observer.as_deref_mut() {
                    obs(layer_idx, batch.expert_id, "gate", &gate);
                    obs(layer_idx, batch.expert_id, "up", &up);
                }
                let gated = self.backend.swiglu(&gate, &up)?;
                if let Some(obs) = expert_observer.as_deref_mut() {
                    obs(layer_idx, batch.expert_id, "swiglu", &gated);
                }
                gated_list.push(gated);
            }
            let down_ops: Vec<BatchLinearOp<'_, B::Tensor, B::Weight>> = plan
                .active_batches
                .iter()
                .zip(gated_list.iter())
                .map(|(batch, gated)| {
                    BatchLinearOp::new(gated, &experts[batch.expert_id].down, None)
                })
                .collect();
            let down_outs = self.backend.linear_batch(&down_ops)?;
            expert_compute_ns =
                expert_compute_ns.saturating_add(t_comp.elapsed().as_nanos() as u64);

            for (batch, exp_out) in plan.active_batches.iter().zip(down_outs) {
                if let Some(obs) = expert_observer.as_deref_mut() {
                    obs(layer_idx, batch.expert_id, "down", &exp_out);
                }
                let t_agg = Instant::now();
                self.backend.scatter_add_weighted_rows(
                    &mut moe_accum,
                    &exp_out,
                    &batch.token_indices,
                    &batch.weights,
                )?;
                expert_aggregation_ns =
                    expert_aggregation_ns.saturating_add(t_agg.elapsed().as_nanos() as u64);
            }
        } else if group_moe_tokens {
            // Expert-grouped prefill (and single-expert fallback): run each
            // active expert once on its contiguous gathered token batch in
            // strictly ascending `expert_id` order; skip all unused experts.
            for batch in &plan.active_batches {
                let exp = &experts[batch.expert_id];
                expert_param_bytes = expert_param_bytes.saturating_add(exp.byte_len);

                let t_disp = Instant::now();
                let exp_input = self.backend.gather_rows(normed, &batch.token_indices)?;
                token_dispatch_ns =
                    token_dispatch_ns.saturating_add(t_disp.elapsed().as_nanos() as u64);
                let batch_io_bytes =
                    (batch.token_indices.len() * hidden_size * std::mem::size_of::<f32>() * 2)
                        as u64;
                peak_gather_scatter_bytes = peak_gather_scatter_bytes.max(batch_io_bytes);

                let t_comp = Instant::now();
                let exp_out = self.execute_expert_ffn_weights(
                    layer_idx,
                    batch.expert_id,
                    &exp_input,
                    &exp.gate,
                    &exp.up,
                    &exp.down,
                    expert_observer,
                )?;
                expert_compute_ns =
                    expert_compute_ns.saturating_add(t_comp.elapsed().as_nanos() as u64);
                drop(exp_input);

                let t_agg = Instant::now();
                self.backend.scatter_add_weighted_rows(
                    &mut moe_accum,
                    &exp_out,
                    &batch.token_indices,
                    &batch.weights,
                )?;
                expert_aggregation_ns =
                    expert_aggregation_ns.saturating_add(t_agg.elapsed().as_nanos() as u64);
            }
        } else {
            // Un-grouped per-token scalar/baseline reference mode (used to
            // compare per-token vs expert-grouped prefill under identical routes).
            let row_io_bytes = (hidden_size * std::mem::size_of::<f32>() * 2) as u64;
            peak_gather_scatter_bytes = peak_gather_scatter_bytes.max(row_io_bytes);
            let mut tok_pairs: Vec<(usize, f32)> = Vec::with_capacity(plan.experts_per_token);
            for tok in 0..seq_len {
                tok_pairs.clear();
                for (&eid, &w) in plan.selected_experts[tok]
                    .iter()
                    .zip(plan.selected_weights[tok].iter())
                {
                    tok_pairs.push((eid, w));
                }
                tok_pairs.sort_unstable_by_key(|&(eid, _)| eid);
                let t_disp = Instant::now();
                let tok_input = self.backend.gather_rows(normed, &[tok])?;
                token_dispatch_ns =
                    token_dispatch_ns.saturating_add(t_disp.elapsed().as_nanos() as u64);
                for &(eid, w) in &tok_pairs {
                    let exp = &experts[eid];
                    expert_param_bytes = expert_param_bytes.saturating_add(exp.byte_len);
                    let t_comp = Instant::now();
                    let exp_out = self.execute_expert_ffn_weights(
                        layer_idx,
                        eid,
                        &tok_input,
                        &exp.gate,
                        &exp.up,
                        &exp.down,
                        expert_observer,
                    )?;
                    expert_compute_ns =
                        expert_compute_ns.saturating_add(t_comp.elapsed().as_nanos() as u64);
                    let t_agg = Instant::now();
                    self.backend.scatter_add_weighted_rows(
                        &mut moe_accum,
                        &exp_out,
                        &[tok],
                        &[w],
                    )?;
                    expert_aggregation_ns =
                        expert_aggregation_ns.saturating_add(t_agg.elapsed().as_nanos() as u64);
                }
            }
        }

        if let Some(tracker) = &self.moe_tracker {
            tracker.record_layer(
                layer_idx,
                &plan,
                expert_param_bytes,
                router_projection_ns,
                topk_selection_ns,
                token_dispatch_ns,
                expert_compute_ns,
                expert_aggregation_ns,
                routing_buf_bytes,
                peak_gather_scatter_bytes,
                accum_bytes,
            );
        }
        observe(Some(layer_idx), "moe_output", &moe_accum);
        Ok(moe_accum)
    }

    /// Acquire and execute one selected MoE expert under `mgr`, automatically
    /// falling back from full-expert (`[gate, up, down]`) -> grouped `[gate, up]`
    /// and `down` -> sequential `gate` / `up` / `down` when operating under tight
    /// memory budgets.
    #[allow(clippy::too_many_arguments)]
    fn execute_managed_single_expert(
        &self,
        mgr: &Arc<WeightResidencyManager<B>>,
        layer_idx: usize,
        exp_roles: &ExpertRoleOwners,
        exp_input: &B::Tensor,
        dynamic_budget: u64,
        full_layer_mode: bool,
        expert_observer: &mut Option<&mut ExpertTensorObserver<'_, B::Tensor>>,
    ) -> Result<(B::Tensor, u64)> {
        if full_layer_mode || exp_roles.unique_bytes <= dynamic_budget {
            let exp_lease = mgr.acquire_owners(&exp_roles.unique_owners, &self.backend)?;
            let gate_w = exp_lease
                .get(exp_roles.gate)
                .expect("leased expert gate weight");
            let up_w = exp_lease
                .get(exp_roles.up)
                .expect("leased expert up weight");
            let down_w = exp_lease
                .get(exp_roles.down)
                .expect("leased expert down weight");
            let t_comp = Instant::now();
            let out = self.execute_expert_ffn_weights(
                layer_idx,
                exp_roles.expert_index,
                exp_input,
                gate_w,
                up_w,
                down_w,
                expert_observer,
            )?;
            let comp_ns = t_comp.elapsed().as_nanos() as u64;
            drop(exp_lease);
            return Ok((out, comp_ns));
        }

        // Tight-budget fallback: split [gate, up] and [down] (or all three
        // individually) while releasing each lease before acquiring the next.
        let mut comp_ns = 0u64;
        let (gate, up) = if exp_roles.gate_up_group_bytes <= dynamic_budget {
            let gu_lease = mgr.acquire_owners(&[exp_roles.gate, exp_roles.up], &self.backend)?;
            let wg = gu_lease
                .get(exp_roles.gate)
                .expect("leased expert gate weight");
            let wu = gu_lease.get(exp_roles.up).expect("leased expert up weight");
            let t_c = Instant::now();
            let mut gu = self.backend.linear_grouped(
                exp_input,
                &[
                    LinearProjection::new(wg, None),
                    LinearProjection::new(wu, None),
                ],
            )?;
            comp_ns = comp_ns.saturating_add(t_c.elapsed().as_nanos() as u64);
            let up = gu.pop().expect("2 grouped expert Gate/Up projections");
            let gate = gu.pop().expect("2 grouped expert Gate/Up projections");
            drop(gu_lease);
            (gate, up)
        } else {
            let gate = {
                let l = mgr.acquire_owner(exp_roles.gate, &self.backend)?;
                let t_c = Instant::now();
                let g = self.backend.linear(exp_input, l.weight(), None)?;
                comp_ns = comp_ns.saturating_add(t_c.elapsed().as_nanos() as u64);
                g
            };
            let up = {
                let l = mgr.acquire_owner(exp_roles.up, &self.backend)?;
                let t_c = Instant::now();
                let u = self.backend.linear(exp_input, l.weight(), None)?;
                comp_ns = comp_ns.saturating_add(t_c.elapsed().as_nanos() as u64);
                u
            };
            (gate, up)
        };
        if let Some(obs) = expert_observer.as_deref_mut() {
            obs(layer_idx, exp_roles.expert_index, "gate", &gate);
            obs(layer_idx, exp_roles.expert_index, "up", &up);
        }
        let t_s = Instant::now();
        let gated = self.backend.swiglu(&gate, &up)?;
        comp_ns = comp_ns.saturating_add(t_s.elapsed().as_nanos() as u64);
        drop(gate);
        drop(up);
        if let Some(obs) = expert_observer.as_deref_mut() {
            obs(layer_idx, exp_roles.expert_index, "swiglu", &gated);
        }
        let exp_out = {
            let d_lease = mgr.acquire_owner(exp_roles.down, &self.backend)?;
            let t_d = Instant::now();
            let o = self.backend.linear(&gated, d_lease.weight(), None)?;
            comp_ns = comp_ns.saturating_add(t_d.elapsed().as_nanos() as u64);
            o
        };
        if let Some(obs) = expert_observer.as_deref_mut() {
            obs(layer_idx, exp_roles.expert_index, "down", &exp_out);
        }
        Ok((exp_out, comp_ns))
    }

    /// Execute selective MoE expert dispatch under `WeightResidencyManager`,
    /// acquiring ONLY selected experts (never unselected experts), scheduling
    /// known next-expert and next-layer shared prefetches, and preserving
    /// deterministic ascending-`expert_id` weighted aggregation.
    #[allow(clippy::too_many_arguments)]
    fn execute_managed_moe_experts(
        &self,
        mgr: &Arc<WeightResidencyManager<B>>,
        layer_idx: usize,
        seq_len: usize,
        normed: &B::Tensor,
        router_logits: Vec<f32>,
        router_projection_ns: u64,
        experts: &[ExpertRoleOwners],
        dynamic_budget: u64,
        full_layer_mode: bool,
        group_moe_tokens: bool,
        observe: &mut impl FnMut(Option<usize>, &'static str, &B::Tensor),
        routing_observer: &mut Option<&mut dyn FnMut(LayerRoutingTrace)>,
        expert_observer: &mut Option<&mut ExpertTensorObserver<'_, B::Tensor>>,
    ) -> Result<B::Tensor> {
        let moe_cfg = self.config.moe().ok_or_else(|| {
            ModelError::InvalidModel("MoE layer plan loaded without MoeConfig".into())
        })?;
        let hidden_size = self.config.hidden_size;

        let t_topk = Instant::now();
        let capture_probs = routing_observer.is_some();
        let (plan, probs_opt) =
            compute_routing_plan(&router_logits, seq_len, moe_cfg, capture_probs)?;
        let topk_selection_ns = t_topk.elapsed().as_nanos() as u64;

        if let Some(obs) = routing_observer.as_deref_mut() {
            obs(LayerRoutingTrace {
                layer_index: layer_idx,
                num_tokens: seq_len,
                expert_count: plan.expert_count,
                experts_per_token: plan.experts_per_token,
                router_logits,
                routing_probs: probs_opt.unwrap_or_default(),
                selected_experts: plan.selected_experts.clone(),
                selected_weights: plan.selected_weights.clone(),
                weight_sums: plan.weight_sums.clone(),
                expert_token_counts: plan.expert_token_counts.clone(),
            });
        }

        let mut moe_accum = self.backend.zeros(vec![seq_len, hidden_size])?;
        let accum_bytes = (seq_len * hidden_size * std::mem::size_of::<f32>()) as u64;
        let routing_buf_bytes = plan.buffer_bytes();
        let mut token_dispatch_ns = 0u64;
        let mut expert_compute_ns = 0u64;
        let mut expert_aggregation_ns = 0u64;
        let mut peak_gather_scatter_bytes = 0u64;
        let mut expert_param_bytes = 0u64;

        // Single-token decode fast path: if ALL selected experts are already
        // resident in the residency cache (zero new budget bytes needed), lock
        // them together and dispatch their Gate/Up projections in one grouped call.
        let can_group_cached_decode = seq_len == 1
            && plan.active_batches.len() > 1
            && plan.active_batches.iter().all(|b| {
                experts[b.expert_id]
                    .unique_owners
                    .iter()
                    .all(|&id| mgr.is_owner_resident(id))
            });

        if can_group_cached_decode {
            if full_layer_mode {
                mgr.schedule_next_stage_prefetch(ExecutionStage::Layer(layer_idx));
            }
            let mut all_owner_ids = Vec::with_capacity(plan.active_batches.len() * 3);
            for batch in &plan.active_batches {
                let er = &experts[batch.expert_id];
                expert_param_bytes = expert_param_bytes.saturating_add(er.unique_bytes);
                all_owner_ids.extend_from_slice(&er.unique_owners);
            }
            let group_lease = mgr.acquire_owners(&all_owner_ids, &self.backend)?;
            let mut projs = Vec::with_capacity(plan.active_batches.len() * 2);
            for batch in &plan.active_batches {
                let er = &experts[batch.expert_id];
                projs.push(LinearProjection::new(
                    group_lease.get(er.gate).expect("leased cached expert gate"),
                    None,
                ));
                projs.push(LinearProjection::new(
                    group_lease.get(er.up).expect("leased cached expert up"),
                    None,
                ));
            }
            let t_comp = Instant::now();
            let mut gate_up_outs = self.backend.linear_grouped(normed, &projs)?;
            expert_compute_ns =
                expert_compute_ns.saturating_add(t_comp.elapsed().as_nanos() as u64);

            let mut pairs = Vec::with_capacity(plan.active_batches.len());
            for _ in 0..plan.active_batches.len() {
                let up = gate_up_outs.pop().expect("2 grouped expert outputs");
                let gate = gate_up_outs.pop().expect("2 grouped expert outputs");
                pairs.push((gate, up));
            }
            pairs.reverse();
            peak_gather_scatter_bytes =
                peak_gather_scatter_bytes.max((hidden_size * std::mem::size_of::<f32>()) as u64);

            let mut gated_list = Vec::with_capacity(plan.active_batches.len());
            let t_c = Instant::now();
            for (batch, (gate, up)) in plan.active_batches.iter().zip(pairs) {
                if let Some(obs) = expert_observer.as_deref_mut() {
                    obs(layer_idx, batch.expert_id, "gate", &gate);
                    obs(layer_idx, batch.expert_id, "up", &up);
                }
                let gated = self.backend.swiglu(&gate, &up)?;
                if let Some(obs) = expert_observer.as_deref_mut() {
                    obs(layer_idx, batch.expert_id, "swiglu", &gated);
                }
                gated_list.push(gated);
            }
            let down_ops: Vec<BatchLinearOp<'_, B::Tensor, B::Weight>> = plan
                .active_batches
                .iter()
                .zip(gated_list.iter())
                .map(|(batch, gated)| {
                    let er = &experts[batch.expert_id];
                    let down_w = group_lease.get(er.down).expect("leased cached expert down");
                    BatchLinearOp::new(gated, down_w, None)
                })
                .collect();
            let down_outs = self.backend.linear_batch(&down_ops)?;
            expert_compute_ns = expert_compute_ns.saturating_add(t_c.elapsed().as_nanos() as u64);

            for (batch, exp_out) in plan.active_batches.iter().zip(down_outs) {
                if let Some(obs) = expert_observer.as_deref_mut() {
                    obs(layer_idx, batch.expert_id, "down", &exp_out);
                }
                let t_agg = Instant::now();
                self.backend.scatter_add_weighted_rows(
                    &mut moe_accum,
                    &exp_out,
                    &batch.token_indices,
                    &batch.weights,
                )?;
                expert_aggregation_ns =
                    expert_aggregation_ns.saturating_add(t_agg.elapsed().as_nanos() as u64);
            }
            drop(group_lease);
        } else if group_moe_tokens {
            let batch_count = plan.active_batches.len();
            let mut batch_pos = 0usize;
            while batch_pos < batch_count {
                // Budget-aware wave formation: pack consecutive selected experts
                // into a concurrent execution wave ONLY when their combined weight
                // footprint fits cleanly within the remaining dynamic residency
                // budget (and cap wave width to 4 experts to bound activation memory).
                // Automatically falls back to bounded single-expert sequential
                // acquisition whenever concurrent acquisition would exceed budget.
                let mut wave_end = batch_pos + 1;
                if full_layer_mode && seq_len > 1 && batch_pos + 1 < batch_count {
                    // Preserve half of dynamic_budget as headroom for in-flight
                    // prefetch / temporary I/O buffers when acquiring non-resident
                    // experts concurrently; already-resident experts need zero new
                    // budget bytes.
                    let all_already_resident = |er: &ExpertRoleOwners| {
                        er.unique_owners.iter().all(|&id| mgr.is_owner_resident(id))
                    };
                    let wave_cap = dynamic_budget / 2;
                    let first_er = &experts[plan.active_batches[batch_pos].expert_id];
                    let mut wave_bytes = if all_already_resident(first_er) {
                        0
                    } else {
                        first_er.unique_bytes
                    };
                    let mut wave_total_bytes = first_er.unique_bytes;
                    while wave_end < batch_count && (wave_end - batch_pos) < 4 {
                        let next_er = &experts[plan.active_batches[wave_end].expert_id];
                        let next_new = if all_already_resident(next_er) {
                            0
                        } else {
                            next_er.unique_bytes
                        };
                        if wave_total_bytes.saturating_add(next_er.unique_bytes) <= dynamic_budget
                            && wave_bytes.saturating_add(next_new) <= wave_cap
                        {
                            wave_bytes = wave_bytes.saturating_add(next_new);
                            wave_total_bytes =
                                wave_total_bytes.saturating_add(next_er.unique_bytes);
                            wave_end += 1;
                        } else {
                            break;
                        }
                    }
                }

                if wave_end - batch_pos >= 2 {
                    let wave = &plan.active_batches[batch_pos..wave_end];
                    let mut wave_owners = Vec::with_capacity(wave.len() * 3);
                    let mut wave_inputs = Vec::with_capacity(wave.len());
                    let mut wave_io_bytes = 0u64;
                    for b in wave {
                        let er = &experts[b.expert_id];
                        expert_param_bytes = expert_param_bytes.saturating_add(er.unique_bytes);
                        wave_owners.extend_from_slice(&er.unique_owners);
                        let t_disp = Instant::now();
                        let inp = self.backend.gather_rows(normed, &b.token_indices)?;
                        token_dispatch_ns =
                            token_dispatch_ns.saturating_add(t_disp.elapsed().as_nanos() as u64);
                        wave_io_bytes = wave_io_bytes.saturating_add(
                            (b.token_indices.len() * hidden_size * std::mem::size_of::<f32>() * 2)
                                as u64,
                        );
                        wave_inputs.push(inp);
                    }
                    peak_gather_scatter_bytes = peak_gather_scatter_bytes.max(wave_io_bytes);

                    let wave_lease = mgr.acquire_owners(&wave_owners, &self.backend)?;
                    if wave_end < batch_count {
                        let next_exp = &experts[plan.active_batches[wave_end].expert_id];
                        mgr.schedule_prefetch(next_exp.unique_owners.clone());
                    } else {
                        mgr.schedule_next_stage_prefetch(ExecutionStage::Layer(layer_idx));
                    }

                    let t_comp = Instant::now();
                    let mut gu_ops = Vec::with_capacity(wave.len() * 2);
                    for (b, inp) in wave.iter().zip(wave_inputs.iter()) {
                        let er = &experts[b.expert_id];
                        gu_ops.push(BatchLinearOp::new(
                            inp,
                            wave_lease.get(er.gate).expect("leased wave expert gate"),
                            None,
                        ));
                        gu_ops.push(BatchLinearOp::new(
                            inp,
                            wave_lease.get(er.up).expect("leased wave expert up"),
                            None,
                        ));
                    }
                    let gu_outs = self.backend.linear_batch(&gu_ops)?;
                    drop(wave_inputs);

                    let mut gated_list = Vec::with_capacity(wave.len());
                    let mut gu_iter = gu_outs.into_iter();
                    for b in wave {
                        let gate = gu_iter.next().expect("wave gate output");
                        let up = gu_iter.next().expect("wave up output");
                        if let Some(obs) = expert_observer.as_deref_mut() {
                            obs(layer_idx, b.expert_id, "gate", &gate);
                            obs(layer_idx, b.expert_id, "up", &up);
                        }
                        let gated = self.backend.swiglu(&gate, &up)?;
                        if let Some(obs) = expert_observer.as_deref_mut() {
                            obs(layer_idx, b.expert_id, "swiglu", &gated);
                        }
                        gated_list.push(gated);
                    }
                    let down_ops: Vec<BatchLinearOp<'_, B::Tensor, B::Weight>> = wave
                        .iter()
                        .zip(gated_list.iter())
                        .map(|(b, gated)| {
                            let er = &experts[b.expert_id];
                            BatchLinearOp::new(
                                gated,
                                wave_lease.get(er.down).expect("leased wave expert down"),
                                None,
                            )
                        })
                        .collect();
                    let down_outs = self.backend.linear_batch(&down_ops)?;
                    expert_compute_ns =
                        expert_compute_ns.saturating_add(t_comp.elapsed().as_nanos() as u64);
                    drop(wave_lease);

                    for (b, exp_out) in wave.iter().zip(down_outs) {
                        if let Some(obs) = expert_observer.as_deref_mut() {
                            obs(layer_idx, b.expert_id, "down", &exp_out);
                        }
                        let t_agg = Instant::now();
                        self.backend.scatter_add_weighted_rows(
                            &mut moe_accum,
                            &exp_out,
                            &b.token_indices,
                            &b.weights,
                        )?;
                        expert_aggregation_ns =
                            expert_aggregation_ns.saturating_add(t_agg.elapsed().as_nanos() as u64);
                    }
                    batch_pos = wave_end;
                    continue;
                }

                let batch = &plan.active_batches[batch_pos];
                let exp_roles = &experts[batch.expert_id];
                expert_param_bytes = expert_param_bytes.saturating_add(exp_roles.unique_bytes);

                // Overlap I/O ONLY for known upcoming work: next selected expert
                // in this layer, or next layer's shared weights + router on the
                // final active expert (NEVER speculatively loading unselected experts).
                if full_layer_mode {
                    if batch_pos + 1 < batch_count {
                        let next_exp = &experts[plan.active_batches[batch_pos + 1].expert_id];
                        mgr.schedule_prefetch(next_exp.unique_owners.clone());
                    } else {
                        mgr.schedule_next_stage_prefetch(ExecutionStage::Layer(layer_idx));
                    }
                }

                let t_disp = Instant::now();
                let exp_input = self.backend.gather_rows(normed, &batch.token_indices)?;
                token_dispatch_ns =
                    token_dispatch_ns.saturating_add(t_disp.elapsed().as_nanos() as u64);
                let batch_io_bytes =
                    (batch.token_indices.len() * hidden_size * std::mem::size_of::<f32>() * 2)
                        as u64;
                peak_gather_scatter_bytes = peak_gather_scatter_bytes.max(batch_io_bytes);

                let (exp_out, comp_ns) = self.execute_managed_single_expert(
                    mgr,
                    layer_idx,
                    exp_roles,
                    &exp_input,
                    dynamic_budget,
                    full_layer_mode,
                    expert_observer,
                )?;
                expert_compute_ns = expert_compute_ns.saturating_add(comp_ns);
                drop(exp_input);

                let t_agg = Instant::now();
                self.backend.scatter_add_weighted_rows(
                    &mut moe_accum,
                    &exp_out,
                    &batch.token_indices,
                    &batch.weights,
                )?;
                expert_aggregation_ns =
                    expert_aggregation_ns.saturating_add(t_agg.elapsed().as_nanos() as u64);
                batch_pos += 1;
            }
        } else {
            // Un-grouped per-token execution for Workload E baseline comparisons.
            let row_io_bytes = (hidden_size * std::mem::size_of::<f32>() * 2) as u64;
            peak_gather_scatter_bytes = peak_gather_scatter_bytes.max(row_io_bytes);
            let mut tok_pairs: Vec<(usize, f32)> = Vec::with_capacity(plan.experts_per_token);
            for tok in 0..seq_len {
                tok_pairs.clear();
                for (&eid, &w) in plan.selected_experts[tok]
                    .iter()
                    .zip(plan.selected_weights[tok].iter())
                {
                    tok_pairs.push((eid, w));
                }
                tok_pairs.sort_unstable_by_key(|&(eid, _)| eid);
                let t_disp = Instant::now();
                let tok_input = self.backend.gather_rows(normed, &[tok])?;
                token_dispatch_ns =
                    token_dispatch_ns.saturating_add(t_disp.elapsed().as_nanos() as u64);
                for &(eid, w) in &tok_pairs {
                    let exp_roles = &experts[eid];
                    expert_param_bytes = expert_param_bytes.saturating_add(exp_roles.unique_bytes);
                    let (exp_out, comp_ns) = self.execute_managed_single_expert(
                        mgr,
                        layer_idx,
                        exp_roles,
                        &tok_input,
                        dynamic_budget,
                        full_layer_mode,
                        expert_observer,
                    )?;
                    expert_compute_ns = expert_compute_ns.saturating_add(comp_ns);
                    let t_agg = Instant::now();
                    self.backend.scatter_add_weighted_rows(
                        &mut moe_accum,
                        &exp_out,
                        &[tok],
                        &[w],
                    )?;
                    expert_aggregation_ns =
                        expert_aggregation_ns.saturating_add(t_agg.elapsed().as_nanos() as u64);
                }
            }
            if full_layer_mode {
                mgr.schedule_next_stage_prefetch(ExecutionStage::Layer(layer_idx));
            }
        }

        if let Some(tracker) = &self.moe_tracker {
            tracker.record_layer(
                layer_idx,
                &plan,
                expert_param_bytes,
                router_projection_ns,
                topk_selection_ns,
                token_dispatch_ns,
                expert_compute_ns,
                expert_aggregation_ns,
                routing_buf_bytes,
                peak_gather_scatter_bytes,
                accum_bytes,
            );
        }
        observe(Some(layer_idx), "moe_output", &moe_accum);
        Ok(moe_accum)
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
        group_moe_tokens: bool,
        mut observe: impl FnMut(Option<usize>, &'static str, &B::Tensor),
        routing_observer: &mut Option<&mut dyn FnMut(LayerRoutingTrace)>,
        expert_observer: &mut Option<&mut ExpertTensorObserver<'_, B::Tensor>>,
    ) -> Result<B::Tensor> {
        let q_heads = self.config.query_heads;
        let kv_heads = self.config.kv_heads;
        let head_dim = self.config.head_dim;
        let q_width = self.config.query_width();
        let eps = self.config.rms_norm_eps;
        let theta = self.config.rope_theta;
        let attn_scale = (head_dim as f32).powf(-0.5);

        let normed = self.backend.rms_norm(&hidden, w.attention_norm, eps)?;
        observe(Some(layer_idx), "input_norm", &normed);

        let mut qkv = self.backend.linear_grouped(
            &normed,
            &[
                LinearProjection::new(w.attn_q, w.attn_q_bias),
                LinearProjection::new(w.attn_k, w.attn_k_bias),
                LinearProjection::new(w.attn_v, w.attn_v_bias),
            ],
        )?;
        let v_lin = qkv
            .pop()
            .expect("3 grouped Q/K/V projections return 3 tensors");
        let k_lin = qkv
            .pop()
            .expect("3 grouped Q/K/V projections return 3 tensors");
        let q_lin = qkv
            .pop()
            .expect("3 grouped Q/K/V projections return 3 tensors");

        let v = self
            .backend
            .reshape(&v_lin, vec![seq_len, kv_heads, head_dim])?;
        let (mut q, mut k) = match self.config.qk_norm {
            QkNormKind::None => {
                let q = self
                    .backend
                    .reshape(&q_lin, vec![seq_len, q_heads, head_dim])?;
                let k = self
                    .backend
                    .reshape(&k_lin, vec![seq_len, kv_heads, head_dim])?;
                observe(Some(layer_idx), "query_projection", &q);
                observe(Some(layer_idx), "key_projection", &k);
                observe(Some(layer_idx), "value_projection", &v);
                (q, k)
            }
            QkNormKind::PerHeadRmsBeforeRope => {
                let mut q = self
                    .backend
                    .reshape(&q_lin, vec![seq_len, q_heads, head_dim])?;
                let mut k = self
                    .backend
                    .reshape(&k_lin, vec![seq_len, kv_heads, head_dim])?;
                observe(Some(layer_idx), "query_projection", &q);
                observe(Some(layer_idx), "key_projection", &k);
                observe(Some(layer_idx), "value_projection", &v);
                if let (Some(q_norm), Some(k_norm)) = (w.attn_q_norm, w.attn_k_norm) {
                    q = self.backend.rms_norm(&q, q_norm, eps)?;
                    k = self.backend.rms_norm(&k, k_norm, eps)?;
                    observe(Some(layer_idx), "query_norm", &q);
                    observe(Some(layer_idx), "key_norm", &k);
                }
                (q, k)
            }
            QkNormKind::FullProjectionRmsBeforeRope => {
                let q_proj_view = self
                    .backend
                    .reshape(&q_lin, vec![seq_len, q_heads, head_dim])?;
                let k_proj_view = self
                    .backend
                    .reshape(&k_lin, vec![seq_len, kv_heads, head_dim])?;
                observe(Some(layer_idx), "query_projection", &q_proj_view);
                observe(Some(layer_idx), "key_projection", &k_proj_view);
                observe(Some(layer_idx), "value_projection", &v);
                drop(q_proj_view);
                drop(k_proj_view);
                let q_norm = w
                    .attn_q_norm
                    .expect("validated full-projection query_norm weight");
                let k_norm = w
                    .attn_k_norm
                    .expect("validated full-projection key_norm weight");
                let q_normed = self.backend.rms_norm(&q_lin, q_norm, eps)?;
                let k_normed = self.backend.rms_norm(&k_lin, k_norm, eps)?;
                let q = self
                    .backend
                    .reshape(&q_normed, vec![seq_len, q_heads, head_dim])?;
                let k = self
                    .backend
                    .reshape(&k_normed, vec![seq_len, kv_heads, head_dim])?;
                observe(Some(layer_idx), "query_norm", &q);
                observe(Some(layer_idx), "key_norm", &k);
                (q, k)
            }
        };

        // Apply split-half RoPE at the exact absolute position before caching K.
        q = self.backend.rope_split_half(&q, theta, start_pos)?;
        k = self.backend.rope_split_half(&k, theta, start_pos)?;
        observe(Some(layer_idx), "query_rope", &q);
        observe(Some(layer_idx), "key_rope", &k);

        let attn = match cache {
            Some(kv) => self
                .backend
                .cached_causal_gqa(kv, layer_idx, &q, &k, &v, start_pos, attn_scale)?,
            None => self.backend.causal_gqa(&q, &k, &v, attn_scale)?,
        };
        let attn = self.backend.reshape(&attn, vec![seq_len, q_width])?;
        observe(Some(layer_idx), "attention", &attn);
        let attn_out = self.backend.linear(&attn, w.attn_o, None)?;
        observe(Some(layer_idx), "attention_projection", &attn_out);
        let hidden = self.backend.add(&hidden, &attn_out)?;
        observe(Some(layer_idx), "attention_residual", &hidden);

        let normed = self.backend.rms_norm(&hidden, w.ffn_norm, eps)?;
        observe(Some(layer_idx), "ffn_norm", &normed);

        let ffn_out = match &w.ffn {
            LayerFfnRefs::Dense {
                ffn_gate,
                ffn_up,
                ffn_down,
            } => {
                let mut gate_up = self.backend.linear_grouped(
                    &normed,
                    &[
                        LinearProjection::new(ffn_gate, None),
                        LinearProjection::new(ffn_up, None),
                    ],
                )?;
                let up = gate_up
                    .pop()
                    .expect("2 grouped Gate/Up projections return 2 tensors");
                let gate = gate_up
                    .pop()
                    .expect("2 grouped Gate/Up projections return 2 tensors");
                observe(Some(layer_idx), "gate", &gate);
                observe(Some(layer_idx), "up", &up);
                let gated = self.backend.swiglu(&gate, &up)?;
                observe(Some(layer_idx), "swiglu", &gated);
                let mlp_out = self.backend.linear(&gated, ffn_down, None)?;
                observe(Some(layer_idx), "down", &mlp_out);
                mlp_out
            }
            LayerFfnRefs::Moe { router, experts } => self.execute_moe_ffn_resident(
                layer_idx,
                seq_len,
                &normed,
                router,
                experts,
                group_moe_tokens,
                &mut observe,
                routing_observer,
                expert_observer,
            )?,
        };
        let hidden = self.backend.add(&hidden, &ffn_out)?;
        observe(Some(layer_idx), "output", &hidden);
        Ok(hidden)
    }

    /// Operator-group streaming execution for tight budgets smaller than one
    /// complete transformer layer (or MoE stage). Uses grouped `Q/K/V` and
    /// `Gate/Up` when the combined group fits within the remaining dynamic
    /// budget, and automatically selects the mathematically equivalent
    /// sequential fallback otherwise.
    #[allow(clippy::too_many_arguments)]
    fn execute_layer_operator_streaming(
        &self,
        mgr: &Arc<WeightResidencyManager<B>>,
        layer: &LayerRoleOwners,
        seq_len: usize,
        start_pos: usize,
        hidden: B::Tensor,
        cache: Option<&mut B::KvCache>,
        group_moe_tokens: bool,
        mut observe: impl FnMut(Option<usize>, &'static str, &B::Tensor),
        routing_observer: &mut Option<&mut dyn FnMut(LayerRoutingTrace)>,
        expert_observer: &mut Option<&mut ExpertTensorObserver<'_, B::Tensor>>,
    ) -> Result<B::Tensor> {
        let layer_idx = layer.layer_index;
        let q_heads = self.config.query_heads;
        let kv_heads = self.config.kv_heads;
        let head_dim = self.config.head_dim;
        let q_width = self.config.query_width();
        let eps = self.config.rms_norm_eps;
        let theta = self.config.rope_theta;
        let attn_scale = (head_dim as f32).powf(-0.5);
        let dynamic_budget = mgr
            .configured_budget_bytes()
            .saturating_sub(mgr.stats().permanently_resident_bytes);

        let normed = {
            let norm_lease = mgr.acquire_owner(layer.attention_norm, &self.backend)?;
            self.backend.rms_norm(&hidden, norm_lease.weight(), eps)?
        };
        observe(Some(layer_idx), "input_norm", &normed);

        let (q_lin, k_lin, v_lin) = if layer.qkv_group_bytes <= dynamic_budget {
            let mut qkv_owner_ids = vec![layer.attn_q, layer.attn_k, layer.attn_v];
            for id in [layer.attn_q_bias, layer.attn_k_bias, layer.attn_v_bias]
                .into_iter()
                .flatten()
            {
                qkv_owner_ids.push(id);
            }
            let group = mgr.acquire_owners(&qkv_owner_ids, &self.backend)?;
            let wq = group.get(layer.attn_q).expect("leased attn_q");
            let wk = group.get(layer.attn_k).expect("leased attn_k");
            let wv = group.get(layer.attn_v).expect("leased attn_v");
            let bq = layer
                .attn_q_bias
                .map(|id| group.get(id).expect("leased attn_q_bias"));
            let bk = layer
                .attn_k_bias
                .map(|id| group.get(id).expect("leased attn_k_bias"));
            let bv = layer
                .attn_v_bias
                .map(|id| group.get(id).expect("leased attn_v_bias"));
            let mut qkv = self.backend.linear_grouped(
                &normed,
                &[
                    LinearProjection::new(wq, bq),
                    LinearProjection::new(wk, bk),
                    LinearProjection::new(wv, bv),
                ],
            )?;
            let v = qkv.pop().expect("3 grouped Q/K/V projections");
            let k = qkv.pop().expect("3 grouped Q/K/V projections");
            let q = qkv.pop().expect("3 grouped Q/K/V projections");
            (q, k, v)
        } else {
            let q = match layer.attn_q_bias {
                Some(b_id) => {
                    let g = mgr.acquire_owners(&[layer.attn_q, b_id], &self.backend)?;
                    self.backend.linear(
                        &normed,
                        g.get(layer.attn_q).expect("leased attn_q"),
                        Some(g.get(b_id).expect("leased attn_q_bias")),
                    )?
                }
                None => {
                    let l = mgr.acquire_owner(layer.attn_q, &self.backend)?;
                    self.backend.linear(&normed, l.weight(), None)?
                }
            };
            let k = match layer.attn_k_bias {
                Some(b_id) => {
                    let g = mgr.acquire_owners(&[layer.attn_k, b_id], &self.backend)?;
                    self.backend.linear(
                        &normed,
                        g.get(layer.attn_k).expect("leased attn_k"),
                        Some(g.get(b_id).expect("leased attn_k_bias")),
                    )?
                }
                None => {
                    let l = mgr.acquire_owner(layer.attn_k, &self.backend)?;
                    self.backend.linear(&normed, l.weight(), None)?
                }
            };
            let v = match layer.attn_v_bias {
                Some(b_id) => {
                    let g = mgr.acquire_owners(&[layer.attn_v, b_id], &self.backend)?;
                    self.backend.linear(
                        &normed,
                        g.get(layer.attn_v).expect("leased attn_v"),
                        Some(g.get(b_id).expect("leased attn_v_bias")),
                    )?
                }
                None => {
                    let l = mgr.acquire_owner(layer.attn_v, &self.backend)?;
                    self.backend.linear(&normed, l.weight(), None)?
                }
            };
            (q, k, v)
        };
        drop(normed);

        let v = self
            .backend
            .reshape(&v_lin, vec![seq_len, kv_heads, head_dim])?;
        let (mut q, mut k) = match self.config.qk_norm {
            QkNormKind::None => {
                let q = self
                    .backend
                    .reshape(&q_lin, vec![seq_len, q_heads, head_dim])?;
                let k = self
                    .backend
                    .reshape(&k_lin, vec![seq_len, kv_heads, head_dim])?;
                observe(Some(layer_idx), "query_projection", &q);
                observe(Some(layer_idx), "key_projection", &k);
                observe(Some(layer_idx), "value_projection", &v);
                (q, k)
            }
            QkNormKind::PerHeadRmsBeforeRope => {
                let mut q = self
                    .backend
                    .reshape(&q_lin, vec![seq_len, q_heads, head_dim])?;
                let mut k = self
                    .backend
                    .reshape(&k_lin, vec![seq_len, kv_heads, head_dim])?;
                observe(Some(layer_idx), "query_projection", &q);
                observe(Some(layer_idx), "key_projection", &k);
                observe(Some(layer_idx), "value_projection", &v);
                if let (Some(qn_id), Some(kn_id)) = (layer.attn_q_norm, layer.attn_k_norm) {
                    let qn = mgr.acquire_owner(qn_id, &self.backend)?;
                    q = self.backend.rms_norm(&q, qn.weight(), eps)?;
                    drop(qn);
                    let kn = mgr.acquire_owner(kn_id, &self.backend)?;
                    k = self.backend.rms_norm(&k, kn.weight(), eps)?;
                    drop(kn);
                    observe(Some(layer_idx), "query_norm", &q);
                    observe(Some(layer_idx), "key_norm", &k);
                }
                (q, k)
            }
            QkNormKind::FullProjectionRmsBeforeRope => {
                let q_proj_view = self
                    .backend
                    .reshape(&q_lin, vec![seq_len, q_heads, head_dim])?;
                let k_proj_view = self
                    .backend
                    .reshape(&k_lin, vec![seq_len, kv_heads, head_dim])?;
                observe(Some(layer_idx), "query_projection", &q_proj_view);
                observe(Some(layer_idx), "key_projection", &k_proj_view);
                observe(Some(layer_idx), "value_projection", &v);
                drop(q_proj_view);
                drop(k_proj_view);
                let qn_id = layer
                    .attn_q_norm
                    .expect("validated full-projection query_norm owner");
                let kn_id = layer
                    .attn_k_norm
                    .expect("validated full-projection key_norm owner");
                let q_normed = {
                    let qn = mgr.acquire_owner(qn_id, &self.backend)?;
                    self.backend.rms_norm(&q_lin, qn.weight(), eps)?
                };
                let k_normed = {
                    let kn = mgr.acquire_owner(kn_id, &self.backend)?;
                    self.backend.rms_norm(&k_lin, kn.weight(), eps)?
                };
                let q = self
                    .backend
                    .reshape(&q_normed, vec![seq_len, q_heads, head_dim])?;
                let k = self
                    .backend
                    .reshape(&k_normed, vec![seq_len, kv_heads, head_dim])?;
                observe(Some(layer_idx), "query_norm", &q);
                observe(Some(layer_idx), "key_norm", &k);
                (q, k)
            }
        };

        q = self.backend.rope_split_half(&q, theta, start_pos)?;
        k = self.backend.rope_split_half(&k, theta, start_pos)?;
        observe(Some(layer_idx), "query_rope", &q);
        observe(Some(layer_idx), "key_rope", &k);

        let attn = match cache {
            Some(kv) => self
                .backend
                .cached_causal_gqa(kv, layer_idx, &q, &k, &v, start_pos, attn_scale)?,
            None => self.backend.causal_gqa(&q, &k, &v, attn_scale)?,
        };
        let attn = self.backend.reshape(&attn, vec![seq_len, q_width])?;
        observe(Some(layer_idx), "attention", &attn);

        let attn_out = {
            let o_lease = mgr.acquire_owner(layer.attn_o, &self.backend)?;
            self.backend.linear(&attn, o_lease.weight(), None)?
        };
        observe(Some(layer_idx), "attention_projection", &attn_out);
        let hidden = self.backend.add(&hidden, &attn_out)?;
        observe(Some(layer_idx), "attention_residual", &hidden);

        let normed = {
            let fn_lease = mgr.acquire_owner(layer.ffn_norm, &self.backend)?;
            self.backend.rms_norm(&hidden, fn_lease.weight(), eps)?
        };
        observe(Some(layer_idx), "ffn_norm", &normed);

        let ffn_out = match &layer.ffn {
            LayerFfnOwners::Dense {
                ffn_gate,
                ffn_up,
                ffn_down,
                gate_up_group_bytes,
            } => {
                let (gate, up) = if *gate_up_group_bytes <= dynamic_budget {
                    let group = mgr.acquire_owners(&[*ffn_gate, *ffn_up], &self.backend)?;
                    let wg = group.get(*ffn_gate).expect("leased ffn_gate");
                    let wu = group.get(*ffn_up).expect("leased ffn_up");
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
                        let l = mgr.acquire_owner(*ffn_gate, &self.backend)?;
                        self.backend.linear(&normed, l.weight(), None)?
                    };
                    let up = {
                        let l = mgr.acquire_owner(*ffn_up, &self.backend)?;
                        self.backend.linear(&normed, l.weight(), None)?
                    };
                    (gate, up)
                };
                drop(normed);
                observe(Some(layer_idx), "gate", &gate);
                observe(Some(layer_idx), "up", &up);

                let gated = self.backend.swiglu(&gate, &up)?;
                observe(Some(layer_idx), "swiglu", &gated);

                let mlp_out = {
                    let d_lease = mgr.acquire_owner(*ffn_down, &self.backend)?;
                    self.backend.linear(&gated, d_lease.weight(), None)?
                };
                observe(Some(layer_idx), "down", &mlp_out);
                mlp_out
            }
            LayerFfnOwners::Moe {
                router, experts, ..
            } => {
                let (router_logits, router_projection_ns) = {
                    let r_lease = mgr.acquire_owner(*router, &self.backend)?;
                    let t_r = Instant::now();
                    let r_tensor = self.backend.linear_exact(&normed, r_lease.weight(), None)?;
                    let logits = self.backend.tensor_to_f32_vec(&r_tensor)?;
                    let r_ns = t_r.elapsed().as_nanos() as u64;
                    observe(Some(layer_idx), "router_logits", &r_tensor);
                    drop(r_tensor);
                    (logits, r_ns)
                };
                self.execute_managed_moe_experts(
                    mgr,
                    layer_idx,
                    seq_len,
                    &normed,
                    router_logits,
                    router_projection_ns,
                    experts,
                    dynamic_budget,
                    false,
                    group_moe_tokens,
                    &mut observe,
                    routing_observer,
                    expert_observer,
                )?
            }
        };
        let hidden = self.backend.add(&hidden, &ffn_out)?;
        observe(Some(layer_idx), "output", &hidden);
        Ok(hidden)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_managed_layers(
        &self,
        mgr: &Arc<WeightResidencyManager<B>>,
        token_ids: &[u32],
        start_pos: usize,
        mut cache: Option<&mut B::KvCache>,
        group_moe_tokens: bool,
        mut observe: impl FnMut(Option<usize>, &'static str, &B::Tensor),
        routing_observer: &mut Option<&mut dyn FnMut(LayerRoutingTrace)>,
        expert_observer: &mut Option<&mut ExpertTensorObserver<'_, B::Tensor>>,
    ) -> Result<B::Tensor> {
        let seq_len = token_ids.len();
        let mut hidden = mgr.embedding_lookup_ranged(token_ids, &self.backend)?;
        observe(None, "embedding", &hidden);

        mgr.schedule_next_stage_prefetch(ExecutionStage::Embedding);

        let plan = mgr.plan();
        match mgr.layer_granularity() {
            LayerStreamingGranularity::FullLayer => {
                let q_heads = self.config.query_heads;
                let kv_heads = self.config.kv_heads;
                let head_dim = self.config.head_dim;
                let q_width = self.config.query_width();
                let eps = self.config.rms_norm_eps;
                let theta = self.config.rope_theta;
                let attn_scale = (head_dim as f32).powf(-0.5);
                let dynamic_budget = mgr
                    .configured_budget_bytes()
                    .saturating_sub(mgr.stats().permanently_resident_bytes);

                for layer_roles in &plan.layers {
                    let layer_idx = layer_roles.layer_index;
                    match &layer_roles.ffn {
                        LayerFfnOwners::Dense {
                            ffn_gate,
                            ffn_up,
                            ffn_down,
                            ..
                        } => {
                            let layer_lease = mgr.acquire_layer(layer_roles, &self.backend)?;
                            mgr.schedule_next_stage_prefetch(ExecutionStage::Layer(layer_idx));
                            let refs = LayerWeightRefs {
                                attention_norm: layer_lease
                                    .get(layer_roles.attention_norm)
                                    .expect("leased attention_norm"),
                                attn_q: layer_lease.get(layer_roles.attn_q).expect("leased attn_q"),
                                attn_k: layer_lease.get(layer_roles.attn_k).expect("leased attn_k"),
                                attn_v: layer_lease.get(layer_roles.attn_v).expect("leased attn_v"),
                                attn_q_bias: layer_roles
                                    .attn_q_bias
                                    .map(|id| layer_lease.get(id).expect("leased attn_q_bias")),
                                attn_k_bias: layer_roles
                                    .attn_k_bias
                                    .map(|id| layer_lease.get(id).expect("leased attn_k_bias")),
                                attn_v_bias: layer_roles
                                    .attn_v_bias
                                    .map(|id| layer_lease.get(id).expect("leased attn_v_bias")),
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
                                ffn: LayerFfnRefs::Dense {
                                    ffn_gate: layer_lease.get(*ffn_gate).expect("leased ffn_gate"),
                                    ffn_up: layer_lease.get(*ffn_up).expect("leased ffn_up"),
                                    ffn_down: layer_lease.get(*ffn_down).expect("leased ffn_down"),
                                },
                            };
                            hidden = self.execute_layer_with_weights(
                                layer_idx,
                                seq_len,
                                start_pos,
                                hidden,
                                &refs,
                                cache.as_deref_mut(),
                                group_moe_tokens,
                                &mut observe,
                                routing_observer,
                                expert_observer,
                            )?;
                            drop(layer_lease);
                        }
                        LayerFfnOwners::Moe {
                            router, experts, ..
                        } => {
                            // Stage 1: Acquire ONLY shared attention + norm + router
                            // weights (never unselected experts!).
                            let (normed, router_logits, router_projection_ns) = {
                                let shared_lease = mgr.acquire_layer(layer_roles, &self.backend)?;
                                let attention_norm = shared_lease
                                    .get(layer_roles.attention_norm)
                                    .expect("leased attention_norm");
                                let attn_q =
                                    shared_lease.get(layer_roles.attn_q).expect("leased attn_q");
                                let attn_k =
                                    shared_lease.get(layer_roles.attn_k).expect("leased attn_k");
                                let attn_v =
                                    shared_lease.get(layer_roles.attn_v).expect("leased attn_v");
                                let attn_q_bias = layer_roles
                                    .attn_q_bias
                                    .map(|id| shared_lease.get(id).expect("leased attn_q_bias"));
                                let attn_k_bias = layer_roles
                                    .attn_k_bias
                                    .map(|id| shared_lease.get(id).expect("leased attn_k_bias"));
                                let attn_v_bias = layer_roles
                                    .attn_v_bias
                                    .map(|id| shared_lease.get(id).expect("leased attn_v_bias"));
                                let attn_o =
                                    shared_lease.get(layer_roles.attn_o).expect("leased attn_o");
                                let attn_q_norm = layer_roles
                                    .attn_q_norm
                                    .map(|id| shared_lease.get(id).expect("leased attn_q_norm"));
                                let attn_k_norm = layer_roles
                                    .attn_k_norm
                                    .map(|id| shared_lease.get(id).expect("leased attn_k_norm"));
                                let ffn_norm = shared_lease
                                    .get(layer_roles.ffn_norm)
                                    .expect("leased ffn_norm");
                                let router_w =
                                    shared_lease.get(*router).expect("leased moe router");

                                let normed_in =
                                    self.backend.rms_norm(&hidden, attention_norm, eps)?;
                                observe(Some(layer_idx), "input_norm", &normed_in);

                                let mut qkv = self.backend.linear_grouped(
                                    &normed_in,
                                    &[
                                        LinearProjection::new(attn_q, attn_q_bias),
                                        LinearProjection::new(attn_k, attn_k_bias),
                                        LinearProjection::new(attn_v, attn_v_bias),
                                    ],
                                )?;
                                let v_lin = qkv.pop().expect("3 grouped Q/K/V projections");
                                let k_lin = qkv.pop().expect("3 grouped Q/K/V projections");
                                let q_lin = qkv.pop().expect("3 grouped Q/K/V projections");

                                let v = self
                                    .backend
                                    .reshape(&v_lin, vec![seq_len, kv_heads, head_dim])?;
                                let (mut q, mut k) = match self.config.qk_norm {
                                    QkNormKind::None => {
                                        let q = self
                                            .backend
                                            .reshape(&q_lin, vec![seq_len, q_heads, head_dim])?;
                                        let k = self
                                            .backend
                                            .reshape(&k_lin, vec![seq_len, kv_heads, head_dim])?;
                                        observe(Some(layer_idx), "query_projection", &q);
                                        observe(Some(layer_idx), "key_projection", &k);
                                        observe(Some(layer_idx), "value_projection", &v);
                                        (q, k)
                                    }
                                    QkNormKind::PerHeadRmsBeforeRope => {
                                        let mut q = self
                                            .backend
                                            .reshape(&q_lin, vec![seq_len, q_heads, head_dim])?;
                                        let mut k = self
                                            .backend
                                            .reshape(&k_lin, vec![seq_len, kv_heads, head_dim])?;
                                        observe(Some(layer_idx), "query_projection", &q);
                                        observe(Some(layer_idx), "key_projection", &k);
                                        observe(Some(layer_idx), "value_projection", &v);
                                        if let (Some(qn), Some(kn)) = (attn_q_norm, attn_k_norm) {
                                            q = self.backend.rms_norm(&q, qn, eps)?;
                                            k = self.backend.rms_norm(&k, kn, eps)?;
                                            observe(Some(layer_idx), "query_norm", &q);
                                            observe(Some(layer_idx), "key_norm", &k);
                                        }
                                        (q, k)
                                    }
                                    QkNormKind::FullProjectionRmsBeforeRope => {
                                        let q_proj_view = self
                                            .backend
                                            .reshape(&q_lin, vec![seq_len, q_heads, head_dim])?;
                                        let k_proj_view = self
                                            .backend
                                            .reshape(&k_lin, vec![seq_len, kv_heads, head_dim])?;
                                        observe(Some(layer_idx), "query_projection", &q_proj_view);
                                        observe(Some(layer_idx), "key_projection", &k_proj_view);
                                        observe(Some(layer_idx), "value_projection", &v);
                                        drop(q_proj_view);
                                        drop(k_proj_view);
                                        let qn = attn_q_norm
                                            .expect("validated full-projection query_norm");
                                        let kn = attn_k_norm
                                            .expect("validated full-projection key_norm");
                                        let q_normed = self.backend.rms_norm(&q_lin, qn, eps)?;
                                        let k_normed = self.backend.rms_norm(&k_lin, kn, eps)?;
                                        let q = self
                                            .backend
                                            .reshape(&q_normed, vec![seq_len, q_heads, head_dim])?;
                                        let k = self.backend.reshape(
                                            &k_normed,
                                            vec![seq_len, kv_heads, head_dim],
                                        )?;
                                        observe(Some(layer_idx), "query_norm", &q);
                                        observe(Some(layer_idx), "key_norm", &k);
                                        (q, k)
                                    }
                                };

                                q = self.backend.rope_split_half(&q, theta, start_pos)?;
                                k = self.backend.rope_split_half(&k, theta, start_pos)?;
                                observe(Some(layer_idx), "query_rope", &q);
                                observe(Some(layer_idx), "key_rope", &k);

                                let attn = match cache.as_deref_mut() {
                                    Some(kv) => self.backend.cached_causal_gqa(
                                        kv, layer_idx, &q, &k, &v, start_pos, attn_scale,
                                    )?,
                                    None => self.backend.causal_gqa(&q, &k, &v, attn_scale)?,
                                };
                                let attn = self.backend.reshape(&attn, vec![seq_len, q_width])?;
                                observe(Some(layer_idx), "attention", &attn);
                                let attn_out = self.backend.linear(&attn, attn_o, None)?;
                                observe(Some(layer_idx), "attention_projection", &attn_out);
                                hidden = self.backend.add(&hidden, &attn_out)?;
                                observe(Some(layer_idx), "attention_residual", &hidden);

                                let ffn_in = self.backend.rms_norm(&hidden, ffn_norm, eps)?;
                                observe(Some(layer_idx), "ffn_norm", &ffn_in);

                                let t_r = Instant::now();
                                let r_tensor =
                                    self.backend.linear_exact(&ffn_in, router_w, None)?;
                                let logits = self.backend.tensor_to_f32_vec(&r_tensor)?;
                                let r_ns = t_r.elapsed().as_nanos() as u64;
                                observe(Some(layer_idx), "router_logits", &r_tensor);
                                drop(r_tensor);
                                // Drop `shared_lease` BEFORE acquiring selected
                                // experts so tight budgets can immediately reuse
                                // non-pinned attention capacity for experts.
                                (ffn_in, logits, r_ns)
                            };

                            // Stage 2: Selective sparse expert execution (only
                            // active experts are acquired and executed).
                            let moe_out = self.execute_managed_moe_experts(
                                mgr,
                                layer_idx,
                                seq_len,
                                &normed,
                                router_logits,
                                router_projection_ns,
                                experts,
                                dynamic_budget,
                                true,
                                group_moe_tokens,
                                &mut observe,
                                routing_observer,
                                expert_observer,
                            )?;
                            drop(normed);
                            hidden = self.backend.add(&hidden, &moe_out)?;
                            observe(Some(layer_idx), "output", &hidden);
                        }
                    }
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
                        group_moe_tokens,
                        &mut observe,
                        routing_observer,
                        expert_observer,
                    )?;
                }
            }
        }
        Ok(hidden)
    }

    /// Execute an uncached full-sequence forward pass up through the final
    /// transformer block, returning hidden states `[seq_len, hidden_size]`.
    fn forward_hidden_with_options(
        &self,
        token_ids: &[u32],
        group_moe_tokens: bool,
        mut observe: impl FnMut(Option<usize>, &'static str, &B::Tensor),
        mut routing_observer: Option<&mut dyn FnMut(LayerRoutingTrace)>,
        mut expert_observer: Option<&mut ExpertTensorObserver<'_, B::Tensor>>,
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
                        group_moe_tokens,
                        &mut observe,
                        &mut routing_observer,
                        &mut expert_observer,
                    )?;
                }
                Ok(hidden)
            }
            ModelWeights::Managed(mgr) => {
                match self.execute_managed_layers(
                    mgr,
                    token_ids,
                    0,
                    None,
                    group_moe_tokens,
                    observe,
                    &mut routing_observer,
                    &mut expert_observer,
                ) {
                    Ok(h) => Ok(h),
                    Err(err) => {
                        mgr.cancel_pending_prefetch();
                        Err(err)
                    }
                }
            }
        }
    }

    fn forward_hidden(
        &self,
        token_ids: &[u32],
        observe: impl FnMut(Option<usize>, &'static str, &B::Tensor),
    ) -> Result<B::Tensor> {
        self.forward_hidden_with_options(token_ids, true, observe, None, None)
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

    /// Execute prompt prefill while capturing per-layer MoE routing traces.
    pub fn prefill_observed_routing(
        &self,
        prompt_tokens: &[u32],
        cache: &mut B::KvCache,
        mut observe_routing: impl FnMut(LayerRoutingTrace),
    ) -> Result<Vec<f32>> {
        self.forward_cached_step_observed(prompt_tokens, 0, cache, Some(&mut observe_routing))
    }

    /// Execute one incremental decode step while capturing per-layer MoE routing traces.
    pub fn decode_token_observed_routing(
        &self,
        token_id: u32,
        cache: &mut B::KvCache,
        mut observe_routing: impl FnMut(LayerRoutingTrace),
    ) -> Result<Vec<f32>> {
        let pos = cache.seq_len();
        self.forward_cached_step_observed(&[token_id], pos, cache, Some(&mut observe_routing))
    }

    fn forward_cached_step(
        &self,
        token_ids: &[u32],
        expected_start_pos: usize,
        cache: &mut B::KvCache,
    ) -> Result<Vec<f32>> {
        self.forward_cached_step_observed(token_ids, expected_start_pos, cache, None)
    }

    fn forward_cached_step_observed(
        &self,
        token_ids: &[u32],
        expected_start_pos: usize,
        cache: &mut B::KvCache,
        mut routing_observer: Option<&mut dyn FnMut(LayerRoutingTrace)>,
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
        match self.execute_cached_layers_and_logits(
            token_ids,
            start_pos,
            cache,
            &mut routing_observer,
        ) {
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
        routing_observer: &mut Option<&mut dyn FnMut(LayerRoutingTrace)>,
    ) -> Result<Vec<f32>> {
        let seq_len = token_ids.len();
        let eps = self.config.rms_norm_eps;
        let mut no_expert: Option<&mut ExpertTensorObserver<'_, B::Tensor>> = None;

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
                        true,
                        |_, _, _| {},
                        routing_observer,
                        &mut no_expert,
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
                    true,
                    |_, _, _| {},
                    routing_observer,
                    &mut no_expert,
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

    /// Execute the uncached path with diagnostic tensor, routing, and per-expert
    /// observation, returning flattened `[seq_len * vocab_size]` FP32 logits.
    pub fn forward_observed_logits_with_routing(
        &self,
        token_ids: &[u32],
        mut observe_tensor: impl FnMut(Option<usize>, &'static str, &B::Tensor),
        mut observe_routing: impl FnMut(LayerRoutingTrace),
        mut observe_expert: impl FnMut(usize, usize, &'static str, &B::Tensor),
    ) -> Result<Vec<f32>> {
        let hidden = self.forward_hidden_with_options(
            token_ids,
            true,
            &mut observe_tensor,
            Some(&mut observe_routing),
            Some(&mut observe_expert),
        )?;
        let eps = self.config.rms_norm_eps;
        match &self.weights {
            ModelWeights::Resident(res) => {
                let hidden = self.backend.rms_norm(&hidden, &res.output_norm, eps)?;
                observe_tensor(None, "final_norm", &hidden);
                let logits = self.backend.linear(&hidden, &res.output_weight, None)?;
                Ok(self.backend.tensor_to_f32_vec(&logits)?)
            }
            ModelWeights::Managed(mgr) => {
                let hidden = {
                    let norm_lease = mgr.acquire_owner(mgr.plan().output_norm, &self.backend)?;
                    mgr.schedule_next_stage_prefetch(ExecutionStage::FinalNorm);
                    self.backend.rms_norm(&hidden, norm_lease.weight(), eps)?
                };
                observe_tensor(None, "final_norm", &hidden);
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

    /// Execute an uncached forward pass with per-token (non-grouped) MoE expert
    /// execution and project the final position's logits (used to benchmark
    /// expert-grouped prefill vs per-token expert execution under identical routes).
    pub fn forward_moe_per_token_last_logits(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let hidden =
            self.forward_hidden_with_options(token_ids, false, |_, _, _| {}, None, None)?;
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
