//! Reusable execution plan mapping logical model stages and roles to validated
//! canonical RIF tensor owners without assuming any physical section or tensor order.

use crate::config::{DecoderConfig, QkNormKind, OUTPUT_NORM, OUTPUT_WEIGHT, TOKEN_EMBEDDING};
use crate::residency::policy::{
    ResidencyBudgetRequirements, VocabStreamingMode, WeightResidencyConfig, WeightResidencyPolicy,
};
use crate::{ModelError, Result};
use engine_backend::WeightEncoding;
use engine_format::{Index, TensorEncoding};
use std::collections::{BTreeMap, BTreeSet};

/// Row alignment for tiled vocabulary projections (matches AVX2 `NR = 4`,
/// `NC = 64`, and 64-row cache-line partitioning for bit-exact output).
pub const VOCAB_TILE_ROW_ALIGN: usize = 64;

/// Canonical storage metadata for one unique owner tensor in a validated RIF index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnerSpec {
    pub owner_id: u32,
    pub name: String,
    pub encoding: WeightEncoding,
    pub shape: Vec<usize>,
    pub payload_offset: u64,
    pub byte_len: u64,
    pub is_norm: bool,
}

impl OwnerSpec {
    /// Compute exact encoded bytes per row for a rank-2 tensor `[rows, cols]`.
    pub fn row_bytes(&self) -> Result<u64> {
        let [_, cols] = self.shape.as_slice() else {
            return Err(ModelError::InvalidModel(format!(
                "owner {:?} (id={}) has rank {}, expected rank 2 for row-range access",
                self.name,
                self.owner_id,
                self.shape.len()
            )));
        };
        let row_bytes = match self.encoding {
            WeightEncoding::Dense(dtype) => dtype.checked_storage_bytes(&[*cols]),
            WeightEncoding::Block(block) => block.checked_row_bytes(*cols),
        }
        .ok_or_else(|| {
            ModelError::InvalidModel(format!(
                "row byte geometry overflow for {:?} ({}, cols={cols})",
                self.name, self.encoding
            ))
        })?;
        Ok(row_bytes as u64)
    }
}

/// Resolved canonical owner IDs for every logical role in one transformer layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerRoleOwners {
    pub layer_index: usize,
    pub attention_norm: u32,
    pub attn_q: u32,
    pub attn_k: u32,
    pub attn_v: u32,
    pub attn_o: u32,
    pub attn_q_norm: Option<u32>,
    pub attn_k_norm: Option<u32>,
    pub ffn_norm: u32,
    pub ffn_gate: u32,
    pub ffn_up: u32,
    pub ffn_down: u32,
    /// Deduplicated canonical owner IDs for this layer sorted by physical offset.
    pub unique_owners: Vec<u32>,
    /// Exact unique byte footprint of this complete transformer layer.
    pub unique_bytes: u64,
    /// Exact unique byte footprint of the grouped Q/K/V projection weights.
    pub qkv_group_bytes: u64,
    /// Exact unique byte footprint of the grouped Gate/Up projection weights.
    pub gate_up_group_bytes: u64,
    /// Largest single weight tensor within this layer.
    pub largest_single_bytes: u64,
}

/// Ordered logical execution stage in a dense causal decoder forward pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecutionStage {
    Embedding,
    Layer(usize),
    FinalNorm,
    OutputProjection,
}

/// Validated execution plan resolving all logical model roles to unique canonical
/// RIF tensor owners, supporting both full-layer and per-owner/group acquisition
/// (preparing for selective expert loading in future MoE milestones).
#[derive(Debug, Clone)]
pub struct ExecutionPlan {
    pub owners: BTreeMap<u32, OwnerSpec>,
    pub token_embedding: u32,
    pub output_weight: u32,
    pub output_norm: u32,
    pub layers: Vec<LayerRoleOwners>,
    pub total_unique_weight_bytes: u64,
    pub total_logical_weight_bytes: u64,
}

impl ExecutionPlan {
    /// Construct a validated execution plan from `index` and `config` purely via
    /// descriptor metadata (independent of physical section or tensor ordering).
    pub fn from_index(index: &Index, config: &DecoderConfig) -> Result<Self> {
        let mut owners = BTreeMap::new();
        let mut total_unique_weight_bytes = 0u64;
        let mut total_logical_weight_bytes = 0u64;

        for tensor in index.tensors() {
            let owner_id = tensor.shared_with.unwrap_or(tensor.id);
            let owner = index
                .tensor(owner_id)
                .ok_or(engine_format::Error::TensorNotFound(owner_id))?;
            let byte_len = owner
                .payload
                .end
                .checked_sub(owner.payload.start)
                .ok_or_else(|| {
                    ModelError::InvalidModel(format!(
                        "inverted payload range for owner tensor {:?}",
                        owner.name
                    ))
                })?;
            total_logical_weight_bytes = total_logical_weight_bytes
                .checked_add(byte_len)
                .ok_or_else(|| {
                    ModelError::InvalidModel("logical weight byte count overflow".into())
                })?;

            if owners.contains_key(&owner_id) {
                continue;
            }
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
            let _ = usize::try_from(byte_len).map_err(|_| {
                ModelError::InvalidModel(format!(
                    "tensor {:?} payload length {byte_len} exceeds usize",
                    owner.name
                ))
            })?;
            let encoding = match owner.storage_encoding()? {
                TensorEncoding::Raw => WeightEncoding::Dense(owner.dtype),
                TensorEncoding::Block(block) => WeightEncoding::Block(block),
            };
            let is_norm = owner.name == OUTPUT_NORM
                || owner.name.ends_with("_norm.weight")
                || owner.name.ends_with(".query_norm.weight")
                || owner.name.ends_with(".key_norm.weight");

            total_unique_weight_bytes = total_unique_weight_bytes
                .checked_add(byte_len)
                .ok_or_else(|| {
                    ModelError::InvalidModel("aggregate unique weight byte count overflow".into())
                })?;
            owners.insert(
                owner_id,
                OwnerSpec {
                    owner_id,
                    name: owner.name.clone(),
                    encoding,
                    shape,
                    payload_offset: owner.payload.start,
                    byte_len,
                    is_norm,
                },
            );
        }

        let resolve_role = |name: &str| -> Result<u32> {
            let info = index.tensor_by_name(name).ok_or_else(|| {
                ModelError::InvalidModel(format!("missing validated tensor role {name:?}"))
            })?;
            Ok(info.shared_with.unwrap_or(info.id))
        };

        let token_embedding = resolve_role(TOKEN_EMBEDDING)?;
        let output_weight = resolve_role(OUTPUT_WEIGHT)?;
        let output_norm = resolve_role(OUTPUT_NORM)?;

        let unique_group_bytes = |ids: &[u32]| -> Result<u64> {
            let mut seen = BTreeSet::new();
            let mut sum = 0u64;
            for &id in ids {
                if seen.insert(id) {
                    let spec = owners
                        .get(&id)
                        .ok_or(engine_format::Error::TensorNotFound(id))?;
                    sum = sum.checked_add(spec.byte_len).ok_or_else(|| {
                        ModelError::InvalidModel("weight group byte count overflow".into())
                    })?;
                }
            }
            Ok(sum)
        };

        let mut layers = Vec::with_capacity(config.layer_count);
        for layer in 0..config.layer_count {
            let attention_norm = resolve_role(&format!("layers.{layer}.attention_norm.weight"))?;
            let attn_q = resolve_role(&format!("layers.{layer}.attention.query.weight"))?;
            let attn_k = resolve_role(&format!("layers.{layer}.attention.key.weight"))?;
            let attn_v = resolve_role(&format!("layers.{layer}.attention.value.weight"))?;
            let attn_o = resolve_role(&format!("layers.{layer}.attention.output.weight"))?;
            let (attn_q_norm, attn_k_norm) = if config.qk_norm == QkNormKind::PerHeadRmsBeforeRope {
                (
                    Some(resolve_role(&format!(
                        "layers.{layer}.attention.query_norm.weight"
                    ))?),
                    Some(resolve_role(&format!(
                        "layers.{layer}.attention.key_norm.weight"
                    ))?),
                )
            } else {
                (None, None)
            };
            let ffn_norm = resolve_role(&format!("layers.{layer}.ffn_norm.weight"))?;
            let ffn_gate = resolve_role(&format!("layers.{layer}.ffn.gate.weight"))?;
            let ffn_up = resolve_role(&format!("layers.{layer}.ffn.up.weight"))?;
            let ffn_down = resolve_role(&format!("layers.{layer}.ffn.down.weight"))?;

            let mut all_ids = vec![
                attention_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_o,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            ];
            if let Some(id) = attn_q_norm {
                all_ids.push(id);
            }
            if let Some(id) = attn_k_norm {
                all_ids.push(id);
            }
            let unique_set: BTreeSet<u32> = all_ids.iter().copied().collect();
            let mut unique_owners: Vec<u32> = unique_set.into_iter().collect();
            unique_owners.sort_unstable_by_key(|id| owners[id].payload_offset);
            let unique_bytes = unique_group_bytes(&unique_owners)?;
            let qkv_group_bytes = unique_group_bytes(&[attn_q, attn_k, attn_v])?;
            let gate_up_group_bytes = unique_group_bytes(&[ffn_gate, ffn_up])?;
            let largest_single_bytes = unique_owners
                .iter()
                .map(|id| owners[id].byte_len)
                .max()
                .unwrap_or(0);

            layers.push(LayerRoleOwners {
                layer_index: layer,
                attention_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_o,
                attn_q_norm,
                attn_k_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                unique_owners,
                unique_bytes,
                qkv_group_bytes,
                gate_up_group_bytes,
                largest_single_bytes,
            });
        }

        Ok(Self {
            owners,
            token_embedding,
            output_weight,
            output_norm,
            layers,
            total_unique_weight_bytes,
            total_logical_weight_bytes,
        })
    }

    pub fn owner(&self, owner_id: u32) -> Result<&OwnerSpec> {
        self.owners
            .get(&owner_id)
            .ok_or_else(|| engine_format::Error::TensorNotFound(owner_id).into())
    }

    /// Return the unique canonical owner IDs required by `stage` in ascending
    /// physical payload offset order.
    pub fn stage_owners(&self, stage: ExecutionStage) -> Vec<u32> {
        match stage {
            ExecutionStage::Embedding => vec![self.token_embedding],
            ExecutionStage::Layer(idx) => self
                .layers
                .get(idx)
                .map(|l| l.unique_owners.clone())
                .unwrap_or_default(),
            ExecutionStage::FinalNorm => vec![self.output_norm],
            ExecutionStage::OutputProjection => vec![self.output_weight],
        }
    }

    /// Next sequential stage in the standard forward execution order.
    pub fn next_stage(&self, stage: ExecutionStage) -> Option<ExecutionStage> {
        match stage {
            ExecutionStage::Embedding => {
                if self.layers.is_empty() {
                    Some(ExecutionStage::FinalNorm)
                } else {
                    Some(ExecutionStage::Layer(0))
                }
            }
            ExecutionStage::Layer(idx) => {
                if idx + 1 < self.layers.len() {
                    Some(ExecutionStage::Layer(idx + 1))
                } else {
                    Some(ExecutionStage::FinalNorm)
                }
            }
            ExecutionStage::FinalNorm => Some(ExecutionStage::OutputProjection),
            ExecutionStage::OutputProjection => None,
        }
    }

    /// Minimum tile byte footprint for one aligned vocabulary projection tile.
    pub fn min_vocab_tile_bytes(&self, explicit_tile_rows: Option<usize>) -> Result<u64> {
        let out_spec = self.owner(self.output_weight)?;
        let vocab_rows = out_spec.shape.first().copied().unwrap_or(0);
        let row_bytes = out_spec.row_bytes()?;
        let tile_rows = match explicit_tile_rows {
            Some(r) if r > 0 => r.min(vocab_rows),
            _ => vocab_rows.min(VOCAB_TILE_ROW_ALIGN),
        };
        (tile_rows as u64)
            .checked_mul(row_bytes)
            .ok_or_else(|| ModelError::InvalidModel("vocab tile byte size overflow".into()))
    }

    /// Select an aligned vocabulary row tile count (`<= vocab_size`, multiple of
    /// `VOCAB_TILE_ROW_ALIGN` when `< vocab_size`) that fits cleanly inside
    /// `available_bytes` (capped to ~32 MiB by default so streaming tiles stay
    /// L3/RAM-friendly while preserving full parallel worker utilization).
    pub fn choose_vocab_tile_rows(
        &self,
        available_bytes: u64,
        explicit_tile_rows: Option<usize>,
    ) -> Result<usize> {
        let out_spec = self.owner(self.output_weight)?;
        let vocab_rows = out_spec.shape.first().copied().unwrap_or(0);
        if vocab_rows == 0 {
            return Ok(0);
        }
        let row_bytes = out_spec.row_bytes()?;
        if row_bytes == 0 {
            return Ok(vocab_rows);
        }
        if let Some(req) = explicit_tile_rows {
            if req == 0 {
                return Err(ModelError::InvalidInput(
                    "vocab_tile_rows must be positive".into(),
                ));
            }
            let clamped = req.min(vocab_rows);
            let tile_bytes = (clamped as u64)
                .checked_mul(row_bytes)
                .ok_or_else(|| ModelError::InvalidModel("vocab tile byte overflow".into()))?;
            if tile_bytes > available_bytes {
                return Err(ModelError::InvalidInput(format!(
                    "requested vocab_tile_rows={req} requires {tile_bytes} bytes, exceeding available budget {available_bytes} bytes"
                )));
            }
            return Ok(clamped);
        }

        // Target up to 32 MiB per tile (e.g., 8,192 rows of Dhir-2B BF16) clamped
        // to the available budget, aligned down to VOCAB_TILE_ROW_ALIGN (64 rows).
        let target_bytes = available_bytes.min(32 << 20);
        let max_rows_u64 = target_bytes / row_bytes;
        let max_rows = usize::try_from(max_rows_u64)
            .unwrap_or(usize::MAX)
            .min(vocab_rows);
        if max_rows == 0 {
            return Err(ModelError::InvalidInput(format!(
                "weight memory budget ({available_bytes} bytes) cannot hold even one output vocabulary row ({row_bytes} bytes)"
            )));
        }
        let aligned = if max_rows >= VOCAB_TILE_ROW_ALIGN {
            (max_rows / VOCAB_TILE_ROW_ALIGN) * VOCAB_TILE_ROW_ALIGN
        } else {
            max_rows
        };
        Ok(aligned.max(1).min(vocab_rows))
    }

    /// Compute exact checked minimum feasible memory budgets for all residency
    /// strategies and the specific `config`.
    pub fn budget_requirements(
        &self,
        config: &WeightResidencyConfig,
    ) -> Result<ResidencyBudgetRequirements> {
        let mut largest_tensor_bytes = 0u64;
        let mut largest_tensor_name = String::new();
        let mut all_norm_bytes = 0u64;
        for spec in self.owners.values() {
            if spec.byte_len >= largest_tensor_bytes {
                largest_tensor_bytes = spec.byte_len;
                largest_tensor_name = spec.name.clone();
            }
            if spec.is_norm {
                all_norm_bytes = all_norm_bytes.checked_add(spec.byte_len).ok_or_else(|| {
                    ModelError::InvalidModel("norm weight byte total overflow".into())
                })?;
            }
        }

        let embedding_bytes = self.owner(self.token_embedding)?.byte_len;
        let output_weight_bytes = self.owner(self.output_weight)?.byte_len;
        let output_norm_bytes = self.owner(self.output_norm)?.byte_len;
        let largest_layer_bytes = self
            .layers
            .iter()
            .map(|l| l.unique_bytes)
            .max()
            .unwrap_or(0);
        let largest_operator_group_bytes = self
            .layers
            .iter()
            .map(|l| {
                l.qkv_group_bytes
                    .max(l.gate_up_group_bytes)
                    .max(l.largest_single_bytes)
            })
            .max()
            .unwrap_or(output_norm_bytes);
        let largest_single_operator_bytes = self
            .layers
            .iter()
            .map(|l| l.largest_single_bytes)
            .max()
            .unwrap_or(output_norm_bytes);
        let min_vocab_tile_bytes = self.min_vocab_tile_bytes(config.vocab_tile_rows)?;
        let emb_row_bytes = self.owner(self.token_embedding)?.row_bytes()?;
        // Never reserve more staging I/O buffer headroom than the largest
        // single layer or tensor in the model.
        let io_buffer_bytes = (config.clamped_io_buffer_bytes() as u64)
            .min(largest_layer_bytes.max(largest_tensor_bytes));

        let checked_add = |a: u64, b: u64| -> Result<u64> {
            a.checked_add(b)
                .ok_or_else(|| ModelError::InvalidModel("budget arithmetic overflow".into()))
        };

        let min_feasible_resident_bytes = self.total_unique_weight_bytes;
        let min_feasible_layer_full_tensor_bytes = checked_add(
            largest_layer_bytes
                .max(embedding_bytes)
                .max(output_weight_bytes)
                .max(output_norm_bytes),
            io_buffer_bytes,
        )?;
        let min_feasible_layer_streaming_bytes = checked_add(
            largest_layer_bytes
                .max(min_vocab_tile_bytes)
                .max(emb_row_bytes)
                .max(output_norm_bytes),
            io_buffer_bytes,
        )?;
        let min_feasible_operator_streaming_bytes = checked_add(
            largest_single_operator_bytes
                .max(min_vocab_tile_bytes)
                .max(emb_row_bytes)
                .max(output_norm_bytes),
            io_buffer_bytes,
        )?;
        let two_layers = largest_layer_bytes
            .checked_mul(2)
            .ok_or_else(|| ModelError::InvalidModel("prefetch budget overflow".into()))?;
        let min_feasible_prefetch_depth1_bytes = checked_add(
            two_layers.max(min_vocab_tile_bytes).max(output_norm_bytes),
            io_buffer_bytes,
        )?;

        let selected_min_feasible_bytes = match config.policy {
            WeightResidencyPolicy::Resident => min_feasible_resident_bytes,
            WeightResidencyPolicy::Mapped => 0,
            WeightResidencyPolicy::Streaming | WeightResidencyPolicy::Hybrid => {
                let emb_floor = if config.enable_range_embedding_lookup {
                    emb_row_bytes
                } else {
                    embedding_bytes
                };
                let vocab_floor = match config.vocab_streaming_mode {
                    VocabStreamingMode::FullTensorOnly => output_weight_bytes,
                    VocabStreamingMode::Auto | VocabStreamingMode::ForceTiled => {
                        min_vocab_tile_bytes
                    }
                };
                checked_add(
                    largest_single_operator_bytes
                        .max(emb_floor)
                        .max(vocab_floor)
                        .max(output_norm_bytes),
                    io_buffer_bytes,
                )?
            }
        };

        Ok(ResidencyBudgetRequirements {
            total_unique_weight_bytes: self.total_unique_weight_bytes,
            total_logical_weight_bytes: self.total_logical_weight_bytes,
            largest_tensor_bytes,
            largest_tensor_name,
            embedding_bytes,
            output_weight_bytes,
            output_norm_bytes,
            all_norm_bytes,
            largest_layer_bytes,
            largest_operator_group_bytes,
            largest_single_operator_bytes,
            min_vocab_tile_bytes,
            io_buffer_bytes,
            min_feasible_resident_bytes,
            min_feasible_layer_full_tensor_bytes,
            min_feasible_layer_streaming_bytes,
            min_feasible_operator_streaming_bytes,
            min_feasible_prefetch_depth1_bytes,
            selected_min_feasible_bytes,
        })
    }

    /// Deterministically select the stable permanently pinned subset for
    /// [`crate::HybridCachePolicy::StablePinned`] given `budget_bytes`,
    /// preserving headroom for streaming non-pinned layers (plus depth-1
    /// prefetch overlap when budget permits).
    ///
    /// Returns `(pinned_owner_ids, pinned_complete_layer_count, effective_prefetch_depth)`.
    pub fn select_stable_pinned_subset(
        &self,
        budget_bytes: u64,
        requested_prefetch_depth: usize,
        io_buffer_bytes: u64,
        reqs: &ResidencyBudgetRequirements,
    ) -> (BTreeSet<u32>, usize, usize) {
        if budget_bytes >= self.total_unique_weight_bytes {
            // Everything fits permanently resident; no streaming or prefetch required.
            let all: BTreeSet<u32> = self.owners.keys().copied().collect();
            return (all, self.layers.len(), 0);
        }

        // Determine streaming reserve for active (and optional depth-1 prefetch)
        // non-pinned layers so we never thrash or violate the budget.
        let one_layer_reserve = reqs
            .largest_layer_bytes
            .max(reqs.min_vocab_tile_bytes)
            .saturating_add(io_buffer_bytes);
        let two_layer_reserve = reqs
            .largest_layer_bytes
            .saturating_mul(2)
            .max(reqs.min_vocab_tile_bytes)
            .saturating_add(io_buffer_bytes);

        let (streaming_reserve, effective_prefetch) =
            if requested_prefetch_depth > 0 && budget_bytes >= two_layer_reserve {
                (two_layer_reserve, 1)
            } else if budget_bytes >= one_layer_reserve {
                (one_layer_reserve, 0)
            } else {
                // Tight operator-group budget: pin nothing large, reserve active operator.
                let op_reserve = reqs
                    .largest_single_operator_bytes
                    .max(reqs.min_vocab_tile_bytes)
                    .saturating_add(io_buffer_bytes);
                (op_reserve, 0)
            };

        let mut remaining_pin_budget = budget_bytes.saturating_sub(streaming_reserve);
        let mut pinned = BTreeSet::new();

        // Priority 1: All small 1D RMSNorm tensors (negligible RAM, eliminates
        // >100 tiny per-token reads/seeks).
        for spec in self.owners.values() {
            if spec.is_norm && spec.byte_len <= remaining_pin_budget {
                pinned.insert(spec.owner_id);
                remaining_pin_budget -= spec.byte_len;
            }
        }

        // Priority 2: Output projection weight (and tied token embedding when tied!),
        // since the full output head is scanned on every single generated token.
        if let Some(out_spec) = self.owners.get(&self.output_weight) {
            if !pinned.contains(&out_spec.owner_id) && out_spec.byte_len <= remaining_pin_budget {
                pinned.insert(out_spec.owner_id);
                remaining_pin_budget -= out_spec.byte_len;
            }
        }

        // Priority 3: Complete transformer layers in deterministic forward order.
        let mut pinned_layers = 0usize;
        for layer in &self.layers {
            let add_bytes: u64 = layer
                .unique_owners
                .iter()
                .filter(|id| !pinned.contains(id))
                .map(|id| self.owners[id].byte_len)
                .sum();
            if add_bytes <= remaining_pin_budget {
                for &id in &layer.unique_owners {
                    pinned.insert(id);
                }
                remaining_pin_budget -= add_bytes;
                pinned_layers += 1;
            } else {
                break;
            }
        }

        // Priority 4: Untied token embedding if room remains after layers.
        if let Some(emb_spec) = self.owners.get(&self.token_embedding) {
            if !pinned.contains(&emb_spec.owner_id) && emb_spec.byte_len <= remaining_pin_budget {
                pinned.insert(emb_spec.owner_id);
            }
        }

        // If every owner ended up pinned, no prefetch worker is needed.
        let final_prefetch = if pinned.len() == self.owners.len() {
            0
        } else {
            effective_prefetch
        };
        (pinned, pinned_layers, final_prefetch)
    }
}
