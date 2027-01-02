use crate::config::{DecoderConfig, OUTPUT_WEIGHT, TOKEN_EMBEDDING};
use crate::residency::{ExecutionPlan, WeightResidencyConfig, WeightResidencyPolicy};
use engine_backend::ExecutionCapabilities;
use engine_format::runtime::{BackendCapabilities, Profile, TensorUse};
use engine_format::{DType, Index, TensorEncoding};
use std::collections::{BTreeMap, BTreeSet};

/// Hardware-neutral preflight adapter connecting `engine_format::runtime::AdmittedModel`
/// to any `engine_backend::Backend`'s `ExecutionCapabilities` and active
/// [`WeightResidencyConfig`].
#[derive(Debug, Clone)]
pub struct DecoderPreflight {
    capabilities: ExecutionCapabilities,
    residency: WeightResidencyConfig,
}

impl DecoderPreflight {
    pub fn new(capabilities: ExecutionCapabilities) -> Self {
        Self {
            capabilities,
            residency: WeightResidencyConfig::resident(),
        }
    }

    pub fn with_residency(
        capabilities: ExecutionCapabilities,
        residency: WeightResidencyConfig,
    ) -> Self {
        Self {
            capabilities,
            residency,
        }
    }
}

impl BackendCapabilities for DecoderPreflight {
    fn check_model(&self, profile: Profile, index: &Index) -> Result<(), String> {
        if !self.capabilities.supports_full_model_execution() {
            return Err(
                "backend does not support full decoder model execution yet \
                 (max_context_len == 0; GPU attention and KV cache operators are not yet implemented)"
                    .into(),
            );
        }
        let config = DecoderConfig::from_index(profile, index)?;
        if config.is_moe() && !self.capabilities.supports_moe {
            return Err(format!(
                "sparse Mixture-of-Experts profile {profile:?} is not supported by this backend \
                 (only qualified dense decoder profiles are admitted; GPU MoE execution is out of scope for Runtime 6C)"
            ));
        }
        if config.head_dim > self.capabilities.max_head_dim {
            return Err(format!(
                "model attention head_dim ({}) exceeds backend maximum supported head_dim ({})",
                config.head_dim, self.capabilities.max_head_dim
            ));
        }
        if self.residency.policy != WeightResidencyPolicy::Resident
            && !self.capabilities.supports_streaming_residency
        {
            return Err(format!(
                "weight residency policy {} is not supported by this backend (only resident loading is supported in Runtime 6C)",
                self.residency.policy
            ));
        }
        let expected = config.expected_roles();

        let mut present = BTreeSet::new();
        for tensor in index.tensors() {
            let Some(expected_shape) = expected.get(&tensor.name) else {
                return Err(format!("unexpected tensor role {:?}", tensor.name));
            };
            if &tensor.shape != expected_shape {
                return Err(format!(
                    "tensor role {:?} has shape {:?}, expected {expected_shape:?}",
                    tensor.name, tensor.shape
                ));
            }
            present.insert(tensor.name.as_str());
        }
        for name in expected.keys() {
            if !present.contains(name.as_str()) {
                return Err(format!("missing required tensor role {name:?}"));
            }
        }

        // Validate semantic embedding tie against validated owner descriptors.
        let emb = index
            .tensor_by_name(TOKEN_EMBEDDING)
            .ok_or_else(|| format!("missing {TOKEN_EMBEDDING:?}"))?;
        let out = index
            .tensor_by_name(OUTPUT_WEIGHT)
            .ok_or_else(|| format!("missing {OUTPUT_WEIGHT:?}"))?;
        if config.tied_embeddings {
            if out.shared_with != Some(emb.id) {
                return Err(format!(
                    "tied_embeddings is true, but {OUTPUT_WEIGHT:?} does not alias {TOKEN_EMBEDDING:?}"
                ));
            }
        } else if out.shared_with.is_some() {
            return Err(format!(
                "tied_embeddings is false, but {OUTPUT_WEIGHT:?} aliases tensor ID {:?}",
                out.shared_with
            ));
        }

        // Check aggregate or policy-appropriate weight memory budget
        // (aliases are never double-counted).
        let mut unique_owners: BTreeMap<u32, u64> = BTreeMap::new();
        for tensor in index.tensors() {
            let owner_id = tensor.shared_with.unwrap_or(tensor.id);
            let owner = index
                .tensor(owner_id)
                .ok_or_else(|| format!("missing owner tensor ID {owner_id}"))?;
            let bytes = owner.payload.end.saturating_sub(owner.payload.start);
            unique_owners.insert(owner_id, bytes);
        }
        let total_weight_bytes: u64 = unique_owners
            .values()
            .try_fold(0u64, |acc, &len| acc.checked_add(len))
            .ok_or_else(|| "aggregate weight byte count overflow".to_string())?;

        let effective_budget = self
            .residency
            .weight_memory_budget
            .unwrap_or(self.capabilities.max_weight_bytes)
            .min(self.capabilities.max_weight_bytes);

        match self.residency.policy {
            WeightResidencyPolicy::Resident => {
                if total_weight_bytes > effective_budget {
                    return Err(format!(
                        "unique model weight payload ({total_weight_bytes} bytes) exceeds backend budget ({effective_budget} bytes)"
                    ));
                }
            }
            WeightResidencyPolicy::Mapped => {
                // Mapped mode does not allocate all unique weights on the heap;
                // source and backend mapping support are validated by the residency manager.
            }
            WeightResidencyPolicy::Streaming | WeightResidencyPolicy::Hybrid => {
                if effective_budget == 0 {
                    return Err("configured weight memory budget must be positive".into());
                }
                let plan = ExecutionPlan::from_index(index, &config)
                    .map_err(|err| format!("failed to build execution plan: {err}"))?;
                let reqs = plan
                    .budget_requirements(&self.residency)
                    .map_err(|err| format!("failed to compute residency budget: {err}"))?;
                if effective_budget < reqs.selected_min_feasible_bytes {
                    return Err(format!(
                        "configured {} weight budget ({effective_budget} bytes) is below minimum feasible budget ({} bytes; largest tensor {:?} = {} bytes, largest layer = {} bytes, io_buffer = {} bytes)",
                        self.residency.policy,
                        reqs.selected_min_feasible_bytes,
                        reqs.largest_tensor_name,
                        reqs.largest_tensor_bytes,
                        reqs.largest_layer_bytes,
                        reqs.io_buffer_bytes
                    ));
                }
            }
        }
        Ok(())
    }

    fn check_tensor(&self, profile: Profile, tensor: TensorUse<'_>) -> Result<(), String> {
        let _ = profile;
        let op = DecoderConfig::role_op(&tensor.role.name)
            .ok_or_else(|| format!("unrecognized tensor role {:?}", tensor.role.name))?;

        // Re-check shape against the owner's geometry even for aliases.
        if tensor.role.shape != tensor.owner.shape {
            return Err(format!(
                "role shape {:?} differs from owner shape {:?}",
                tensor.role.shape, tensor.owner.shape
            ));
        }

        match tensor.encoding {
            TensorEncoding::Raw => {
                if !self.capabilities.supports_dense_dtype(tensor.owner.dtype) {
                    return Err(format!(
                        "dense dtype {} is not supported for {op} by this backend",
                        tensor.owner.dtype
                    ));
                }
                let actual_bytes = tensor
                    .owner
                    .payload
                    .end
                    .saturating_sub(tensor.owner.payload.start);
                if actual_bytes > self.capabilities.max_storage_buffer_bytes {
                    return Err(format!(
                        "dense tensor payload ({actual_bytes} bytes) exceeds backend max storage buffer size ({} bytes)",
                        self.capabilities.max_storage_buffer_bytes
                    ));
                }
            }
            TensorEncoding::Block(block) => {
                if tensor.owner.dtype != DType::F32 {
                    return Err(format!(
                        "packed block encoding {} requires logical dtype F32, got {}",
                        block.name(),
                        tensor.owner.dtype
                    ));
                }
                if !self.capabilities.supports_block_encoding(op, block) {
                    return Err(format!(
                        "packed block encoding {} is not supported for {op} by this backend",
                        block.name()
                    ));
                }
                let shape_usize = tensor
                    .role
                    .shape
                    .iter()
                    .map(|&d| {
                        usize::try_from(d)
                            .map_err(|_| format!("dimension {d} exceeds platform usize for {op}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let expected_bytes =
                    block.checked_payload_bytes(&shape_usize).ok_or_else(|| {
                        format!(
                            "shape {:?} is not aligned to {} block size {}",
                            tensor.role.shape,
                            block.name(),
                            block.block_elements()
                        )
                    })?;
                let actual_bytes = tensor
                    .owner
                    .payload
                    .end
                    .saturating_sub(tensor.owner.payload.start);
                if actual_bytes != expected_bytes as u64 {
                    return Err(format!(
                        "packed payload length ({actual_bytes} bytes) does not match expected {expected_bytes} bytes for {} shape {:?}",
                        block.name(),
                        tensor.role.shape
                    ));
                }
            }
        }
        Ok(())
    }
}
