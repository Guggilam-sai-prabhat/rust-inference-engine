//! Hardware-neutral admission checks for a validated RIF artifact.
use crate::source::WeightSource;
use crate::{DType, Error, Index, RifReader, TensorEncoding, TensorInfo};
use std::io::{Read, Seek};
use std::sync::Arc;

/// The normalized architecture ID and configuration revision are resolved
/// together. Container versions and source provenance are independent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Profile {
    LlamaV1,
    DhirV1,
    LlamaV2,
    DhirMoeV1,
    Qwen2V1,
    OlmoeV1,
}

/// Machine-readable architecture capability matrix describing what each
/// admitted RIF 1.1 profile supports and rejects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProfileCapabilities {
    pub profile: Profile,
    pub architecture: &'static str,
    pub configuration_version: u32,
    pub is_moe: bool,
    pub supports_safetensors_import: bool,
    pub supports_gguf_import: bool,
    pub qk_norm: &'static str,
    pub supports_qkv_bias: bool,
    pub supports_output_bias: bool,
    pub supports_mlp_bias: bool,
    pub supports_sliding_window: bool,
    pub supports_shared_experts: bool,
    pub supports_mixed_layer_schedules: bool,
    pub supports_router_bias: bool,
    pub supports_unnormalized_topk: bool,
    pub allows_padded_vocab: bool,
}

impl Profile {
    /// Complete ordered list of runtime-admitted architecture profiles.
    pub const ALL: &'static [Self] = &[
        Self::LlamaV1,
        Self::LlamaV2,
        Self::DhirV1,
        Self::DhirMoeV1,
        Self::Qwen2V1,
        Self::OlmoeV1,
    ];

    pub fn resolve(index: &Index) -> Result<Self, AdmissionError> {
        let metadata = index.metadata();
        match (
            metadata.architecture.as_str(),
            metadata.configuration_version,
        ) {
            ("org.rif.llama", 1) => Ok(Self::LlamaV1),
            ("org.rif.dhir", 1) => Ok(Self::DhirV1),
            ("org.rif.llama", 2) => Ok(Self::LlamaV2),
            ("org.rif.dhir_moe", 1) => Ok(Self::DhirMoeV1),
            ("org.rif.qwen2", 1) => Ok(Self::Qwen2V1),
            ("org.rif.olmoe", 1) => Ok(Self::OlmoeV1),
            (architecture, revision) => Err(AdmissionError::Profile {
                architecture: architecture.into(),
                revision,
            }),
        }
    }

    /// Return the static capability descriptor for this admitted profile.
    pub const fn capabilities(self) -> ProfileCapabilities {
        match self {
            Self::LlamaV1 => ProfileCapabilities {
                profile: self,
                architecture: "org.rif.llama",
                configuration_version: 1,
                is_moe: false,
                supports_safetensors_import: true,
                supports_gguf_import: false,
                qk_norm: "none",
                supports_qkv_bias: false,
                supports_output_bias: false,
                supports_mlp_bias: false,
                supports_sliding_window: false,
                supports_shared_experts: false,
                supports_mixed_layer_schedules: false,
                supports_router_bias: false,
                supports_unnormalized_topk: false,
                allows_padded_vocab: false,
            },
            Self::LlamaV2 => ProfileCapabilities {
                profile: self,
                architecture: "org.rif.llama",
                configuration_version: 2,
                is_moe: false,
                supports_safetensors_import: false,
                supports_gguf_import: true,
                qk_norm: "none",
                supports_qkv_bias: false,
                supports_output_bias: false,
                supports_mlp_bias: false,
                supports_sliding_window: false,
                supports_shared_experts: false,
                supports_mixed_layer_schedules: false,
                supports_router_bias: false,
                supports_unnormalized_topk: false,
                allows_padded_vocab: false,
            },
            Self::DhirV1 => ProfileCapabilities {
                profile: self,
                architecture: "org.rif.dhir",
                configuration_version: 1,
                is_moe: false,
                supports_safetensors_import: true,
                supports_gguf_import: true,
                qk_norm: "per_head_rms_before_rope",
                supports_qkv_bias: false,
                supports_output_bias: false,
                supports_mlp_bias: false,
                supports_sliding_window: false,
                supports_shared_experts: false,
                supports_mixed_layer_schedules: false,
                supports_router_bias: false,
                supports_unnormalized_topk: false,
                allows_padded_vocab: false,
            },
            Self::DhirMoeV1 => ProfileCapabilities {
                profile: self,
                architecture: "org.rif.dhir_moe",
                configuration_version: 1,
                is_moe: true,
                supports_safetensors_import: true,
                supports_gguf_import: true,
                qk_norm: "per_head_rms_before_rope",
                supports_qkv_bias: false,
                supports_output_bias: false,
                supports_mlp_bias: false,
                supports_sliding_window: false,
                supports_shared_experts: false,
                supports_mixed_layer_schedules: false,
                supports_router_bias: false,
                supports_unnormalized_topk: true,
                allows_padded_vocab: false,
            },
            Self::Qwen2V1 => ProfileCapabilities {
                profile: self,
                architecture: "org.rif.qwen2",
                configuration_version: 1,
                is_moe: false,
                supports_safetensors_import: true,
                supports_gguf_import: true,
                qk_norm: "none",
                supports_qkv_bias: true,
                supports_output_bias: false,
                supports_mlp_bias: false,
                supports_sliding_window: false,
                supports_shared_experts: false,
                supports_mixed_layer_schedules: false,
                supports_router_bias: false,
                supports_unnormalized_topk: false,
                allows_padded_vocab: true,
            },
            Self::OlmoeV1 => ProfileCapabilities {
                profile: self,
                architecture: "org.rif.olmoe",
                configuration_version: 1,
                is_moe: true,
                supports_safetensors_import: true,
                supports_gguf_import: true,
                qk_norm: "full_projection_rms_before_rope",
                supports_qkv_bias: false,
                supports_output_bias: false,
                supports_mlp_bias: false,
                supports_sliding_window: false,
                supports_shared_experts: false,
                supports_mixed_layer_schedules: false,
                supports_router_bias: false,
                supports_unnormalized_topk: true,
                allows_padded_vocab: true,
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TensorUse<'a> {
    /// The logical role, even when its bytes belong to another descriptor.
    pub role: &'a TensorInfo,
    pub owner: &'a TensorInfo,
    pub encoding: TensorEncoding,
}

/// A backend's preflight for token-ID execution. Implementations must reject
/// unsupported options and resources before constructing an executable model.
pub trait BackendCapabilities {
    /// Validate the profile's normalized configuration, complete role/shape
    /// set and semantic ties. Check the requested execution configuration and
    /// aggregate resource limits using the backend's own planning inputs.
    fn check_model(&self, profile: Profile, index: &Index) -> Result<(), String>;

    /// Validate this role's operation, shape, dtype and physical encoding.
    /// Called for every logical role, including aliases.
    fn check_tensor(&self, profile: Profile, tensor: TensorUse<'_>) -> Result<(), String>;
}

#[derive(Debug, thiserror::Error)]
pub enum AdmissionError {
    #[error("unsupported runtime profile {architecture:?} configuration revision {revision}")]
    Profile { architecture: String, revision: u32 },
    #[error("backend rejected {profile:?}: {reason}")]
    Model { profile: Profile, reason: String },
    #[error("backend rejected tensor role {role:?} ({encoding}, {dtype}): {reason}")]
    Tensor {
        role: String,
        encoding: &'static str,
        dtype: DType,
        reason: String,
    },
    #[error(transparent)]
    Storage(#[from] Error),
}

/// Carries the same validated reader through all checks and into backend setup.
/// Admission applies only to the backend and settings used for preflight.
#[derive(Debug)]
pub struct AdmittedModel<S> {
    profile: Profile,
    reader: RifReader<S>,
}

impl<S: Read + Seek> AdmittedModel<S> {
    pub fn admit(
        reader: RifReader<S>,
        backend: &impl BackendCapabilities,
    ) -> Result<Self, AdmissionError> {
        let index = reader.index();
        let profile = Profile::resolve(index)?;
        backend
            .check_model(profile, index)
            .map_err(|reason| AdmissionError::Model { profile, reason })?;
        for role in index.tensors() {
            let owner_id = role.shared_with.unwrap_or(role.id);
            let owner = index
                .tensor(owner_id)
                .ok_or(Error::TensorNotFound(owner_id))?;
            let encoding = owner.storage_encoding()?;
            backend
                .check_tensor(
                    profile,
                    TensorUse {
                        role,
                        owner,
                        encoding,
                    },
                )
                .map_err(|reason| AdmissionError::Tensor {
                    role: role.name.clone(),
                    encoding: encoding.name(),
                    dtype: owner.dtype,
                    reason,
                })?;
        }
        Ok(Self { profile, reader })
    }

    pub fn profile(&self) -> Profile {
        self.profile
    }

    /// Use the reader's bounded copy APIs or borrow payloads from a slice-backed
    /// reader. The underlying snapshot stays alive as long as the reader does.
    pub fn storage(&mut self) -> &mut RifReader<S> {
        &mut self.reader
    }

    /// Consume admission and return the resolved profile alongside the validated reader.
    pub fn into_parts(self) -> (Profile, RifReader<S>) {
        (self.profile, self.reader)
    }
}

/// Carries a validated [`WeightSource`] through full admission checks into
/// weight residency setup, keeping the immutable backing alive for the model's
/// entire lifetime.
#[derive(Debug)]
pub struct AdmittedWeightSource {
    profile: Profile,
    source: Arc<dyn WeightSource>,
}

impl AdmittedWeightSource {
    pub fn admit(
        source: Arc<dyn WeightSource>,
        backend: &impl BackendCapabilities,
    ) -> Result<Self, AdmissionError> {
        let index = source.index();
        let profile = Profile::resolve(index)?;
        backend
            .check_model(profile, index)
            .map_err(|reason| AdmissionError::Model { profile, reason })?;
        for role in index.tensors() {
            let owner_id = role.shared_with.unwrap_or(role.id);
            let owner = index
                .tensor(owner_id)
                .ok_or(Error::TensorNotFound(owner_id))?;
            let encoding = owner.storage_encoding()?;
            backend
                .check_tensor(
                    profile,
                    TensorUse {
                        role,
                        owner,
                        encoding,
                    },
                )
                .map_err(|reason| AdmissionError::Tensor {
                    role: role.name.clone(),
                    encoding: encoding.name(),
                    dtype: owner.dtype,
                    reason,
                })?;
        }
        Ok(Self { profile, source })
    }

    pub fn profile(&self) -> Profile {
        self.profile
    }

    pub fn source(&self) -> &Arc<dyn WeightSource> {
        &self.source
    }

    pub fn into_parts(self) -> (Profile, Arc<dyn WeightSource>) {
        (self.profile, self.source)
    }
}
