//! Hardware-neutral Llama, Dhir, and sparse MoE causal decoder models and
//! autoregressive generation pipeline driven solely by `Backend`.
#![forbid(unsafe_code)]

mod config;
mod decoder;
mod generate;
pub mod moe;
mod preflight;
pub mod residency;

pub use config::{
    AttentionBiasMode, DecoderConfig, FeedForwardConfig, MoeConfig, QkNormKind,
    RouterScoreFunction, RoutingConfig, TopKSelectionOrder, OUTPUT_NORM, OUTPUT_WEIGHT,
    TOKEN_EMBEDDING,
};
pub use decoder::{load_from_slice, DecoderModel, WeightEncodingSummary};
pub use engine_kvcache::{
    KvCache, KvCacheConfig, KvCacheError, KvCacheMemoryStats, KvCacheSpec, SequenceId,
};
pub use generate::{
    generate, generate_streaming, generate_streaming_with_cache, GenerationConfig,
    GenerationExecutionMode, GenerationResult, GenerationTimings, PromptInput,
};
pub use moe::{
    compute_routing_plan, ExpertBatch, LayerRoutingTrace, MoeExecutionStats, RoutingPlan,
};
pub use preflight::DecoderPreflight;
pub use residency::{
    ExecutionPlan, ExecutionStage, ExpertRoleOwners, HybridCachePolicy, LayerFfnOwners,
    LayerRoleOwners, LayerStreamingGranularity, OwnerRoleCategory, OwnerSpec,
    ResidencyBudgetRequirements, ResidencyStats, TransientWeightLease, VocabStreamingMode,
    WeightGroupLease, WeightLease, WeightResidencyConfig, WeightResidencyManager,
    WeightResidencyPolicy, DEFAULT_RESIDENCY_IO_BUFFER_BYTES, MAX_PREFETCH_DEPTH,
    MAX_RESIDENCY_IO_BUFFER_BYTES, MIN_RESIDENCY_IO_BUFFER_BYTES, VOCAB_TILE_ROW_ALIGN,
};

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error(transparent)]
    Format(#[from] engine_format::Error),
    #[error(transparent)]
    Admission(#[from] engine_format::runtime::AdmissionError),
    #[error(transparent)]
    Backend(#[from] engine_backend::BackendError),
    #[error(transparent)]
    Tokenizer(#[from] engine_tokenizer::TokenizerError),
    #[error(transparent)]
    Sampling(#[from] engine_sampler::SamplingError),
    #[error("invalid model: {0}")]
    InvalidModel(String),
    #[error("invalid execution input: {0}")]
    InvalidInput(String),
}

pub type Result<T> = std::result::Result<T, ModelError>;
