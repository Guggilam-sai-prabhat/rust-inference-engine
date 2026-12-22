//! Hardware-neutral Llama and Dhir causal decoder models and autoregressive
//! generation pipeline driven solely by `Backend`.
#![forbid(unsafe_code)]

mod config;
mod decoder;
mod generate;
mod preflight;

pub use config::{DecoderConfig, QkNormKind, OUTPUT_NORM, OUTPUT_WEIGHT, TOKEN_EMBEDDING};
pub use decoder::{load_from_slice, DecoderModel, WeightEncodingSummary};
pub use engine_kvcache::{
    KvCache, KvCacheConfig, KvCacheError, KvCacheMemoryStats, KvCacheSpec, SequenceId,
};
pub use generate::{
    generate, generate_streaming, generate_streaming_with_cache, GenerationConfig,
    GenerationExecutionMode, GenerationResult, GenerationTimings, PromptInput,
};
pub use preflight::DecoderPreflight;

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
