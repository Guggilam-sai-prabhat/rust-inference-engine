//! Hardware-neutral Llama and Dhir causal decoder models driven solely by `Backend`.
#![forbid(unsafe_code)]

mod config;
mod decoder;
mod preflight;

pub use config::{DecoderConfig, QkNormKind, OUTPUT_NORM, OUTPUT_WEIGHT, TOKEN_EMBEDDING};
pub use decoder::{load_from_slice, DecoderModel};
pub use preflight::DecoderPreflight;

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error(transparent)]
    Format(#[from] engine_format::Error),
    #[error(transparent)]
    Admission(#[from] engine_format::runtime::AdmissionError),
    #[error(transparent)]
    Backend(#[from] engine_backend::BackendError),
    #[error("invalid model: {0}")]
    InvalidModel(String),
    #[error("invalid execution input: {0}")]
    InvalidInput(String),
}

pub type Result<T> = std::result::Result<T, ModelError>;
