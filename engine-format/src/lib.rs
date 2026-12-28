//! Native RIF 1.1 container IO.
#![forbid(unsafe_code)]

pub mod checkpoint;
mod encoding;
mod metadata;
mod reader;
pub mod reference;
pub mod runtime;
pub mod source;
mod wire;
mod writer;

pub use encoding::{BlockEncoding, BlockField, BlockFieldType, BlockSpec, TensorEncoding};
pub use engine_tensor::DType;
pub use engine_weights::{MappedPrivateSnapshot, PrivateSnapshot};
pub use metadata::{Conversion, ModelMetadata, Provenance};
pub use reader::{Index, RifOpenTimings, RifReader, SectionInfo, TensorInfo};
pub use source::{
    GroupReadStats, MappedPayloadView, MappedRifWeightSource, ModelIdentity, RifWeightSource,
    SharedBytes, TensorDescriptor, WeightSource, WeightSourceKind,
};
pub use writer::{write, SectionInput, TensorInput, TensorSource};

/// Admission limits applied before reading or allocating from declared lengths.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_file_bytes: u64,
    pub max_sections: u32,
    pub max_metadata_bytes: usize,
    pub max_tensor_directory_bytes: usize,
    pub max_tensors: u32,
    pub max_name_bytes: usize,
    /// Maximum for an owned payload read. Use streaming for larger tensors.
    pub max_payload_read_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_file_bytes: 1 << 40,
            max_sections: 256,
            max_metadata_bytes: 1 << 20,
            max_tensor_directory_bytes: 32 << 20,
            max_tensors: 100_000,
            max_name_bytes: 4096,
            max_payload_read_bytes: 64 << 20,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid RIF magic")]
    Magic,
    #[error("unsupported RIF version 1.0; reconvert the original model with engine convert to produce RIF 1.1")]
    LegacyVersion,
    #[error("unsupported RIF version {major}.{minor}; expected 1.1")]
    UnsupportedVersion { major: u16, minor: u16 },
    #[error("unsupported required RIF section {0:#x}")]
    UnsupportedSection(u32),
    #[error("unsupported RIF tensor {field} {code}")]
    UnsupportedTensor { field: &'static str, code: u16 },
    #[error("unsupported logical dtype {0}")]
    UnsupportedDType(DType),
    #[error("invalid RIF: {0}")]
    Invalid(&'static str),
    #[error("RIF integer overflow")]
    Overflow,
    #[error("RIF resource limit exceeded: {0}")]
    Limit(&'static str),
    #[error("RIF header/directory checksum mismatch")]
    DirectoryChecksum,
    #[error("RIF section {0:#x} checksum mismatch")]
    SectionChecksum(u32),
    #[error("unknown RIF tensor ID {0}")]
    TensorNotFound(u32),
    #[error("unknown RIF section {0:#x}")]
    SectionNotFound(u32),
    #[error("truncated RIF data")]
    Truncated,
    #[error("invalid RIF metadata: {0}")]
    Metadata(#[from] serde_json::Error),
    #[error("RIF IO: {0}")]
    Io(#[source] std::io::Error),
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        if error.kind() == std::io::ErrorKind::UnexpectedEof {
            Self::Truncated
        } else {
            Self::Io(error)
        }
    }
}

pub(crate) type Result<T> = std::result::Result<T, Error>;

pub const TOKENIZER: u32 = 0x10;
pub const CHAT_TEMPLATES: u32 = 0x11;
pub const GENERATION_DEFAULTS: u32 = 0x12;
pub const QUANTIZATION_METADATA: u32 = 0x13;
pub const BACKEND_PACKING: u32 = 0x14;
