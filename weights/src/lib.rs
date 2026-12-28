//! Untrusted model-weight import. No inference or device logic belongs here.
#![deny(unsafe_code)]

mod safetensors;
mod snapshot;
pub use safetensors::{
    validate_bytes, Error, Index, LoadLimits, MappedSafetensors, SnapshotSafetensors, TensorInfo,
    TensorReader, TensorView, MAX_HEADER_BYTES, MAX_METADATA_ENTRIES, MAX_RANK, MAX_TENSORS,
};
pub use snapshot::{MappedPrivateSnapshot, PrivateSnapshot};
