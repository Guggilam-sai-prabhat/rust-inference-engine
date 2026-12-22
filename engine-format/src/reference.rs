//! Scalar reference reconstruction of canonical RIF 1.1 blocks.
use crate::encoding::map_block_error;
use crate::{BlockEncoding, Result};

/// Reconstruct a single encoded block into exactly its logical number of values.
///
/// Both slices must match the registry's block size. Multiplication and
/// addition/subtraction use ordinary binary32 operations without contraction.
pub fn decode_block(encoding: BlockEncoding, packed: &[u8], values: &mut [f32]) -> Result<()> {
    engine_tensor::decode_block(encoding, packed, values).map_err(map_block_error)
}
