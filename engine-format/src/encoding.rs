use crate::wire::{self, MAX_RANK, RAW, ROW_MAJOR};
use crate::{DType, Error, Result};
pub use engine_tensor::{BlockEncoding, BlockError, BlockField, BlockFieldType, BlockSpec};
use std::io::Read;

const ROW_MAJOR_BLOCKS: u16 = 2;

pub(crate) fn map_block_error(err: BlockError) -> Error {
    match err {
        BlockError::InvalidBlockLength => Error::Invalid("quantized block byte length"),
        BlockError::NonFiniteScale => Error::Invalid("nonfinite quantization parameter"),
        BlockError::InvalidOutputLength => Error::Invalid("reference decoder output block length"),
    }
}

/// On-disk tensor encoding. Its layout is fixed by the canonical registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorEncoding {
    Raw,
    Block(BlockEncoding),
}

impl TensorEncoding {
    pub const fn id(self) -> u16 {
        match self {
            Self::Raw => RAW,
            Self::Block(block) => block.id(),
        }
    }

    pub const fn layout(self) -> u16 {
        match self {
            Self::Raw => ROW_MAJOR,
            Self::Block(_) => ROW_MAJOR_BLOCKS,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Block(block) => block.spec().name,
        }
    }

    pub(crate) fn from_record(id: u16, layout: u16) -> Result<Self> {
        let encoding = if id == RAW {
            Self::Raw
        } else {
            Self::Block(BlockEncoding::from_id(id).ok_or(Error::UnsupportedTensor {
                field: "encoding",
                code: id,
            })?)
        };
        if layout != encoding.layout() {
            return Err(Error::UnsupportedTensor {
                field: "layout",
                code: layout,
            });
        }
        Ok(encoding)
    }

    /// Checked canonical payload length, independent of any container alignment.
    pub fn payload_len(self, dtype: DType, shape: &[u64]) -> Result<u64> {
        let Self::Block(block) = self else {
            return wire::storage_size(dtype, shape);
        };
        if dtype != DType::F32 {
            return Err(Error::Invalid(
                "quantized tensors require logical F32 dtype",
            ));
        }
        let Some((&columns, outer)) = shape.split_last() else {
            return Err(Error::Invalid("quantized tensors require nonzero rank"));
        };
        if shape.len() > MAX_RANK || shape.contains(&0) {
            return Err(Error::Invalid("quantized tensor rank or zero dimension"));
        }
        let spec = block.spec();
        let elements = spec.elements as u64;
        if columns % elements != 0 {
            return Err(Error::Invalid(
                "quantized row width is not a multiple of the block size",
            ));
        }
        let multiply = |a: u64, b: u64| a.checked_mul(b).ok_or(Error::Overflow);
        let rows = outer.iter().copied().try_fold(1, multiply)?;
        multiply(rows, columns)?;
        let row_bytes = multiply(columns / elements, spec.bytes as u64)?;
        multiply(rows, row_bytes)
    }

    pub(crate) fn transfer(
        self,
        input: &mut (impl Read + ?Sized),
        len: u64,
        consume: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        self.transfer_buffered(input, len, &mut [0u8; 64 * 1024], consume)
    }

    pub(crate) fn transfer_buffered(
        self,
        input: &mut (impl Read + ?Sized),
        len: u64,
        buffer: &mut [u8],
        mut consume: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let Self::Block(block) = self else {
            return wire::transfer_buffered(input, len, buffer, consume);
        };
        let spec = block.spec();
        let capacity = buffer.len() / spec.bytes * spec.bytes;
        if len % spec.bytes as u64 != 0 || capacity == 0 {
            return Err(Error::Invalid("quantized payload or buffer block length"));
        }
        // read_exact reassembles short reads. Each completed transfer chunk
        // ends on a block boundary even when the underlying reads do not.
        wire::transfer_buffered(input, len, &mut buffer[..capacity], |bytes| {
            for block in bytes.chunks_exact(spec.bytes) {
                spec.validate_block(block).map_err(map_block_error)?;
            }
            consume(bytes)
        })
    }
}
