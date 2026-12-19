use crate::wire::{self, MAX_RANK, RAW, ROW_MAJOR};
use crate::{DType, Error, Result};
use std::io::Read;

const ROW_MAJOR_BLOCKS: u16 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockFieldType {
    F16,
    U8,
    I8,
    U32Le,
}

impl BlockFieldType {
    pub const fn bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::U8 | Self::I8 => 1,
            Self::U32Le => 4,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BlockField {
    pub name: &'static str,
    pub offset: usize,
    pub field_type: BlockFieldType,
    pub count: usize,
}

impl BlockField {
    const fn new(
        name: &'static str,
        offset: usize,
        field_type: BlockFieldType,
        count: usize,
    ) -> Self {
        Self {
            name,
            offset,
            field_type,
            count,
        }
    }

    pub const fn byte_len(self) -> usize {
        self.count * self.field_type.bytes()
    }
}

#[derive(Debug)]
pub struct BlockSpec {
    pub name: &'static str,
    pub elements: usize,
    pub bytes: usize,
    pub fields: &'static [BlockField],
    scale_offsets: [usize; 2],
    scale_count: usize,
}

impl BlockSpec {
    const fn new(name: &'static str, elements: usize, fields: &'static [BlockField]) -> Self {
        let mut bytes = 0;
        let mut scale_offsets = [0; 2];
        let mut scale_count = 0;
        let mut index = 0;
        while index < fields.len() {
            let field = fields[index];
            assert!(field.offset == bytes);
            if matches!(field.field_type, BlockFieldType::F16) {
                assert!(field.count == 1);
                scale_offsets[scale_count] = field.offset;
                scale_count += 1;
            }
            bytes += field.byte_len();
            index += 1;
        }
        Self {
            name,
            elements,
            bytes,
            fields,
            scale_offsets,
            scale_count,
        }
    }

    pub(crate) fn validate_block(&self, block: &[u8]) -> Result<()> {
        if block.len() != self.bytes {
            return Err(Error::Invalid("quantized block byte length"));
        }
        for &offset in &self.scale_offsets[..self.scale_count] {
            // The exponent occupies bits 2 through 6 of the high byte.
            if block[offset + 1] & 0x7c == 0x7c {
                return Err(Error::Invalid("nonfinite quantization parameter"));
            }
        }
        Ok(())
    }
}

/// Canonical RIF 1.1 block encoding IDs.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum BlockEncoding {
    Q4_0 = 0x0100,
    Q4_1 = 0x0101,
    Q5_0 = 0x0102,
    Q5_1 = 0x0103,
    Q8_0 = 0x0104,
    Q2_K = 0x0110,
    Q3_K = 0x0111,
    Q4_K = 0x0112,
    Q5_K = 0x0113,
    Q6_K = 0x0114,
}

impl BlockEncoding {
    pub const ALL: [Self; 10] = [
        Self::Q4_0,
        Self::Q4_1,
        Self::Q5_0,
        Self::Q5_1,
        Self::Q8_0,
        Self::Q2_K,
        Self::Q3_K,
        Self::Q4_K,
        Self::Q5_K,
        Self::Q6_K,
    ];

    pub const fn id(self) -> u16 {
        self as u16
    }

    pub fn from_id(id: u16) -> Option<Self> {
        Self::ALL.into_iter().find(|encoding| encoding.id() == id)
    }

    pub const fn spec(self) -> &'static BlockSpec {
        use BlockFieldType::*;
        match self {
            Self::Q4_0 => {
                const {
                    const FIELDS: &[BlockField] = &[
                        BlockField::new("d", 0, F16, 1),
                        BlockField::new("qs", 2, U8, 16),
                    ];
                    &BlockSpec::new("Q4_0", 32, FIELDS)
                }
            }
            Self::Q4_1 => {
                const {
                    const FIELDS: &[BlockField] = &[
                        BlockField::new("d", 0, F16, 1),
                        BlockField::new("m", 2, F16, 1),
                        BlockField::new("qs", 4, U8, 16),
                    ];
                    &BlockSpec::new("Q4_1", 32, FIELDS)
                }
            }
            Self::Q5_0 => {
                const {
                    const FIELDS: &[BlockField] = &[
                        BlockField::new("d", 0, F16, 1),
                        BlockField::new("qh", 2, U32Le, 1),
                        BlockField::new("qs", 6, U8, 16),
                    ];
                    &BlockSpec::new("Q5_0", 32, FIELDS)
                }
            }
            Self::Q5_1 => {
                const {
                    const FIELDS: &[BlockField] = &[
                        BlockField::new("d", 0, F16, 1),
                        BlockField::new("m", 2, F16, 1),
                        BlockField::new("qh", 4, U32Le, 1),
                        BlockField::new("qs", 8, U8, 16),
                    ];
                    &BlockSpec::new("Q5_1", 32, FIELDS)
                }
            }
            Self::Q8_0 => {
                const {
                    const FIELDS: &[BlockField] = &[
                        BlockField::new("d", 0, F16, 1),
                        BlockField::new("qs", 2, I8, 32),
                    ];
                    &BlockSpec::new("Q8_0", 32, FIELDS)
                }
            }
            Self::Q2_K => {
                const {
                    const FIELDS: &[BlockField] = &[
                        BlockField::new("sc", 0, U8, 16),
                        BlockField::new("qs", 16, U8, 64),
                        BlockField::new("d", 80, F16, 1),
                        BlockField::new("dmin", 82, F16, 1),
                    ];
                    &BlockSpec::new("Q2_K", 256, FIELDS)
                }
            }
            Self::Q3_K => {
                const {
                    const FIELDS: &[BlockField] = &[
                        BlockField::new("hm", 0, U8, 32),
                        BlockField::new("qs", 32, U8, 64),
                        BlockField::new("sc", 96, U8, 12),
                        BlockField::new("d", 108, F16, 1),
                    ];
                    &BlockSpec::new("Q3_K", 256, FIELDS)
                }
            }
            Self::Q4_K => {
                const {
                    const FIELDS: &[BlockField] = &[
                        BlockField::new("d", 0, F16, 1),
                        BlockField::new("dmin", 2, F16, 1),
                        BlockField::new("sc", 4, U8, 12),
                        BlockField::new("qs", 16, U8, 128),
                    ];
                    &BlockSpec::new("Q4_K", 256, FIELDS)
                }
            }
            Self::Q5_K => {
                const {
                    const FIELDS: &[BlockField] = &[
                        BlockField::new("d", 0, F16, 1),
                        BlockField::new("dmin", 2, F16, 1),
                        BlockField::new("sc", 4, U8, 12),
                        BlockField::new("qh", 16, U8, 32),
                        BlockField::new("qs", 48, U8, 128),
                    ];
                    &BlockSpec::new("Q5_K", 256, FIELDS)
                }
            }
            Self::Q6_K => {
                const {
                    const FIELDS: &[BlockField] = &[
                        BlockField::new("ql", 0, U8, 128),
                        BlockField::new("qh", 128, U8, 64),
                        BlockField::new("sc", 192, I8, 16),
                        BlockField::new("d", 208, F16, 1),
                    ];
                    &BlockSpec::new("Q6_K", 256, FIELDS)
                }
            }
        }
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
                spec.validate_block(block)?;
            }
            consume(bytes)
        })
    }
}
