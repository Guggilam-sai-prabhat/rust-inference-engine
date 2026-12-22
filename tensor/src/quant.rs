//! Canonical RIF 1.1 block quantization registry and scalar FP32 reference decoder.
//!
//! Defines the ten registered block encodings (`Q4_0` through `Q6_K`), their
//! checked row/payload geometry, finite scale validation, and bit-exact scalar
//! reference reconstruction using binary32 arithmetic without contraction.

use crate::{f16_bits_to_f32, DType};
use std::fmt;

/// Maximum logical tensor rank permitted for canonical block-quantized tensors.
pub const MAX_BLOCK_RANK: usize = 32;

/// Maximum logical element count of any registered block encoding (`Q2_K`..`Q6_K` = 256).
pub const MAX_BLOCK_ELEMENTS: usize = 256;

/// Scalar field type within a canonical packed quantization block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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

/// Named field descriptor within a canonical packed quantization block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

/// Error produced when validating or decoding a canonical quantization block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockError {
    InvalidBlockLength,
    NonFiniteScale,
    InvalidOutputLength,
}

impl fmt::Display for BlockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBlockLength => f.write_str("quantized block byte length"),
            Self::NonFiniteScale => f.write_str("nonfinite quantization parameter"),
            Self::InvalidOutputLength => f.write_str("reference decoder output block length"),
        }
    }
}

impl std::error::Error for BlockError {}

/// Canonical geometry and field layout specification for one block encoding.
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

    /// Validate that `block` has the exact byte length for this encoding and
    /// that all embedded `f16` scale / minimum parameters are finite.
    pub fn validate_block(&self, block: &[u8]) -> Result<(), BlockError> {
        if block.len() != self.bytes {
            return Err(BlockError::InvalidBlockLength);
        }
        for &offset in &self.scale_offsets[..self.scale_count] {
            // The binary16 exponent occupies bits 2..=6 of the high byte.
            if block[offset + 1] & 0x7c == 0x7c {
                return Err(BlockError::NonFiniteScale);
            }
        }
        Ok(())
    }
}

/// Canonical RIF 1.1 block encoding IDs.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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

    pub const fn name(self) -> &'static str {
        self.spec().name
    }

    pub const fn block_elements(self) -> usize {
        self.spec().elements
    }

    pub const fn block_bytes(self) -> usize {
        self.spec().bytes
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

    /// Checked encoded byte count for one row of `cols` logical elements.
    ///
    /// Returns `None` if `cols == 0`, `cols` is not a whole multiple of the
    /// block element count, or multiplication overflows `usize`.
    pub fn checked_row_bytes(self, cols: usize) -> Option<usize> {
        let spec = self.spec();
        if cols == 0 || cols % spec.elements != 0 {
            return None;
        }
        (cols / spec.elements).checked_mul(spec.bytes)
    }

    /// Checked canonical payload byte length for a row-major block tensor of
    /// logical `shape` (rank `1..=32`, all dimensions positive, innermost
    /// dimension a whole multiple of the block element count).
    pub fn checked_payload_bytes(self, shape: &[usize]) -> Option<usize> {
        let (&cols, outer) = shape.split_last()?;
        if shape.len() > MAX_BLOCK_RANK || shape.contains(&0) {
            return None;
        }
        let rows = outer.iter().copied().try_fold(1usize, usize::checked_mul)?;
        // Validate logical element count as well as physical byte count.
        rows.checked_mul(cols)?;
        let row_bytes = self.checked_row_bytes(cols)?;
        rows.checked_mul(row_bytes)
    }
}

impl fmt::Display for BlockEncoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Device-independent storage encoding for a model weight tensor: either dense
/// raw little-endian elements in `DType` or canonical RIF 1.1 packed blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightEncoding {
    Dense(DType),
    Block(BlockEncoding),
}

impl WeightEncoding {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Dense(dtype) => dtype.as_str(),
            Self::Block(block) => block.name(),
        }
    }

    pub const fn is_block(self) -> bool {
        matches!(self, Self::Block(_))
    }

    pub const fn block_encoding(self) -> Option<BlockEncoding> {
        match self {
            Self::Dense(_) => None,
            Self::Block(block) => Some(block),
        }
    }

    /// Logical scalar representation: the raw `DType` for dense weights, or
    /// `DType::F32` for canonical block-quantized weights.
    pub const fn logical_dtype(self) -> DType {
        match self {
            Self::Dense(dtype) => dtype,
            Self::Block(_) => DType::F32,
        }
    }

    /// Checked encoded byte length for a weight of logical `shape`.
    pub fn checked_payload_bytes(self, shape: &[usize]) -> Option<usize> {
        match self {
            Self::Dense(dtype) => dtype.checked_storage_bytes(shape),
            Self::Block(block) => block.checked_payload_bytes(shape),
        }
    }
}

impl fmt::Display for WeightEncoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Reconstruct a single validated or untrusted encoded block into exactly its
/// logical number of FP32 values.
///
/// Validates both slice lengths and finite binary16 scale parameters. All
/// arithmetic follows RIF 1.1 section 3.2 binary32 order without contraction.
pub fn decode_block(
    encoding: BlockEncoding,
    packed: &[u8],
    values: &mut [f32],
) -> Result<(), BlockError> {
    let spec = encoding.spec();
    spec.validate_block(packed)?;
    if values.len() != spec.elements {
        return Err(BlockError::InvalidOutputLength);
    }
    decode_block_validated(encoding, packed, values);
    Ok(())
}

/// Decode a single block whose byte length and finite half scale fields have
/// already been validated (for example during immutable weight upload).
///
/// Panics if `packed.len() != encoding.block_bytes()` or
/// `values.len() != encoding.block_elements()`.
pub fn decode_block_validated(encoding: BlockEncoding, packed: &[u8], values: &mut [f32]) {
    use BlockEncoding::*;
    match encoding {
        Q4_0 => decode_q4_0_block(
            packed,
            values
                .try_into()
                .expect("Q4_0 output slice must have 32 elements"),
        ),
        Q4_1 => decode_q4_1_block(
            packed,
            values
                .try_into()
                .expect("Q4_1 output slice must have 32 elements"),
        ),
        Q5_0 => decode_q5_0_block(
            packed,
            values
                .try_into()
                .expect("Q5_0 output slice must have 32 elements"),
        ),
        Q5_1 => decode_q5_1_block(
            packed,
            values
                .try_into()
                .expect("Q5_1 output slice must have 32 elements"),
        ),
        Q8_0 => decode_q8_0_block(
            packed,
            values
                .try_into()
                .expect("Q8_0 output slice must have 32 elements"),
        ),
        Q2_K => decode_q2_k_block(
            packed,
            values
                .try_into()
                .expect("Q2_K output slice must have 256 elements"),
        ),
        Q3_K => decode_q3_k_block(
            packed,
            values
                .try_into()
                .expect("Q3_K output slice must have 256 elements"),
        ),
        Q4_K => decode_q4_k_block(
            packed,
            values
                .try_into()
                .expect("Q4_K output slice must have 256 elements"),
        ),
        Q5_K => decode_q5_k_block(
            packed,
            values
                .try_into()
                .expect("Q5_K output slice must have 256 elements"),
        ),
        Q6_K => decode_q6_k_block(
            packed,
            values
                .try_into()
                .expect("Q6_K output slice must have 256 elements"),
        ),
    }
}

#[inline]
fn half_le(bytes: &[u8]) -> f32 {
    f16_bits_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

#[inline]
pub fn decode_q4_0_block(packed: &[u8], out: &mut [f32; 32]) {
    let d = half_le(&packed[0..2]);
    let qs = &packed[2..18];
    for (i, &byte) in qs.iter().enumerate() {
        out[i] = d * (i32::from(byte & 0x0f) - 8) as f32;
        out[i + 16] = d * (i32::from(byte >> 4) - 8) as f32;
    }
}

#[inline]
pub fn decode_q4_1_block(packed: &[u8], out: &mut [f32; 32]) {
    let d = half_le(&packed[0..2]);
    let m = half_le(&packed[2..4]);
    let qs = &packed[4..20];
    for (i, &byte) in qs.iter().enumerate() {
        out[i] = d * f32::from(byte & 0x0f) + m;
        out[i + 16] = d * f32::from(byte >> 4) + m;
    }
}

#[inline]
pub fn decode_q5_0_block(packed: &[u8], out: &mut [f32; 32]) {
    let d = half_le(&packed[0..2]);
    let qh = u32::from_le_bytes([packed[2], packed[3], packed[4], packed[5]]);
    let qs = &packed[6..22];
    for (i, &byte) in qs.iter().enumerate() {
        let h0 = (((qh >> i) & 1) << 4) as i32;
        let h1 = (((qh >> (i + 16)) & 1) << 4) as i32;
        out[i] = d * (i32::from(byte & 0x0f) + h0 - 16) as f32;
        out[i + 16] = d * (i32::from(byte >> 4) + h1 - 16) as f32;
    }
}

#[inline]
pub fn decode_q5_1_block(packed: &[u8], out: &mut [f32; 32]) {
    let d = half_le(&packed[0..2]);
    let m = half_le(&packed[2..4]);
    let qh = u32::from_le_bytes([packed[4], packed[5], packed[6], packed[7]]);
    let qs = &packed[8..24];
    for (i, &byte) in qs.iter().enumerate() {
        let h0 = (((qh >> i) & 1) << 4) as i32;
        let h1 = (((qh >> (i + 16)) & 1) << 4) as i32;
        out[i] = d * (i32::from(byte & 0x0f) + h0) as f32 + m;
        out[i + 16] = d * (i32::from(byte >> 4) + h1) as f32 + m;
    }
}

#[inline]
pub fn decode_q8_0_block(packed: &[u8], out: &mut [f32; 32]) {
    let d = half_le(&packed[0..2]);
    let qs = &packed[2..34];
    for (slot, &q) in out.iter_mut().zip(qs.iter()) {
        *slot = d * f32::from(q as i8);
    }
}

#[inline]
pub fn decode_q2_k_block(packed: &[u8], out: &mut [f32; 256]) {
    let sc = &packed[0..16];
    let qs = &packed[16..80];
    let d = half_le(&packed[80..82]);
    let dmin = half_le(&packed[82..84]);
    for group in 0..16 {
        let s = sc[group];
        let ds = d * f32::from(s & 15);
        let dm = dmin * f32::from(s >> 4);
        let half_block = group / 8;
        let plane = (group % 8) / 2;
        let shift = 2 * plane;
        let lane_base = 16 * (group % 2);
        let qs_slice = &qs[32 * half_block + lane_base..32 * half_block + lane_base + 16];
        let dst = &mut out[group * 16..group * 16 + 16];
        for (slot, &byte) in dst.iter_mut().zip(qs_slice.iter()) {
            let q = (byte >> shift) & 3;
            *slot = ds * f32::from(q) - dm;
        }
    }
}

#[inline]
pub fn decode_q3_k_block(packed: &[u8], out: &mut [f32; 256]) {
    let hm = &packed[0..32];
    let qs = &packed[32..96];
    let sc = &packed[96..108];
    let d = half_le(&packed[108..110]);
    for group in 0..16 {
        let low = (sc[group % 8] >> (4 * (group / 8))) & 15;
        let high = (sc[8 + group % 4] >> (2 * (group / 4))) & 3;
        let scale = i32::from(low | (high << 4)) - 32;
        let ds = d * scale as f32;
        let half_block = group / 8;
        let plane = (group % 8) / 2;
        let q_shift = 2 * plane;
        let hm_shift = group / 2;
        let lane_base = 16 * (group % 2);
        let qs_slice = &qs[32 * half_block + lane_base..32 * half_block + lane_base + 16];
        let hm_slice = &hm[lane_base..lane_base + 16];
        let dst = &mut out[group * 16..group * 16 + 16];
        for ((slot, &q_byte), &hm_byte) in dst.iter_mut().zip(qs_slice.iter()).zip(hm_slice.iter())
        {
            let mask_bit = (hm_byte >> hm_shift) & 1;
            let q = i32::from((q_byte >> q_shift) & 3) - 4 * i32::from(1 - mask_bit);
            *slot = ds * q as f32;
        }
    }
}

#[inline]
pub fn decode_q4_k_block(packed: &[u8], out: &mut [f32; 256]) {
    let d = half_le(&packed[0..2]);
    let dmin = half_le(&packed[2..4]);
    let sc = &packed[4..16];
    let qs = &packed[16..144];
    for group in 0..8 {
        let (scale, minimum) = scale_and_minimum(sc, group);
        let ds = d * f32::from(scale);
        let dm = dmin * f32::from(minimum);
        let shift = 4 * (group % 2);
        let qs_slice = &qs[32 * (group / 2)..32 * (group / 2) + 32];
        let dst = &mut out[group * 32..group * 32 + 32];
        for (slot, &byte) in dst.iter_mut().zip(qs_slice.iter()) {
            let q = (byte >> shift) & 15;
            *slot = ds * f32::from(q) - dm;
        }
    }
}

#[inline]
pub fn decode_q5_k_block(packed: &[u8], out: &mut [f32; 256]) {
    let d = half_le(&packed[0..2]);
    let dmin = half_le(&packed[2..4]);
    let sc = &packed[4..16];
    let qh = &packed[16..48];
    let qs = &packed[48..176];
    for group in 0..8 {
        let (scale, minimum) = scale_and_minimum(sc, group);
        let ds = d * f32::from(scale);
        let dm = dmin * f32::from(minimum);
        let shift = 4 * (group % 2);
        let qs_slice = &qs[32 * (group / 2)..32 * (group / 2) + 32];
        let dst = &mut out[group * 32..group * 32 + 32];
        for ((slot, &q_byte), &h_byte) in dst.iter_mut().zip(qs_slice.iter()).zip(qh.iter()) {
            let q = ((q_byte >> shift) & 15) | (((h_byte >> group) & 1) << 4);
            *slot = ds * f32::from(q) - dm;
        }
    }
}

#[inline]
pub fn decode_q6_k_block(packed: &[u8], out: &mut [f32; 256]) {
    let ql = &packed[0..128];
    let qh = &packed[128..192];
    let sc = &packed[192..208];
    let d = half_le(&packed[208..210]);
    for group in 0..16 {
        let ds = d * f32::from(sc[group] as i8);
        let half_block = group / 8;
        let plane = (group % 8) / 2;
        let lane_base = 16 * (group % 2);
        let ql_base = 64 * half_block + 32 * (plane % 2) + lane_base;
        let qh_base = 32 * half_block + lane_base;
        let ql_shift = 4 * (plane / 2);
        let qh_shift = 2 * plane;
        let ql_slice = &ql[ql_base..ql_base + 16];
        let qh_slice = &qh[qh_base..qh_base + 16];
        let dst = &mut out[group * 16..group * 16 + 16];
        for ((slot, &l_byte), &h_byte) in dst.iter_mut().zip(ql_slice.iter()).zip(qh_slice.iter()) {
            let low = (l_byte >> ql_shift) & 15;
            let high = (h_byte >> qh_shift) & 3;
            let q = i32::from(low | (high << 4)) - 32;
            *slot = ds * q as f32;
        }
    }
}

#[inline]
fn scale_and_minimum(sc: &[u8], group: usize) -> (u8, u8) {
    if group < 4 {
        (sc[group] & 63, sc[group + 4] & 63)
    } else {
        let low = sc[group + 4];
        (
            (low & 15) | ((sc[group - 4] >> 6) << 4),
            (low >> 4) | ((sc[group] >> 6) << 4),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_geometry_validates_alignment_and_overflow() {
        assert_eq!(BlockEncoding::Q4_0.checked_row_bytes(32), Some(18));
        assert_eq!(BlockEncoding::Q4_0.checked_row_bytes(33), None);
        assert_eq!(BlockEncoding::Q4_0.checked_row_bytes(0), None);
        assert_eq!(
            BlockEncoding::Q4_K.checked_payload_bytes(&[4, 512]),
            Some(4 * 288)
        );
        assert_eq!(BlockEncoding::Q4_K.checked_payload_bytes(&[4, 128]), None);
        assert_eq!(BlockEncoding::Q4_K.checked_payload_bytes(&[]), None);
        assert_eq!(BlockEncoding::Q4_K.checked_payload_bytes(&[0, 256]), None);
        assert_eq!(
            BlockEncoding::Q4_K.checked_payload_bytes(&[usize::MAX, 256]),
            None
        );
    }

    #[test]
    fn nonfinite_scale_is_rejected() {
        let mut block = [0u8; 18];
        block[0..2].copy_from_slice(&0x7c00u16.to_le_bytes()); // +inf
        let mut out = [0.0f32; 32];
        assert_eq!(
            decode_block(BlockEncoding::Q4_0, &block, &mut out),
            Err(BlockError::NonFiniteScale)
        );
    }
}
