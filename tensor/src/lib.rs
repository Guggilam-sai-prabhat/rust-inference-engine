//! Device-independent tensor vocabulary. No backend or file-format dependencies.
#![forbid(unsafe_code)]

pub mod quant;

pub use quant::{
    decode_block, decode_block_validated, BlockEncoding, BlockError, BlockField, BlockFieldType,
    BlockSpec, WeightEncoding, MAX_BLOCK_ELEMENTS, MAX_BLOCK_RANK,
};

use std::fmt;
use std::str::FromStr;

/// Element encodings understood by the importer, not a promise of kernel support.
/// Packed import types are not the engine's future GGUF quantization blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    BF16,
    F32,
    F64,
    C64,
    F4,
    F6E2M3,
    F6E3M2,
    F8E5M2,
    F8E4M3,
    F8E8M0,
    F8E4M3Fnuz,
    F8E5M2Fnuz,
}

impl DType {
    pub const fn bits(self) -> usize {
        match self {
            Self::F4 => 4,
            Self::F6E2M3 | Self::F6E3M2 => 6,
            Self::Bool
            | Self::U8
            | Self::I8
            | Self::F8E5M2
            | Self::F8E4M3
            | Self::F8E8M0
            | Self::F8E4M3Fnuz
            | Self::F8E5M2Fnuz => 8,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 16,
            Self::U32 | Self::I32 | Self::F32 => 32,
            Self::U64 | Self::I64 | Self::F64 | Self::C64 => 64,
        }
    }
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::U16 => "U16",
            Self::I16 => "I16",
            Self::U32 => "U32",
            Self::I32 => "I32",
            Self::U64 => "U64",
            Self::I64 => "I64",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F32 => "F32",
            Self::F64 => "F64",
            Self::C64 => "C64",
            Self::F4 => "F4",
            Self::F6E2M3 => "F6_E2M3",
            Self::F6E3M2 => "F6_E3M2",
            Self::F8E5M2 => "F8_E5M2",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E8M0 => "F8_E8M0",
            Self::F8E4M3Fnuz => "F8_E4M3FNUZ",
            Self::F8E5M2Fnuz => "F8_E5M2FNUZ",
        }
    }
    /// Returns `true` for dense floating-point storage types (`F32`, `F16`, `BF16`).
    pub const fn is_dense_float(self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }

    /// Validates nonzero dimensions even for empty tensors, since future
    /// kernels can derive strides from them. Scalars have one element.
    pub fn checked_storage_bytes(self, dims: &[usize]) -> Option<usize> {
        let bits = dims
            .iter()
            .filter(|&&d| d != 0)
            .try_fold(self.bits(), |acc, &d| acc.checked_mul(d))?;
        let bits = if dims.contains(&0) { 0 } else { bits };
        if bits % 8 == 0 {
            Some(bits / 8)
        } else {
            None
        }
    }
}

/// Convert IEEE 754 binary16 bits to binary32.
///
/// Preserves signed zero, subnormals, normals, infinities, and NaNs.
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    match exp {
        0 => {
            if frac == 0 {
                f32::from_bits(sign)
            } else {
                // Subnormal binary16 values are exact integer multiples of 2^-24.
                let magnitude = frac as f32 * f32::from_bits(0x3380_0000);
                f32::from_bits(magnitude.to_bits() | sign)
            }
        }
        0x1f => {
            if frac == 0 {
                f32::from_bits(sign | 0x7f80_0000)
            } else {
                // Preserve quiet/payload bits while ensuring NaN.
                f32::from_bits(sign | 0x7fc0_0000 | (frac << 13))
            }
        }
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13)),
    }
}

/// Convert IEEE-style bfloat16 bits to binary32.
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnknownDType;
impl fmt::Display for UnknownDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("unsupported tensor dtype")
    }
}
impl std::error::Error for UnknownDType {}

impl FromStr for DType {
    type Err = UnknownDType;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s {
            "BOOL" => Self::Bool,
            "U8" => Self::U8,
            "I8" => Self::I8,
            "U16" => Self::U16,
            "I16" => Self::I16,
            "U32" => Self::U32,
            "I32" => Self::I32,
            "U64" => Self::U64,
            "I64" => Self::I64,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "F32" => Self::F32,
            "F64" => Self::F64,
            "C64" => Self::C64,
            "F4" => Self::F4,
            "F6_E2M3" => Self::F6E2M3,
            "F6_E3M2" => Self::F6E3M2,
            "F8_E5M2" => Self::F8E5M2,
            "F8_E4M3" => Self::F8E4M3,
            "F8_E8M0" => Self::F8E8M0,
            "F8_E4M3FNUZ" => Self::F8E4M3Fnuz,
            "F8_E5M2FNUZ" => Self::F8E5M2Fnuz,
            _ => return Err(UnknownDType),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scalar_empty_packed_and_overflow() {
        assert_eq!(DType::F32.checked_storage_bytes(&[]), Some(4));
        assert_eq!(DType::F32.checked_storage_bytes(&[3, 0, 7]), Some(0));
        assert_eq!(DType::F32.checked_storage_bytes(&[0, usize::MAX]), None);
        assert_eq!(DType::F4.checked_storage_bytes(&[2]), Some(1));
        assert_eq!(DType::F6E2M3.checked_storage_bytes(&[4]), Some(3));
        assert_eq!(DType::F4.checked_storage_bytes(&[1]), None);
    }

    #[test]
    fn f16_and_bf16_conversions_preserve_special_values() {
        assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xc000), -2.0);
        // Smallest positive f16 subnormal: 2^-24
        assert_eq!(f16_bits_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f16_bits_to_f32(0x8001), -2.0f32.powi(-24));
        // Largest f16 subnormal: 1023 * 2^-24
        assert_eq!(f16_bits_to_f32(0x03ff), 1023.0 * 2.0f32.powi(-24));
        assert_eq!(f16_bits_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_bits_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(f16_bits_to_f32(0x7e00).is_nan());

        assert_eq!(bf16_bits_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(bf16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(bf16_bits_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_bits_to_f32(0xc000), -2.0);
        assert_eq!(bf16_bits_to_f32(0x7f80), f32::INFINITY);
        assert!(bf16_bits_to_f32(0x7fc0).is_nan());
    }
}
