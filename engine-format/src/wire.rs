use crate::{DType, Error, Result};
use std::io::{self, Read, Write};

pub(crate) const VERSION: (u16, u16) = (1, 1);
pub(crate) const MAGIC: &[u8; 8] = b"RIF\0\r\n\x1a\n";
pub(crate) const HEADER_SIZE: usize = 32;
pub(crate) const ENTRY_SIZE: usize = 24;
pub(crate) const RECORD_SIZE: usize = 40;
pub(crate) const ALIGN: u64 = 64;
pub(crate) const MAX_RANK: usize = 32;
pub(crate) const MODEL: u32 = 1;
pub(crate) const TENSORS: u32 = 2;
pub(crate) const WEIGHTS: u32 = 3;
pub(crate) const REQUIRED: u32 = 1;
pub(crate) const RAW: u16 = 1;
pub(crate) const ROW_MAJOR: u16 = 1;

pub(crate) fn known_required(id: u32) -> bool {
    matches!(id, MODEL | TENSORS | WEIGHTS)
}

pub(crate) fn add(start: u64, len: u64) -> Result<u64> {
    start.checked_add(len).ok_or(Error::Overflow)
}

pub(crate) fn align(offset: u64) -> Result<u64> {
    add(offset, (ALIGN - offset % ALIGN) % ALIGN)
}

pub(crate) fn dtype(code: u16) -> Result<DType> {
    match code {
        1 => Ok(DType::F32),
        2 => Ok(DType::F16),
        3 => Ok(DType::BF16),
        4 => Ok(DType::U8),
        5 => Ok(DType::I32),
        _ => Err(Error::UnsupportedTensor {
            field: "dtype",
            code,
        }),
    }
}

pub(crate) fn dtype_code(dtype: DType) -> Result<u16> {
    match dtype {
        DType::F32 => Ok(1),
        DType::F16 => Ok(2),
        DType::BF16 => Ok(3),
        DType::U8 => Ok(4),
        DType::I32 => Ok(5),
        _ => Err(Error::UnsupportedDType(dtype)),
    }
}

pub(crate) fn storage_size(dtype: DType, shape: &[u64]) -> Result<u64> {
    dtype_code(dtype)?;
    if shape.len() > MAX_RANK {
        return Err(Error::Invalid("tensor rank exceeds 32"));
    }
    let bytes = shape
        .iter()
        .copied()
        .filter(|&dim| dim != 0)
        .try_fold((dtype.bits() / 8) as u64, |product, dim| {
            product.checked_mul(dim).ok_or(Error::Overflow)
        })?;
    Ok(if shape.contains(&0) { 0 } else { bytes })
}

pub(crate) trait ReadLe: Read {
    fn array<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut bytes = [0; N];
        self.read_exact(&mut bytes)?;
        Ok(bytes)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.array::<1>()?[0])
    }
    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
}
impl<R: Read + ?Sized> ReadLe for R {}

pub(crate) fn buffer(len: usize, label: &'static str) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| Error::Limit(label))?;
    bytes.resize(len, 0);
    Ok(bytes)
}

pub(crate) fn read_padding(input: &mut impl Read, count: u64) -> Result<()> {
    let mut bytes = [0; ALIGN as usize];
    input.read_exact(&mut bytes[..count as usize])?;
    if bytes[..count as usize].iter().any(|&byte| byte != 0) {
        return Err(Error::Invalid("nonzero alignment padding"));
    }
    Ok(())
}

pub(crate) fn write_padding(output: &mut impl Write, count: u64) -> Result<()> {
    output.write_all(&[0; ALIGN as usize][..count as usize])?;
    Ok(())
}

const fn crc_table() -> [u32; 256] {
    let mut table = [0; 256];
    let mut index = 0;
    while index < table.len() {
        let mut value = index as u32;
        let mut bit = 0;
        while bit < 8 {
            value = (value >> 1) ^ if value & 1 != 0 { 0xedb8_8320 } else { 0 };
            bit += 1;
        }
        table[index] = value;
        index += 1;
    }
    table
}

const CRC_TABLE: [u32; 256] = crc_table();

pub(crate) struct Crc(u32);

impl Crc {
    pub(crate) fn new() -> Self {
        Self(u32::MAX)
    }

    pub(crate) fn update(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 >> 8) ^ CRC_TABLE[((self.0 as u8) ^ byte) as usize];
        }
    }

    pub(crate) fn finish(self) -> u32 {
        !self.0
    }
}

pub(crate) fn transfer(
    input: &mut (impl Read + ?Sized),
    count: u64,
    consume: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let mut buf = [0; 64 * 1024];
    transfer_buffered(input, count, &mut buf, consume)
}

pub(crate) fn transfer_buffered(
    input: &mut (impl Read + ?Sized),
    count: u64,
    buf: &mut [u8],
    mut consume: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    assert!(!buf.is_empty());
    let mut remaining = count;
    while remaining != 0 {
        let chunk = remaining.min(buf.len() as u64) as usize;
        input.read_exact(&mut buf[..chunk])?;
        consume(&buf[..chunk])?;
        remaining -= chunk as u64;
    }
    Ok(())
}

pub(crate) fn require_eof(input: &mut (impl Read + ?Sized), message: &'static str) -> Result<()> {
    match input.array::<1>() {
        Ok(_) => Err(Error::Invalid(message)),
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Ok(()),
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_reference_vector() {
        let mut crc = Crc::new();
        crc.update(b"1234");
        crc.update(b"56789");
        assert_eq!(crc.finish(), 0xcbf4_3926);
    }

    #[test]
    fn checked_wire_arithmetic() {
        assert_eq!(align(64).unwrap(), 64);
        assert_eq!(align(65).unwrap(), 128);
        assert!(matches!(align(u64::MAX), Err(Error::Overflow)));
        assert_eq!(storage_size(DType::F32, &[]).unwrap(), 4);
        assert_eq!(storage_size(DType::BF16, &[4, 0, 8]).unwrap(), 0);
        assert!(matches!(
            storage_size(DType::F16, &[0, u64::MAX]),
            Err(Error::Overflow)
        ));
    }
}
