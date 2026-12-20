//! Bounded binary parsers for RIF 1.1 auxiliary tokenizer, chat, and generation sections.

use crate::{Result, TokenizerError};
use std::collections::{btree_map::Entry, BTreeMap};

/// Maximum aggregate size of a single auxiliary section read into memory (64 MiB).
pub const MAX_SECTION_BYTES: usize = 64 << 20;
const MAX_GGTK_ENTRIES: u64 = 65_536;
const MAX_GGTK_ARRAY_ELEMENTS: u64 = 4_000_000;
const MAX_GGTK_STRING_BYTES: u64 = 4 << 20;
const MAX_GGTK_NESTING: u8 = 4;

/// Parsed `HFAS` v1 asset bundle (used by RIF sections `0x10` and `0x11`).
#[derive(Debug, Clone)]
pub struct HfasBundle {
    pub files: BTreeMap<String, Vec<u8>>,
}

impl HfasBundle {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_SECTION_BYTES {
            return Err(TokenizerError::Limit(format!(
                "HFAS bundle exceeds limit ({} > {MAX_SECTION_BYTES} bytes)",
                bytes.len()
            )));
        }
        if bytes.len() < 8 {
            return Err(TokenizerError::MalformedAsset(
                "HFAS bundle shorter than 8-byte header".into(),
            ));
        }
        if &bytes[0..4] != b"HFAS" {
            return Err(TokenizerError::MalformedAsset(
                "invalid HFAS bundle magic".into(),
            ));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != 1 {
            return Err(TokenizerError::Unsupported(format!(
                "unsupported HFAS bundle version {version}; expected 1"
            )));
        }
        let count = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
        let mut cursor = 8usize;
        let mut files = BTreeMap::new();
        let mut prev_name: Option<String> = None;

        for _ in 0..count {
            if cursor + 10 > bytes.len() {
                return Err(TokenizerError::MalformedAsset(
                    "truncated HFAS entry header".into(),
                ));
            }
            let name_len = u16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]) as usize;
            let payload_len_u64 = u64::from_le_bytes(
                bytes[cursor + 2..cursor + 10]
                    .try_into()
                    .expect("8-byte slice"),
            );
            cursor += 10;
            let payload_len = usize::try_from(payload_len_u64).map_err(|_| {
                TokenizerError::Limit("HFAS entry length exceeds addressable usize".into())
            })?;
            let name_end = cursor.checked_add(name_len).ok_or_else(|| {
                TokenizerError::MalformedAsset("HFAS name length overflow".into())
            })?;
            let payload_end = name_end.checked_add(payload_len).ok_or_else(|| {
                TokenizerError::MalformedAsset("HFAS payload length overflow".into())
            })?;
            if payload_end > bytes.len() {
                return Err(TokenizerError::MalformedAsset(
                    "truncated HFAS entry payload".into(),
                ));
            }
            let name = std::str::from_utf8(&bytes[cursor..name_end])
                .map_err(|_| TokenizerError::MalformedAsset("non-UTF-8 HFAS entry name".into()))?
                .to_string();
            if name.is_empty() || name.contains('\0') {
                return Err(TokenizerError::MalformedAsset(
                    "invalid empty or NUL-containing HFAS entry name".into(),
                ));
            }
            if let Some(prev) = &prev_name {
                if &name <= prev {
                    return Err(TokenizerError::MalformedAsset(format!(
                        "HFAS entries are not strictly ordered or contain duplicate {name:?}"
                    )));
                }
            }
            prev_name = Some(name.clone());
            let payload = bytes[name_end..payload_end].to_vec();
            files.insert(name, payload);
            cursor = payload_end;
        }
        if cursor != bytes.len() {
            return Err(TokenizerError::MalformedAsset(format!(
                "trailing {} bytes in HFAS bundle",
                bytes.len() - cursor
            )));
        }
        Ok(Self { files })
    }

    pub fn get(&self, name: &str) -> Option<&[u8]> {
        self.files.get(name).map(Vec::as_slice)
    }
}

/// Typed GGUF v3 metadata value extracted from a `GGTK` v1 bundle.
#[derive(Debug, Clone, PartialEq)]
pub enum GgtkValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    StringArray(Vec<String>),
    I32Array(Vec<i32>),
    U32Array(Vec<u32>),
    F32Array(Vec<f32>),
    OtherArray { element_tag: u32, count: usize },
}

/// Parsed `GGTK` v1 bundle (RIF section `0x10` emitted by the GGUF converter).
#[derive(Debug, Clone)]
pub struct GgtkBundle {
    pub entries: BTreeMap<String, GgtkValue>,
}

impl GgtkBundle {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_SECTION_BYTES {
            return Err(TokenizerError::Limit(format!(
                "GGTK bundle exceeds limit ({} > {MAX_SECTION_BYTES} bytes)",
                bytes.len()
            )));
        }
        if bytes.len() < 16 {
            return Err(TokenizerError::MalformedAsset(
                "GGTK bundle shorter than 16-byte header".into(),
            ));
        }
        if &bytes[0..4] != b"GGTK" {
            return Err(TokenizerError::MalformedAsset(
                "invalid GGTK bundle magic".into(),
            ));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        let reserved = u16::from_le_bytes([bytes[6], bytes[7]]);
        if version != 1 {
            return Err(TokenizerError::Unsupported(format!(
                "unsupported GGTK bundle version {version}; expected 1"
            )));
        }
        if reserved != 0 {
            return Err(TokenizerError::MalformedAsset(format!(
                "nonzero GGTK reserved header field {reserved:#x}"
            )));
        }
        let count = u64::from_le_bytes(bytes[8..16].try_into().expect("8-byte slice"));
        if count > MAX_GGTK_ENTRIES {
            return Err(TokenizerError::Limit(format!(
                "GGTK entry count {count} exceeds limit {MAX_GGTK_ENTRIES}"
            )));
        }

        let mut reader = SliceReader { bytes, pos: 16 };
        let mut entries = BTreeMap::new();
        for _ in 0..count {
            let key = reader.read_string(4096)?;
            if key.is_empty() || key.contains('\0') {
                return Err(TokenizerError::MalformedAsset(
                    "invalid empty or NUL-containing GGTK metadata key".into(),
                ));
            }
            let tag = reader.read_u32()?;
            let value = reader.read_value(tag, 0)?;
            match entries.entry(key) {
                Entry::Vacant(slot) => {
                    slot.insert(value);
                }
                Entry::Occupied(existing) => {
                    return Err(TokenizerError::MalformedAsset(format!(
                        "duplicate GGTK metadata key {:?}",
                        existing.key()
                    )));
                }
            }
        }
        if reader.pos != bytes.len() {
            return Err(TokenizerError::MalformedAsset(format!(
                "trailing {} bytes in GGTK bundle",
                bytes.len() - reader.pos
            )));
        }
        Ok(Self { entries })
    }

    pub fn get_string(&self, key: &str) -> Result<Option<&str>> {
        match self.entries.get(key) {
            None => Ok(None),
            Some(GgtkValue::String(s)) => Ok(Some(s.as_str())),
            Some(_) => Err(TokenizerError::MalformedAsset(format!(
                "GGTK key {key:?} must be a string"
            ))),
        }
    }

    pub fn get_u32(&self, key: &str) -> Result<Option<u32>> {
        match self.entries.get(key) {
            None => Ok(None),
            Some(GgtkValue::U32(v)) => Ok(Some(*v)),
            Some(GgtkValue::I32(v)) if *v >= 0 => Ok(Some(*v as u32)),
            Some(_) => Err(TokenizerError::MalformedAsset(format!(
                "GGTK key {key:?} must be an unsigned 32-bit integer"
            ))),
        }
    }

    pub fn get_bool(&self, key: &str) -> Result<Option<bool>> {
        match self.entries.get(key) {
            None => Ok(None),
            Some(GgtkValue::Bool(v)) => Ok(Some(*v)),
            Some(_) => Err(TokenizerError::MalformedAsset(format!(
                "GGTK key {key:?} must be a boolean"
            ))),
        }
    }
}

struct SliceReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SliceReader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| TokenizerError::MalformedAsset("GGTK offset overflow".into()))?;
        if end > self.bytes.len() {
            return Err(TokenizerError::MalformedAsset(
                "truncated GGTK bundle".into(),
            ));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().expect("2")))
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4")))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8")))
    }

    fn read_string(&mut self, limit: u64) -> Result<String> {
        let len_u64 = self.read_u64()?;
        if len_u64 > limit.min(MAX_GGTK_STRING_BYTES) {
            return Err(TokenizerError::Limit(format!(
                "GGTK string length {len_u64} exceeds limit"
            )));
        }
        let len = usize::try_from(len_u64)
            .map_err(|_| TokenizerError::Limit("GGTK string length exceeds usize".into()))?;
        let slice = self.take(len)?;
        std::str::from_utf8(slice)
            .map(str::to_owned)
            .map_err(|_| TokenizerError::MalformedAsset("invalid UTF-8 in GGTK string".into()))
    }

    fn read_value(&mut self, tag: u32, depth: u8) -> Result<GgtkValue> {
        Ok(match tag {
            0 => GgtkValue::U8(self.read_u8()?),
            1 => GgtkValue::I8(self.read_u8()? as i8),
            2 => GgtkValue::U16(self.read_u16()?),
            3 => GgtkValue::I16(self.read_u16()? as i16),
            4 => GgtkValue::U32(self.read_u32()?),
            5 => GgtkValue::I32(self.read_u32()? as i32),
            6 => GgtkValue::F32(f32::from_bits(self.read_u32()?)),
            7 => match self.read_u8()? {
                0 => GgtkValue::Bool(false),
                1 => GgtkValue::Bool(true),
                other => {
                    return Err(TokenizerError::MalformedAsset(format!(
                        "invalid GGTK bool value {other}"
                    )))
                }
            },
            8 => GgtkValue::String(self.read_string(MAX_GGTK_STRING_BYTES)?),
            9 => {
                if depth >= MAX_GGTK_NESTING {
                    return Err(TokenizerError::Limit(
                        "GGTK array nesting limit exceeded".into(),
                    ));
                }
                let elem_tag = self.read_u32()?;
                let count_u64 = self.read_u64()?;
                if count_u64 > MAX_GGTK_ARRAY_ELEMENTS {
                    return Err(TokenizerError::Limit(format!(
                        "GGTK array count {count_u64} exceeds limit {MAX_GGTK_ARRAY_ELEMENTS}"
                    )));
                }
                let count = usize::try_from(count_u64)
                    .map_err(|_| TokenizerError::Limit("GGTK array count exceeds usize".into()))?;
                match elem_tag {
                    8 => {
                        let min_bytes = count.checked_mul(8).ok_or_else(|| {
                            TokenizerError::MalformedAsset("GGTK string array size overflow".into())
                        })?;
                        if self.pos + min_bytes > self.bytes.len() {
                            return Err(TokenizerError::MalformedAsset(
                                "truncated GGTK string array".into(),
                            ));
                        }
                        let mut out = Vec::with_capacity(count);
                        for _ in 0..count {
                            out.push(self.read_string(MAX_GGTK_STRING_BYTES)?);
                        }
                        GgtkValue::StringArray(out)
                    }
                    5 => {
                        let raw = self.take(count.checked_mul(4).ok_or_else(|| {
                            TokenizerError::MalformedAsset("GGTK i32 array overflow".into())
                        })?)?;
                        let out = raw
                            .chunks_exact(4)
                            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        GgtkValue::I32Array(out)
                    }
                    4 => {
                        let raw = self.take(count.checked_mul(4).ok_or_else(|| {
                            TokenizerError::MalformedAsset("GGTK u32 array overflow".into())
                        })?)?;
                        let out = raw
                            .chunks_exact(4)
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        GgtkValue::U32Array(out)
                    }
                    6 => {
                        let raw = self.take(count.checked_mul(4).ok_or_else(|| {
                            TokenizerError::MalformedAsset("GGTK f32 array overflow".into())
                        })?)?;
                        let out = raw
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        GgtkValue::F32Array(out)
                    }
                    _ => {
                        for _ in 0..count {
                            self.read_value(elem_tag, depth + 1)?;
                        }
                        GgtkValue::OtherArray {
                            element_tag: elem_tag,
                            count,
                        }
                    }
                }
            }
            10 => GgtkValue::U64(self.read_u64()?),
            11 => GgtkValue::I64(self.read_u64()? as i64),
            12 => GgtkValue::F64(f64::from_bits(self.read_u64()?)),
            other => {
                return Err(TokenizerError::MalformedAsset(format!(
                    "unknown GGTK metadata tag {other}"
                )));
            }
        })
    }
}
