use super::{unsupported, Tensor};
use crate::checkpoint::{invalid, Result};
use crate::wire::{add, buffer, read_padding};
use crate::{BlockEncoding, DType, Error, Limits, TensorEncoding};
use std::collections::{btree_map::Entry, BTreeMap};
use std::io::{BufReader, Read, Seek, SeekFrom};

const MAX_METADATA_BYTES: u64 = 64 << 20;
const MAX_METADATA_ENTRIES: u64 = 65_536;
const MAX_ARRAY_ELEMENTS: u64 = 4_000_000;
const MAX_DESCRIPTIVE_ITEMS: u64 = 4096;
const MAX_STRING_BYTES: u64 = 4 << 20;
const MAX_ALIGNMENT: u32 = 1 << 20;
const MAX_RANK: u32 = 4;

pub(super) enum Value {
    Bool(bool),
    U32(u32),
    I32(i32),
    F32(f32),
    String(String),
    Strings(Vec<String>),
    Array { tag: u32, count: u64 },
    Other,
}

pub(super) struct Parsed {
    pub metadata: BTreeMap<String, Value>,
    pub tensors: BTreeMap<String, Tensor>,
    pub tokenizer: Vec<u8>,
}

impl Parsed {
    pub fn architecture(&self) -> &str {
        match &self.metadata["general.architecture"] {
            Value::String(name) => name,
            _ => unreachable!("validated GGUF architecture"),
        }
    }

    pub fn read(file: &mut (impl Read + Seek), len: u64, limits: Limits) -> Result<Self> {
        let mut header = Header {
            input: BufReader::with_capacity(64 * 1024, file),
            position: 0,
            len,
            limit: MAX_METADATA_BYTES,
            capture: false,
            tokenizer: b"GGTK\x01\0\0\0\0\0\0\0\0\0\0\0".to_vec(),
        };
        if header.bytes::<4>()? != *b"GGUF" {
            return Err(invalid("invalid GGUF magic"));
        }
        let version = header.bytes::<4>()?;
        if version == 3u32.to_be_bytes() {
            return Err(unsupported("big-endian GGUF v3; expected little-endian v3"));
        }
        if version != 3u32.to_le_bytes() {
            return Err(unsupported(format!(
                "GGUF version {} (expected little-endian v3)",
                u32::from_le_bytes(version)
            )));
        }
        let tensor_count = header.u64()?;
        let metadata_count = header.u64()?;
        if tensor_count > u64::from(limits.max_tensors) || metadata_count > MAX_METADATA_ENTRIES {
            return Err(Error::Limit("GGUF tensor or metadata count").into());
        }
        let mut metadata = BTreeMap::new();
        let mut tokenizer_count = 0u64;
        for _ in 0..metadata_count {
            let key = header.name(limits.max_name_bytes.min(u16::MAX as usize))?;
            if !key.split('.').all(|part| {
                !part.is_empty()
                    && part.bytes().all(|byte| {
                        byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_'
                    })
            }) {
                return Err(invalid(format!("invalid GGUF metadata key {key:?}")));
            }
            let Entry::Vacant(entry) = metadata.entry(key) else {
                return Err(invalid("duplicate GGUF metadata key"));
            };
            let tokenizer = entry.key().starts_with("tokenizer.");
            if tokenizer {
                let key = entry.key().as_bytes();
                header
                    .tokenizer
                    .extend_from_slice(&(key.len() as u64).to_le_bytes());
                header.tokenizer.extend_from_slice(key);
                tokenizer_count += 1;
            }
            header.capture = tokenizer;
            let tag = header.u32()?;
            let keep = if tokenizer
                && !matches!(
                    entry.key().as_str(),
                    "tokenizer.ggml.model" | "tokenizer.ggml.pre"
                ) {
                Keep::None
            } else if matches!(
                entry.key().as_str(),
                "general.tags" | "general.languages" | "general.datasets"
            ) {
                Keep::StringArray
            } else {
                Keep::Scalar
            };
            let value = header.value(tag, 0, keep)?;
            header.capture = false;
            entry.insert(value);
        }
        if metadata.keys().any(|key| key.starts_with("split.")) {
            return Err(unsupported("sharded GGUF (split metadata)"));
        }
        match metadata.get("general.architecture") {
            Some(Value::String(arch))
                if matches!(
                    arch.as_str(),
                    "llama" | "dhir" | "dhirmoe" | "qwen2" | "olmoe"
                ) => {}
            Some(Value::String(arch)) => {
                return Err(super::super::ConvertError::UnsupportedArchitecture(
                    format!(
                        "{arch}; expected llama, dhir, dhirmoe, qwen2, or olmoe in GGUF general.architecture"
                    ),
                ));
            }
            _ => return Err(invalid("GGUF requires a string general.architecture")),
        }
        let alignment = match metadata.get("general.alignment") {
            None => 32,
            Some(Value::U32(alignment)) if alignment.is_power_of_two() => *alignment,
            _ => return Err(invalid("GGUF general.alignment must be a power-of-two u32")),
        };
        if alignment > MAX_ALIGNMENT {
            return Err(Error::Limit("GGUF alignment").into());
        }
        let alignment = u64::from(alignment);
        header.limit = add(header.position, limits.max_tensor_directory_bytes as u64)?;
        let mut tensors = BTreeMap::new();
        let mut end = 0;
        let mut gaps = Vec::new();
        for _ in 0..tensor_count {
            let name = header.name(limits.max_name_bytes.min(64))?;
            let Entry::Vacant(entry) = tensors.entry(name) else {
                return Err(invalid("duplicate GGUF tensor name"));
            };
            let rank = header.u32()?;
            if !(1..=MAX_RANK).contains(&rank) {
                return Err(invalid(format!(
                    "invalid GGUF rank {rank} for {:?}",
                    entry.key()
                )));
            }
            let mut shape = (0..rank)
                .map(|_| header.u64())
                .collect::<Result<Vec<_>>>()?;
            shape.reverse();
            if shape.contains(&0) {
                return Err(invalid(format!(
                    "zero GGUF dimension for {:?}",
                    entry.key()
                )));
            }
            let kind = header.u32()?;
            let offset = header.u64()?;
            let (dtype, encoding) = storage(kind).ok_or_else(|| {
                unsupported(format!(
                    "GGML tensor type {kind} for {:?}; use F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, or Q2_K through Q6_K",
                    entry.key()
                ))
            })?;
            if encoding != TensorEncoding::Raw
                && !matches!(
                    metadata.get("general.quantization_version"),
                    Some(Value::U32(2))
                )
            {
                return Err(unsupported(format!(
                    "{:?} uses GGML type {kind}, which requires general.quantization_version = u32(2)",
                    entry.key()
                )));
            }
            let size = encoding.payload_len(dtype, &shape).map_err(|error| {
                invalid(format!(
                    "invalid GGUF shape for {:?} (GGML type {kind}): {error}",
                    entry.key()
                ))
            })?;
            let expected = align(end, alignment)?;
            if offset != expected {
                return Err(invalid(format!(
                    "GGUF tensor {:?} (GGML type {kind}) offset {offset}, expected {expected}",
                    entry.key()
                )));
            }
            if offset != end {
                gaps.push((end, offset - end));
            }
            end = add(offset, size)?;
            entry.insert(Tensor {
                shape,
                kind,
                dtype,
                encoding,
                offset,
                len: size,
            });
        }
        let data = align(header.position, alignment)?;
        let final_end = align(end, alignment)?;
        if add(data, final_end)? != len {
            return Err(invalid(format!(
                "GGUF file length {len} differs from canonical aligned end {}",
                add(data, final_end)?
            )));
        }
        // Seek over payloads during preflight. Use the underlying handle for
        // padding reads so a small gap does not trigger 64 KiB of read-ahead.
        let input = header.input.into_inner();
        if data != header.position {
            input.seek(SeekFrom::Start(header.position))?;
            read_padding(input, data - header.position)?;
        }
        if end != final_end {
            gaps.push((end, final_end - end));
        }
        for (start, size) in gaps {
            input.seek(SeekFrom::Start(add(data, start)?))?;
            read_padding(input, size)?;
        }
        for tensor in tensors.values_mut() {
            tensor.offset = add(tensor.offset, data)?;
        }
        if tokenizer_count == 0 {
            header.tokenizer.clear();
        } else {
            header.tokenizer[8..16].copy_from_slice(&tokenizer_count.to_le_bytes());
        }
        Ok(Self {
            metadata,
            tensors,
            tokenizer: header.tokenizer,
        })
    }
}

fn align(position: u64, alignment: u64) -> Result<u64> {
    Ok(add(position, alignment - 1)? & !(alignment - 1))
}

fn storage(kind: u32) -> Option<(DType, TensorEncoding)> {
    use BlockEncoding::*;
    let block = match kind {
        0 => return Some((DType::F32, TensorEncoding::Raw)),
        1 => return Some((DType::F16, TensorEncoding::Raw)),
        30 => return Some((DType::BF16, TensorEncoding::Raw)),
        2 => Q4_0,
        3 => Q4_1,
        6 => Q5_0,
        7 => Q5_1,
        8 => Q8_0,
        10 => Q2_K,
        11 => Q3_K,
        12 => Q4_K,
        13 => Q5_K,
        14 => Q6_K,
        _ => return None,
    };
    Some((DType::F32, TensorEncoding::Block(block)))
}

#[derive(Clone, Copy)]
enum Keep {
    None,
    Scalar,
    StringArray,
}

struct Header<R> {
    input: R,
    position: u64,
    len: u64,
    limit: u64,
    capture: bool,
    tokenizer: Vec<u8>,
}

impl<R: Read> Header<R> {
    fn check(&self, size: u64) -> Result<u64> {
        let end = add(self.position, size)?;
        if end > self.limit {
            return Err(Error::Limit("GGUF header or tensor descriptor bytes").into());
        }
        if end > self.len {
            return Err(Error::Truncated.into());
        }
        Ok(end)
    }

    fn read(&mut self, bytes: &mut [u8]) -> Result<()> {
        let end = self.check(bytes.len() as u64)?;
        self.input.read_exact(bytes).map_err(Error::from)?;
        if self.capture {
            self.tokenizer.extend_from_slice(bytes);
        }
        self.position = end;
        Ok(())
    }

    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut bytes = [0; N];
        self.read(&mut bytes)?;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn name(&mut self, limit: usize) -> Result<String> {
        let name = self.string(limit as u64)?;
        if name.is_empty() || name.contains('\0') {
            return Err(invalid("invalid empty or NUL-containing GGUF name"));
        }
        Ok(name)
    }

    fn string(&mut self, limit: u64) -> Result<String> {
        let size = self.u64()?;
        if size > limit.min(MAX_STRING_BYTES) {
            return Err(Error::Limit("GGUF string length").into());
        }
        self.check(size)?;
        let mut bytes = buffer(size as usize, "GGUF string")?;
        self.read(&mut bytes)?;
        String::from_utf8(bytes).map_err(|_| invalid("invalid UTF-8 in GGUF string"))
    }

    fn value(&mut self, tag: u32, depth: u8, keep: Keep) -> Result<Value> {
        match tag {
            4 => Ok(Value::U32(self.u32()?)),
            5 => Ok(Value::I32(i32::from_le_bytes(self.bytes()?))),
            6 => Ok(Value::F32(f32::from_bits(self.u32()?))),
            7 => {
                let [raw] = self.bytes::<1>()?;
                if raw > 1 {
                    return Err(invalid("invalid GGUF bool value"));
                }
                Ok(if !matches!(keep, Keep::None) {
                    Value::Bool(raw == 1)
                } else {
                    Value::Other
                })
            }
            8 => {
                let string = self.string(MAX_STRING_BYTES)?;
                Ok(if !matches!(keep, Keep::None) {
                    Value::String(string)
                } else {
                    Value::Other
                })
            }
            9 => {
                if depth == 4 {
                    return Err(Error::Limit("GGUF array nesting").into());
                }
                let element_tag = self.u32()?;
                let count = self.u64()?;
                if count > MAX_ARRAY_ELEMENTS {
                    return Err(Error::Limit("GGUF array element count").into());
                }
                if let Some(width) = scalar_width(element_tag) {
                    self.scalars(element_tag, count * width)?;
                } else if matches!(element_tag, 8 | 9) {
                    self.check(count * if element_tag == 8 { 8 } else { 12 })?;
                    if element_tag == 8 && matches!(keep, Keep::StringArray) {
                        if count > MAX_DESCRIPTIVE_ITEMS {
                            return Err(Error::Limit("GGUF descriptive array elements").into());
                        }
                        let strings = (0..count)
                            .map(|_| self.string(MAX_STRING_BYTES))
                            .collect::<Result<Vec<_>>>()?;
                        return Ok(Value::Strings(strings));
                    }
                    for _ in 0..count {
                        self.value(element_tag, depth + 1, Keep::None)?;
                    }
                } else {
                    return Err(invalid(format!(
                        "unknown GGUF array element tag {element_tag}"
                    )));
                }
                Ok(Value::Array {
                    tag: element_tag,
                    count,
                })
            }
            _ => {
                let width = scalar_width(tag)
                    .ok_or_else(|| invalid(format!("unknown GGUF metadata tag {tag}")))?;
                self.scalars(tag, width)?;
                Ok(Value::Other)
            }
        }
    }

    fn scalars(&mut self, tag: u32, mut bytes: u64) -> Result<()> {
        self.check(bytes)?;
        let mut scratch = [0; 4096];
        while bytes != 0 {
            let size = bytes.min(scratch.len() as u64) as usize;
            self.read(&mut scratch[..size])?;
            if tag == 7 && scratch[..size].iter().any(|&value| value > 1) {
                return Err(invalid("invalid GGUF bool value"));
            }
            bytes -= size as u64;
        }
        Ok(())
    }
}

fn scalar_width(tag: u32) -> Option<u64> {
    Some(match tag {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}
