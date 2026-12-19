use engine_tensor::DType;
use memmap2::{Mmap, MmapOptions};
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::collections::{btree_map::Entry, BTreeMap};
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::Mutex;

const PREFIX_BYTES: usize = 8;
/// The upstream parser also uses a 100,000,000-byte header ceiling.
pub const MAX_HEADER_BYTES: usize = 100_000_000;
/// Local resource limits, not format restrictions.
pub const MAX_TENSORS: usize = 100_000;
pub const MAX_RANK: usize = 32;
pub const MAX_METADATA_ENTRIES: usize = 16_384;
const MAX_NAME_BYTES: usize = 4096;
const MAX_METADATA_VALUE_BYTES: usize = 65_536;

#[derive(Debug, Clone, Copy)]
pub struct LoadLimits {
    /// Limits snapshot disk use and the mapping's virtual address space.
    pub max_file_bytes: u64,
    /// Can be lowered by the caller; never exceeds MAX_HEADER_BYTES.
    pub max_header_bytes: usize,
}
impl Default for LoadLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: 1 << 40, // 1 TiB; operators should lower as needed.
            max_header_bytes: MAX_HEADER_BYTES,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("file I/O: {0}")]
    Io(#[from] io::Error),
    #[error("not a regular file")]
    NotRegularFile,
    #[error("file size {0} exceeds configured or address-space limit")]
    FileTooLarge(u64),
    #[error("file is shorter than its 8-byte length prefix")]
    MissingPrefix,
    #[error("header length {0} exceeds the limit")]
    HeaderTooLarge(u64),
    #[error("header is empty, truncated, or outside the file")]
    HeaderBounds,
    #[error("header must begin with an opening brace")]
    HeaderStart,
    #[error("header must be UTF-8")]
    HeaderUtf8,
    #[error("header JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("header has non-space trailing bytes")]
    HeaderPadding,
    #[error("cannot reserve the bounded header buffer")]
    HeaderAllocation,
    #[error("tensor {0:?} has an unknown dtype")]
    UnsupportedDType(String),
    #[error("tensor {0:?} has an invalid shape, overflowing size, or non-byte-aligned storage")]
    InvalidSize(String),
    #[error("tensor {0:?} has invalid or out-of-bounds offsets")]
    InvalidOffsets(String),
    #[error("tensor {0:?} has a byte length inconsistent with its dtype and shape")]
    SizeMismatch(String),
    #[error("tensor {0:?} overlaps another tensor or leaves a hole in the data buffer")]
    NonContiguous(String),
    #[error("data buffer contains unindexed bytes")]
    UnindexedData,
    #[error("source file changed length while reading")]
    SourceLengthChanged,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    dtype: DType,
    shape: Vec<usize>,
    offsets: Range<usize>,
}
impl TensorInfo {
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    /// Relative to the beginning of the data buffer, not to the file.
    pub fn data_offsets(&self) -> Range<usize> {
        self.offsets.clone()
    }
    pub fn byte_len(&self) -> usize {
        self.offsets.end - self.offsets.start
    }
}

/// A validated, immutable index. Does not own tensor bytes.
#[derive(Debug)]
pub struct Index {
    data_start: usize,
    data_len: usize,
    tensors: BTreeMap<String, TensorInfo>,
    metadata: BTreeMap<String, String>,
}
impl Index {
    pub fn data_start(&self) -> usize {
        self.data_start
    }
    pub fn data_len(&self) -> usize {
        self.data_len
    }
    /// Deterministic lexicographic order of names.
    pub fn tensors(&self) -> &BTreeMap<String, TensorInfo> {
        &self.tensors
    }
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }
}

/// A borrowed, byte-oriented view; no unaligned typed casts.
#[derive(Debug)]
pub struct TensorView<'a> {
    pub info: &'a TensorInfo,
    pub bytes: &'a [u8],
}

/// The index and mmap refer to the same immutable snapshot. No mutable mapping
/// or writable file handle escapes this module.
#[derive(Debug)]
pub struct MappedSafetensors {
    index: Index,
    map: Mmap,
}
impl MappedSafetensors {
    /// Copies into a private unnamed temporary file and maps it read-only.
    /// Set `snapshot_dir` to a trusted local disk with enough space.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open_with_limits(path, LoadLimits::default(), None)
    }

    pub fn open_with_limits(
        path: impl AsRef<Path>,
        limits: LoadLimits,
        snapshot_dir: Option<&Path>,
    ) -> Result<Self, Error> {
        let path = path.as_ref();
        // Reject special files before opening, then check the actual opened file.
        if !path.metadata()?.is_file() {
            return Err(Error::NotRegularFile);
        }
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NONBLOCK);
        }
        let source = options.open(path)?;
        let (index, snapshot, file_len) = snapshot_file(source, limits, snapshot_dir)?;
        let map = map_private_snapshot(snapshot, file_len)?;
        Ok(Self { index, map })
    }

    pub fn index(&self) -> &Index {
        &self.index
    }
    pub fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let info = self.index.tensors.get(name)?;
        let start = self.index.data_start.checked_add(info.offsets.start)?;
        let end = self.index.data_start.checked_add(info.offsets.end)?;
        Some(TensorView {
            info,
            bytes: self.map.get(start..end)?,
        })
    }
}

fn snapshot_file(
    mut source: File,
    limits: LoadLimits,
    snapshot_dir: Option<&Path>,
) -> Result<(Index, File, usize), Error> {
    let metadata = source.metadata()?;
    if !metadata.is_file() {
        return Err(Error::NotRegularFile);
    }
    let file_len = checked_file_len(metadata.len(), limits)?;
    if file_len < PREFIX_BYTES {
        return Err(Error::MissingPrefix);
    }

    let mut prefix = [0u8; PREFIX_BYTES];
    source.read_exact(&mut prefix)?;
    let header_len = checked_header_len(&prefix, file_len, limits)?;
    let mut header = Vec::new();
    header
        .try_reserve_exact(header_len)
        .map_err(|_| Error::HeaderAllocation)?;
    header.resize(header_len, 0);
    source.read_exact(&mut header)?;
    let index = parse_header(&header, file_len)?;
    // Only after full header and offset validation do we reserve snapshot disk
    // space. Copy a bounded number of bytes; never allocate a weight-sized Vec.
    let mut snapshot = match snapshot_dir {
        Some(dir) => tempfile::tempfile_in(dir)?,
        None => tempfile::tempfile()?,
    };
    snapshot.write_all(&prefix)?;
    snapshot.write_all(&header)?;
    let copied = {
        let payload = (&mut source).take(index.data_len as u64);
        // Group Windows file IO into larger requests for the snapshot copy.
        #[cfg(windows)]
        let payload = io::BufReader::with_capacity(1 << 20, payload);
        io::copy(&mut { payload }, &mut snapshot)?
    };
    if copied != index.data_len as u64 {
        return Err(Error::SourceLengthChanged);
    }
    let mut extra = [0u8; 1];
    if source.read(&mut extra)? != 0 {
        return Err(Error::SourceLengthChanged);
    }
    snapshot.flush()?;
    Ok((index, snapshot, file_len))
}

/// Validated private snapshot with bounded buffered IO and no mapped pages.
#[derive(Debug)]
pub struct SnapshotSafetensors {
    index: Index,
    file: Mutex<SnapshotFile>,
    file_len: u64,
}

#[derive(Debug)]
struct SnapshotFile {
    input: BufReader<File>,
    position: u64,
}

impl SnapshotSafetensors {
    /// Takes an opened input so callers can enforce directory confinement before parsing.
    /// The caller can apportion the read buffer independently of the snapshot size limit.
    pub fn from_file(
        mut source: File,
        limits: LoadLimits,
        snapshot_dir: Option<&Path>,
        read_buffer_bytes: usize,
    ) -> Result<Self, Error> {
        if !source.metadata()?.is_file() {
            return Err(Error::NotRegularFile);
        }
        source.seek(SeekFrom::Start(0))?;
        let (index, mut file, file_len) = snapshot_file(source, limits, snapshot_dir)?;
        file.seek(SeekFrom::Start(0))?;
        Ok(Self {
            index,
            file: Mutex::new(SnapshotFile {
                input: BufReader::with_capacity(read_buffer_bytes, file),
                position: 0,
            }),
            file_len: file_len as u64,
        })
    }

    pub fn index(&self) -> &Index {
        &self.index
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn tensor_reader(&self, name: &str) -> Option<TensorReader<'_>> {
        let info = self.index.tensors.get(name)?;
        let start = self.index.data_start.checked_add(info.offsets.start)?;
        let end = self.index.data_start.checked_add(info.offsets.end)?;
        Some(TensorReader {
            file: &self.file,
            offset: start as u64,
            end: end as u64,
        })
    }
}

/// Independent bounded cursor over one tensor in a private snapshot.
pub struct TensorReader<'a> {
    file: &'a Mutex<SnapshotFile>,
    offset: u64,
    end: u64,
}

impl Read for TensorReader<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let count = (self.end - self.offset).min(output.len() as u64) as usize;
        if count == 0 {
            return Ok(0);
        }
        let mut file = self
            .file
            .lock()
            .map_err(|_| io::Error::other("snapshot lock poisoned"))?;
        if self.offset != file.position {
            file.input.seek(SeekFrom::Start(self.offset))?;
            file.position = self.offset;
        }
        let read = file.input.read(&mut output[..count])?;
        self.offset += read as u64;
        file.position = self.offset;
        if read == 0 {
            return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
        }
        Ok(read)
    }
}

/// Validate arbitrary in-memory content using the same layout checks as the
/// loader. This is also the entry point for future fuzz targets.
pub fn validate_bytes(bytes: &[u8], limits: LoadLimits) -> Result<Index, Error> {
    let len = checked_file_len(bytes.len() as u64, limits)?;
    let prefix: &[u8; PREFIX_BYTES] = bytes
        .get(..PREFIX_BYTES)
        .ok_or(Error::MissingPrefix)?
        .try_into()
        .map_err(|_| Error::MissingPrefix)?;
    let header_len = checked_header_len(prefix, len, limits)?;
    let end = PREFIX_BYTES
        .checked_add(header_len)
        .ok_or(Error::HeaderBounds)?;
    let header = bytes.get(PREFIX_BYTES..end).ok_or(Error::HeaderBounds)?;
    parse_header(header, len)
}

fn checked_file_len(len: u64, limits: LoadLimits) -> Result<usize, Error> {
    if len > limits.max_file_bytes || len > isize::MAX as u64 {
        return Err(Error::FileTooLarge(len));
    }
    usize::try_from(len).map_err(|_| Error::FileTooLarge(len))
}

fn checked_header_len(
    prefix: &[u8; PREFIX_BYTES],
    file_len: usize,
    limits: LoadLimits,
) -> Result<usize, Error> {
    let n = u64::from_le_bytes(*prefix);
    if n > limits.max_header_bytes.min(MAX_HEADER_BYTES) as u64 {
        return Err(Error::HeaderTooLarge(n));
    }
    let n = usize::try_from(n).map_err(|_| Error::HeaderTooLarge(n))?;
    if n == 0
        || PREFIX_BYTES
            .checked_add(n)
            .filter(|&end| end <= file_len)
            .is_none()
    {
        return Err(Error::HeaderBounds);
    }
    Ok(n)
}

fn parse_header(header: &[u8], file_len: usize) -> Result<Index, Error> {
    if header.first() != Some(&b'{') {
        return Err(Error::HeaderStart);
    }
    std::str::from_utf8(header).map_err(|_| Error::HeaderUtf8)?;
    let mut stream = serde_json::Deserializer::from_slice(header).into_iter::<RawHeader>();
    let raw = stream.next().ok_or(Error::HeaderBounds)??;
    // The spec permits trailing ASCII spaces, not arbitrary appended content.
    if !header
        .get(stream.byte_offset()..)
        .ok_or(Error::HeaderBounds)?
        .iter()
        .all(|&b| b == b' ')
    {
        return Err(Error::HeaderPadding);
    }
    let data_start = PREFIX_BYTES
        .checked_add(header.len())
        .ok_or(Error::HeaderBounds)?;
    let data_len = file_len
        .checked_sub(data_start)
        .ok_or(Error::HeaderBounds)?;
    let mut tensors = BTreeMap::new();
    for (name, RawTensor(raw)) in raw.tensors {
        let dtype: DType = raw
            .dtype
            .0
            .parse()
            .map_err(|_| Error::UnsupportedDType(name.clone()))?;
        let expected = dtype
            .checked_storage_bytes(&raw.shape.0)
            .ok_or_else(|| Error::InvalidSize(name.clone()))?;
        let [start, end] = raw.data_offsets;
        let start = usize::try_from(start).map_err(|_| Error::InvalidOffsets(name.clone()))?;
        let end = usize::try_from(end).map_err(|_| Error::InvalidOffsets(name.clone()))?;
        if start > end || end > data_len {
            return Err(Error::InvalidOffsets(name));
        }
        if end - start != expected {
            return Err(Error::SizeMismatch(name));
        }
        tensors.insert(
            name,
            TensorInfo {
                dtype,
                shape: raw.shape.0,
                offsets: start..end,
            },
        );
    }
    // Sort by both endpoints. Empty tensors at a shared boundary precede
    // nonempty ones; JSON object order is not meaningful.
    let mut ordered: Vec<_> = tensors.iter().collect();
    ordered.sort_unstable_by_key(|(_, info)| (info.offsets.start, info.offsets.end));
    let mut cursor = 0;
    for (name, info) in ordered {
        if info.offsets.start != cursor {
            return Err(Error::NonContiguous(name.clone()));
        }
        cursor = info.offsets.end;
    }
    if cursor != data_len {
        return Err(Error::UnindexedData);
    }
    Ok(Index {
        data_start,
        data_len,
        tensors,
        metadata: raw.metadata.unwrap_or_default().0,
    })
}

/// Deliberately isolated unsafe operation, for a newly-created unnamed file
/// under our sole control (not a caller-supplied descriptor).
#[allow(unsafe_code)]
fn map_private_snapshot(snapshot: File, len: usize) -> Result<Mmap, Error> {
    // SAFETY: the only caller creates a private unnamed/unlinked file with
    // tempfile, writes the validated bytes, then moves the sole handle here.
    // We don't expose or clone it and never write/truncate after mapping.
    // The map retains the backing storage after the descriptor is dropped.
    // As with ordinary process memory, this assumes the OS and processes
    // with authority to access our private descriptors are trusted.
    let map = unsafe { MmapOptions::new().len(len).map(&snapshot)? };
    drop(snapshot);
    Ok(map)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTensorFields {
    dtype: BoundedString<32>,
    shape: BoundedShape,
    data_offsets: [u64; 2],
}

struct RawTensor(RawTensorFields);
impl<'de> Deserialize<'de> for RawTensor {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct TensorVisitor;
        impl<'de> Visitor<'de> for TensorVisitor {
            type Value = RawTensor;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a tensor descriptor object")
            }
            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                RawTensorFields::deserialize(de::value::MapAccessDeserializer::new(map))
                    .map(RawTensor)
            }
        }
        d.deserialize_map(TensorVisitor)
    }
}

// Validate decoded UTF-8 byte length before copying into an owned String.
// serde_json may use scratch space for escapes, bounded by the header limit.
struct BoundedString<const N: usize>(String);
impl<'de, const N: usize> Deserialize<'de> for BoundedString<N> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct StringVisitor<const N: usize>;
        impl<'de, const N: usize> Visitor<'de> for StringVisitor<N> {
            type Value = BoundedString<N>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "a string of at most {N} UTF-8 bytes")
            }
            fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
                if value.len() > N {
                    return Err(E::custom("string length limit exceeded"));
                }
                Ok(BoundedString(value.to_owned()))
            }
        }
        d.deserialize_str(StringVisitor::<N>)
    }
}

struct BoundedShape(Vec<usize>);
impl<'de> Deserialize<'de> for BoundedShape {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct ShapeVisitor;
        impl<'de> Visitor<'de> for ShapeVisitor {
            type Value = BoundedShape;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a bounded array of unsigned dimensions")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut dims = Vec::new();
                while let Some(dim) = seq.next_element::<u64>()? {
                    if dims.len() >= MAX_RANK {
                        return Err(de::Error::custom("rank limit exceeded"));
                    }
                    dims.push(usize::try_from(dim).map_err(de::Error::custom)?);
                }
                Ok(BoundedShape(dims))
            }
        }
        d.deserialize_seq(ShapeVisitor)
    }
}

#[derive(Default)]
struct RawMetadata(BTreeMap<String, String>);
impl<'de> Deserialize<'de> for RawMetadata {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct MetadataVisitor;
        impl<'de> Visitor<'de> for MetadataVisitor {
            type Value = RawMetadata;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string-to-string metadata object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut metadata = BTreeMap::new();
                while let Some(BoundedString(key)) =
                    map.next_key::<BoundedString<MAX_NAME_BYTES>>()?
                {
                    if metadata.len() >= MAX_METADATA_ENTRIES {
                        return Err(de::Error::custom("metadata limit exceeded"));
                    }
                    match metadata.entry(key) {
                        Entry::Occupied(_) => {
                            return Err(de::Error::custom("duplicate metadata key"))
                        }
                        Entry::Vacant(entry) => {
                            let BoundedString(value): BoundedString<MAX_METADATA_VALUE_BYTES> =
                                map.next_value()?;
                            entry.insert(value);
                        }
                    }
                }
                Ok(RawMetadata(metadata))
            }
        }
        d.deserialize_map(MetadataVisitor)
    }
}

struct RawHeader {
    tensors: BTreeMap<String, RawTensor>,
    metadata: Option<RawMetadata>,
}
impl<'de> Deserialize<'de> for RawHeader {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct HeaderVisitor;
        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = RawHeader;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a safetensors header object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut header = RawHeader {
                    tensors: BTreeMap::new(),
                    metadata: None,
                };
                while let Some(BoundedString(key)) =
                    map.next_key::<BoundedString<MAX_NAME_BYTES>>()?
                {
                    if key == "__metadata__" {
                        if header.metadata.is_some() {
                            return Err(de::Error::custom("duplicate __metadata__"));
                        }
                        header.metadata = Some(map.next_value()?);
                        continue;
                    }
                    if header.tensors.len() >= MAX_TENSORS {
                        return Err(de::Error::custom("tensor count limit exceeded"));
                    }
                    match header.tensors.entry(key) {
                        Entry::Occupied(_) => {
                            return Err(de::Error::custom("duplicate tensor name"))
                        }
                        Entry::Vacant(entry) => {
                            entry.insert(map.next_value()?);
                        }
                    }
                }
                Ok(header)
            }
        }
        d.deserialize_map(HeaderVisitor)
    }
}
