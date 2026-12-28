use crate::source::{MappedRifWeightSource, RifWeightSource, SharedBytes, WeightSourceKind};
use crate::wire::*;
use crate::{DType, Error, Limits, ModelMetadata, Result, TensorEncoding};
use engine_weights::PrivateSnapshot;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Breakdown of snapshot creation and full container validation time recorded
/// when opening a RIF 1.1 artifact.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RifOpenTimings {
    pub snapshot_creation: Duration,
    pub validation: Duration,
    pub total: Duration,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionInfo {
    pub id: u32,
    pub required: bool,
    /// Absolute content offset. The checksum follows the content.
    pub offset: u64,
    pub len: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub id: u32,
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub encoding: u16,
    pub layout: u16,
    pub shared_with: Option<u32>,
    /// Absolute range of the resolved owner's bytes.
    pub payload: Range<u64>,
}

impl TensorInfo {
    /// Interpret the descriptor's canonical encoding and layout IDs.
    pub fn storage_encoding(&self) -> Result<TensorEncoding> {
        TensorEncoding::from_record(self.encoding, self.layout)
    }
}

#[derive(Debug)]
pub(crate) struct TensorIndex {
    pub(crate) entries: Vec<TensorInfo>,
    ids: BTreeMap<u32, usize>,
    names: BTreeMap<String, usize>,
}

impl TensorIndex {
    pub(crate) fn new(mut entries: Vec<TensorInfo>, limits: Limits) -> Result<Self> {
        let mut ids = BTreeMap::new();
        let mut names = BTreeMap::new();
        for (index, tensor) in entries.iter().enumerate() {
            if tensor.id == 0 || tensor.name.is_empty() || tensor.name.contains('\0') {
                return Err(Error::Invalid("tensor ID or name"));
            }
            if tensor.name.len() > limits.max_name_bytes {
                return Err(Error::Limit("tensor name"));
            }
            if ids.insert(tensor.id, index).is_some() {
                return Err(Error::Invalid("duplicate tensor ID"));
            }
            if names.insert(tensor.name.clone(), index).is_some() {
                return Err(Error::Invalid("duplicate tensor name"));
            }
        }
        for index in 0..entries.len() {
            let tensor = &entries[index];
            if let Some(id) = tensor.shared_with {
                let target = ids
                    .get(&id)
                    .ok_or(Error::Invalid("missing shared tensor target"))?;
                let owner = &entries[*target];
                if owner.shared_with.is_some()
                    || tensor.shape != owner.shape
                    || tensor.dtype != owner.dtype
                    || tensor.encoding != owner.encoding
                    || tensor.layout != owner.layout
                {
                    return Err(Error::Invalid("invalid shared tensor target"));
                }
                entries[index].payload = owner.payload.clone();
            }
        }
        Ok(Self {
            entries,
            ids,
            names,
        })
    }
}

#[derive(Debug)]
pub struct Index {
    file_len: u64,
    sections: Vec<SectionInfo>,
    metadata: ModelMetadata,
    tensors: TensorIndex,
}

impl Index {
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    pub fn sections(&self) -> &[SectionInfo] {
        &self.sections
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors.entries
    }

    pub fn tensor(&self, id: u32) -> Option<&TensorInfo> {
        self.tensors
            .ids
            .get(&id)
            .map(|&index| &self.tensors.entries[index])
    }

    pub fn tensor_by_name(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors
            .names
            .get(name)
            .map(|&index| &self.tensors.entries[index])
    }
}

/// A fully validated artifact backed by a private snapshot or immutable byte slice.
#[derive(Debug)]
pub struct RifReader<S = PrivateSnapshot> {
    index: Index,
    source: S,
    limits: Limits,
    open_timings: RifOpenTimings,
}

impl RifReader<PrivateSnapshot> {
    pub(crate) fn into_buffered(self) -> RifReader<BufReader<PrivateSnapshot>> {
        RifReader {
            index: self.index,
            source: BufReader::with_capacity(1 << 20, self.source),
            limits: self.limits,
            open_timings: self.open_timings,
        }
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_limits(path, Limits::default(), None)
    }

    pub fn open_with_limits(
        path: impl AsRef<Path>,
        limits: Limits,
        snapshot_dir: Option<&Path>,
    ) -> Result<Self> {
        let path = path.as_ref();
        let (input, len) = open_regular(path)?;
        Self::snapshot(
            BufReader::with_capacity(1 << 20, input),
            Some(len),
            limits,
            snapshot_dir,
        )
    }

    /// Accepts a complete RIF stream, including EOF, using bounded memory.
    pub fn from_stream(
        input: impl Read,
        limits: Limits,
        snapshot_dir: Option<&Path>,
    ) -> Result<Self> {
        Self::snapshot(input, None, limits, snapshot_dir)
    }

    /// Convert this validated private-snapshot reader into a thread-safe
    /// file-backed [`RifWeightSource`] suitable for streaming and hybrid residency.
    pub fn into_file_weight_source(self) -> RifWeightSource<PrivateSnapshot> {
        RifWeightSource::new(
            self.index,
            self.source,
            WeightSourceKind::PrivateSnapshotFile,
            self.open_timings,
        )
    }

    /// Seal the validated private snapshot into a read-only virtual memory
    /// mapping without copying model weights into heap buffers.
    pub fn into_mapped_weight_source(self) -> Result<MappedRifWeightSource> {
        let file_len = self.index.file_len();
        let mapped = self.source.into_readonly_map(file_len)?;
        MappedRifWeightSource::new(
            self.index,
            Arc::new(mapped),
            WeightSourceKind::MappedPrivateSnapshot,
            self.open_timings,
        )
    }

    fn snapshot(
        mut input: impl Read,
        actual_len: Option<u64>,
        limits: Limits,
        snapshot_dir: Option<&Path>,
    ) -> Result<Self> {
        let t_total = Instant::now();
        let t_snap = Instant::now();
        let directory = read_directory(&mut input, actual_len, limits)?;
        let mut source = PrivateSnapshot::create(snapshot_dir)?;
        {
            let mut output = BufWriter::with_capacity(1 << 20, &mut source);
            output.write_all(&directory.header)?;
            output.write_all(&directory.bytes)?;
            transfer(&mut input, directory.file_len - directory.end, |bytes| {
                output.write_all(bytes)?;
                Ok(())
            })?;
            output.flush()?;
        }
        require_eof(&mut input, "trailing file bytes")?;
        let snapshot_creation = t_snap.elapsed();

        let t_val = Instant::now();
        let index = validate(
            &mut BufReader::with_capacity(1 << 20, &mut source),
            directory,
            limits,
        )?;
        let validation = t_val.elapsed();
        Ok(Self {
            index,
            source,
            limits,
            open_timings: RifOpenTimings {
                snapshot_creation,
                validation,
                total: t_total.elapsed(),
            },
        })
    }
}

impl RifReader<Cursor<SharedBytes>> {
    /// Validate a complete RIF 1.1 artifact stored in immutable shared memory.
    pub fn from_owned_bytes(bytes: SharedBytes, limits: Limits) -> Result<Self> {
        let t_total = Instant::now();
        let len = bytes.len() as u64;
        let mut source = Cursor::new(bytes);
        let directory = read_directory(&mut source, Some(len), limits)?;
        let index = validate(&mut source, directory, limits)?;
        let validation = t_total.elapsed();
        Ok(Self {
            index,
            source,
            limits,
            open_timings: RifOpenTimings {
                snapshot_creation: Duration::ZERO,
                validation,
                total: validation,
            },
        })
    }

    /// Expose this validated immutable in-memory artifact as a zero-copy
    /// [`MappedRifWeightSource`].
    pub fn into_mapped_weight_source(self) -> Result<MappedRifWeightSource> {
        let backing = Arc::new(self.source.into_inner());
        MappedRifWeightSource::new(
            self.index,
            backing,
            WeightSourceKind::OwnedBytes,
            self.open_timings,
        )
    }
}

impl<'a> RifReader<Cursor<&'a [u8]>> {
    pub fn from_bytes(bytes: &'a [u8], limits: Limits) -> Result<Self> {
        let t_total = Instant::now();
        let mut source = Cursor::new(bytes);
        let directory = read_directory(&mut source, Some(bytes.len() as u64), limits)?;
        let index = validate(&mut source, directory, limits)?;
        let validation = t_total.elapsed();
        Ok(Self {
            index,
            source,
            limits,
            open_timings: RifOpenTimings {
                snapshot_creation: Duration::ZERO,
                validation,
                total: validation,
            },
        })
    }

    /// Borrow the encoded little-endian payload, including packed blocks.
    pub fn tensor_bytes(&self, id: u32) -> Result<&'a [u8]> {
        let range = self
            .index
            .tensor(id)
            .ok_or(Error::TensorNotFound(id))?
            .payload
            .clone();
        let start = usize::try_from(range.start).map_err(|_| Error::Overflow)?;
        let end = usize::try_from(range.end).map_err(|_| Error::Overflow)?;
        self.source
            .get_ref()
            .get(start..end)
            .ok_or(Error::Truncated)
    }
}

impl<S: Read + Seek> RifReader<S> {
    pub fn index(&self) -> &Index {
        &self.index
    }

    pub fn open_timings(&self) -> RifOpenTimings {
        self.open_timings
    }

    /// Convert any `'static + Send` seekable reader into a validated [`RifWeightSource`].
    pub fn into_weight_source(self, backing_kind: WeightSourceKind) -> RifWeightSource<S>
    where
        S: Send + 'static,
    {
        RifWeightSource::new(self.index, self.source, backing_kind, self.open_timings)
    }

    /// Read an owned copy of the encoded payload, subject to the read limit.
    pub fn read_tensor(&mut self, id: u32) -> Result<Vec<u8>> {
        let range = self
            .index
            .tensor(id)
            .ok_or(Error::TensorNotFound(id))?
            .payload
            .clone();
        read_blob(
            &mut self.source,
            range.start,
            range.end - range.start,
            self.limits.max_payload_read_bytes,
            "owned tensor bytes",
        )
    }

    /// Copy one tensor's encoded payload to a sink with bounded memory.
    pub fn copy_tensor(&mut self, id: u32, output: &mut impl Write) -> Result<u64> {
        let range = self
            .index
            .tensor(id)
            .ok_or(Error::TensorNotFound(id))?
            .payload
            .clone();
        self.copy_range(range.start, range.end - range.start, output)
    }

    /// Copy validated section content, including opaque optional sections.
    pub fn copy_section(&mut self, id: u32, output: &mut impl Write) -> Result<u64> {
        let section = self
            .index
            .sections
            .iter()
            .find(|entry| entry.id == id)
            .ok_or(Error::SectionNotFound(id))?;
        self.copy_range(section.offset, section.len, output)
    }

    fn copy_range(&mut self, offset: u64, len: u64, output: &mut impl Write) -> Result<u64> {
        self.source.seek(SeekFrom::Start(offset))?;
        transfer(&mut self.source, len, |bytes| {
            output.write_all(bytes)?;
            Ok(())
        })?;
        Ok(len)
    }
}

pub(crate) struct Directory {
    header: [u8; HEADER_SIZE],
    bytes: Vec<u8>,
    pub(crate) file_len: u64,
    pub(crate) end: u64,
    pub(crate) sections: Vec<SectionInfo>,
}

pub(crate) fn read_directory(
    input: &mut impl Read,
    actual_len: Option<u64>,
    limits: Limits,
) -> Result<Directory> {
    // Check the stable signature and version prefix before interpreting v1 fields.
    if &input.array::<8>()? != MAGIC {
        return Err(Error::Magic);
    }
    let major = input.u16()?;
    let minor = input.u16()?;
    match (major, minor) {
        VERSION => {}
        (1, 0) => return Err(Error::LegacyVersion),
        _ => return Err(Error::UnsupportedVersion { major, minor }),
    }
    let mut header = [0; HEADER_SIZE];
    header[..8].copy_from_slice(MAGIC);
    header[8..10].copy_from_slice(&major.to_le_bytes());
    header[10..12].copy_from_slice(&minor.to_le_bytes());
    input.read_exact(&mut header[12..])?;
    let mut fields = &header[12..];
    let count = fields.u32()?;
    let file_len = fields.u64()?;
    let flags = fields.u32()?;
    let checksum = fields.u32()?;
    if flags != 0 {
        return Err(Error::Invalid("nonzero header flags"));
    }
    if file_len > limits.max_file_bytes || count > limits.max_sections {
        return Err(Error::Limit("file length or section count"));
    }
    let directory_len = u64::from(count) * ENTRY_SIZE as u64;
    let end = HEADER_SIZE as u64 + directory_len;
    if file_len < end || actual_len.is_some_and(|len| len < file_len) {
        return Err(Error::Truncated);
    }
    if actual_len.is_some_and(|len| len > file_len) {
        return Err(Error::Invalid("trailing file bytes"));
    }
    let mut bytes = buffer(
        usize::try_from(directory_len).map_err(|_| Error::Overflow)?,
        "section directory",
    )?;
    input.read_exact(&mut bytes)?;
    let mut crc = Crc::new();
    crc.update(&header[..28]);
    crc.update(&bytes);
    if crc.finish() != checksum {
        return Err(Error::DirectoryChecksum);
    }

    let mut sections = Vec::new();
    let mut ids = BTreeSet::new();
    let mut next = end;
    for mut entry in bytes.chunks_exact(ENTRY_SIZE) {
        let id = entry.u32()?;
        let flags = entry.u32()?;
        let offset = entry.u64()?;
        let len = entry.u64()?;
        if id == 0 || !ids.insert(id) || flags & !REQUIRED != 0 {
            return Err(Error::Invalid("section ID or flags"));
        }
        let required = flags == REQUIRED;
        if required && !known_required(id) {
            return Err(Error::UnsupportedSection(id));
        }
        if known_required(id) && !required {
            return Err(Error::Invalid("core section must be marked required"));
        }
        let section_end = add(add(offset, len)?, 4)?;
        if offset != align(next)? || section_end > file_len {
            return Err(Error::Invalid("section alignment, overlap, or bounds"));
        }
        if (id == MODEL && len > limits.max_metadata_bytes as u64)
            || (id == TENSORS && len > limits.max_tensor_directory_bytes as u64)
        {
            return Err(Error::Limit("model metadata or tensor directory"));
        }
        sections.push(SectionInfo {
            id,
            required,
            offset,
            len,
        });
        next = section_end;
    }
    if next != file_len || ![MODEL, TENSORS, WEIGHTS].iter().all(|id| ids.contains(id)) {
        return Err(Error::Invalid(
            "missing core section or unindexed file bytes",
        ));
    }
    Ok(Directory {
        header,
        bytes,
        file_len,
        end,
        sections,
    })
}

fn validate(
    source: &mut (impl Read + Seek),
    directory: Directory,
    limits: Limits,
) -> Result<Index> {
    let weights = directory
        .sections
        .iter()
        .find(|entry| entry.id == WEIGHTS)
        .ok_or(Error::SectionNotFound(WEIGHTS))?;
    let table = directory
        .sections
        .iter()
        .find(|entry| entry.id == TENSORS)
        .ok_or(Error::SectionNotFound(TENSORS))?;
    // Reordered files may put weights first. Fetch the descriptors before
    // scanning weights in that case, and skip the table bytes on the main scan.
    let mut tensors = if table.offset > weights.offset {
        source.seek(SeekFrom::Start(table.offset))?;
        Some(parse_tensors(
            &read_checked_blob(source, table)?,
            weights,
            limits,
        )?)
    } else {
        None
    };
    let mut metadata = None;
    let mut next = directory.end;
    source.seek(SeekFrom::Start(next))?;
    let mut scratch = [0u8; 64 * 1024];
    for entry in &directory.sections {
        read_padding(source, entry.offset - next)?;
        next = add(add(entry.offset, entry.len)?, 4)?;
        match entry.id {
            MODEL => metadata = Some(parse_metadata(&read_checked_blob(source, entry)?)?),
            TENSORS if tensors.is_some() => {
                source.seek(SeekFrom::Start(next))?;
            }
            TENSORS => {
                tensors = Some(parse_tensors(
                    &read_checked_blob(source, entry)?,
                    weights,
                    limits,
                )?);
            }
            WEIGHTS => {
                let tensors = tensors.as_ref().ok_or(Error::SectionNotFound(TENSORS))?;
                let mut section = SectionReader::new(source, entry);
                let mut cursor = entry.offset;
                for tensor in tensors
                    .entries
                    .iter()
                    .filter(|tensor| tensor.shared_with.is_none())
                {
                    read_padding(&mut section, tensor.payload.start - cursor)?;
                    tensor.storage_encoding()?.transfer_buffered(
                        &mut section,
                        tensor.payload.end - tensor.payload.start,
                        &mut scratch,
                        |_| Ok(()),
                    )?;
                    cursor = tensor.payload.end;
                }
                section.finish()?;
            }
            _ => {
                let mut section = SectionReader::new(source, entry);
                transfer_buffered(&mut section, entry.len, &mut scratch, |_| Ok(()))?;
                section.finish()?;
            }
        }
    }
    Ok(Index {
        file_len: directory.file_len,
        sections: directory.sections,
        metadata: metadata.ok_or(Error::SectionNotFound(MODEL))?,
        tensors: tensors.ok_or(Error::SectionNotFound(TENSORS))?,
    })
}

pub(crate) fn read_checked_blob(input: &mut impl Read, entry: &SectionInfo) -> Result<Vec<u8>> {
    // The directory parser already applied the metadata and tensor-table limits.
    let len = usize::try_from(entry.len).map_err(|_| Error::Overflow)?;
    let mut bytes = buffer(len, "model metadata or tensor directory")?;
    let mut section = SectionReader::new(input, entry);
    section.read_exact(&mut bytes)?;
    section.finish()?;
    Ok(bytes)
}

pub(crate) fn parse_metadata(bytes: &[u8]) -> Result<ModelMetadata> {
    let metadata: ModelMetadata = serde_json::from_slice(bytes)?;
    metadata.validate()?;
    Ok(metadata)
}

/// Restrict reads to one section and checksum the same bytes the caller consumes.
pub(crate) struct SectionReader<'a, R> {
    content: io::Take<&'a mut R>,
    crc: Crc,
    id: u32,
}

impl<'a, R: Read> SectionReader<'a, R> {
    pub(crate) fn new(source: &'a mut R, section: &SectionInfo) -> Self {
        Self {
            content: source.take(section.len),
            crc: Crc::new(),
            id: section.id,
        }
    }

    pub(crate) fn finish(self) -> Result<()> {
        if self.content.limit() != 0 {
            return Err(Error::Truncated);
        }
        if self.content.into_inner().u32()? != self.crc.finish() {
            return Err(Error::SectionChecksum(self.id));
        }
        Ok(())
    }
}

impl<R: Read> Read for SectionReader<'_, R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let len = self.content.read(bytes)?;
        self.crc.update(&bytes[..len]);
        Ok(len)
    }
}

fn read_blob(
    source: &mut (impl Read + Seek),
    offset: u64,
    len: u64,
    max_len: usize,
    label: &'static str,
) -> Result<Vec<u8>> {
    if len > max_len as u64 {
        return Err(Error::Limit(label));
    }
    let mut bytes = buffer(len as usize, label)?;
    source.seek(SeekFrom::Start(offset))?;
    source.read_exact(&mut bytes)?;
    Ok(bytes)
}

pub(crate) fn parse_tensors(
    mut bytes: &[u8],
    weights: &SectionInfo,
    limits: Limits,
) -> Result<TensorIndex> {
    let count = bytes.u32()?;
    if count > limits.max_tensors {
        return Err(Error::Limit("tensor count"));
    }
    if u64::from(count) * (RECORD_SIZE + 1) as u64 > bytes.len() as u64 {
        return Err(Error::Truncated);
    }
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(count as usize)
        .map_err(|_| Error::Limit("tensor count"))?;
    let mut next = 0;
    for _ in 0..count {
        let id = bytes.u32()?;
        let name_len = usize::from(bytes.u16()?);
        let rank = usize::from(bytes.u8()?);
        let kind = bytes.u8()?;
        let dtype = dtype(bytes.u16()?)?;
        let encoding = bytes.u16()?;
        let layout = bytes.u16()?;
        let reserved = bytes.u16()?;
        let target = bytes.u32()?;
        let reserved2 = bytes.u32()?;
        let offset = bytes.u64()?;
        let len = bytes.u64()?;
        if reserved != 0 || reserved2 != 0 || rank > MAX_RANK {
            return Err(Error::Invalid("tensor rank or reserved fields"));
        }
        if name_len > limits.max_name_bytes {
            return Err(Error::Limit("tensor name"));
        }
        let storage = TensorEncoding::from_record(encoding, layout)?;
        let shape = (0..rank)
            .map(|_| bytes.u64())
            .collect::<io::Result<Vec<_>>>()?;
        let name = bytes.get(..name_len).ok_or(Error::Truncated)?;
        let name = std::str::from_utf8(name)
            .map_err(|_| Error::Invalid("tensor name UTF-8"))?
            .to_owned();
        bytes = &bytes[name_len..];
        let expected = storage.payload_len(dtype, &shape)?;
        let (shared_with, payload) = match kind {
            0 if target == 0 => {
                let end = add(offset, len)?;
                if len != expected || offset != align(next)? || end > weights.len {
                    return Err(Error::Invalid("tensor size, alignment, overlap, or bounds"));
                }
                next = end;
                (
                    None,
                    add(weights.offset, offset)?..add(weights.offset, end)?,
                )
            }
            1 if target != 0 && offset == 0 && len == 0 => (Some(target), 0..0),
            _ => return Err(Error::Invalid("tensor storage kind or reference fields")),
        };
        entries.push(TensorInfo {
            id,
            name,
            dtype,
            shape,
            encoding,
            layout,
            shared_with,
            payload,
        });
    }
    if !bytes.is_empty() || next != weights.len {
        return Err(Error::Invalid(
            "unindexed tensor directory or payload bytes",
        ));
    }
    TensorIndex::new(entries, limits)
}

pub(crate) fn open_regular(path: &Path) -> Result<(File, u64)> {
    if !fs::metadata(path)?.is_file() {
        return Err(Error::Invalid("source must be a regular file"));
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    let input = options.open(path)?;
    let metadata = input.metadata()?;
    if !metadata.is_file() {
        return Err(Error::Invalid("source must be a regular file"));
    }
    Ok((input, metadata.len()))
}

pub(crate) fn private_snapshot(directory: Option<&Path>) -> io::Result<File> {
    match directory {
        Some(path) => tempfile::tempfile_in(path),
        None => tempfile::tempfile(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct CountReads<'a> {
        source: Cursor<&'a [u8]>,
        bytes_read: usize,
    }

    impl Read for CountReads<'_> {
        fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
            let count = self.source.read(output)?;
            self.bytes_read += count;
            Ok(count)
        }
    }

    impl Seek for CountReads<'_> {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            self.source.seek(position)
        }
    }

    #[test]
    fn scans_each_byte_once_in_either_core_section_order() {
        for bytes in [
            include_bytes!("../../conformance/fixtures/rif/v11-example.rif").as_slice(),
            include_bytes!("../../conformance/fixtures/rif/v11-reordered.rif").as_slice(),
        ] {
            let mut source = CountReads {
                source: Cursor::new(bytes),
                bytes_read: 0,
            };
            let limits = Limits::default();
            let directory = read_directory(&mut source, Some(bytes.len() as u64), limits).unwrap();
            validate(&mut source, directory, limits).unwrap();
            assert_eq!(source.bytes_read, bytes.len());
        }
    }
}
