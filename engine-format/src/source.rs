//! Validated, thread-safe read-only tensor weight source abstraction.
//!
//! Reuses the validated RIF 1.1 [`Index`] and private snapshot storage without
//! introducing a second parser. Enforces checked range bounds, handles short
//! and interrupted I/O, detects truncation, resolves logical aliases to
//! canonical owners, and supports coalesced physical-order reads and sound
//! read-only mapped private-snapshot views.

use crate::{DType, Error, Index, Result, RifOpenTimings, TensorEncoding, TensorInfo};
use std::collections::BTreeSet;
use std::fmt;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::{Deref, Range};
use std::sync::{Arc, Mutex};

/// Immutable, `Send + Sync` shared byte buffer usable with `RifReader` and
/// [`MappedRifWeightSource`].
#[derive(Debug, Clone)]
pub struct SharedBytes(Arc<[u8]>);

impl SharedBytes {
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self(Arc::from(bytes))
    }

    pub fn from_arc(bytes: Arc<[u8]>) -> Self {
        Self(bytes)
    }

    pub fn as_arc(&self) -> Arc<[u8]> {
        Arc::clone(&self.0)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl AsRef<[u8]> for SharedBytes {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl Deref for SharedBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0
    }
}

/// Classification of the underlying validated backing store for a [`WeightSource`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightSourceKind {
    /// Process-private temporary file snapshot accessed via bounded seek/read I/O.
    PrivateSnapshotFile,
    /// Read-only virtual memory mapping over a sealed process-private snapshot.
    MappedPrivateSnapshot,
    /// Immutable in-memory byte buffer owned via `Arc`.
    OwnedBytes,
    /// Caller-supplied custom `Read + Seek` or test source.
    Custom,
}

impl WeightSourceKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PrivateSnapshotFile => "private-snapshot-file",
            Self::MappedPrivateSnapshot => "mapped-private-snapshot",
            Self::OwnedBytes => "owned-bytes",
            Self::Custom => "custom",
        }
    }
}

impl fmt::Display for WeightSourceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Stable identity summary for a validated RIF 1.1 model artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelIdentity {
    pub architecture: String,
    pub configuration_version: u32,
    pub file_len: u64,
    pub tensor_count: usize,
    pub unique_owner_count: usize,
    pub backing_kind: WeightSourceKind,
    pub source_label: Option<String>,
}

impl ModelIdentity {
    pub fn from_index(index: &Index, backing_kind: WeightSourceKind) -> Self {
        let mut owners = BTreeSet::new();
        for tensor in index.tensors() {
            owners.insert(tensor.shared_with.unwrap_or(tensor.id));
        }
        let metadata = index.metadata();
        Self {
            architecture: metadata.architecture.clone(),
            configuration_version: metadata.configuration_version,
            file_len: index.file_len(),
            tensor_count: index.tensors().len(),
            unique_owner_count: owners.len(),
            backing_kind,
            source_label: metadata.provenance.source.clone(),
        }
    }
}

/// Validated descriptor for a logical tensor or canonical owner resolved from
/// the RIF 1.1 tensor index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDescriptor {
    pub id: u32,
    pub owner_id: u32,
    pub name: String,
    pub dtype: DType,
    pub encoding: TensorEncoding,
    pub shape: Vec<u64>,
    pub payload_offset: u64,
    pub payload_len: u64,
    pub is_alias: bool,
}

impl TensorDescriptor {
    pub fn from_info(role: &TensorInfo, owner: &TensorInfo) -> Result<Self> {
        let encoding = owner.storage_encoding()?;
        let payload_len = owner
            .payload
            .end
            .checked_sub(owner.payload.start)
            .ok_or(Error::Invalid("inverted validated tensor range"))?;
        Ok(Self {
            id: role.id,
            owner_id: owner.id,
            name: role.name.clone(),
            dtype: owner.dtype,
            encoding,
            shape: owner.shape.clone(),
            payload_offset: owner.payload.start,
            payload_len,
            is_alias: role.shared_with.is_some(),
        })
    }
}

/// Validated read-only sub-range view over an immutable shared byte backing.
#[derive(Clone)]
pub struct MappedPayloadView {
    pub backing: Arc<dyn AsRef<[u8]> + Send + Sync>,
    pub range: Range<usize>,
}

impl fmt::Debug for MappedPayloadView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MappedPayloadView")
            .field("range", &self.range)
            .field("len", &(self.range.end - self.range.start))
            .finish()
    }
}

/// Summary of I/O performed by [`WeightSource::read_owner_group_into`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GroupReadStats {
    /// Exact sum of requested tensor payload bytes.
    pub logical_bytes: u64,
    /// Exact bytes read through the underlying file/stream (includes tiny <= 64 B
    /// RIF alignment gaps bridged during coalesced adjacent reads).
    pub source_bytes_read: u64,
    /// Number of underlying read operations issued.
    pub read_ops: u64,
    /// Number of coalesced multi-tensor runs executed.
    pub coalesced_runs: u64,
    /// Peak temporary staging buffer bytes used during coalescing (`0` when all
    /// tensors were read directly into caller-owned destination buffers).
    pub peak_temp_buffer_bytes: u64,
}

/// Maximum RIF alignment gap (64 bytes per RIF 1.1 section 1) bridged when
/// coalescing physically adjacent small tensor reads.
const MAX_COALESCE_GAP_BYTES: u64 = 64;
/// Minimum temporary transfer buffer for [`WeightSource::copy_tensor_into`].
const MIN_COPY_BUFFER_BYTES: usize = 4 * 1024;
/// Maximum temporary transfer buffer for [`WeightSource::copy_tensor_into`].
const MAX_COPY_BUFFER_BYTES: usize = 4 * 1024 * 1024;

/// Validated, thread-safe read-only model weight source abstraction.
///
/// Reuses the validated RIF 1.1 [`Index`], resolves aliases to canonical owners,
/// validates all range arithmetic, handles interrupted and short reads, detects
/// truncated backing storage, and allows safe access from foreground execution
/// and a dedicated background prefetch worker.
pub trait WeightSource: Send + Sync + fmt::Debug {
    /// Stable identity metadata for the validated model artifact.
    fn model_identity(&self) -> &ModelIdentity;

    /// Timings recorded when the underlying RIF artifact was snapshotted and validated.
    fn open_timings(&self) -> RifOpenTimings {
        RifOpenTimings::default()
    }

    /// Validated RIF 1.1 index.
    fn index(&self) -> &Index;

    /// Resolve a logical or owner tensor ID to its canonical owner tensor ID.
    fn resolve_owner(&self, tensor_id: u32) -> Result<u32> {
        let info = self
            .index()
            .tensor(tensor_id)
            .ok_or(Error::TensorNotFound(tensor_id))?;
        let owner_id = info.shared_with.unwrap_or(info.id);
        let owner = self
            .index()
            .tensor(owner_id)
            .ok_or(Error::TensorNotFound(owner_id))?;
        if owner.shared_with.is_some() {
            return Err(Error::Invalid("alias chain in validated index"));
        }
        Ok(owner_id)
    }

    /// Return the validated descriptor for `tensor_id` (resolving alias target metadata).
    fn tensor_descriptor(&self, tensor_id: u32) -> Result<TensorDescriptor> {
        let role = self
            .index()
            .tensor(tensor_id)
            .ok_or(Error::TensorNotFound(tensor_id))?;
        let owner_id = role.shared_with.unwrap_or(role.id);
        let owner = self
            .index()
            .tensor(owner_id)
            .ok_or(Error::TensorNotFound(owner_id))?;
        TensorDescriptor::from_info(role, owner)
    }

    /// Return the validated descriptor for logical role `name`.
    fn tensor_descriptor_by_name(&self, name: &str) -> Result<TensorDescriptor> {
        let role = self
            .index()
            .tensor_by_name(name)
            .ok_or(Error::Invalid("unknown tensor name"))?;
        let owner_id = role.shared_with.unwrap_or(role.id);
        let owner = self
            .index()
            .tensor(owner_id)
            .ok_or(Error::TensorNotFound(owner_id))?;
        TensorDescriptor::from_info(role, owner)
    }

    /// Read the complete canonical payload for `tensor_id` into a fallibly
    /// allocated `Vec<u8>`.
    fn read_tensor(&self, tensor_id: u32) -> Result<Vec<u8>> {
        let desc = self.tensor_descriptor(tensor_id)?;
        let len = usize::try_from(desc.payload_len).map_err(|_| Error::Overflow)?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len)
            .map_err(|_| Error::Limit("tensor payload allocation"))?;
        buf.resize(len, 0);
        self.read_tensor_range_into(desc.owner_id, 0..desc.payload_len, &mut buf)?;
        Ok(buf)
    }

    /// Read validated sub-range `relative_range` (relative to the tensor's
    /// payload start) into a fallibly allocated `Vec<u8>`.
    fn read_tensor_range(&self, tensor_id: u32, relative_range: Range<u64>) -> Result<Vec<u8>> {
        let (_, len) =
            validate_tensor_range(self.index(), tensor_id, relative_range.clone(), None)?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len)
            .map_err(|_| Error::Limit("tensor range allocation"))?;
        buf.resize(len, 0);
        self.read_tensor_range_into(tensor_id, relative_range, &mut buf)?;
        Ok(buf)
    }

    /// Fill `dst` completely from validated sub-range `relative_range` of `tensor_id`.
    /// Rejects out-of-bounds, inverted, or overflowing ranges and handles short
    /// reads, interrupted I/O, and truncated backing storage.
    fn read_tensor_range_into(
        &self,
        tensor_id: u32,
        relative_range: Range<u64>,
        dst: &mut [u8],
    ) -> Result<()>;

    /// Stream the complete canonical payload of `tensor_id` into `sink` using a
    /// bounded temporary buffer of at most `buffer_bytes`.
    fn copy_tensor_into(
        &self,
        tensor_id: u32,
        sink: &mut dyn Write,
        buffer_bytes: usize,
    ) -> Result<u64> {
        let desc = self.tensor_descriptor(tensor_id)?;
        let chunk_cap = buffer_bytes.clamp(MIN_COPY_BUFFER_BYTES, MAX_COPY_BUFFER_BYTES);
        let buf_len = usize::try_from(desc.payload_len.min(chunk_cap as u64)).unwrap_or(chunk_cap);
        let mut buf = Vec::new();
        buf.try_reserve_exact(buf_len)
            .map_err(|_| Error::Limit("bounded copy transfer buffer"))?;
        buf.resize(buf_len, 0);

        let mut offset = 0u64;
        while offset < desc.payload_len {
            let step = (desc.payload_len - offset).min(buf.len() as u64);
            let step_usize = step as usize;
            let end = offset.checked_add(step).ok_or(Error::Overflow)?;
            self.read_tensor_range_into(desc.owner_id, offset..end, &mut buf[..step_usize])?;
            sink.write_all(&buf[..step_usize])?;
            offset = end;
        }
        Ok(desc.payload_len)
    }

    /// Read a batch of complete canonical owners into caller-owned buffers in
    /// ascending physical offset order, optionally coalescing adjacent small
    /// tensors across <= 64-byte RIF alignment gaps using a bounded temporary
    /// buffer of at most `coalesce_max_bytes`.
    fn read_owner_group_into(
        &self,
        requests: &mut [(u32, &mut [u8])],
        coalesce_max_bytes: usize,
    ) -> Result<GroupReadStats> {
        let mut order: Vec<(u64, u64, u32, usize)> = Vec::with_capacity(requests.len());
        for (idx, (tensor_id, dst)) in requests.iter().enumerate() {
            let desc = self.tensor_descriptor(*tensor_id)?;
            if desc.payload_len != dst.len() as u64 {
                return Err(Error::Invalid("destination buffer length mismatch"));
            }
            order.push((desc.payload_offset, desc.payload_len, desc.owner_id, idx));
        }
        order.sort_unstable_by_key(|&(offset, _, _, _)| offset);

        let mut stats = GroupReadStats::default();
        let mut staging: Vec<u8> = Vec::new();
        let mut i = 0usize;
        while i < order.len() {
            let (start_off, first_len, first_owner, first_idx) = order[i];
            let first_end = start_off.checked_add(first_len).ok_or(Error::Overflow)?;
            // Check whether a contiguous multi-tensor run of small tensors can
            // be coalesced within `coalesce_max_bytes`.
            let mut run_end_idx = i + 1;
            let mut run_end_off = first_end;
            if coalesce_max_bytes > 0 && first_len <= coalesce_max_bytes as u64 {
                while run_end_idx < order.len() {
                    let (next_off, next_len, _, _) = order[run_end_idx];
                    if next_off < run_end_off {
                        break;
                    }
                    let gap = next_off - run_end_off;
                    if gap > MAX_COALESCE_GAP_BYTES {
                        break;
                    }
                    let Some(cand_end) = next_off.checked_add(next_len) else {
                        break;
                    };
                    let Some(span) = cand_end.checked_sub(start_off) else {
                        break;
                    };
                    if span > coalesce_max_bytes as u64 {
                        break;
                    }
                    run_end_off = cand_end;
                    run_end_idx += 1;
                }
            }

            if run_end_idx > i + 1 {
                let span_u64 = run_end_off.checked_sub(start_off).ok_or(Error::Overflow)?;
                let span_len = usize::try_from(span_u64).map_err(|_| Error::Overflow)?;
                if staging.len() < span_len {
                    staging.clear();
                    staging
                        .try_reserve_exact(span_len)
                        .map_err(|_| Error::Limit("coalesced I/O staging buffer"))?;
                    staging.resize(span_len, 0);
                }
                if self.read_validated_span_into(start_off, &mut staging[..span_len])? {
                    stats.peak_temp_buffer_bytes =
                        stats.peak_temp_buffer_bytes.max(staging.capacity() as u64);
                    stats.source_bytes_read = stats
                        .source_bytes_read
                        .checked_add(span_u64)
                        .ok_or(Error::Overflow)?;
                    stats.read_ops += 1;
                    stats.coalesced_runs += 1;
                    for &(off, len, _, req_idx) in &order[i..run_end_idx] {
                        let rel = usize::try_from(off - start_off).map_err(|_| Error::Overflow)?;
                        let len_usize = usize::try_from(len).map_err(|_| Error::Overflow)?;
                        requests[req_idx]
                            .1
                            .copy_from_slice(&staging[rel..rel + len_usize]);
                        stats.logical_bytes = stats
                            .logical_bytes
                            .checked_add(len)
                            .ok_or(Error::Overflow)?;
                    }
                    i = run_end_idx;
                    continue;
                }
            }

            // Default or large tensor: read directly into destination slice (0 staging copy).
            self.read_tensor_range_into(first_owner, 0..first_len, requests[first_idx].1)?;
            stats.logical_bytes = stats
                .logical_bytes
                .checked_add(first_len)
                .ok_or(Error::Overflow)?;
            stats.source_bytes_read = stats
                .source_bytes_read
                .checked_add(first_len)
                .ok_or(Error::Overflow)?;
            stats.read_ops += 1;
            i += 1;
        }
        Ok(stats)
    }

    /// Internal hook enabling coalesced reads across <= 64-byte validated RIF
    /// alignment gaps. Returns `Ok(true)` when filled or `Ok(false)` when unsupported.
    fn read_validated_span_into(&self, _abs_offset: u64, _dst: &mut [u8]) -> Result<bool> {
        Ok(false)
    }

    /// Return a validated zero-copy read-only view of `tensor_id` when backed
    /// by a sound immutable mapped or in-memory buffer. Returns `Ok(None)` when
    /// the source requires explicit I/O reads.
    fn mapped_tensor_view(&self, _tensor_id: u32) -> Result<Option<MappedPayloadView>> {
        Ok(None)
    }

    /// Total mapped virtual address space in bytes (`0` when not memory-mapped).
    fn mapped_virtual_bytes(&self) -> u64 {
        0
    }

    /// Returns `true` iff this source provides sound zero-copy mapped access.
    fn supports_mapped_access(&self) -> bool {
        false
    }
}

/// Validate `relative_range` against `tensor_id`'s canonical owner payload in
/// `index`, returning `(absolute_file_offset, byte_len)`.
pub fn validate_tensor_range(
    index: &Index,
    tensor_id: u32,
    relative_range: Range<u64>,
    expected_dst_len: Option<usize>,
) -> Result<(u64, usize)> {
    if relative_range.start > relative_range.end {
        return Err(Error::Invalid("inverted tensor byte range"));
    }
    let role = index
        .tensor(tensor_id)
        .ok_or(Error::TensorNotFound(tensor_id))?;
    let owner_id = role.shared_with.unwrap_or(role.id);
    let owner = index
        .tensor(owner_id)
        .ok_or(Error::TensorNotFound(owner_id))?;
    if owner.shared_with.is_some() {
        return Err(Error::Invalid("alias chain in validated index"));
    }
    let payload_len = owner
        .payload
        .end
        .checked_sub(owner.payload.start)
        .ok_or(Error::Invalid("inverted owner payload range"))?;
    if relative_range.end > payload_len {
        return Err(Error::Invalid("tensor byte range out of bounds"));
    }
    let abs_start = owner
        .payload
        .start
        .checked_add(relative_range.start)
        .ok_or(Error::Overflow)?;
    let abs_end = owner
        .payload
        .start
        .checked_add(relative_range.end)
        .ok_or(Error::Overflow)?;
    if abs_end > owner.payload.end || abs_end > index.file_len() {
        return Err(Error::Invalid("tensor byte range exceeds validated file"));
    }
    let len_u64 = relative_range.end - relative_range.start;
    let len = usize::try_from(len_u64).map_err(|_| Error::Overflow)?;
    if let Some(dst_len) = expected_dst_len {
        if dst_len != len {
            return Err(Error::Invalid("destination slice length mismatch"));
        }
    }
    Ok((abs_start, len))
}

/// Read exactly `dst.len()` bytes from `reader`, retrying on
/// `ErrorKind::Interrupted`, looping across short reads, and reporting early EOF
/// as [`Error::Truncated`].
pub fn read_exact_retrying(reader: &mut impl Read, mut dst: &mut [u8]) -> Result<()> {
    while !dst.is_empty() {
        match reader.read(dst) {
            Ok(0) => return Err(Error::Truncated),
            Ok(n) => {
                let (_, rest) = dst.split_at_mut(n);
                dst = rest;
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.into()),
        }
    }
    Ok(())
}

struct CursorState<S> {
    source: S,
    position: Option<u64>,
}

/// Validated [`WeightSource`] backed by a seekable immutable snapshot or stream
/// (`RifReader<S>`), keeping the validated storage handle alive for the model's
/// complete lifetime.
pub struct RifWeightSource<S> {
    index: Index,
    identity: ModelIdentity,
    open_timings: RifOpenTimings,
    state: Mutex<CursorState<S>>,
}

impl<S> fmt::Debug for RifWeightSource<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RifWeightSource")
            .field("identity", &self.identity)
            .field("open_timings", &self.open_timings)
            .finish()
    }
}

impl<S: Read + Seek + Send + 'static> RifWeightSource<S> {
    pub(crate) fn new(
        index: Index,
        source: S,
        backing_kind: WeightSourceKind,
        open_timings: RifOpenTimings,
    ) -> Self {
        let identity = ModelIdentity::from_index(&index, backing_kind);
        Self {
            index,
            identity,
            open_timings,
            state: Mutex::new(CursorState {
                source,
                position: None,
            }),
        }
    }

    fn read_at_checked(&self, abs_offset: u64, dst: &mut [u8]) -> Result<()> {
        let len_u64 = dst.len() as u64;
        let abs_end = abs_offset.checked_add(len_u64).ok_or(Error::Overflow)?;
        if abs_end > self.index.file_len() {
            return Err(Error::Invalid("read exceeds validated artifact length"));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let mut guard = self
            .state
            .lock()
            .map_err(|_| Error::Io(io::Error::other("weight source lock poisoned")))?;
        if guard.position != Some(abs_offset) {
            let sought = guard.source.seek(SeekFrom::Start(abs_offset))?;
            if sought != abs_offset {
                guard.position = None;
                return Err(Error::Truncated);
            }
            guard.position = Some(abs_offset);
        }
        // Invalidate cached position if read fails mid-way so future calls re-seek cleanly.
        guard.position = None;
        read_exact_retrying(&mut guard.source, dst)?;
        guard.position = Some(abs_end);
        Ok(())
    }
}

impl<S: Read + Seek + Send + 'static> WeightSource for RifWeightSource<S> {
    fn model_identity(&self) -> &ModelIdentity {
        &self.identity
    }

    fn open_timings(&self) -> RifOpenTimings {
        self.open_timings
    }

    fn index(&self) -> &Index {
        &self.index
    }

    fn read_tensor_range_into(
        &self,
        tensor_id: u32,
        relative_range: Range<u64>,
        dst: &mut [u8],
    ) -> Result<()> {
        let (abs_start, _) =
            validate_tensor_range(&self.index, tensor_id, relative_range, Some(dst.len()))?;
        self.read_at_checked(abs_start, dst)
    }

    fn read_validated_span_into(&self, abs_offset: u64, dst: &mut [u8]) -> Result<bool> {
        self.read_at_checked(abs_offset, dst)?;
        Ok(true)
    }
}

/// Validated [`WeightSource`] backed by a sealed, read-only memory-mapped
/// private snapshot (`MappedPrivateSnapshot`) or immutable `SharedBytes`.
pub struct MappedRifWeightSource {
    index: Index,
    identity: ModelIdentity,
    open_timings: RifOpenTimings,
    backing: Arc<dyn AsRef<[u8]> + Send + Sync>,
    mapped_len: usize,
}

impl fmt::Debug for MappedRifWeightSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MappedRifWeightSource")
            .field("identity", &self.identity)
            .field("mapped_len", &self.mapped_len)
            .field("open_timings", &self.open_timings)
            .finish()
    }
}

impl MappedRifWeightSource {
    pub(crate) fn new(
        index: Index,
        backing: Arc<dyn AsRef<[u8]> + Send + Sync>,
        backing_kind: WeightSourceKind,
        open_timings: RifOpenTimings,
    ) -> Result<Self> {
        let slice: &[u8] = backing.as_ref().as_ref();
        let mapped_len = slice.len();
        if mapped_len as u64 != index.file_len() {
            return Err(Error::Truncated);
        }
        let identity = ModelIdentity::from_index(&index, backing_kind);
        Ok(Self {
            index,
            identity,
            open_timings,
            backing,
            mapped_len,
        })
    }
}

impl WeightSource for MappedRifWeightSource {
    fn model_identity(&self) -> &ModelIdentity {
        &self.identity
    }

    fn open_timings(&self) -> RifOpenTimings {
        self.open_timings
    }

    fn index(&self) -> &Index {
        &self.index
    }

    fn read_tensor_range_into(
        &self,
        tensor_id: u32,
        relative_range: Range<u64>,
        dst: &mut [u8],
    ) -> Result<()> {
        let (abs_start, len) =
            validate_tensor_range(&self.index, tensor_id, relative_range, Some(dst.len()))?;
        let start = usize::try_from(abs_start).map_err(|_| Error::Overflow)?;
        let end = start.checked_add(len).ok_or(Error::Overflow)?;
        let bytes: &[u8] = self.backing.as_ref().as_ref();
        let slice = bytes.get(start..end).ok_or(Error::Truncated)?;
        dst.copy_from_slice(slice);
        Ok(())
    }

    fn read_validated_span_into(&self, abs_offset: u64, dst: &mut [u8]) -> Result<bool> {
        let start = usize::try_from(abs_offset).map_err(|_| Error::Overflow)?;
        let end = start.checked_add(dst.len()).ok_or(Error::Overflow)?;
        let bytes: &[u8] = self.backing.as_ref().as_ref();
        let slice = bytes.get(start..end).ok_or(Error::Truncated)?;
        dst.copy_from_slice(slice);
        Ok(true)
    }

    fn mapped_tensor_view(&self, tensor_id: u32) -> Result<Option<MappedPayloadView>> {
        let desc = self.tensor_descriptor(tensor_id)?;
        let start = usize::try_from(desc.payload_offset).map_err(|_| Error::Overflow)?;
        let len = usize::try_from(desc.payload_len).map_err(|_| Error::Overflow)?;
        let end = start.checked_add(len).ok_or(Error::Overflow)?;
        if end > self.mapped_len {
            return Err(Error::Truncated);
        }
        Ok(Some(MappedPayloadView {
            backing: Arc::clone(&self.backing),
            range: start..end,
        }))
    }

    fn mapped_virtual_bytes(&self) -> u64 {
        self.mapped_len as u64
    }

    fn supports_mapped_access(&self) -> bool {
        true
    }
}
