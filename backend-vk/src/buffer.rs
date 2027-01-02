//! Safe, RAII-owned Vulkan GPU buffer abstraction with shared-handle cloning,
//! explicit zero-length semantics, range/usage validation, cross-device rejection,
//! and in-flight / deferred-release lifetime tracking.

use crate::allocator::{VkAllocation, VkMemoryManager};
use crate::device::{VkDeviceCore, VkDeviceId};
use crate::error::{VkBackendError, VkResult};
use crate::memory::{VkBufferRole, VkMemoryLocation};
use ash::vk;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

/// Validated buffer usage bitmask (safe wrapper; raw `vk::BufferUsageFlags` stay private).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VkBufferUsage(u32);

impl VkBufferUsage {
    pub const STORAGE: Self = Self(1 << 0);
    pub const TRANSFER_SRC: Self = Self(1 << 1);
    pub const TRANSFER_DST: Self = Self(1 << 2);

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Typical compute buffer: storage + transfer source + transfer destination.
    pub const fn compute_storage() -> Self {
        Self(Self::STORAGE.0 | Self::TRANSFER_SRC.0 | Self::TRANSFER_DST.0)
    }

    pub(crate) fn to_vk(self) -> vk::BufferUsageFlags {
        let mut flags = vk::BufferUsageFlags::empty();
        if self.contains(Self::STORAGE) {
            flags |= vk::BufferUsageFlags::STORAGE_BUFFER;
        }
        if self.contains(Self::TRANSFER_SRC) {
            flags |= vk::BufferUsageFlags::TRANSFER_SRC;
        }
        if self.contains(Self::TRANSFER_DST) {
            flags |= vk::BufferUsageFlags::TRANSFER_DST;
        }
        flags
    }
}

pub(crate) struct VkBufferInner {
    pub(crate) core: Arc<VkDeviceCore>,
    pub(crate) memory_manager: Arc<VkMemoryManager>,
    /// `None` ONLY for zero-length logical sentinel buffers (no invalid 0-byte `vkCreateBuffer`).
    pub(crate) raw_buffer: Option<vk::Buffer>,
    pub(crate) allocation: Option<VkAllocation>,
    pub(crate) logical_size: u64,
    pub(crate) location: VkMemoryLocation,
    pub(crate) role: VkBufferRole,
    pub(crate) usage: VkBufferUsage,
    /// Number of external application `VkBuffer` handles referencing this buffer.
    external_handles: AtomicUsize,
    /// Number of recorded-but-unsubmitted command batches referencing this buffer.
    recorded_uses: AtomicUsize,
    /// Number of active uncompleted GPU submissions referencing this buffer.
    in_flight_uses: AtomicUsize,
    /// Set to `true` if `external_handles` reached `0` while `recorded_uses > 0 || in_flight_uses > 0`.
    deferred_marked: AtomicBool,
}

impl VkBufferInner {
    #[inline]
    pub(crate) fn aligned_allocation_bytes(&self) -> u64 {
        self.allocation
            .as_ref()
            .map_or(0, VkAllocation::aligned_size)
    }

    #[inline]
    fn clear_deferred_if_idle(&self, bytes: u64) {
        if bytes > 0
            && self.recorded_uses.load(Ordering::Acquire) == 0
            && self.in_flight_uses.load(Ordering::Acquire) == 0
            && self.deferred_marked.swap(false, Ordering::AcqRel)
        {
            self.memory_manager.remove_deferred_release_bytes(bytes);
        }
    }
}

impl Drop for VkBufferInner {
    fn drop(&mut self) {
        if let Some(buf) = self.raw_buffer.take() {
            // SAFETY:
            // - Ordering: destroy `vk::Buffer` strictly BEFORE dropping `self.allocation`
            //   (which returns the backing `VkDeviceMemory` span / frees dedicated memory)
            //   and strictly BEFORE `Arc<VkDeviceCore>` drops.
            // - Lifetime safety: `VkCommandBatch` holds `VkRecordedBufferRetention` and
            //   `VkSubmission` holds `VkBufferRetention(Arc<VkBufferInner>)`, so
            //   `VkBufferInner::drop` cannot execute while any recorded or submitted GPU
            //   work still references it.
            #[allow(unsafe_code)]
            unsafe {
                self.core.device.destroy_buffer(buf, None);
            }
        }
        drop(self.allocation.take());
    }
}

/// Internal retention guard held by a recorded-but-unsubmitted [`crate::VkCommandBatch`].
///
/// Guarantees a buffer dropped after recording remains alive until either:
/// - The command batch is safely discarded (releasing recorded retention), or
/// - The command batch is submitted (atomically promoting to [`VkBufferRetention`]).
pub(crate) struct VkRecordedBufferRetention {
    inner: Arc<VkBufferInner>,
    tracked_bytes: u64,
    promoted: bool,
}

impl VkRecordedBufferRetention {
    pub(crate) fn retain_recorded(buffer: &VkBuffer) -> Self {
        let bytes = buffer.inner.aligned_allocation_bytes();
        let prev = buffer.inner.recorded_uses.fetch_add(1, Ordering::AcqRel);
        if prev == 0 && bytes > 0 {
            buffer
                .inner
                .memory_manager
                .add_recorded_unsubmitted_bytes(bytes);
        }
        Self {
            inner: Arc::clone(&buffer.inner),
            tracked_bytes: bytes,
            promoted: false,
        }
    }

    #[inline]
    pub(crate) fn role(&self) -> VkBufferRole {
        self.inner.role
    }

    #[inline]
    pub(crate) fn tracked_bytes(&self) -> u64 {
        self.tracked_bytes
    }

    #[inline]
    pub(crate) fn is_already_in_flight(&self) -> bool {
        self.inner.in_flight_uses.load(Ordering::Acquire) > 0
    }

    #[inline]
    pub(crate) fn buffer_ptr_key(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    /// Atomically transition this recorded retention to a submitted in-flight retention
    /// so `recorded_uses + in_flight_uses` never momentarily drops to 0.
    pub(crate) fn promote_to_in_flight(
        mut self,
        allow_isolated_oversized_weight: bool,
    ) -> VkResult<VkBufferRetention> {
        let in_flight = VkBufferRetention::retain_inner(
            Arc::clone(&self.inner),
            self.tracked_bytes,
            allow_isolated_oversized_weight,
        )?;
        // Only release recorded count AFTER in-flight retention succeeded!
        self.promoted = true;
        let prev = self.inner.recorded_uses.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 && self.tracked_bytes > 0 {
            self.inner
                .memory_manager
                .remove_recorded_unsubmitted_bytes(self.tracked_bytes);
        }
        Ok(in_flight)
    }
}

impl Drop for VkRecordedBufferRetention {
    fn drop(&mut self) {
        if !self.promoted {
            let prev = self.inner.recorded_uses.fetch_sub(1, Ordering::AcqRel);
            if prev == 1 && self.tracked_bytes > 0 {
                self.inner
                    .memory_manager
                    .remove_recorded_unsubmitted_bytes(self.tracked_bytes);
                self.inner.clear_deferred_if_idle(self.tracked_bytes);
            }
        }
    }
}

/// Internal retention guard held by an uncompleted `VkSubmission`.
///
/// Keeps the underlying `vk::Buffer` and `VkAllocation` alive even if every
/// external [`VkBuffer`] handle is dropped before GPU completion, and accurately
/// updates `in_flight_bytes` and `deferred_release_bytes` on completion.
pub(crate) struct VkBufferRetention {
    inner: Arc<VkBufferInner>,
    tracked_bytes: u64,
}

impl VkBufferRetention {
    fn retain_inner(
        inner: Arc<VkBufferInner>,
        bytes: u64,
        allow_isolated_oversized_weight: bool,
    ) -> VkResult<Self> {
        let prev = inner.in_flight_uses.fetch_add(1, Ordering::AcqRel);
        if prev == 0 && bytes > 0 {
            if let Err(err) = inner.memory_manager.add_in_flight_bytes(
                bytes,
                inner.role,
                allow_isolated_oversized_weight,
            ) {
                inner.in_flight_uses.fetch_sub(1, Ordering::AcqRel);
                return Err(err);
            }
        }
        Ok(Self {
            inner,
            tracked_bytes: bytes,
        })
    }
}

impl Drop for VkBufferRetention {
    fn drop(&mut self) {
        let prev = self.inner.in_flight_uses.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 && self.tracked_bytes > 0 {
            self.inner
                .memory_manager
                .remove_in_flight_bytes(self.tracked_bytes, self.inner.role);
            self.inner.clear_deferred_if_idle(self.tracked_bytes);
        }
    }
}

/// Safe RAII handle to a Vulkan GPU buffer.
///
/// - `Clone` shares the underlying GPU payload via `Arc` without duplicating VRAM.
/// - Zero-length buffers are represented cleanly without issuing invalid 0-byte Vulkan API calls.
/// - Never exposes an unrestricted `&mut [u8]` slice into GPU-accessible memory.
/// - Dropping the last `VkBuffer` handle while GPU commands are still using it defers
///   physical destruction until GPU completion and accounts for the retained bytes under
///   `deferred_release_bytes`.
pub struct VkBuffer {
    pub(crate) inner: Arc<VkBufferInner>,
}

impl Clone for VkBuffer {
    fn clone(&self) -> Self {
        self.inner.external_handles.fetch_add(1, Ordering::AcqRel);
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl Drop for VkBuffer {
    fn drop(&mut self) {
        let prev_ext = self.inner.external_handles.fetch_sub(1, Ordering::AcqRel);
        if prev_ext == 1 {
            let bytes = self.inner.aligned_allocation_bytes();
            let active_gpu = self.inner.recorded_uses.load(Ordering::Acquire) > 0
                || self.inner.in_flight_uses.load(Ordering::Acquire) > 0;
            if bytes > 0 && active_gpu && !self.inner.deferred_marked.swap(true, Ordering::AcqRel) {
                self.inner.memory_manager.add_deferred_release_bytes(bytes);
                // Re-check race where the last recorded/in-flight retention finished concurrently.
                self.inner.clear_deferred_if_idle(bytes);
            }
        }
    }
}

impl VkBuffer {
    /// Allocate a validated Vulkan buffer owned by `core` + `memory_manager`.
    pub(crate) fn create(
        core: Arc<VkDeviceCore>,
        memory_manager: Arc<VkMemoryManager>,
        logical_size: u64,
        usage: VkBufferUsage,
        location: VkMemoryLocation,
    ) -> VkResult<Self> {
        Self::create_with_role(
            core,
            memory_manager,
            logical_size,
            usage,
            location,
            VkBufferRole::General,
        )
    }

    /// Allocate a validated Vulkan buffer with an explicit semantic memory role.
    pub(crate) fn create_with_role(
        core: Arc<VkDeviceCore>,
        memory_manager: Arc<VkMemoryManager>,
        logical_size: u64,
        usage: VkBufferUsage,
        location: VkMemoryLocation,
        role: VkBufferRole,
    ) -> VkResult<Self> {
        core.ensure_usable("create_buffer")?;
        if usage.is_empty() {
            return Err(VkBackendError::InvalidArgument {
                op: "create_buffer",
                message: "buffer usage flags must not be empty".into(),
            });
        }

        // Explicit zero-length buffer semantics: valid empty sentinel, zero Vulkan handles.
        if logical_size == 0 {
            return Ok(Self {
                inner: Arc::new(VkBufferInner {
                    core,
                    memory_manager,
                    raw_buffer: None,
                    allocation: None,
                    logical_size: 0,
                    location,
                    role,
                    usage,
                    external_handles: AtomicUsize::new(1),
                    recorded_uses: AtomicUsize::new(0),
                    in_flight_uses: AtomicUsize::new(0),
                    deferred_marked: AtomicBool::new(false),
                }),
            });
        }

        let create_info = vk::BufferCreateInfo::default()
            .size(logical_size)
            .usage(usage.to_vk())
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        // SAFETY:
        // - `core.device` is valid and `logical_size > 0` with valid non-empty `usage`.
        #[allow(unsafe_code)]
        let raw_buffer = unsafe { core.device.create_buffer(&create_info, None) }
            .map_err(|e| core.map_vk_result("create_buffer", e, "vkCreateBuffer failed"))?;

        // Allocate & bind backing GPU memory; partial construction cleanup destroys
        // `raw_buffer` immediately on any budget or driver failure.
        let allocation =
            match memory_manager.allocate_for_buffer(raw_buffer, logical_size, location, role) {
                Ok(alloc) => alloc,
                Err(err) => {
                    // SAFETY: `raw_buffer` was just created and never bound or submitted.
                    #[allow(unsafe_code)]
                    unsafe {
                        core.device.destroy_buffer(raw_buffer, None);
                    }
                    return Err(err);
                }
            };

        Ok(Self {
            inner: Arc::new(VkBufferInner {
                core,
                memory_manager,
                raw_buffer: Some(raw_buffer),
                allocation: Some(allocation),
                logical_size,
                location,
                role,
                usage,
                external_handles: AtomicUsize::new(1),
                recorded_uses: AtomicUsize::new(0),
                in_flight_uses: AtomicUsize::new(0),
                deferred_marked: AtomicBool::new(false),
            }),
        })
    }

    #[inline]
    pub fn device_id(&self) -> VkDeviceId {
        self.inner.core.device_id
    }

    #[inline]
    pub fn len_bytes(&self) -> u64 {
        self.inner.logical_size
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.logical_size == 0
    }

    #[inline]
    pub fn aligned_allocation_bytes(&self) -> u64 {
        self.inner.aligned_allocation_bytes()
    }

    #[inline]
    pub fn allocation_offset(&self) -> u64 {
        self.inner
            .allocation
            .as_ref()
            .map_or(0, VkAllocation::offset)
    }

    #[inline]
    pub fn location(&self) -> VkMemoryLocation {
        self.inner.location
    }

    #[inline]
    pub fn role(&self) -> VkBufferRole {
        self.inner.role
    }

    #[inline]
    pub fn usage(&self) -> VkBufferUsage {
        self.inner.usage
    }

    #[inline]
    pub fn is_host_visible(&self) -> bool {
        self.inner
            .allocation
            .as_ref()
            .is_some_and(VkAllocation::is_host_visible)
    }

    #[inline]
    pub fn is_host_coherent(&self) -> bool {
        self.inner
            .allocation
            .as_ref()
            .is_some_and(|a| a.memory_type().host_coherent)
    }

    #[inline]
    pub fn is_recorded(&self) -> bool {
        self.inner.recorded_uses.load(Ordering::Acquire) > 0
    }

    #[inline]
    pub fn is_in_flight(&self) -> bool {
        self.inner.in_flight_uses.load(Ordering::Acquire) > 0
    }

    /// True if this buffer has exactly one external handle and zero recorded or in-flight GPU uses.
    #[inline]
    pub(crate) fn is_exclusively_idle(&self) -> bool {
        Arc::strong_count(&self.inner) == 1
            && self.inner.external_handles.load(Ordering::Acquire) == 1
            && !self.is_recorded()
            && !self.is_in_flight()
    }

    /// Unique pointer identity for intra-scope dependency tracking.
    #[inline]
    pub(crate) fn identity_key(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    /// Returns `true` if two `VkBuffer` handles alias the exact same GPU buffer payload.
    #[inline]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Reject buffers created by a different logical Vulkan device.
    pub fn validate_device(&self, op: &'static str, expected: VkDeviceId) -> VkResult<()> {
        validate_device_match(op, expected, self.device_id())
    }

    /// Validate that `self` carries all `required` usage flags.
    pub fn validate_usage(&self, op: &'static str, required: VkBufferUsage) -> VkResult<()> {
        if !self.inner.usage.contains(required) {
            return Err(VkBackendError::InvalidArgument {
                op,
                message: format!(
                    "buffer usage {:?} does not include required usage {:?}",
                    self.inner.usage, required
                ),
            });
        }
        Ok(())
    }

    /// Validate a `[offset, offset + len)` byte range against `self.len_bytes()`.
    pub fn validate_range(&self, op: &'static str, offset: u64, len: u64) -> VkResult<()> {
        validate_byte_range(op, self.inner.logical_size, offset, len)
    }

    /// Validate a storage buffer descriptor binding range against device alignment and limits.
    pub fn validate_storage_binding(
        &self,
        op: &'static str,
        offset: u64,
        range: u64,
    ) -> VkResult<()> {
        self.validate_usage(op, VkBufferUsage::STORAGE)?;
        let limits = &self.inner.core.info.capabilities.limits;
        validate_storage_descriptor_range(
            op,
            self.inner.logical_size,
            offset,
            range,
            limits.min_storage_buffer_offset_alignment,
            limits.max_storage_buffer_range as u64,
        )
    }

    /// Safe host write into a host-visible buffer (rejected while the buffer is in flight on GPU!).
    pub fn write_host_bytes(&self, offset: u64, src: &[u8]) -> VkResult<()> {
        self.validate_range("write_host_bytes", offset, src.len() as u64)?;
        if src.is_empty() {
            return Ok(());
        }
        if self.is_recorded() || self.is_in_flight() {
            return Err(VkBackendError::InvalidArgument {
                op: "write_host_bytes",
                message: "refusing host write into a buffer currently in use by recorded or uncompleted GPU commands".into(),
            });
        }
        let alloc =
            self.inner
                .allocation
                .as_ref()
                .ok_or_else(|| VkBackendError::InvalidArgument {
                    op: "write_host_bytes",
                    message: "empty buffer has no backing allocation".into(),
                })?;
        alloc.write_host_bytes(offset, src)
    }

    /// Safe host read from a host-visible buffer (rejected while the buffer is in flight on GPU!).
    pub fn read_host_bytes(&self, offset: u64, dst: &mut [u8]) -> VkResult<()> {
        self.validate_range("read_host_bytes", offset, dst.len() as u64)?;
        if dst.is_empty() {
            return Ok(());
        }
        if self.is_recorded() || self.is_in_flight() {
            return Err(VkBackendError::InvalidArgument {
                op: "read_host_bytes",
                message: "refusing host read from a buffer currently in use by recorded or uncompleted GPU commands".into(),
            });
        }
        let alloc =
            self.inner
                .allocation
                .as_ref()
                .ok_or_else(|| VkBackendError::InvalidArgument {
                    op: "read_host_bytes",
                    message: "empty buffer has no backing allocation".into(),
                })?;
        alloc.read_host_bytes(offset, dst)
    }

    pub(crate) fn raw_handle(&self) -> Option<vk::Buffer> {
        self.inner.raw_buffer
    }
}

/// Pure safe cross-device validation helper (unit-testable without Vulkan).
pub fn validate_device_match(
    op: &'static str,
    expected: VkDeviceId,
    actual: VkDeviceId,
) -> VkResult<()> {
    if expected != actual {
        return Err(VkBackendError::CrossDeviceResource {
            op,
            expected_device: expected.raw(),
            actual_device: actual.raw(),
        });
    }
    Ok(())
}

/// Pure safe checked buffer range validation helper (unit-testable without Vulkan).
pub fn validate_byte_range(
    op: &'static str,
    buffer_size: u64,
    offset: u64,
    len: u64,
) -> VkResult<()> {
    let end = offset
        .checked_add(len)
        .ok_or(VkBackendError::ArithmeticOverflow { op })?;
    if end > buffer_size {
        return Err(VkBackendError::InvalidBufferRange {
            op,
            message: format!("range [{offset}, {end}) exceeds buffer size {buffer_size}"),
        });
    }
    Ok(())
}

/// Pure safe storage descriptor binding validation helper (unit-testable without Vulkan).
pub fn validate_storage_descriptor_range(
    op: &'static str,
    buffer_size: u64,
    offset: u64,
    range: u64,
    min_offset_alignment: u64,
    max_storage_buffer_range: u64,
) -> VkResult<()> {
    if range == 0 {
        return Err(VkBackendError::InvalidBufferRange {
            op,
            message: "storage buffer descriptor binding range must be > 0 (zero-length buffers cannot be bound as storage descriptors)".into(),
        });
    }
    validate_byte_range(op, buffer_size, offset, range)?;
    let align = min_offset_alignment.max(1);
    if offset % align != 0 {
        return Err(VkBackendError::InvalidBufferRange {
            op,
            message: format!(
                "storage buffer descriptor offset {offset} is not aligned to minStorageBufferOffsetAlignment ({align})"
            ),
        });
    }
    if range > max_storage_buffer_range {
        return Err(VkBackendError::InvalidBufferRange {
            op,
            message: format!(
                "storage buffer descriptor range {range} exceeds device maxStorageBufferRange ({max_storage_buffer_range})"
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_range_and_storage_descriptor_validation() {
        assert!(validate_byte_range("copy", 1024, 0, 1024).is_ok());
        assert!(validate_byte_range("copy", 0, 0, 0).is_ok());
        assert!(matches!(
            validate_byte_range("copy", 1024, 512, 600),
            Err(VkBackendError::InvalidBufferRange { .. })
        ));
        assert!(matches!(
            validate_byte_range("copy", u64::MAX, u64::MAX - 4, 16),
            Err(VkBackendError::ArithmeticOverflow { .. })
        ));

        // Zero-length storage binding rejected cleanly.
        assert!(matches!(
            validate_storage_descriptor_range("bind", 0, 0, 0, 64, 1 << 30),
            Err(VkBackendError::InvalidBufferRange { .. })
        ));
        // Misaligned offset rejected.
        assert!(matches!(
            validate_storage_descriptor_range("bind", 1024, 16, 256, 64, 1 << 30),
            Err(VkBackendError::InvalidBufferRange { .. })
        ));
        // Exceeding maxStorageBufferRange rejected.
        assert!(matches!(
            validate_storage_descriptor_range("bind", 4096, 0, 2048, 64, 1024),
            Err(VkBackendError::InvalidBufferRange { .. })
        ));
        // Valid aligned binding succeeds.
        assert!(validate_storage_descriptor_range("bind", 1024, 64, 256, 64, 1024).is_ok());
    }

    #[test]
    fn cross_device_rejection_detects_distinct_device_ids() {
        let d1 = VkDeviceId::next();
        let d2 = VkDeviceId::next();
        assert!(validate_device_match("copy", d1, d1).is_ok());
        assert!(matches!(
            validate_device_match("copy", d1, d2),
            Err(VkBackendError::CrossDeviceResource { .. })
        ));
    }
}
