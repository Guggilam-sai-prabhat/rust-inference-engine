//! Device-resident Vulkan activation tensor (`VkTensor`), dense weight (`VkWeight`),
//! bounded post-completion activation buffer recycling pool (`VkActivationPool`),
//! and validated aligned storage view helpers (`0` unsafe blocks).

use crate::buffer::{validate_storage_descriptor_range, VkBuffer};
use crate::command::VkSubmission;
use crate::descriptor::VkStorageBinding;
use crate::device::VkDeviceId;
use crate::diagnostics::VkDeviceContext;
use crate::error::{VkBackendError, VkResult};
use crate::memory::{align_up, VkBufferRole};
use engine_backend::{BackendError, Result as BackendResult, WeightEncoding};
use engine_tensor::DType;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// Memory layout descriptor for a device-resident [`VkTensor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VkTensorLayout {
    /// Standard contiguous row-major elements (innermost axis varies fastest).
    ContiguousRowMajor,
}

/// Execution readiness state of a published [`VkTensor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum VkTensorReadiness {
    /// Tensor contents are finalized on the device and ready for immediate readback or compute.
    Ready = 0,
    /// Tensor is produced by a recorded-but-unsubmitted command batch.
    Recorded = 1,
    /// Tensor is produced by an in-flight submitted GPU batch.
    Submitted = 2,
    /// Producing execution scope failed or was discarded before submission; tensor MUST NOT be used.
    Invalidated = 3,
}

impl VkTensorReadiness {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Ready,
            1 => Self::Recorded,
            2 => Self::Submitted,
            _ => Self::Invalidated,
        }
    }
}

/// Shared execution synchronization state attached to a [`VkTensor`].
///
/// Tracks whether the tensor's producing command batch is still recording,
/// in flight on the GPU queue, completed, or invalidated by an aborted scope.
pub(crate) struct VkTensorSyncState {
    status: AtomicU8,
    batch_id: AtomicU64,
    submission: Mutex<Option<VkSubmission>>,
}

impl VkTensorSyncState {
    pub(crate) fn ready() -> Arc<Self> {
        Arc::new(Self {
            status: AtomicU8::new(VkTensorReadiness::Ready as u8),
            batch_id: AtomicU64::new(0),
            submission: Mutex::new(None),
        })
    }

    pub(crate) fn recorded(batch_id: u64) -> Arc<Self> {
        Arc::new(Self {
            status: AtomicU8::new(VkTensorReadiness::Recorded as u8),
            batch_id: AtomicU64::new(batch_id),
            submission: Mutex::new(None),
        })
    }

    #[inline]
    pub(crate) fn readiness(&self) -> VkTensorReadiness {
        VkTensorReadiness::from_u8(self.status.load(Ordering::Acquire))
    }

    #[inline]
    pub(crate) fn producer_batch_id(&self) -> u64 {
        self.batch_id.load(Ordering::Acquire)
    }

    pub(crate) fn mark_submitted(&self, submission: VkSubmission) {
        if let Ok(mut guard) = self.submission.lock() {
            *guard = Some(submission);
        }
        self.status
            .store(VkTensorReadiness::Submitted as u8, Ordering::Release);
    }

    pub(crate) fn mark_ready(&self) {
        if let Ok(mut guard) = self.submission.lock() {
            *guard = None;
        }
        self.status
            .store(VkTensorReadiness::Ready as u8, Ordering::Release);
    }

    pub(crate) fn mark_invalidated(&self) {
        if let Ok(mut guard) = self.submission.lock() {
            *guard = None;
        }
        self.status
            .store(VkTensorReadiness::Invalidated as u8, Ordering::Release);
    }

    pub(crate) fn producer_submission(&self) -> Option<VkSubmission> {
        self.submission.lock().ok().and_then(|g| g.clone())
    }
}

/// Telemetry snapshot for the bounded post-completion activation buffer pool.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkActivationPoolStats {
    pub pool_hits: u64,
    pub pool_misses: u64,
    pub pooled_buffers: usize,
    pub pooled_bytes: u64,
    pub peak_pooled_bytes: u64,
    pub max_pool_bytes: u64,
}

struct ActivationPoolInner {
    free_by_size: HashMap<u64, Vec<VkBuffer>>,
    pooled_bytes: u64,
    peak_pooled_bytes: u64,
    pool_hits: u64,
    pool_misses: u64,
    max_pool_bytes: u64,
}

/// Bounded recycling pool for device-local activation [`VkBuffer`] handles.
///
/// Only buffers that are 100% idle (`!is_recorded() && !is_in_flight()` and
/// uniquely owned with zero live `VkTensor` aliases or views) are ever recycled,
/// preventing aliasing or use-before-completion hazards.
pub struct VkActivationPool {
    inner: Mutex<ActivationPoolInner>,
}

impl VkActivationPool {
    pub(crate) fn new(max_pool_bytes: u64) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(ActivationPoolInner {
                free_by_size: HashMap::new(),
                pooled_bytes: 0,
                peak_pooled_bytes: 0,
                pool_hits: 0,
                pool_misses: 0,
                max_pool_bytes,
            }),
        })
    }

    pub fn stats(&self) -> VkActivationPoolStats {
        let guard = self.inner.lock().expect("activation pool mutex poisoned");
        let pooled_buffers: usize = guard.free_by_size.values().map(Vec::len).sum();
        VkActivationPoolStats {
            pool_hits: guard.pool_hits,
            pool_misses: guard.pool_misses,
            pooled_buffers,
            pooled_bytes: guard.pooled_bytes,
            peak_pooled_bytes: guard.peak_pooled_bytes,
            max_pool_bytes: guard.max_pool_bytes,
        }
    }

    /// Acquire a device-local activation buffer of exact logical size `byte_len`,
    /// reusing an idle pooled buffer when available or allocating from the slab allocator.
    pub(crate) fn acquire(&self, ctx: &VkDeviceContext, byte_len: u64) -> VkResult<VkBuffer> {
        if byte_len == 0 {
            return ctx.create_device_local_buffer_with_role(0, VkBufferRole::Activation);
        }

        // Non-blocking check for any completed submissions before looking in the pool.
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(list) = guard.free_by_size.get_mut(&byte_len) {
                if let Some(pos) = list.iter().rposition(VkBuffer::is_exclusively_idle) {
                    let buf = list.swap_remove(pos);
                    guard.pooled_bytes = guard
                        .pooled_bytes
                        .saturating_sub(buf.aligned_allocation_bytes());
                    guard.pool_hits += 1;
                    return Ok(buf);
                }
            }
            guard.pool_misses += 1;
        }

        match ctx.create_device_local_buffer_with_role(byte_len, VkBufferRole::Activation) {
            Ok(buf) => Ok(buf),
            Err(VkBackendError::BudgetExceeded { .. })
            | Err(VkBackendError::AllocationCountExceeded { .. }) => {
                // Evict idle cached activation buffers and empty slabs before failing closed.
                self.clear();
                ctx.memory.reclaim_empty_slabs();
                ctx.create_device_local_buffer_with_role(byte_len, VkBufferRole::Activation)
            }
            Err(err) => Err(err),
        }
    }

    pub(crate) fn recycle(&self, buffer: VkBuffer) {
        if buffer.is_empty() || !buffer.is_exclusively_idle() {
            return;
        }
        let aligned = buffer.aligned_allocation_bytes();
        let logical = buffer.len_bytes();
        if let Ok(mut guard) = self.inner.lock() {
            if guard.max_pool_bytes == 0 || aligned > guard.max_pool_bytes {
                return;
            }
            if guard.pooled_bytes.saturating_add(aligned) <= guard.max_pool_bytes {
                guard.pooled_bytes = guard.pooled_bytes.saturating_add(aligned);
                guard.peak_pooled_bytes = guard.peak_pooled_bytes.max(guard.pooled_bytes);
                guard.free_by_size.entry(logical).or_default().push(buffer);
            }
        }
    }

    /// Release all idle cached activation buffers back to the slab suballocator immediately.
    pub fn clear(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.free_by_size.clear();
            guard.pooled_bytes = 0;
        }
    }
}

struct VkTensorInner {
    buffer: Option<VkBuffer>,
    shape: Vec<usize>,
    dtype: DType,
    byte_offset: u64,
    logical_byte_len: u64,
    device_id: VkDeviceId,
    layout: VkTensorLayout,
    sync_state: Arc<VkTensorSyncState>,
    activation_pool: Option<Weak<VkActivationPool>>,
}

impl Drop for VkTensorInner {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            if let Some(pool) = self.activation_pool.as_ref().and_then(Weak::upgrade) {
                if buffer.role() == VkBufferRole::Activation && buffer.is_exclusively_idle() {
                    pool.recycle(buffer);
                }
            }
        }
    }
}

/// Immutable device-resident FP32 activation tensor owned by [`crate::VkBackend`].
///
/// - Backed by device-local [`VkBuffer`] storage (zero mandatory host mirror).
/// - Carries validated shape, dtype (`DType::F32`), logical byte offset/length,
///   explicit [`VkDeviceId`], and execution readiness tracking.
/// - Cloning and valid metadata-only reshapes/views share the underlying GPU buffer
///   via `Arc` with zero GPU allocation, copy, or shader dispatch.
#[derive(Clone)]
pub struct VkTensor {
    inner: Arc<VkTensorInner>,
}

impl VkTensor {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_validated(
        op: &'static str,
        buffer: VkBuffer,
        shape: Vec<usize>,
        dtype: DType,
        byte_offset: u64,
        logical_byte_len: u64,
        layout: VkTensorLayout,
        sync_state: Arc<VkTensorSyncState>,
        activation_pool: Option<Weak<VkActivationPool>>,
    ) -> BackendResult<Self> {
        if dtype != DType::F32 {
            return Err(BackendError::UnsupportedDType { op, dtype });
        }
        let expected_bytes = checked_f32_byte_len(&shape, op)?;
        if expected_bytes != logical_byte_len {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!(
                    "tensor shape {shape:?} ({dtype}) expects {expected_bytes} bytes, got {logical_byte_len}"
                ),
            });
        }
        if byte_offset % 4 != 0 {
            return Err(BackendError::InvalidArgument {
                op,
                message: format!("FP32 tensor byte offset {byte_offset} must be 4-byte aligned"),
            });
        }
        buffer
            .validate_range(op, byte_offset, logical_byte_len)
            .map_err(BackendError::from)?;
        let device_id = buffer.device_id();
        Ok(Self {
            inner: Arc::new(VkTensorInner {
                buffer: Some(buffer),
                shape,
                dtype,
                byte_offset,
                logical_byte_len,
                device_id,
                layout,
                sync_state,
                activation_pool,
            }),
        })
    }

    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.inner.shape
    }

    #[inline]
    pub fn dtype(&self) -> DType {
        self.inner.dtype
    }

    #[inline]
    pub fn numel(&self) -> usize {
        (self.inner.logical_byte_len / 4) as usize
    }

    #[inline]
    pub fn byte_offset(&self) -> u64 {
        self.inner.byte_offset
    }

    #[inline]
    pub fn logical_byte_len(&self) -> u64 {
        self.inner.logical_byte_len
    }

    #[inline]
    pub fn physical_allocation_bytes(&self) -> u64 {
        self.buffer().aligned_allocation_bytes()
    }

    #[inline]
    pub fn device_id(&self) -> VkDeviceId {
        self.inner.device_id
    }

    #[inline]
    pub fn layout(&self) -> VkTensorLayout {
        self.inner.layout
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.logical_byte_len == 0
    }

    #[inline]
    pub fn readiness(&self) -> VkTensorReadiness {
        self.inner.sync_state.readiness()
    }

    #[inline]
    pub fn is_invalidated(&self) -> bool {
        self.readiness() == VkTensorReadiness::Invalidated
    }

    /// Returns `true` if two `VkTensor` handles share the exact same underlying `VkBuffer`.
    #[inline]
    pub fn shares_buffer(&self, other: &Self) -> bool {
        self.buffer().ptr_eq(other.buffer())
    }

    #[inline]
    pub(crate) fn buffer(&self) -> &VkBuffer {
        self.inner
            .buffer
            .as_ref()
            .expect("VkTensor buffer alive while handle exists")
    }

    #[inline]
    pub(crate) fn sync_state(&self) -> &Arc<VkTensorSyncState> {
        &self.inner.sync_state
    }

    pub(crate) fn validate_device_and_usable(
        &self,
        op: &'static str,
        expected_device: VkDeviceId,
    ) -> VkResult<()> {
        self.buffer().validate_device(op, expected_device)?;
        if self.is_invalidated() {
            return Err(VkBackendError::InvalidTensorState {
                op,
                message:
                    "tensor belongs to a failed or discarded execution scope and cannot be consumed"
                        .into(),
            });
        }
        Ok(())
    }

    /// Compute a spec-valid storage buffer descriptor binding respecting
    /// `minStorageBufferOffsetAlignment` and `maxStorageBufferRange`, returning
    /// `(binding, elem_offset_in_f32)` so sliced views remain zero-copy even when
    /// their logical offset is not directly aligned to `minStorageBufferOffsetAlignment`.
    pub(crate) fn aligned_storage_binding(
        &self,
        op: &'static str,
        binding_index: u32,
        min_offset_alignment: u64,
        max_storage_buffer_range: u64,
    ) -> VkResult<(VkStorageBinding, u32)> {
        if self.logical_byte_len() == 0 {
            return Err(VkBackendError::InvalidBufferRange {
                op,
                message: "cannot bind zero-length VkTensor as storage descriptor".into(),
            });
        }
        let (aligned_off, bound_range, elem_offset) = compute_aligned_f32_view_binding(
            op,
            self.buffer().len_bytes(),
            self.inner.byte_offset,
            self.inner.logical_byte_len,
            min_offset_alignment,
            max_storage_buffer_range,
        )?;
        Ok((
            VkStorageBinding::range(
                binding_index,
                self.buffer().clone(),
                aligned_off,
                bound_range,
            ),
            elem_offset,
        ))
    }

    /// Create a validated metadata-only reshaped view sharing the underlying GPU buffer.
    pub(crate) fn reshape_view(&self, shape: Vec<usize>) -> BackendResult<Self> {
        if self.inner.layout != VkTensorLayout::ContiguousRowMajor {
            return Err(BackendError::InvalidArgument {
                op: "reshape",
                message: format!(
                    "metadata-only reshape requires contiguous row-major layout, got {:?}",
                    self.inner.layout
                ),
            });
        }
        let expected_bytes = checked_f32_byte_len(&shape, "reshape")?;
        if expected_bytes != self.inner.logical_byte_len {
            return Err(BackendError::ShapeMismatch {
                op: "reshape",
                message: format!(
                    "cannot reshape {:?} ({} elements) to {shape:?} ({} elements)",
                    self.inner.shape,
                    self.numel(),
                    expected_bytes / 4
                ),
            });
        }
        Ok(Self {
            inner: Arc::new(VkTensorInner {
                buffer: Some(self.buffer().clone()),
                shape,
                dtype: self.inner.dtype,
                byte_offset: self.inner.byte_offset,
                logical_byte_len: self.inner.logical_byte_len,
                device_id: self.inner.device_id,
                layout: self.inner.layout,
                sync_state: Arc::clone(&self.inner.sync_state),
                activation_pool: self.inner.activation_pool.clone(),
            }),
        })
    }

    /// Create a validated zero-copy sub-view (used by `slice_last_row` when aligned binding fits).
    pub(crate) fn slice_view(
        &self,
        op: &'static str,
        shape: Vec<usize>,
        rel_byte_offset: u64,
        logical_byte_len: u64,
    ) -> BackendResult<Self> {
        let new_offset = self
            .inner
            .byte_offset
            .checked_add(rel_byte_offset)
            .ok_or_else(|| BackendError::ShapeMismatch {
                op,
                message: "slice byte offset overflow".into(),
            })?;
        let rel_end = rel_byte_offset
            .checked_add(logical_byte_len)
            .ok_or_else(|| BackendError::ShapeMismatch {
                op,
                message: "slice byte range overflow".into(),
            })?;
        if rel_end > self.inner.logical_byte_len {
            return Err(BackendError::ShapeMismatch {
                op,
                message: format!(
                    "slice range [{rel_byte_offset}, {rel_end}) exceeds tensor logical size {}",
                    self.inner.logical_byte_len
                ),
            });
        }
        Self::new_validated(
            op,
            self.buffer().clone(),
            shape,
            self.inner.dtype,
            new_offset,
            logical_byte_len,
            self.inner.layout,
            Arc::clone(&self.inner.sync_state),
            self.inner.activation_pool.clone(),
        )
    }
}

struct VkWeightInner {
    buffer: VkBuffer,
    shape: Vec<usize>,
    encoding: WeightEncoding,
    logical_byte_len: u64,
    physical_storage_byte_len: u64,
    padding_bytes: u64,
    device_id: VkDeviceId,
}

/// Immutable device-resident dense weight handle owned by [`crate::VkBackend`].
///
/// - Preserves original dense `F32`, `F16`, or `BF16` byte payloads verbatim in
///   device-local GPU memory without persistent FP32 expansion.
/// - For `F16`/`BF16`, physical storage is 4-byte padded (`0` or `2` tail zero bytes)
///   so portable Vulkan 1.2 shaders safely load 32-bit storage words without ever
///   reading past the bound buffer range.
/// - Cloning shares the underlying GPU allocation via `Arc` (`ptr_eq == true`) with
///   zero additional VRAM allocation or transfer.
#[derive(Clone)]
pub struct VkWeight {
    inner: Arc<VkWeightInner>,
}

impl VkWeight {
    pub(crate) fn new(
        buffer: VkBuffer,
        shape: Vec<usize>,
        encoding: WeightEncoding,
        logical_byte_len: u64,
        physical_storage_byte_len: u64,
    ) -> Self {
        let padding_bytes = physical_storage_byte_len.saturating_sub(logical_byte_len);
        let device_id = buffer.device_id();
        Self {
            inner: Arc::new(VkWeightInner {
                buffer,
                shape,
                encoding,
                logical_byte_len,
                physical_storage_byte_len,
                padding_bytes,
                device_id,
            }),
        }
    }

    #[inline]
    pub fn encoding(&self) -> WeightEncoding {
        self.inner.encoding
    }

    #[inline]
    pub fn dtype(&self) -> DType {
        self.inner.encoding.logical_dtype()
    }

    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.inner.shape
    }

    /// Logical canonical payload byte length (matches `Backend::weight_byte_len`).
    #[inline]
    pub fn logical_byte_len(&self) -> u64 {
        self.inner.logical_byte_len
    }

    /// Actual device buffer size in bytes (includes 4-byte word padding for odd F16/BF16 counts).
    #[inline]
    pub fn physical_storage_byte_len(&self) -> u64 {
        self.inner.physical_storage_byte_len
    }

    /// Tail zero-padding bytes added strictly for portable 32-bit word storage access (`0` or `2`).
    #[inline]
    pub fn padding_bytes(&self) -> u64 {
        self.inner.padding_bytes
    }

    /// Underlying aligned backing allocation bytes inside `VkMemoryManager`.
    #[inline]
    pub fn aligned_allocation_bytes(&self) -> u64 {
        self.inner.buffer.aligned_allocation_bytes()
    }

    #[inline]
    pub fn device_id(&self) -> VkDeviceId {
        self.inner.device_id
    }

    /// Returns `true` when two `VkWeight` handles alias the exact same GPU allocation
    /// (e.g., cloned tied `token_embedding.weight` and `output.weight`).
    #[inline]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner) && self.inner.buffer.ptr_eq(&other.inner.buffer)
    }

    #[inline]
    pub(crate) fn buffer(&self) -> &VkBuffer {
        &self.inner.buffer
    }

    pub(crate) fn validate_device(&self, op: &'static str, expected: VkDeviceId) -> VkResult<()> {
        self.inner.buffer.validate_device(op, expected)
    }

    pub(crate) fn storage_binding(
        &self,
        op: &'static str,
        binding_index: u32,
        max_storage_buffer_range: u64,
    ) -> VkResult<VkStorageBinding> {
        let range = self.inner.physical_storage_byte_len;
        if range == 0 {
            return Err(VkBackendError::InvalidBufferRange {
                op,
                message: "cannot bind zero-length VkWeight as storage descriptor".into(),
            });
        }
        validate_storage_descriptor_range(
            op,
            self.inner.buffer.len_bytes(),
            0,
            range,
            1,
            max_storage_buffer_range,
        )?;
        Ok(VkStorageBinding::range(
            binding_index,
            self.inner.buffer.clone(),
            0,
            range,
        ))
    }
}

/// Pure checked element-count calculation for any tensor shape.
pub fn checked_tensor_numel(shape: &[usize], op: &'static str) -> BackendResult<usize> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| BackendError::ShapeMismatch {
            op,
            message: format!("element count overflow for shape {shape:?}"),
        })
}

/// Pure checked logical FP32 activation byte length (`numel * 4` in `u64`).
pub fn checked_f32_byte_len(shape: &[usize], op: &'static str) -> BackendResult<u64> {
    let numel = checked_tensor_numel(shape, op)?;
    (numel as u64)
        .checked_mul(4)
        .ok_or_else(|| BackendError::ShapeMismatch {
            op,
            message: format!("FP32 byte length overflow for shape {shape:?}"),
        })
}

/// Pure checked physical storage byte length for dense `F32`/`F16`/`BF16` weights.
///
/// `F16` and `BF16` weights are padded up to the next 4-byte multiple (`0` or `2` tail bytes)
/// so portable 32-bit storage word shaders never read past the end of the bound buffer.
pub fn compute_dense_weight_physical_bytes(
    dtype: DType,
    logical_bytes: u64,
) -> VkResult<(u64, u64)> {
    if logical_bytes == 0 {
        return Ok((0, 0));
    }
    let physical = match dtype {
        DType::F32 => logical_bytes,
        DType::F16 | DType::BF16 => align_up(logical_bytes, 4)?,
        _ => {
            return Err(VkBackendError::InvalidArgument {
                op: "dense_weight_physical_bytes",
                message: format!("unsupported dense weight dtype {dtype}"),
            })
        }
    };
    Ok((physical, physical - logical_bytes))
}

/// Pure aligned descriptor binding geometry for a 4-byte-aligned FP32 tensor view.
///
/// Returns `(aligned_byte_offset, binding_byte_range, shader_elem_offset_f32)` guaranteed
/// to satisfy `minStorageBufferOffsetAlignment` and `maxStorageBufferRange`.
pub fn compute_aligned_f32_view_binding(
    op: &'static str,
    buffer_size: u64,
    logical_byte_offset: u64,
    logical_byte_len: u64,
    min_offset_alignment: u64,
    max_storage_buffer_range: u64,
) -> VkResult<(u64, u64, u32)> {
    if logical_byte_len == 0 {
        return Err(VkBackendError::InvalidBufferRange {
            op,
            message: "storage binding length must be positive".into(),
        });
    }
    if logical_byte_offset % 4 != 0 || logical_byte_len % 4 != 0 {
        return Err(VkBackendError::InvalidBufferRange {
            op,
            message: format!(
                "FP32 view offset ({logical_byte_offset}) and length ({logical_byte_len}) must be 4-byte aligned"
            ),
        });
    }
    let align = min_offset_alignment.max(1);
    let aligned_off = if align <= 4 {
        logical_byte_offset
    } else {
        (logical_byte_offset / align) * align
    };
    let prefix_bytes = logical_byte_offset - aligned_off;
    if prefix_bytes % 4 != 0 {
        return Err(VkBackendError::InvalidBufferRange {
            op,
            message: format!(
                "device minStorageBufferOffsetAlignment ({align}) produced non-4-byte prefix ({prefix_bytes})"
            ),
        });
    }
    let bound_range = prefix_bytes
        .checked_add(logical_byte_len)
        .ok_or(VkBackendError::ArithmeticOverflow { op })?;
    validate_storage_descriptor_range(
        op,
        buffer_size,
        aligned_off,
        bound_range,
        align,
        max_storage_buffer_range,
    )?;
    let elem_offset =
        u32::try_from(prefix_bytes / 4).map_err(|_| VkBackendError::ArithmeticOverflow { op })?;
    Ok((aligned_off, bound_range, elem_offset))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_weight_physical_padding_accounts_for_odd_and_even_halfwords() {
        assert_eq!(
            compute_dense_weight_physical_bytes(DType::F32, 0).unwrap(),
            (0, 0)
        );
        assert_eq!(
            compute_dense_weight_physical_bytes(DType::F32, 12).unwrap(),
            (12, 0)
        );
        assert_eq!(
            compute_dense_weight_physical_bytes(DType::F16, 0).unwrap(),
            (0, 0)
        );
        // Odd element count: 3 * 2 = 6 logical bytes -> 8 physical bytes (+2 pad)
        assert_eq!(
            compute_dense_weight_physical_bytes(DType::F16, 6).unwrap(),
            (8, 2)
        );
        // Even element count: 4 * 2 = 8 logical bytes -> 8 physical bytes (+0 pad)
        assert_eq!(
            compute_dense_weight_physical_bytes(DType::BF16, 8).unwrap(),
            (8, 0)
        );
        // Single scalar BF16: 2 logical bytes -> 4 physical bytes (+2 pad)
        assert_eq!(
            compute_dense_weight_physical_bytes(DType::BF16, 2).unwrap(),
            (4, 2)
        );
    }

    #[test]
    fn aligned_f32_view_binding_handles_unaligned_slice_offsets_safely() {
        // Intel UHD minStorageBufferOffsetAlignment = 64, row width = 7 f32 (28 B), row 2 starts at byte 56.
        let (off, range, elem_off) =
            compute_aligned_f32_view_binding("slice", 84, 56, 28, 64, 1 << 30).unwrap();
        assert_eq!(off, 0);
        assert_eq!(range, 84);
        assert_eq!(elem_off, 14); // 56 / 4

        // Already aligned (e.g., byte 128 on 64-byte alignment): zero prefix overhead!
        let (off2, range2, elem_off2) =
            compute_aligned_f32_view_binding("slice", 256, 128, 64, 64, 1 << 30).unwrap();
        assert_eq!(off2, 128);
        assert_eq!(range2, 64);
        assert_eq!(elem_off2, 0);

        // Exceeding maxStorageBufferRange rejected cleanly.
        assert!(compute_aligned_f32_view_binding("slice", 4096, 64, 2048, 64, 1024).is_err());
    }
}
