//! Bounded, reusable host-visible staging buffer pool for chunked uploads and readbacks.

use crate::allocator::VkMemoryManager;
use crate::buffer::{VkBuffer, VkBufferUsage};
use crate::device::VkDeviceCore;
use crate::error::{VkBackendError, VkResult};
use crate::memory::{VkBufferRole, VkMemoryLocation};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

/// Direction of a host-visible staging buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VkStagingKind {
    Upload,
    Readback,
}

/// Cumulative staging pool telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkStagingStats {
    pub staging_allocations: u64,
    pub staging_reuses: u64,
    pub pooled_upload_buffers: usize,
    pub pooled_readback_buffers: usize,
    pub pooled_bytes: u64,
    pub staging_chunk_bytes: u64,
    pub max_staging_bytes: u64,
}

struct StagingPoolInner {
    upload_free: Vec<VkBuffer>,
    readback_free: Vec<VkBuffer>,
    staging_allocations: u64,
    staging_reuses: u64,
    max_staging_bytes: u64,
    staging_chunk_bytes: u64,
}

/// Bounded reusable pool of host-visible upload and readback staging buffers.
///
/// Staging leases returned to callers are automatically recycled ONLY when
/// dropped (after any submission holding them has completed).
pub struct VkStagingPool {
    core: Arc<VkDeviceCore>,
    memory: Arc<VkMemoryManager>,
    inner: Mutex<StagingPoolInner>,
}

impl VkStagingPool {
    pub(crate) fn new(
        core: Arc<VkDeviceCore>,
        memory: Arc<VkMemoryManager>,
        max_staging_bytes: u64,
        staging_chunk_bytes: u64,
    ) -> Self {
        Self {
            core,
            memory,
            inner: Mutex::new(StagingPoolInner {
                upload_free: Vec::new(),
                readback_free: Vec::new(),
                staging_allocations: 0,
                staging_reuses: 0,
                max_staging_bytes,
                staging_chunk_bytes,
            }),
        }
    }

    pub fn chunk_bytes(&self) -> u64 {
        self.inner
            .lock()
            .map(|g| g.staging_chunk_bytes)
            .unwrap_or(0)
    }

    pub fn max_staging_bytes(&self) -> u64 {
        self.inner.lock().map(|g| g.max_staging_bytes).unwrap_or(0)
    }

    pub fn stats(&self) -> VkStagingStats {
        let guard = self.inner.lock().expect("staging pool mutex poisoned");
        let pooled_bytes: u64 = guard
            .upload_free
            .iter()
            .chain(guard.readback_free.iter())
            .map(VkBuffer::len_bytes)
            .sum();
        VkStagingStats {
            staging_allocations: guard.staging_allocations,
            staging_reuses: guard.staging_reuses,
            pooled_upload_buffers: guard.upload_free.len(),
            pooled_readback_buffers: guard.readback_free.len(),
            pooled_bytes,
            staging_chunk_bytes: guard.staging_chunk_bytes,
            max_staging_bytes: guard.max_staging_bytes,
        }
    }

    /// Acquire a reusable staging buffer of at least `min_bytes` (capped by `max_staging_bytes`).
    pub fn acquire(
        self: &Arc<Self>,
        kind: VkStagingKind,
        min_bytes: u64,
    ) -> VkResult<VkStagingBuffer> {
        self.core.ensure_usable("staging.acquire")?;
        if min_bytes == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "staging.acquire",
                message: "staging acquisition size must be positive".into(),
            });
        }

        let mut guard = self
            .inner
            .lock()
            .map_err(|_| VkBackendError::InternalState("staging pool mutex poisoned".into()))?;

        if min_bytes > guard.max_staging_bytes {
            return Err(VkBackendError::BudgetExceeded {
                category: "staging",
                requested_bytes: min_bytes,
                current_bytes: 0,
                budget_bytes: guard.max_staging_bytes,
            });
        }

        let free_list = match kind {
            VkStagingKind::Upload => &mut guard.upload_free,
            VkStagingKind::Readback => &mut guard.readback_free,
        };

        // Best-fit search for an existing idle staging buffer >= min_bytes.
        if let Some((idx, _)) = free_list
            .iter()
            .enumerate()
            .filter(|(_, b)| b.len_bytes() >= min_bytes && !b.is_recorded() && !b.is_in_flight())
            .min_by_key(|(_, b)| b.len_bytes())
        {
            let buffer = free_list.swap_remove(idx);
            guard.staging_reuses += 1;
            return Ok(VkStagingBuffer {
                pool: Arc::clone(self),
                kind,
                buffer: Some(buffer),
                recycle_on_drop: true,
            });
        }

        // Release smaller idle staging buffers if staging budget would otherwise be tight.
        let alloc_bytes = min_bytes.max(guard.staging_chunk_bytes.min(guard.max_staging_bytes));
        let (usage, location) = match kind {
            VkStagingKind::Upload => (VkBufferUsage::TRANSFER_SRC, VkMemoryLocation::UploadStaging),
            VkStagingKind::Readback => (
                VkBufferUsage::TRANSFER_DST,
                VkMemoryLocation::ReadbackStaging,
            ),
        };

        // Drop lock while creating buffer so allocator lock ordering stays strictly hierarchical.
        drop(guard);

        let buffer = match VkBuffer::create_with_role(
            Arc::clone(&self.core),
            Arc::clone(&self.memory),
            alloc_bytes,
            usage,
            location,
            VkBufferRole::Staging,
        ) {
            Ok(b) => b,
            Err(VkBackendError::BudgetExceeded { .. }) => {
                // Evict idle cached staging buffers and retry once with exact `min_bytes`.
                self.clear_idle();
                self.memory.reclaim_empty_slabs();
                VkBuffer::create_with_role(
                    Arc::clone(&self.core),
                    Arc::clone(&self.memory),
                    min_bytes,
                    usage,
                    location,
                    VkBufferRole::Staging,
                )?
            }
            Err(err) => return Err(err),
        };

        if let Ok(mut guard) = self.inner.lock() {
            guard.staging_allocations += 1;
        }

        Ok(VkStagingBuffer {
            pool: Arc::clone(self),
            kind,
            buffer: Some(buffer),
            recycle_on_drop: true,
        })
    }

    /// Allocate a fresh non-reused staging buffer (for cold-staging benchmark measurements).
    pub fn allocate_fresh(
        self: &Arc<Self>,
        kind: VkStagingKind,
        bytes: u64,
    ) -> VkResult<VkStagingBuffer> {
        self.core.ensure_usable("staging.allocate_fresh")?;
        if bytes == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "staging.allocate_fresh",
                message: "staging allocation size must be positive".into(),
            });
        }
        let (usage, location) = match kind {
            VkStagingKind::Upload => (VkBufferUsage::TRANSFER_SRC, VkMemoryLocation::UploadStaging),
            VkStagingKind::Readback => (
                VkBufferUsage::TRANSFER_DST,
                VkMemoryLocation::ReadbackStaging,
            ),
        };
        let buffer = VkBuffer::create_with_role(
            Arc::clone(&self.core),
            Arc::clone(&self.memory),
            bytes,
            usage,
            location,
            VkBufferRole::Staging,
        )?;
        if let Ok(mut guard) = self.inner.lock() {
            guard.staging_allocations += 1;
        }
        Ok(VkStagingBuffer {
            pool: Arc::clone(self),
            kind,
            buffer: Some(buffer),
            recycle_on_drop: false,
        })
    }

    /// Drop all idle pooled staging buffers immediately.
    pub fn clear_idle(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.upload_free.clear();
            guard.readback_free.clear();
        }
    }

    fn recycle(&self, kind: VkStagingKind, buffer: VkBuffer) {
        if self.core.is_device_lost() {
            return;
        }
        if let Ok(mut guard) = self.inner.lock() {
            let current_pooled: u64 = guard
                .upload_free
                .iter()
                .chain(guard.readback_free.iter())
                .map(VkBuffer::len_bytes)
                .sum();
            if current_pooled.saturating_add(buffer.len_bytes()) <= guard.max_staging_bytes {
                match kind {
                    VkStagingKind::Upload => guard.upload_free.push(buffer),
                    VkStagingKind::Readback => guard.readback_free.push(buffer),
                }
            }
        }
    }
}

/// RAII lease to a host-visible staging buffer.
///
/// Recycled into [`VkStagingPool`] automatically on `Drop` once no longer in flight.
pub struct VkStagingBuffer {
    pool: Arc<VkStagingPool>,
    kind: VkStagingKind,
    buffer: Option<VkBuffer>,
    recycle_on_drop: bool,
}

impl VkStagingBuffer {
    #[inline]
    pub fn buffer(&self) -> &VkBuffer {
        self.buffer.as_ref().expect("staging buffer alive")
    }

    #[inline]
    pub fn capacity_bytes(&self) -> u64 {
        self.buffer().len_bytes()
    }

    #[inline]
    pub fn kind(&self) -> VkStagingKind {
        self.kind
    }

    pub fn write_bytes(&self, offset: u64, data: &[u8]) -> VkResult<()> {
        self.buffer().write_host_bytes(offset, data)
    }

    pub fn read_bytes(&self, offset: u64, out: &mut [u8]) -> VkResult<()> {
        self.buffer().read_host_bytes(offset, out)
    }
}

impl Drop for VkStagingBuffer {
    fn drop(&mut self) {
        if let Some(buf) = self.buffer.take() {
            if self.recycle_on_drop && !buf.is_recorded() && !buf.is_in_flight() {
                self.pool.recycle(self.kind, buf);
            }
        }
    }
}
