//! Bounded Vulkan GPU memory allocator with slab suballocation, dedicated
//! allocation fallback, non-coherent atom isolation, and checked rollback.

use crate::capabilities::VkMemoryTypeInfo;
use crate::config::VkMemoryBudgetConfig;
use crate::device::VkDeviceCore;
use crate::error::{VkBackendError, VkResult};
use crate::memory::{
    align_non_coherent_range, align_up, lcm_alignment, select_memory_type, BackingReservation,
    VkBudgetLedger, VkBufferRole, VkMemoryLocation, VkMemoryStats,
};
use ash::vk;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FreeSpan {
    offset: u64,
    size: u64,
}

/// One backing `VkDeviceMemory` block (either a reusable pooled slab or a
/// controlled dedicated allocation).
struct BackingBlock {
    id: u64,
    memory: vk::DeviceMemory,
    memory_type: VkMemoryTypeInfo,
    location: VkMemoryLocation,
    size: u64,
    dedicated: bool,
    reservation: BackingReservation,
    /// Persistent host mapping for `HOST_VISIBLE` blocks (never exposed as `&mut [u8]`).
    mapped_ptr: Option<*mut u8>,
    /// Sorted, non-overlapping free intervals within `[0, size)`.
    free_spans: Vec<FreeSpan>,
    live_suballocations: u32,
}

// SAFETY: `mapped_ptr` points to a valid host mapping of `self.memory` owned
// solely inside `VkMemoryManager`'s `Mutex<AllocatorInner>` (for block metadata)
// and accessed only through disjoint suballocation offsets owned by individual
// `VkAllocation` handles; unmapped strictly before `vkFreeMemory`.
#[allow(unsafe_code)]
unsafe impl Send for BackingBlock {}

impl BackingBlock {
    /// Attempt to carve an aligned `[offset, offset + aligned_size)` span out of this block.
    fn try_suballocate(&mut self, aligned_size: u64, alignment: u64) -> VkResult<Option<u64>> {
        for idx in 0..self.free_spans.len() {
            let span = self.free_spans[idx];
            let aligned_offset = align_up(span.offset, alignment)?;
            let Some(end) = aligned_offset.checked_add(aligned_size) else {
                return Err(VkBackendError::ArithmeticOverflow {
                    op: "slab.try_suballocate",
                });
            };
            let span_end = span.offset + span.size;
            if end <= span_end {
                let prefix_len = aligned_offset - span.offset;
                let suffix_len = span_end - end;
                self.free_spans.remove(idx);
                let mut insert_at = idx;
                if prefix_len > 0 {
                    self.free_spans.insert(
                        insert_at,
                        FreeSpan {
                            offset: span.offset,
                            size: prefix_len,
                        },
                    );
                    insert_at += 1;
                }
                if suffix_len > 0 {
                    self.free_spans.insert(
                        insert_at,
                        FreeSpan {
                            offset: end,
                            size: suffix_len,
                        },
                    );
                }
                self.live_suballocations += 1;
                return Ok(Some(aligned_offset));
            }
        }
        Ok(None)
    }

    /// Return a previously carved suballocation and coalesce adjacent free spans.
    fn release_suballocation(&mut self, offset: u64, aligned_size: u64) {
        self.live_suballocations = self.live_suballocations.saturating_sub(1);
        let new_span = FreeSpan {
            offset,
            size: aligned_size,
        };
        let pos = self
            .free_spans
            .binary_search_by_key(&offset, |s| s.offset)
            .unwrap_or_else(|p| p);
        self.free_spans.insert(pos, new_span);

        // Coalesce with next span.
        if pos + 1 < self.free_spans.len()
            && self.free_spans[pos].offset + self.free_spans[pos].size
                == self.free_spans[pos + 1].offset
        {
            self.free_spans[pos].size += self.free_spans[pos + 1].size;
            self.free_spans.remove(pos + 1);
        }
        // Coalesce with previous span.
        if pos > 0
            && self.free_spans[pos - 1].offset + self.free_spans[pos - 1].size
                == self.free_spans[pos].offset
        {
            self.free_spans[pos - 1].size += self.free_spans[pos].size;
            self.free_spans.remove(pos);
        }
    }

    fn destroy(&mut self, core: &VkDeviceCore) {
        if self.mapped_ptr.take().is_some() {
            // SAFETY:
            // - `core.device` and `self.memory` are valid handles.
            // - `self.live_suballocations == 0` when destroying a block, so no
            //   live `VkAllocation` holds pointers into this mapping.
            #[allow(unsafe_code)]
            unsafe {
                core.device.unmap_memory(self.memory);
            }
        }
        if self.memory != vk::DeviceMemory::null() {
            // SAFETY:
            // - `core.device` and `self.memory` are valid handles.
            // - All bound `vk::Buffer` handles referencing this block have been
            //   destroyed prior to releasing their `VkAllocation`.
            #[allow(unsafe_code)]
            unsafe {
                core.device.free_memory(self.memory, None);
            }
            self.memory = vk::DeviceMemory::null();
        }
    }
}

struct AllocatorInner {
    ledger: VkBudgetLedger,
    blocks: Vec<BackingBlock>,
    next_block_id: u64,
}

/// Bounded GPU memory manager owning backing `VkDeviceMemory` slabs and
/// dedicated allocations for one logical Vulkan device.
pub struct VkMemoryManager {
    pub(crate) core: Arc<VkDeviceCore>,
    inner: Mutex<AllocatorInner>,
    total_alloc_time_ns: AtomicU64,
    total_alloc_calls: AtomicU64,
}

impl VkMemoryManager {
    pub(crate) fn new(
        core: Arc<VkDeviceCore>,
        budget: VkMemoryBudgetConfig,
        max_scratch_bytes: u64,
    ) -> Self {
        let ledger = VkBudgetLedger::with_scratch_budget(
            budget,
            max_scratch_bytes,
            &core.info.memory_heaps,
            core.info.capabilities.limits.max_memory_allocation_count,
        );
        Self {
            core,
            inner: Mutex::new(AllocatorInner {
                ledger,
                blocks: Vec::new(),
                next_block_id: 1,
            }),
            total_alloc_time_ns: AtomicU64::new(0),
            total_alloc_calls: AtomicU64::new(0),
        }
    }

    pub fn config(&self) -> VkMemoryBudgetConfig {
        self.inner
            .lock()
            .map(|g| g.ledger.config().clone())
            .unwrap_or_default()
    }

    pub fn total_allocation_time_ns(&self) -> u64 {
        self.total_alloc_time_ns.load(Ordering::Relaxed)
    }

    pub fn total_allocation_calls(&self) -> u64 {
        self.total_alloc_calls.load(Ordering::Relaxed)
    }

    /// Snapshot current engine-owned GPU memory statistics, refreshing advisory
    /// `VK_EXT_memory_budget` telemetry when available.
    pub fn stats(&self) -> VkMemoryStats {
        let advisory = self.core.query_advisory_memory_budgets();
        let mut guard = self.inner.lock().expect("VkMemoryManager mutex poisoned");
        if !advisory.is_empty() {
            guard.ledger.update_advisory_budgets(&advisory);
        }
        guard.ledger.snapshot()
    }

    /// Allocate backing memory satisfying `mem_reqs` and bind it to `buffer`.
    pub(crate) fn allocate_for_buffer(
        self: &Arc<Self>,
        buffer: vk::Buffer,
        logical_size: u64,
        location: VkMemoryLocation,
        role: VkBufferRole,
    ) -> VkResult<VkAllocation> {
        self.core.ensure_usable("allocate_for_buffer")?;
        let start = Instant::now();

        // Query memory requirements + dedicated requirements (core in Vulkan 1.1/1.2).
        let req_info = vk::BufferMemoryRequirementsInfo2::default().buffer(buffer);
        let mut dedicated_reqs = vk::MemoryDedicatedRequirements::default();
        let mut mem_reqs2 = vk::MemoryRequirements2::default().push_next(&mut dedicated_reqs);
        // SAFETY: `self.core.device` and `buffer` are valid handles; Vulkan 1.2
        // guarantees `vkGetBufferMemoryRequirements2` is available as core.
        #[allow(unsafe_code)]
        unsafe {
            self.core
                .device
                .get_buffer_memory_requirements2(&req_info, &mut mem_reqs2);
        }
        let reqs = mem_reqs2.memory_requirements;
        let requires_dedicated = dedicated_reqs.requires_dedicated_allocation == vk::TRUE;

        let mem_type = select_memory_type(
            &self.core.info.memory_types,
            reqs.memory_type_bits,
            location,
        )?;

        // Prevent non-coherent atom sharing between independent suballocations!
        let atom_size = self.core.info.capabilities.limits.non_coherent_atom_size;
        let effective_alignment = if mem_type.is_non_coherent_host_visible() {
            lcm_alignment(reqs.alignment, atom_size)?
        } else {
            reqs.alignment.max(1)
        };
        let aligned_size = align_up(reqs.size, effective_alignment)?;

        let max_single_alloc = self
            .core
            .info
            .capabilities
            .limits
            .max_memory_allocation_size;
        if aligned_size > max_single_alloc {
            return Err(VkBackendError::DriverAllocationFailed {
                code: ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw(),
                requested_bytes: aligned_size,
                memory_type_index: mem_type.index,
                message: format!(
                    "aligned allocation ({aligned_size} bytes) exceeds device maxMemoryAllocationSize ({max_single_alloc} bytes)"
                ),
            });
        }

        let mut guard = self
            .inner
            .lock()
            .map_err(|_| VkBackendError::InternalState("allocator mutex poisoned".into()))?;

        let slab_size_cfg = guard.ledger.config().slab_size_bytes;
        let use_dedicated = requires_dedicated || aligned_size > (slab_size_cfg / 2);

        // 1. Try existing pooled slab when suballocation is permitted.
        let mut chosen: Option<(u64, vk::DeviceMemory, u64, Option<*mut u8>, u64)> = None;
        if !use_dedicated {
            for block in &mut guard.blocks {
                if !block.dedicated
                    && block.memory_type.index == mem_type.index
                    && block.location == location
                {
                    if let Some(offset) =
                        block.try_suballocate(aligned_size, effective_alignment)?
                    {
                        chosen =
                            Some((block.id, block.memory, offset, block.mapped_ptr, block.size));
                        break;
                    }
                }
            }
        }

        // 2. If no existing slab satisfied the request, allocate a new backing block
        //    (reclaiming empty slabs first if needed to stay within configured budget).
        if chosen.is_none() {
            let block_size = if use_dedicated {
                aligned_size
            } else {
                let remaining = guard.ledger.remaining_budget_for(location);
                if remaining < aligned_size {
                    // Reclaim any empty idle slabs before deciding budget exhaustion.
                    Self::reclaim_empty_blocks_locked(&self.core, &mut guard);
                }
                let remaining = guard.ledger.remaining_budget_for(location);
                let target_slab = slab_size_cfg.min(max_single_alloc);
                if remaining >= target_slab {
                    target_slab.max(aligned_size)
                } else if remaining >= aligned_size {
                    // Fit within remaining budget without wasting headroom.
                    align_up(aligned_size, effective_alignment)?
                } else {
                    aligned_size
                }
            };

            // Reclaim empty blocks if allocation count is tight or budget needs headroom.
            if guard.ledger.remaining_budget_for(location) < block_size
                || guard.blocks.len() as u32 >= guard.ledger.effective_max_allocations()
            {
                Self::reclaim_empty_blocks_locked(&self.core, &mut guard);
            }

            let reservation =
                guard
                    .ledger
                    .reserve_backing(mem_type.heap_index, location, block_size)?;

            let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
            let mut alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(block_size)
                .memory_type_index(mem_type.index);
            if requires_dedicated {
                alloc_info = alloc_info.push_next(&mut dedicated_info);
            }

            // SAFETY:
            // - `self.core.device` is valid.
            // - `block_size > 0`, `mem_type.index` came from `memory_type_bits`.
            // - On failure, `reservation` is immediately rolled back before returning `Err`.
            #[allow(unsafe_code)]
            let memory = match unsafe { self.core.device.allocate_memory(&alloc_info, None) } {
                Ok(mem) => mem,
                Err(e) => {
                    guard.ledger.release_backing(reservation);
                    if e == vk::Result::ERROR_DEVICE_LOST {
                        self.core.mark_device_lost();
                        return Err(VkBackendError::DeviceLost {
                            op: "allocate_memory",
                            message: "device lost during vkAllocateMemory".into(),
                        });
                    }
                    return Err(VkBackendError::DriverAllocationFailed {
                        code: e.as_raw(),
                        requested_bytes: block_size,
                        memory_type_index: mem_type.index,
                        message: format!("vkAllocateMemory failed: {e:?}"),
                    });
                }
            };

            let mapped_ptr = if mem_type.host_visible {
                // SAFETY:
                // - `memory` was just allocated with a `HOST_VISIBLE` memory type.
                // - On map failure, we immediately free `memory` and roll back `reservation`.
                #[allow(unsafe_code)]
                match unsafe {
                    self.core
                        .device
                        .map_memory(memory, 0, block_size, vk::MemoryMapFlags::empty())
                } {
                    Ok(ptr) => Some(ptr as *mut u8),
                    Err(e) => {
                        // SAFETY: `memory` is valid and has no bound resources.
                        #[allow(unsafe_code)]
                        unsafe {
                            self.core.device.free_memory(memory, None);
                        }
                        guard.ledger.release_backing(reservation);
                        return Err(VkBackendError::DriverAllocationFailed {
                            code: e.as_raw(),
                            requested_bytes: block_size,
                            memory_type_index: mem_type.index,
                            message: format!("vkMapMemory failed: {e:?}"),
                        });
                    }
                }
            } else {
                None
            };

            let block_id = guard.next_block_id;
            guard.next_block_id += 1;

            let mut block = BackingBlock {
                id: block_id,
                memory,
                memory_type: mem_type,
                location,
                size: block_size,
                dedicated: use_dedicated,
                reservation,
                mapped_ptr,
                free_spans: vec![FreeSpan {
                    offset: 0,
                    size: block_size,
                }],
                live_suballocations: 0,
            };

            let offset = match block.try_suballocate(aligned_size, effective_alignment) {
                Ok(Some(off)) => off,
                other => {
                    block.destroy(&self.core);
                    guard.ledger.release_backing(reservation);
                    return match other {
                        Err(e) => Err(e),
                        Ok(None) => Err(VkBackendError::InternalState(
                            "fresh backing block could not satisfy requested suballocation".into(),
                        )),
                        Ok(Some(_)) => unreachable!(),
                    };
                }
            };
            let b_size = block.size;
            guard.blocks.push(block);
            chosen = Some((block_id, memory, offset, mapped_ptr, b_size));
        }

        let (block_id, memory, offset, mapped_ptr, backing_block_size) =
            chosen.expect("chosen allocation present");

        // Record live suballocation in ledger before binding; rollback on failure.
        if let Err(err) = guard.ledger.record_live_allocation_with_role(
            mem_type.heap_index,
            location,
            role,
            logical_size,
            aligned_size,
        ) {
            Self::release_suballoc_locked(&self.core, &mut guard, block_id, offset, aligned_size);
            return Err(err);
        }

        // SAFETY:
        // - `self.core.device`, `buffer`, and `memory` are valid handles.
        // - `offset` is aligned to `effective_alignment >= reqs.alignment` and
        //   `offset + aligned_size <= backing_block_size`.
        // - On failure, we roll back both the ledger and suballocation cleanly.
        #[allow(unsafe_code)]
        if let Err(e) = unsafe { self.core.device.bind_buffer_memory(buffer, memory, offset) } {
            guard.ledger.release_live_allocation_with_role(
                mem_type.heap_index,
                location,
                role,
                logical_size,
                aligned_size,
            );
            Self::release_suballoc_locked(&self.core, &mut guard, block_id, offset, aligned_size);
            return Err(self.core.map_vk_result(
                "bind_buffer_memory",
                e,
                "vkBindBufferMemory failed",
            ));
        }

        let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.total_alloc_time_ns
            .fetch_add(elapsed_ns, Ordering::Relaxed);
        self.total_alloc_calls.fetch_add(1, Ordering::Relaxed);

        Ok(VkAllocation {
            manager: Arc::clone(self),
            block_id,
            memory,
            memory_type: mem_type,
            location,
            role,
            offset,
            logical_size,
            aligned_size,
            backing_block_size,
            mapped_ptr,
        })
    }

    /// Reclaim all pooled backing slabs that currently hold zero live suballocations.
    pub fn reclaim_empty_slabs(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            Self::reclaim_empty_blocks_locked(&self.core, &mut guard);
        }
    }

    pub(crate) fn add_recorded_unsubmitted_bytes(&self, bytes: u64) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.ledger.add_recorded_unsubmitted(bytes);
        }
    }

    pub(crate) fn remove_recorded_unsubmitted_bytes(&self, bytes: u64) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.ledger.remove_recorded_unsubmitted(bytes);
        }
    }

    pub(crate) fn add_in_flight_bytes(
        &self,
        bytes: u64,
        role: VkBufferRole,
        allow_isolated_oversized_weight: bool,
    ) -> VkResult<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| VkBackendError::InternalState("allocator mutex poisoned".into()))?;
        guard
            .ledger
            .add_in_flight_with_role(bytes, role, allow_isolated_oversized_weight)
    }

    pub(crate) fn remove_in_flight_bytes(&self, bytes: u64, role: VkBufferRole) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.ledger.remove_in_flight_with_role(bytes, role);
        }
    }

    pub(crate) fn add_deferred_release_bytes(&self, bytes: u64) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.ledger.add_deferred_release(bytes);
        }
    }

    pub(crate) fn remove_deferred_release_bytes(&self, bytes: u64) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.ledger.remove_deferred_release(bytes);
        }
    }

    fn reclaim_empty_blocks_locked(core: &VkDeviceCore, inner: &mut AllocatorInner) {
        let mut idx = 0;
        while idx < inner.blocks.len() {
            if inner.blocks[idx].live_suballocations == 0 {
                let mut block = inner.blocks.swap_remove(idx);
                let res = block.reservation;
                block.destroy(core);
                inner.ledger.release_backing(res);
            } else {
                idx += 1;
            }
        }
    }

    fn release_suballoc_locked(
        core: &VkDeviceCore,
        inner: &mut AllocatorInner,
        block_id: u64,
        offset: u64,
        aligned_size: u64,
    ) {
        if let Some(pos) = inner.blocks.iter().position(|b| b.id == block_id) {
            inner.blocks[pos].release_suballocation(offset, aligned_size);
            // Free dedicated allocations immediately; keep bounded pooled slabs reusable.
            if inner.blocks[pos].dedicated && inner.blocks[pos].live_suballocations == 0 {
                let mut block = inner.blocks.swap_remove(pos);
                let res = block.reservation;
                block.destroy(core);
                inner.ledger.release_backing(res);
            }
        }
    }

    fn release_allocation(&self, alloc: &VkAllocation) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.ledger.release_live_allocation_with_role(
                alloc.memory_type.heap_index,
                alloc.location,
                alloc.role,
                alloc.logical_size,
                alloc.aligned_size,
            );
            Self::release_suballoc_locked(
                &self.core,
                &mut guard,
                alloc.block_id,
                alloc.offset,
                alloc.aligned_size,
            );
        }
    }
}

impl Drop for VkMemoryManager {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.inner.lock() {
            // Release all pooled backing `VkDeviceMemory` blocks cleanly before
            // `Arc<VkDeviceCore>` drops.
            let blocks = std::mem::take(&mut guard.blocks);
            for mut block in blocks {
                let res = block.reservation;
                block.destroy(&self.core);
                guard.ledger.release_backing(res);
            }
        }
    }
}

/// RAII GPU memory suballocation owned exclusively by one [`crate::VkBuffer`].
///
/// Retains `Arc<VkMemoryManager>` (which retains `Arc<VkDeviceCore>`) so mapped
/// ranges and backing `VkDeviceMemory` can never outlive the device or be freed
/// while this allocation is alive.
pub struct VkAllocation {
    manager: Arc<VkMemoryManager>,
    block_id: u64,
    memory: vk::DeviceMemory,
    memory_type: VkMemoryTypeInfo,
    location: VkMemoryLocation,
    role: VkBufferRole,
    offset: u64,
    logical_size: u64,
    aligned_size: u64,
    backing_block_size: u64,
    mapped_ptr: Option<*mut u8>,
}

// SAFETY: `VkAllocation` owns an exclusive non-overlapping byte subrange inside
// its backing block (`mapped_ptr` is only dereferenced within `[offset, offset + logical_size)`
// by controlled `write_host_bytes`/`read_host_bytes` calls).
#[allow(unsafe_code)]
unsafe impl Send for VkAllocation {}
// SAFETY: Concurrent access is synchronized by callers / buffer access state;
// no safe unchecked `&mut [u8]` slice into GPU memory is ever handed out.
#[allow(unsafe_code)]
unsafe impl Sync for VkAllocation {}

impl VkAllocation {
    #[inline]
    pub fn offset(&self) -> u64 {
        self.offset
    }

    #[inline]
    pub fn logical_size(&self) -> u64 {
        self.logical_size
    }

    #[inline]
    pub fn aligned_size(&self) -> u64 {
        self.aligned_size
    }

    #[inline]
    pub fn memory_type(&self) -> VkMemoryTypeInfo {
        self.memory_type
    }

    #[inline]
    pub fn location(&self) -> VkMemoryLocation {
        self.location
    }

    #[inline]
    pub fn is_host_visible(&self) -> bool {
        self.mapped_ptr.is_some()
    }

    /// Safely copy `src` bytes into this host-visible allocation at relative `rel_offset`,
    /// flushing non-coherent memory atoms when `!HOST_COHERENT`.
    pub(crate) fn write_host_bytes(&self, rel_offset: u64, src: &[u8]) -> VkResult<()> {
        let Some(base_ptr) = self.mapped_ptr else {
            return Err(VkBackendError::InvalidArgument {
                op: "write_host_bytes",
                message: "buffer allocation is not host-visible".into(),
            });
        };
        let len = src.len() as u64;
        let end = rel_offset
            .checked_add(len)
            .ok_or(VkBackendError::ArithmeticOverflow {
                op: "write_host_bytes",
            })?;
        if end > self.logical_size {
            return Err(VkBackendError::InvalidBufferRange {
                op: "write_host_bytes",
                message: format!(
                    "write range [{rel_offset}, {end}) exceeds logical buffer size {}",
                    self.logical_size
                ),
            });
        }
        if src.is_empty() {
            return Ok(());
        }
        let abs_offset =
            self.offset
                .checked_add(rel_offset)
                .ok_or(VkBackendError::ArithmeticOverflow {
                    op: "write_host_bytes",
                })?;
        let abs_offset_usize =
            usize::try_from(abs_offset).map_err(|_| VkBackendError::ArithmeticOverflow {
                op: "write_host_bytes",
            })?;

        // SAFETY:
        // - `base_ptr` is a valid persistent mapping of `self.memory` of length `backing_block_size`.
        // - `[abs_offset, abs_offset + src.len())` is proven within `[self.offset, self.offset + self.logical_size) <= backing_block_size`.
        // - This `VkAllocation` exclusively owns `[self.offset, self.offset + self.aligned_size)`, and
        //   callers ensure the buffer is not currently accessed by in-flight GPU work.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), base_ptr.add(abs_offset_usize), src.len());
        }

        if !self.memory_type.host_coherent {
            let atom = self
                .manager
                .core
                .info
                .capabilities
                .limits
                .non_coherent_atom_size;
            if let Some(aligned) =
                align_non_coherent_range(abs_offset, len, atom, self.backing_block_size)?
            {
                let range = vk::MappedMemoryRange::default()
                    .memory(self.memory)
                    .offset(aligned.offset)
                    .size(aligned.size);
                // SAFETY:
                // - `self.memory` is currently mapped.
                // - `aligned.offset` and `aligned.size` satisfy `nonCoherentAtomSize` rules
                //   and lie within `backing_block_size`, and suballocations in non-coherent blocks
                //   never share an atom granule.
                #[allow(unsafe_code)]
                unsafe {
                    self.manager
                        .core
                        .device
                        .flush_mapped_memory_ranges(&[range])
                }
                .map_err(|e| {
                    self.manager.core.map_vk_result(
                        "flush_mapped_memory_ranges",
                        e,
                        "vkFlushMappedMemoryRanges failed",
                    )
                })?;
            }
        }
        Ok(())
    }

    /// Safely copy bytes out of this host-visible allocation at relative `rel_offset`
    /// into `dst`, invalidating non-coherent memory atoms before reading when `!HOST_COHERENT`.
    pub(crate) fn read_host_bytes(&self, rel_offset: u64, dst: &mut [u8]) -> VkResult<()> {
        let Some(base_ptr) = self.mapped_ptr else {
            return Err(VkBackendError::InvalidArgument {
                op: "read_host_bytes",
                message: "buffer allocation is not host-visible".into(),
            });
        };
        let len = dst.len() as u64;
        let end = rel_offset
            .checked_add(len)
            .ok_or(VkBackendError::ArithmeticOverflow {
                op: "read_host_bytes",
            })?;
        if end > self.logical_size {
            return Err(VkBackendError::InvalidBufferRange {
                op: "read_host_bytes",
                message: format!(
                    "read range [{rel_offset}, {end}) exceeds logical buffer size {}",
                    self.logical_size
                ),
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        let abs_offset =
            self.offset
                .checked_add(rel_offset)
                .ok_or(VkBackendError::ArithmeticOverflow {
                    op: "read_host_bytes",
                })?;
        let abs_offset_usize =
            usize::try_from(abs_offset).map_err(|_| VkBackendError::ArithmeticOverflow {
                op: "read_host_bytes",
            })?;

        if !self.memory_type.host_coherent {
            let atom = self
                .manager
                .core
                .info
                .capabilities
                .limits
                .non_coherent_atom_size;
            if let Some(aligned) =
                align_non_coherent_range(abs_offset, len, atom, self.backing_block_size)?
            {
                let range = vk::MappedMemoryRange::default()
                    .memory(self.memory)
                    .offset(aligned.offset)
                    .size(aligned.size);
                // SAFETY:
                // - `self.memory` is currently mapped.
                // - GPU writes completed before caller invoked `read_host_bytes`.
                // - `aligned` satisfies `nonCoherentAtomSize` rules and bounds.
                #[allow(unsafe_code)]
                unsafe {
                    self.manager
                        .core
                        .device
                        .invalidate_mapped_memory_ranges(&[range])
                }
                .map_err(|e| {
                    self.manager.core.map_vk_result(
                        "invalidate_mapped_memory_ranges",
                        e,
                        "vkInvalidateMappedMemoryRanges failed",
                    )
                })?;
            }
        }

        // SAFETY:
        // - `base_ptr` is valid for `backing_block_size`, `[abs_offset, abs_offset + dst.len())`
        //   is strictly within this allocation's owned bounds, and GPU completion occurred
        //   before host readback.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(
                base_ptr.add(abs_offset_usize),
                dst.as_mut_ptr(),
                dst.len(),
            );
        }
        Ok(())
    }
}

impl Drop for VkAllocation {
    fn drop(&mut self) {
        self.manager.release_allocation(self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slab_suballocator_coalesces_free_spans_and_preserves_alignment() {
        let mut block = BackingBlock {
            id: 1,
            memory: vk::DeviceMemory::null(),
            memory_type: VkMemoryTypeInfo {
                index: 0,
                heap_index: 0,
                device_local: true,
                host_visible: false,
                host_coherent: false,
                host_cached: false,
            },
            location: VkMemoryLocation::DeviceLocal,
            size: 1024,
            dedicated: false,
            reservation: BackingReservation {
                heap_index: 0,
                location: VkMemoryLocation::DeviceLocal,
                bytes: 1024,
                counts_towards_device_local_budget: true,
                counts_towards_host_visible_budget: false,
                counts_towards_staging_budget: false,
            },
            mapped_ptr: None,
            free_spans: vec![FreeSpan {
                offset: 0,
                size: 1024,
            }],
            live_suballocations: 0,
        };

        let a = block.try_suballocate(256, 64).unwrap().unwrap();
        let b = block.try_suballocate(256, 128).unwrap().unwrap();
        let c = block.try_suballocate(512, 64).unwrap().unwrap();
        assert_eq!(a, 0);
        assert_eq!(b, 256);
        assert_eq!(c, 512);
        assert_eq!(block.try_suballocate(64, 64).unwrap(), None);

        // Release out of order and verify full coalescing back to [0, 1024).
        block.release_suballocation(b, 256);
        block.release_suballocation(a, 256);
        block.release_suballocation(c, 512);
        assert_eq!(block.live_suballocations, 0);
        assert_eq!(
            block.free_spans,
            vec![FreeSpan {
                offset: 0,
                size: 1024
            }]
        );
    }
}
