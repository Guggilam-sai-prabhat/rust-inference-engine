//! Bounded Vulkan descriptor pool and immutable-per-submission descriptor set recycling.

use crate::buffer::VkBuffer;
use crate::device::VkDeviceCore;
use crate::error::{VkBackendError, VkResult};
use ash::vk;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Validated storage-buffer binding passed into compute dispatch.
#[derive(Clone)]
pub struct VkStorageBinding {
    pub binding: u32,
    pub buffer: VkBuffer,
    pub offset: u64,
    pub range: u64,
}

impl VkStorageBinding {
    /// Bind an entire non-empty [`VkBuffer`] at `binding`.
    pub fn whole(binding: u32, buffer: VkBuffer) -> Self {
        let range = buffer.len_bytes();
        Self {
            binding,
            buffer,
            offset: 0,
            range,
        }
    }

    /// Bind a validated sub-range `[offset, offset + range)` of `buffer`.
    pub fn range(binding: u32, buffer: VkBuffer, offset: u64, range: u64) -> Self {
        Self {
            binding,
            buffer,
            offset,
            range,
        }
    }
}

/// Telemetry snapshot for descriptor pool allocations and post-completion reuse.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkDescriptorStats {
    pub pool_count: usize,
    pub sets_allocated: u64,
    pub sets_reused: u64,
    pub sets_currently_in_use: usize,
    pub sets_cached_free: usize,
}

struct DescriptorPoolChunk {
    pool: vk::DescriptorPool,
    remaining_sets: u32,
    remaining_storage_buffers: u32,
}

struct DescriptorManagerInner {
    /// Canonical `VkDescriptorSetLayout` handles keyed by `storage_buffer_count`.
    /// Owned for the full lifetime of `VkDescriptorManager` so recycled
    /// `VkDescriptorSet`s remain valid even if compute pipelines are evicted or dropped
    /// (satisfying Vulkan spec `VUID-VkWriteDescriptorSet-dstSet-00320`).
    layouts: HashMap<u32, vk::DescriptorSetLayout>,
    pools: Vec<DescriptorPoolChunk>,
    /// Free immutable sets keyed by `storage_buffer_count`, safe to update & rebind
    /// ONLY because they are returned strictly after their submission fence signals.
    free_sets: HashMap<u32, Vec<vk::DescriptorSet>>,
    sets_per_pool: u32,
    sets_allocated: u64,
    sets_reused: u64,
    sets_in_use: usize,
}

/// Bounded descriptor manager providing safe, validated storage-buffer descriptor
/// sets recycled strictly after GPU completion.
pub struct VkDescriptorManager {
    core: Arc<VkDeviceCore>,
    inner: Mutex<DescriptorManagerInner>,
}

impl VkDescriptorManager {
    pub(crate) fn new(core: Arc<VkDeviceCore>, sets_per_pool: u32) -> Self {
        Self {
            core,
            inner: Mutex::new(DescriptorManagerInner {
                layouts: HashMap::new(),
                pools: Vec::new(),
                free_sets: HashMap::new(),
                sets_per_pool: sets_per_pool.max(1),
                sets_allocated: 0,
                sets_reused: 0,
                sets_in_use: 0,
            }),
        }
    }

    /// Return the canonical `VkDescriptorSetLayout` for `storage_buffer_count` compute
    /// SSBO bindings (`set = 0, binding = 0..storage_buffer_count`), creating and caching
    /// it once per device context so recycled descriptor sets never outlive their layout.
    pub(crate) fn get_or_create_layout(
        &self,
        storage_buffer_count: u32,
    ) -> VkResult<vk::DescriptorSetLayout> {
        self.core.ensure_usable("descriptor.get_or_create_layout")?;
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| VkBackendError::InternalState("descriptor mutex poisoned".into()))?;
        if let Some(&layout) = guard.layouts.get(&storage_buffer_count) {
            return Ok(layout);
        }
        let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = (0..storage_buffer_count)
            .map(|idx| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(idx)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY:
        // - `self.core.device` is valid and `bindings` live across this call.
        // - The returned layout is stored in `guard.layouts` and destroyed in
        //   `VkDescriptorManager::drop` strictly AFTER all descriptor pools are destroyed.
        #[allow(unsafe_code)]
        let layout = unsafe {
            self.core
                .device
                .create_descriptor_set_layout(&dsl_info, None)
        }
        .map_err(|e| {
            if e == vk::Result::ERROR_DEVICE_LOST {
                self.core.mark_device_lost();
                VkBackendError::DeviceLost {
                    op: "create_descriptor_set_layout",
                    message: "device lost during vkCreateDescriptorSetLayout".into(),
                }
            } else {
                VkBackendError::PipelineCreationFailed {
                    code: e.as_raw(),
                    message: format!("vkCreateDescriptorSetLayout failed: {e:?}"),
                }
            }
        })?;
        guard.layouts.insert(storage_buffer_count, layout);
        Ok(layout)
    }

    pub fn stats(&self) -> VkDescriptorStats {
        let guard = self
            .inner
            .lock()
            .expect("descriptor manager mutex poisoned");
        let cached_free: usize = guard.free_sets.values().map(Vec::len).sum();
        VkDescriptorStats {
            pool_count: guard.pools.len(),
            sets_allocated: guard.sets_allocated,
            sets_reused: guard.sets_reused,
            sets_currently_in_use: guard.sets_in_use,
            sets_cached_free: cached_free,
        }
    }

    /// Acquire an idle or freshly allocated descriptor set matching `layout`, validate
    /// every binding (device match, usage, offset alignment, max storage range), and
    /// update it before recording into a command buffer.
    pub(crate) fn acquire_and_update(
        self: &Arc<Self>,
        layout: vk::DescriptorSetLayout,
        expected_storage_buffers: u32,
        bindings: &[VkStorageBinding],
    ) -> VkResult<VkDescriptorSetLease> {
        self.core.ensure_usable("descriptor.acquire_and_update")?;

        if bindings.len() != expected_storage_buffers as usize {
            return Err(VkBackendError::InvalidArgument {
                op: "descriptor.acquire_and_update",
                message: format!(
                    "pipeline expects {expected_storage_buffers} storage buffer binding(s), got {}",
                    bindings.len()
                ),
            });
        }

        let max_per_stage = self
            .core
            .info
            .capabilities
            .limits
            .max_per_stage_descriptor_storage_buffers;
        if expected_storage_buffers > max_per_stage {
            return Err(VkBackendError::InvalidArgument {
                op: "descriptor.acquire_and_update",
                message: format!(
                    "storage buffer binding count ({expected_storage_buffers}) exceeds device limit ({max_per_stage})"
                ),
            });
        }

        // Validate every required binding index `0..expected_storage_buffers` is present once.
        let mut seen = vec![false; expected_storage_buffers as usize];
        for b in bindings {
            if b.binding >= expected_storage_buffers {
                return Err(VkBackendError::InvalidArgument {
                    op: "descriptor.acquire_and_update",
                    message: format!(
                        "binding index {} out of range 0..{expected_storage_buffers}",
                        b.binding
                    ),
                });
            }
            if seen[b.binding as usize] {
                return Err(VkBackendError::InvalidArgument {
                    op: "descriptor.acquire_and_update",
                    message: format!("duplicate descriptor binding index {}", b.binding),
                });
            }
            seen[b.binding as usize] = true;
            b.buffer
                .validate_device("descriptor.bind", self.core.device_id)?;
            b.buffer
                .validate_storage_binding("descriptor.bind", b.offset, b.range)?;
        }

        let set = self.acquire_raw_set(layout, expected_storage_buffers)?;

        // Prepare descriptor buffer infos and writes.
        let mut buf_infos = Vec::with_capacity(bindings.len());
        for b in bindings {
            let raw_buf =
                b.buffer
                    .raw_handle()
                    .ok_or_else(|| VkBackendError::InvalidBufferRange {
                        op: "descriptor.bind",
                        message: "cannot bind zero-length buffer as storage descriptor".into(),
                    })?;
            buf_infos.push(
                vk::DescriptorBufferInfo::default()
                    .buffer(raw_buf)
                    .offset(b.offset)
                    .range(b.range),
            );
        }

        let writes: Vec<vk::WriteDescriptorSet<'_>> = bindings
            .iter()
            .enumerate()
            .map(|(i, b)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(b.binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&buf_infos[i]))
            })
            .collect();

        // SAFETY:
        // - `self.core.device` and `set` are valid.
        // - `set` was either freshly allocated or returned to `free_sets` strictly AFTER
        //   all prior submissions referencing it signaled completion, so no pending GPU
        //   command is currently reading `set`.
        // - Every `raw_buf` in `buf_infos` is valid and its caller retains `VkBuffer`.
        #[allow(unsafe_code)]
        unsafe {
            self.core.device.update_descriptor_sets(&writes, &[]);
        }

        Ok(VkDescriptorSetLease {
            manager: Arc::clone(self),
            storage_buffer_count: expected_storage_buffers,
            set: Some(set),
        })
    }

    fn acquire_raw_set(
        &self,
        layout: vk::DescriptorSetLayout,
        storage_buffer_count: u32,
    ) -> VkResult<vk::DescriptorSet> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| VkBackendError::InternalState("descriptor mutex poisoned".into()))?;

        if let Some(list) = guard.free_sets.get_mut(&storage_buffer_count) {
            if let Some(set) = list.pop() {
                guard.sets_reused += 1;
                guard.sets_in_use += 1;
                return Ok(set);
            }
        }

        // Enforce bounded descriptor set capacity (`sets_per_pool` total sets maximum)
        // so unbounded pending descriptor allocations fail closed instead of growing forever.
        if guard.sets_allocated >= u64::from(guard.sets_per_pool) {
            return Err(VkBackendError::DescriptorAllocationFailed {
                code: vk::Result::ERROR_OUT_OF_POOL_MEMORY.as_raw(),
                message: format!(
                    "descriptor set budget exhausted ({} allocated / {} max, {} currently in use)",
                    guard.sets_allocated, guard.sets_per_pool, guard.sets_in_use
                ),
            });
        }

        // Find a pool chunk with room for 1 set and `storage_buffer_count` storage descriptors.
        let needed_desc = storage_buffer_count.max(1);
        let pool_idx = guard
            .pools
            .iter()
            .position(|p| p.remaining_sets >= 1 && p.remaining_storage_buffers >= needed_desc);

        let pool_idx = match pool_idx {
            Some(idx) => idx,
            None => {
                let max_sets = guard.sets_per_pool;
                let max_ssbo = max_sets.saturating_mul(needed_desc.max(8));
                let pool_sizes = [vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(max_ssbo)];
                let pool_info = vk::DescriptorPoolCreateInfo::default()
                    .max_sets(max_sets)
                    .pool_sizes(&pool_sizes);
                // SAFETY: `self.core.device` is valid and `max_sets > 0`, `max_ssbo > 0`.
                #[allow(unsafe_code)]
                let pool = unsafe { self.core.device.create_descriptor_pool(&pool_info, None) }
                    .map_err(|e| {
                        if e == vk::Result::ERROR_DEVICE_LOST {
                            self.core.mark_device_lost();
                            VkBackendError::DeviceLost {
                                op: "create_descriptor_pool",
                                message: "device lost during vkCreateDescriptorPool".into(),
                            }
                        } else {
                            VkBackendError::DescriptorAllocationFailed {
                                code: e.as_raw(),
                                message: format!("vkCreateDescriptorPool failed: {e:?}"),
                            }
                        }
                    })?;
                guard.pools.push(DescriptorPoolChunk {
                    pool,
                    remaining_sets: max_sets,
                    remaining_storage_buffers: max_ssbo,
                });
                guard.pools.len() - 1
            }
        };

        let pool_handle = guard.pools[pool_idx].pool;
        let layouts = [layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool_handle)
            .set_layouts(&layouts);

        // SAFETY:
        // - `self.core.device`, `pool_handle`, and `layout` are valid.
        // - Access to `pool_handle` is externally synchronized by `self.inner` mutex.
        #[allow(unsafe_code)]
        let sets =
            unsafe { self.core.device.allocate_descriptor_sets(&alloc_info) }.map_err(|e| {
                if e == vk::Result::ERROR_DEVICE_LOST {
                    self.core.mark_device_lost();
                    VkBackendError::DeviceLost {
                        op: "allocate_descriptor_sets",
                        message: "device lost during vkAllocateDescriptorSets".into(),
                    }
                } else {
                    VkBackendError::DescriptorAllocationFailed {
                        code: e.as_raw(),
                        message: format!("vkAllocateDescriptorSets failed: {e:?}"),
                    }
                }
            })?;

        guard.pools[pool_idx].remaining_sets -= 1;
        guard.pools[pool_idx].remaining_storage_buffers -= needed_desc;
        guard.sets_allocated += 1;
        guard.sets_in_use += 1;
        Ok(sets[0])
    }

    fn recycle_set(&self, storage_buffer_count: u32, set: vk::DescriptorSet) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.sets_in_use = guard.sets_in_use.saturating_sub(1);
            if !self.core.is_device_lost() {
                guard
                    .free_sets
                    .entry(storage_buffer_count)
                    .or_default()
                    .push(set);
            }
        }
    }
}

impl Drop for VkDescriptorManager {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.free_sets.clear();
            for chunk in guard.pools.drain(..) {
                // SAFETY:
                // - All `VkDescriptorSetLease` instances hold `Arc<VkDescriptorManager>`,
                //   so no active submission references any set from `chunk.pool` when
                //   `VkDescriptorManager::drop` runs.
                #[allow(unsafe_code)]
                unsafe {
                    self.core.device.destroy_descriptor_pool(chunk.pool, None);
                }
            }
            for (_, layout) in guard.layouts.drain() {
                // SAFETY:
                // - All descriptor pools (and therefore all sets allocated from `layout`)
                //   were destroyed immediately above, and all `VkComputePipeline` handles
                //   hold `Arc<VkDescriptorManager>`, so no pipeline layout still references
                //   `layout` when `VkDescriptorManager::drop` runs.
                #[allow(unsafe_code)]
                unsafe {
                    self.core.device.destroy_descriptor_set_layout(layout, None);
                }
            }
        }
    }
}

/// RAII lease for one immutable-per-submission descriptor set.
///
/// Retained inside `VkSubmission` so the descriptor set is NEVER recycled or
/// overwritten until GPU execution completes.
pub(crate) struct VkDescriptorSetLease {
    manager: Arc<VkDescriptorManager>,
    storage_buffer_count: u32,
    set: Option<vk::DescriptorSet>,
}

impl VkDescriptorSetLease {
    #[inline]
    pub(crate) fn raw(&self) -> vk::DescriptorSet {
        self.set.expect("descriptor set lease alive")
    }
}

impl Drop for VkDescriptorSetLease {
    fn drop(&mut self) {
        if let Some(set) = self.set.take() {
            self.manager.recycle_set(self.storage_buffer_count, set);
        }
    }
}
