//! Logical Vulkan device creation, single compute+transfer queue ownership,
//! unique device identity tokens, and device-lost state management.

use crate::capabilities::{
    admit_runtime_features, select_physical_device, VkDeviceInfo, VkEnabledRuntimeFeatures,
};
use crate::config::VkBackendConfig;
use crate::error::{VkBackendError, VkResult};
use crate::instance::{VkInstanceContext, VkInstanceInner};
use ash::vk;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

static NEXT_DEVICE_ID: AtomicU64 = AtomicU64::new(1);

/// Unique process-local identifier assigned to each created logical Vulkan device.
///
/// Prevents accidentally mixing buffers, descriptors, or pipelines across two
/// independent logical devices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VkDeviceId(u64);

impl VkDeviceId {
    pub(crate) fn next() -> Self {
        Self(NEXT_DEVICE_ID.fetch_add(1, Ordering::Relaxed))
    }

    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Shared logical Vulkan device core owned via `Arc` by all child resources.
///
/// Strict acyclic ownership invariant:
/// `VkBuffer / VkAllocation / VkPipeline / VkSubmission / ... -> Arc<VkDeviceCore> -> Arc<VkInstanceInner>`.
/// Because every child resource holds `Arc<VkDeviceCore>`, `VkDeviceCore::drop`
/// cannot execute until every child Vulkan handle has already been destroyed.
pub(crate) struct VkDeviceCore {
    pub(crate) instance: Arc<VkInstanceInner>,
    pub(crate) device_id: VkDeviceId,
    pub(crate) physical_device: vk::PhysicalDevice,
    pub(crate) device: ash::Device,
    pub(crate) queue_family_index: u32,
    pub(crate) queue_timestamp_valid_bits: u32,
    pub(crate) queue: Mutex<vk::Queue>,
    pub(crate) info: VkDeviceInfo,
    pub(crate) enabled_features: VkEnabledRuntimeFeatures,
    pub(crate) device_lost: AtomicBool,
    pub(crate) device_selection_duration_ns: u64,
    pub(crate) device_creation_duration_ns: u64,
}

impl VkDeviceCore {
    /// Select a physical device according to `config` and create a headless
    /// Vulkan 1.2 logical device with one compute+transfer queue.
    pub(crate) fn create(
        instance_ctx: &VkInstanceContext,
        config: &VkBackendConfig,
    ) -> VkResult<Arc<Self>> {
        config.validate()?;

        let sel_start = Instant::now();
        let handles = instance_ctx.enumerate_physical_device_handles()?;
        let mut devices = Vec::with_capacity(handles.len());
        for (idx, phys) in handles.iter().copied().enumerate() {
            devices.push(instance_ctx.inspect_physical_device(idx, phys)?);
        }

        let selected_idx = select_physical_device(
            &devices,
            &config.device_selector,
            config.allow_software_device,
        )?;
        let physical_device = handles[selected_idx];
        let mut info = devices.swap_remove(selected_idx);
        let enabled_features = admit_runtime_features(
            &info,
            config,
            instance_ctx.validation_enabled(),
            instance_ctx.sync_validation_enabled(),
            instance_ctx.gpu_assisted_enabled(),
        )?;
        info.capabilities.runtime_enabled = enabled_features;
        let device_selection_duration_ns =
            sel_start.elapsed().as_nanos().min(u64::MAX as u128) as u64;

        let queue_family_index =
            info.capabilities
                .selected_compute_queue_family
                .ok_or_else(|| {
                    VkBackendError::NoCompatibleDevice(
                        "selected device has no compute queue".into(),
                    )
                })?;
        let queue_timestamp_valid_bits = info
            .queue_families
            .iter()
            .find(|q| q.index == queue_family_index)
            .map(|q| q.timestamp_valid_bits)
            .unwrap_or(0);

        let create_start = Instant::now();
        let priorities = [1.0f32];
        let queue_create_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities)];

        // Enable ONLY core Vulkan 1.2 baseline + optional timeline semaphore if admitted.
        // Never duplicate promoted extension structs (Vulkan12Features covers timelineSemaphore).
        let mut vk12_features = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(enabled_features.timeline_semaphore);
        let base_features = vk::PhysicalDeviceFeatures::default();

        let mut device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_infos)
            .enabled_features(&base_features);
        if enabled_features.timeline_semaphore {
            device_create_info = device_create_info.push_next(&mut vk12_features);
        }

        // SAFETY:
        // - `instance_ctx.inner.instance` and `physical_device` are valid.
        // - `queue_family_index` was enumerated on `physical_device` with `queue_count >= 1`.
        // - `vk12_features` contains only hardware-verified features and lives across `create_device`.
        #[allow(unsafe_code)]
        let device = unsafe {
            instance_ctx
                .inner
                .instance
                .create_device(physical_device, &device_create_info, None)
        }
        .map_err(|e| {
            if e == vk::Result::ERROR_DEVICE_LOST {
                VkBackendError::DeviceLost {
                    op: "create_device",
                    message: "device lost during logical device creation".into(),
                }
            } else {
                VkBackendError::DeviceCreationFailed {
                    code: e.as_raw(),
                    message: format!("vkCreateDevice failed: {e:?}"),
                }
            }
        })?;

        // SAFETY:
        // - `device` is valid and `queue_family_index` was created with 1 queue (index 0).
        #[allow(unsafe_code)]
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
        let device_creation_duration_ns =
            create_start.elapsed().as_nanos().min(u64::MAX as u128) as u64;

        Ok(Arc::new(Self {
            instance: Arc::clone(&instance_ctx.inner),
            device_id: VkDeviceId::next(),
            physical_device,
            device,
            queue_family_index,
            queue_timestamp_valid_bits,
            queue: Mutex::new(queue),
            info,
            enabled_features,
            device_lost: AtomicBool::new(false),
            device_selection_duration_ns,
            device_creation_duration_ns,
        }))
    }

    #[inline]
    pub(crate) fn is_device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn mark_device_lost(&self) {
        self.device_lost.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn ensure_usable(&self, op: &'static str) -> VkResult<()> {
        if self.is_device_lost() {
            return Err(VkBackendError::DeviceLost {
                op,
                message: "logical device is marked unusable after a prior VK_ERROR_DEVICE_LOST; recreate VkDeviceContext explicitly".into(),
            });
        }
        Ok(())
    }

    /// Query fresh advisory per-heap `(budget, usage)` bytes via `VK_EXT_memory_budget`.
    pub(crate) fn query_advisory_memory_budgets(&self) -> Vec<(u64, u64)> {
        if !self.enabled_features.memory_budget_query {
            return Vec::new();
        }
        let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut mem_props2 =
            vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
        // SAFETY: `self.instance.instance` and `self.physical_device` are valid,
        // and `VK_EXT_memory_budget` was verified supported before setting `memory_budget_query`.
        #[allow(unsafe_code)]
        unsafe {
            self.instance
                .instance
                .get_physical_device_memory_properties2(self.physical_device, &mut mem_props2);
        }
        let count = mem_props2.memory_properties.memory_heap_count as usize;
        (0..count.min(vk::MAX_MEMORY_HEAPS))
            .map(|i| (budget_props.heap_budget[i], budget_props.heap_usage[i]))
            .collect()
    }

    /// Record a `vk::Result`, poisoning the logical device immediately on `ERROR_DEVICE_LOST`.
    pub(crate) fn map_vk_result(
        &self,
        op: &'static str,
        result: vk::Result,
        context: impl Into<String>,
    ) -> VkBackendError {
        if result == vk::Result::ERROR_DEVICE_LOST {
            self.mark_device_lost();
        }
        VkBackendError::from_vk_result(op, result, context)
    }
}

impl Drop for VkDeviceCore {
    fn drop(&mut self) {
        // SAFETY:
        // - Ownership ordering: every child resource holds `Arc<VkDeviceCore>`,
        //   so all buffers, allocations, pools, pipelines, fences, and query pools
        //   have already been destroyed before `VkDeviceCore::drop` executes.
        // - Per Vulkan spec, if `VK_ERROR_DEVICE_LOST` occurred, `vkDestroyDevice`
        //   remains valid after host-side resource cleanup.
        // - External synchronization: unique access via `&mut self` in `Drop`.
        #[allow(unsafe_code)]
        unsafe {
            if !self.is_device_lost() {
                let _ = self.device.device_wait_idle();
            }
            self.device.destroy_device(None);
        }
    }
}
