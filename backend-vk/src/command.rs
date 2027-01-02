//! Vulkan command pool, command buffer lifecycle management, submission
//! execution, completion polling/waiting, and in-flight resource retention.

use crate::allocator::VkMemoryManager;
use crate::buffer::{VkBuffer, VkBufferRetention, VkBufferUsage, VkRecordedBufferRetention};
use crate::descriptor::{VkDescriptorManager, VkDescriptorSetLease, VkStorageBinding};
use crate::device::VkDeviceCore;
use crate::error::{VkBackendError, VkResult};
use crate::memory::VkBufferRole;
use crate::pipeline::{
    validate_dispatch_groups, validate_push_constants, VkComputePipeline, VkPushConstants,
};
use crate::profiler::{TimestampQueryPair, VkProfiler, VkSubmissionTiming};
use crate::staging::VkStagingBuffer;
use crate::sync::{VkBarrierKind, VkCommandState, VkSubmissionState, VkTimelineSemaphore};
use ash::vk;
use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Cumulative command executor pool & lifecycle telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkCommandExecutorStats {
    pub command_buffers_allocated: u64,
    pub command_buffer_reuses: u64,
    pub active_in_flight_submissions: usize,
    pub total_submissions: u64,
    pub total_completed_submissions: u64,
    pub total_timeouts: u64,
    pub timeline_semaphore_active: bool,
    pub last_completed_timeline_value: u64,
}

/// Reusable command execution slot: one command buffer, one fence, and optional GPU timestamp query pair.
struct CommandSlot {
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    timestamps: Option<TimestampQueryPair>,
    state: VkCommandState,
}

/// Resources retained strictly alive until their GPU submission signals completion.
struct RetainedResources {
    _buffers: Vec<VkBufferRetention>,
    _pipelines: Vec<VkComputePipeline>,
    _descriptors: Vec<VkDescriptorSetLease>,
    _staging: Vec<VkStagingBuffer>,
}

struct InFlightSubmission {
    submission_id: u64,
    timeline_value: Option<u64>,
    state: VkSubmissionState,
    slot: Option<CommandSlot>,
    retained: Option<RetainedResources>,
    timestamps_recorded: bool,
    recording_ns: u64,
    submission_ns: u64,
    dispatches: u64,
    barriers: u64,
    completed_timing: Option<VkSubmissionTiming>,
}

struct ExecutorInner {
    command_pool: vk::CommandPool,
    free_slots: Vec<CommandSlot>,
    active_submissions: VecDeque<Arc<Mutex<InFlightSubmission>>>,
    command_buffers_allocated: u64,
    command_buffer_reuses: u64,
    total_submissions: u64,
    total_completed: u64,
    total_timeouts: u64,
    max_in_flight: usize,
    default_timeout: Duration,
}

/// Single-queue Vulkan compute & transfer command execution manager.
///
/// Enforces Vulkan external synchronization for `VkCommandPool` and `VkQueue`,
/// tracks all in-flight submissions so dropping a [`VkSubmission`] handle early
/// never releases GPU resources prematurely, and recycles fences/command buffers
/// only after verified GPU completion.
pub struct VkCommandExecutor {
    pub(crate) core: Arc<VkDeviceCore>,
    memory: Arc<VkMemoryManager>,
    descriptors: Arc<VkDescriptorManager>,
    profiler: Arc<VkProfiler>,
    timeline: Option<VkTimelineSemaphore>,
    inner: Mutex<ExecutorInner>,
    next_submission_id: AtomicU64,
}

impl VkCommandExecutor {
    pub(crate) fn new(
        core: Arc<VkDeviceCore>,
        memory: Arc<VkMemoryManager>,
        descriptors: Arc<VkDescriptorManager>,
        profiler: Arc<VkProfiler>,
        max_in_flight: usize,
        default_timeout: Duration,
    ) -> VkResult<Arc<Self>> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(core.queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);

        // SAFETY: `core.device` is valid and `queue_family_index` was created on `core.device`.
        #[allow(unsafe_code)]
        let command_pool =
            unsafe { core.device.create_command_pool(&pool_info, None) }.map_err(|e| {
                core.map_vk_result("create_command_pool", e, "vkCreateCommandPool failed")
            })?;

        let timeline = match VkTimelineSemaphore::try_create(Arc::clone(&core)) {
            Ok(tl) => tl,
            Err(err) => {
                // SAFETY: `command_pool` was just created with zero command buffers.
                #[allow(unsafe_code)]
                unsafe {
                    core.device.destroy_command_pool(command_pool, None);
                }
                return Err(err);
            }
        };

        Ok(Arc::new(Self {
            core,
            memory,
            descriptors,
            profiler,
            timeline,
            inner: Mutex::new(ExecutorInner {
                command_pool,
                free_slots: Vec::new(),
                active_submissions: VecDeque::new(),
                command_buffers_allocated: 0,
                command_buffer_reuses: 0,
                total_submissions: 0,
                total_completed: 0,
                total_timeouts: 0,
                max_in_flight: max_in_flight.max(1),
                default_timeout,
            }),
            next_submission_id: AtomicU64::new(1),
        }))
    }

    pub fn stats(&self) -> VkCommandExecutorStats {
        let guard = self.inner.lock().expect("executor mutex poisoned");
        let last_tl = self
            .timeline
            .as_ref()
            .and_then(|t| t.current_completed_value().ok())
            .unwrap_or(0);
        VkCommandExecutorStats {
            command_buffers_allocated: guard.command_buffers_allocated,
            command_buffer_reuses: guard.command_buffer_reuses,
            active_in_flight_submissions: guard.active_submissions.len(),
            total_submissions: guard.total_submissions,
            total_completed_submissions: guard.total_completed,
            total_timeouts: guard.total_timeouts,
            timeline_semaphore_active: self.timeline.is_some(),
            last_completed_timeline_value: last_tl,
        }
    }

    pub fn default_timeout(&self) -> Duration {
        self.inner
            .lock()
            .map(|g| g.default_timeout)
            .unwrap_or(Duration::from_secs(30))
    }

    /// Begin recording a new command batch on an available or freshly allocated
    /// command buffer.
    pub fn begin_batch(self: &Arc<Self>) -> VkResult<VkCommandBatch> {
        self.core.ensure_usable("begin_batch")?;

        // Reclaim any already-completed submissions first; if at the in-flight
        // submission cap, wait for the oldest in-flight submission cleanly.
        let _ = self.reclaim_completed()?;
        self.enforce_in_flight_cap()?;

        let mut slot = self.acquire_slot()?;
        let rec_start = Instant::now();

        slot.state = slot.state.transition(VkCommandState::Recording)?;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);

        // SAFETY:
        // - `self.core.device` and `slot.command_buffer` are valid and in `Available` state.
        // - Partial error cleanup: if `begin_command_buffer` fails, reset & return slot cleanly.
        #[allow(unsafe_code)]
        if let Err(e) = unsafe {
            self.core
                .device
                .begin_command_buffer(slot.command_buffer, &begin_info)
        } {
            let _ = self.return_failed_slot(slot);
            return Err(self.map_recording_err("begin_command_buffer", e));
        }

        // Reset GPU timestamp query pool inside the command buffer when enabled.
        let mut timestamps_started = false;
        if let Some(ts) = &slot.timestamps {
            // SAFETY: `slot.command_buffer` is in `Recording` state and `ts.raw()` has 2 queries.
            #[allow(unsafe_code)]
            unsafe {
                self.core
                    .device
                    .cmd_reset_query_pool(slot.command_buffer, ts.raw(), 0, 2);
                self.core.device.cmd_write_timestamp(
                    slot.command_buffer,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    ts.raw(),
                    0,
                );
            }
            timestamps_started = true;
        }

        Ok(VkCommandBatch {
            executor: Arc::clone(self),
            slot: Some(slot),
            retained_buffers: Vec::new(),
            retained_pipelines: Vec::new(),
            retained_descriptors: Vec::new(),
            retained_staging: Vec::new(),
            recording_start: rec_start,
            timestamps_started,
            dispatches: 0,
            barriers: 0,
            submitted: false,
        })
    }

    /// Non-blocking reclamation of all finished submissions, freeing deferred-release
    /// resources and recycling command buffers, fences, descriptors, and staging buffers.
    pub fn reclaim_completed(&self) -> VkResult<usize> {
        let entries: Vec<Arc<Mutex<InFlightSubmission>>> = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| VkBackendError::InternalState("executor mutex poisoned".into()))?;
            guard.active_submissions.iter().cloned().collect()
        };

        let mut reclaimed = 0usize;
        for entry in entries {
            if self.poll_entry(&entry)? {
                reclaimed += 1;
            }
        }
        Ok(reclaimed)
    }

    /// Wait for every currently active in-flight submission to finish and reclaim its resources.
    pub fn wait_all_idle(&self) -> VkResult<()> {
        let timeout = self.default_timeout();
        loop {
            let next = {
                let guard = self
                    .inner
                    .lock()
                    .map_err(|_| VkBackendError::InternalState("executor mutex poisoned".into()))?;
                guard.active_submissions.front().cloned()
            };
            let Some(entry) = next else {
                return Ok(());
            };
            let _ = self.wait_entry(&entry, timeout)?;
        }
    }

    fn enforce_in_flight_cap(&self) -> VkResult<()> {
        let (oldest, timeout) = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| VkBackendError::InternalState("executor mutex poisoned".into()))?;
            if guard.active_submissions.len() >= guard.max_in_flight {
                (
                    guard.active_submissions.front().cloned(),
                    guard.default_timeout,
                )
            } else {
                (None, guard.default_timeout)
            }
        };
        if let Some(entry) = oldest {
            let _ = self.wait_entry(&entry, timeout)?;
        }
        Ok(())
    }

    fn acquire_slot(&self) -> VkResult<CommandSlot> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| VkBackendError::InternalState("executor mutex poisoned".into()))?;

        if let Some(mut slot) = guard.free_slots.pop() {
            // Reset command buffer and fence strictly AFTER completion (when slot entered free_slots).
            // SAFETY:
            // - Command pool access is synchronized by `self.inner` mutex.
            // - `slot.command_buffer` and `slot.fence` are idle (completed & recycled).
            #[allow(unsafe_code)]
            unsafe {
                self.core
                    .device
                    .reset_command_buffer(slot.command_buffer, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| self.map_recording_err("reset_command_buffer", e))?;
                self.core.device.reset_fences(&[slot.fence]).map_err(|e| {
                    self.core
                        .map_vk_result("reset_fences", e, "vkResetFences failed")
                })?;
            }
            slot.state = VkCommandState::Available;
            guard.command_buffer_reuses += 1;
            return Ok(slot);
        }

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(guard.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `self.core.device` and `guard.command_pool` are valid; synchronized by mutex.
        #[allow(unsafe_code)]
        let cbs = unsafe { self.core.device.allocate_command_buffers(&alloc_info) }
            .map_err(|e| self.map_recording_err("allocate_command_buffers", e))?;
        let command_buffer = cbs[0];

        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: `self.core.device` is valid; on failure free `command_buffer` cleanly.
        #[allow(unsafe_code)]
        let fence = match unsafe { self.core.device.create_fence(&fence_info, None) } {
            Ok(f) => f,
            Err(e) => {
                // SAFETY: `command_buffer` was just allocated from `guard.command_pool`.
                #[allow(unsafe_code)]
                unsafe {
                    self.core
                        .device
                        .free_command_buffers(guard.command_pool, &[command_buffer]);
                }
                return Err(self
                    .core
                    .map_vk_result("create_fence", e, "vkCreateFence failed"));
            }
        };

        let timestamps = match TimestampQueryPair::try_create(Arc::clone(&self.core)) {
            Ok(ts) => ts,
            Err(err) => {
                // SAFETY: clean up partially constructed fence and command buffer.
                #[allow(unsafe_code)]
                unsafe {
                    self.core.device.destroy_fence(fence, None);
                    self.core
                        .device
                        .free_command_buffers(guard.command_pool, &[command_buffer]);
                }
                return Err(err);
            }
        };

        guard.command_buffers_allocated += 1;
        Ok(CommandSlot {
            command_buffer,
            fence,
            timestamps,
            state: VkCommandState::Available,
        })
    }

    fn return_failed_slot(&self, mut slot: CommandSlot) -> VkResult<()> {
        if let Ok(mut guard) = self.inner.lock() {
            if !self.core.is_device_lost() {
                // SAFETY: slot was never submitted to the GPU queue, so resetting is safe.
                #[allow(unsafe_code)]
                let _ = unsafe {
                    self.core.device.reset_command_buffer(
                        slot.command_buffer,
                        vk::CommandBufferResetFlags::empty(),
                    )
                };
                slot.state = VkCommandState::Recycled;
                guard.free_slots.push(slot);
            } else {
                // SAFETY: device is lost; destroy fence and free command buffer cleanly.
                #[allow(unsafe_code)]
                unsafe {
                    self.core.device.destroy_fence(slot.fence, None);
                    self.core
                        .device
                        .free_command_buffers(guard.command_pool, &[slot.command_buffer]);
                }
            }
        }
        Ok(())
    }

    fn poll_entry(&self, entry: &Arc<Mutex<InFlightSubmission>>) -> VkResult<bool> {
        let mut sub = entry
            .lock()
            .map_err(|_| VkBackendError::InternalState("submission mutex poisoned".into()))?;
        if sub.state == VkSubmissionState::Completed {
            return Ok(true);
        }
        if sub.state == VkSubmissionState::Failed {
            return Err(VkBackendError::DeviceLost {
                op: "poll_submission",
                message: "submission previously failed due to device loss".into(),
            });
        }
        let fence = sub
            .slot
            .as_ref()
            .ok_or_else(|| VkBackendError::InternalState("missing in-flight fence".into()))?
            .fence;

        // SAFETY: `self.core.device` and `fence` are valid and retained inside `sub.slot`.
        #[allow(unsafe_code)]
        let signaled = unsafe { self.core.device.get_fence_status(fence) }.map_err(|e| {
            let mapped = self
                .core
                .map_vk_result("get_fence_status", e, "vkGetFenceStatus failed");
            if mapped.is_device_lost() {
                sub.state = VkSubmissionState::Failed;
            }
            mapped
        })?;

        if signaled {
            self.finalize_completed_locked(&mut sub, 0);
            drop(sub);
            self.remove_active_entry(entry);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn wait_entry(
        &self,
        entry: &Arc<Mutex<InFlightSubmission>>,
        timeout: Duration,
    ) -> VkResult<VkSubmissionTiming> {
        let wait_start = Instant::now();
        let (fence, sub_id) = {
            let sub = entry
                .lock()
                .map_err(|_| VkBackendError::InternalState("submission mutex poisoned".into()))?;
            if let Some(timing) = sub.completed_timing {
                return Ok(timing);
            }
            if sub.state == VkSubmissionState::Failed {
                return Err(VkBackendError::DeviceLost {
                    op: "wait_submission",
                    message: "submission failed due to device loss".into(),
                });
            }
            let fence = sub
                .slot
                .as_ref()
                .ok_or_else(|| VkBackendError::InternalState("missing in-flight fence".into()))?
                .fence;
            (fence, sub.submission_id)
        };

        let timeout_ns = timeout.as_nanos().min(u64::MAX as u128) as u64;
        // SAFETY: `self.core.device` and `fence` are valid; `entry` keeps `slot` alive
        // inside `active_submissions` for the entire duration of `wait_for_fences`.
        #[allow(unsafe_code)]
        let res = unsafe { self.core.device.wait_for_fences(&[fence], true, timeout_ns) };
        let wait_ns = wait_start.elapsed().as_nanos().min(u64::MAX as u128) as u64;

        match res {
            Ok(()) => {
                let mut sub = entry.lock().map_err(|_| {
                    VkBackendError::InternalState("submission mutex poisoned".into())
                })?;
                if let Some(timing) = sub.completed_timing {
                    return Ok(timing);
                }
                let timing = self.finalize_completed_locked(&mut sub, wait_ns);
                drop(sub);
                self.remove_active_entry(entry);
                Ok(timing)
            }
            Err(vk::Result::TIMEOUT) => {
                // CRITICAL: Do NOT destroy, reset, or recycle resources on timeout!
                if let Ok(mut sub) = entry.lock() {
                    if let Ok(next) = sub
                        .state
                        .transition(VkSubmissionState::TimedOutStillInFlight)
                    {
                        sub.state = next;
                    }
                }
                if let Ok(mut guard) = self.inner.lock() {
                    guard.total_timeouts += 1;
                }
                Err(VkBackendError::Timeout {
                    op: "wait_submission",
                    timeout_ms: timeout.as_millis().min(u64::MAX as u128) as u64,
                })
            }
            Err(e) => {
                let mapped = self.core.map_vk_result(
                    "wait_submission",
                    e,
                    format!("vkWaitForFences failed for submission #{sub_id}"),
                );
                if let Ok(mut sub) = entry.lock() {
                    sub.state = VkSubmissionState::Failed;
                }
                Err(mapped)
            }
        }
    }

    fn finalize_completed_locked(
        &self,
        sub: &mut InFlightSubmission,
        wait_ns: u64,
    ) -> VkSubmissionTiming {
        let mut gpu_exec_ns = None;
        if let Some(mut slot) = sub.slot.take() {
            if sub.timestamps_recorded {
                if let Some(ts) = &slot.timestamps {
                    gpu_exec_ns = ts.read_elapsed_ns();
                }
            }
            slot.state = VkCommandState::Completed;
            slot.state = VkCommandState::Recycled;
            if let Ok(mut guard) = self.inner.lock() {
                guard.total_completed += 1;
                guard.free_slots.push(slot);
            }
        }
        // Release all retained buffers, pipelines, descriptors, and staging buffers NOW
        // strictly AFTER the fence signaled!
        drop(sub.retained.take());

        sub.state = VkSubmissionState::Completed;
        self.profiler.record_completion(wait_ns, gpu_exec_ns);
        let timing = VkSubmissionTiming {
            submission_id: sub.submission_id,
            command_recording_ns: sub.recording_ns,
            queue_submission_ns: sub.submission_ns,
            completion_wait_ns: wait_ns,
            gpu_execution_ns: gpu_exec_ns,
            dispatches: sub.dispatches,
            barriers: sub.barriers,
        };
        sub.completed_timing = Some(timing);
        timing
    }

    fn remove_active_entry(&self, target: &Arc<Mutex<InFlightSubmission>>) {
        if let Ok(mut guard) = self.inner.lock() {
            guard
                .active_submissions
                .retain(|item| !Arc::ptr_eq(item, target));
        }
    }

    fn map_recording_err(&self, op: &'static str, err: vk::Result) -> VkBackendError {
        if err == vk::Result::ERROR_DEVICE_LOST {
            self.core.mark_device_lost();
            VkBackendError::DeviceLost {
                op,
                message: format!("device lost during {op}"),
            }
        } else {
            VkBackendError::CommandRecordingFailed {
                code: err.as_raw(),
                message: format!("{op} failed: {err:?}"),
            }
        }
    }
}

impl Drop for VkCommandExecutor {
    fn drop(&mut self) {
        // Controlled teardown: wait for any remaining active submissions (or device idle
        // if non-lost) BEFORE releasing retained resources and destroying the command pool.
        if !self.core.is_device_lost() {
            let _ = self.wait_all_idle();
            // SAFETY: ensure queue work has finished before destroying command pool.
            #[allow(unsafe_code)]
            unsafe {
                let _ = self.core.device.device_wait_idle();
            }
        }
        if let Ok(mut guard) = self.inner.lock() {
            let pool = guard.command_pool;
            for entry in guard.active_submissions.drain(..) {
                if let Ok(mut sub) = entry.lock() {
                    if let Some(slot) = sub.slot.take() {
                        // SAFETY: device is idle or lost; destroy fence and free command buffer.
                        #[allow(unsafe_code)]
                        unsafe {
                            self.core.device.destroy_fence(slot.fence, None);
                            self.core
                                .device
                                .free_command_buffers(pool, &[slot.command_buffer]);
                        }
                    }
                    drop(sub.retained.take());
                }
            }
            for slot in guard.free_slots.drain(..) {
                // SAFETY: slot is idle; destroy fence before destroying command pool.
                #[allow(unsafe_code)]
                unsafe {
                    self.core.device.destroy_fence(slot.fence, None);
                    self.core
                        .device
                        .free_command_buffers(pool, &[slot.command_buffer]);
                }
            }
            // SAFETY: all command buffers allocated from `pool` are idle and freed.
            #[allow(unsafe_code)]
            unsafe {
                self.core.device.destroy_command_pool(pool, None);
            }
        }
    }
}

/// Recording builder for one Vulkan command buffer submission.
///
/// Automatically retains references to every buffer, pipeline, descriptor set,
/// and staging buffer touched by recorded commands so they remain alive until
/// GPU execution completes.
pub struct VkCommandBatch {
    executor: Arc<VkCommandExecutor>,
    slot: Option<CommandSlot>,
    retained_buffers: Vec<VkRecordedBufferRetention>,
    retained_pipelines: Vec<VkComputePipeline>,
    retained_descriptors: Vec<VkDescriptorSetLease>,
    retained_staging: Vec<VkStagingBuffer>,
    recording_start: Instant,
    timestamps_started: bool,
    dispatches: u64,
    barriers: u64,
    submitted: bool,
}

impl VkCommandBatch {
    #[inline]
    pub fn dispatch_count(&self) -> u64 {
        self.dispatches
    }

    #[inline]
    pub fn barrier_count(&self) -> u64 {
        self.barriers
    }

    #[inline]
    pub fn descriptor_count(&self) -> usize {
        self.retained_descriptors.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.dispatches == 0 && self.barriers == 0 && self.retained_buffers.is_empty()
    }

    fn command_buffer(&self) -> VkResult<vk::CommandBuffer> {
        let slot = self.slot.as_ref().ok_or_else(|| {
            VkBackendError::InternalState("command batch already consumed".into())
        })?;
        if slot.state != VkCommandState::Recording {
            return Err(VkBackendError::CommandStateViolation {
                expected: "recording",
                actual: slot.state.as_str(),
            });
        }
        Ok(slot.command_buffer)
    }

    /// Retain a [`VkStagingBuffer`] alive for the duration of recording and submission.
    pub fn retain_staging(&mut self, staging: VkStagingBuffer) -> VkResult<()> {
        let ret = VkRecordedBufferRetention::retain_recorded(staging.buffer());
        self.retained_buffers.push(ret);
        self.retained_staging.push(staging);
        Ok(())
    }

    /// Record a validated device-local buffer fill (`vkCmdFillBuffer`) with a 32-bit word `value`.
    ///
    /// Both `offset` and `size` must be multiples of 4 bytes (Vulkan 1.2 spec).
    /// Zero-length fills (`size == 0`) are validated and treated as safe no-ops.
    pub fn fill_buffer(
        &mut self,
        dst: &VkBuffer,
        offset: u64,
        size: u64,
        value: u32,
    ) -> VkResult<&mut Self> {
        let cb = self.command_buffer()?;
        dst.validate_device("cmd_fill_buffer.dst", self.executor.core.device_id)?;
        dst.validate_usage("cmd_fill_buffer.dst", VkBufferUsage::TRANSFER_DST)?;
        dst.validate_range("cmd_fill_buffer.dst", offset, size)?;
        if offset % 4 != 0 || size % 4 != 0 {
            return Err(VkBackendError::InvalidBufferRange {
                op: "cmd_fill_buffer",
                message: format!(
                    "offset ({offset}) and size ({size}) must both be multiples of 4 bytes"
                ),
            });
        }
        if size == 0 {
            return Ok(self);
        }
        let dst_raw = dst
            .raw_handle()
            .ok_or_else(|| VkBackendError::InvalidBufferRange {
                op: "cmd_fill_buffer",
                message: "destination buffer is empty".into(),
            })?;

        self.retained_buffers
            .push(VkRecordedBufferRetention::retain_recorded(dst));

        // SAFETY: `cb` is in `Recording` state; `dst_raw` is valid, 4-byte aligned,
        // range-checked, usage-checked (`TRANSFER_DST`), and retained in `self.retained_buffers`.
        #[allow(unsafe_code)]
        unsafe {
            self.executor
                .core
                .device
                .cmd_fill_buffer(cb, dst_raw, offset, size, value);
        }
        Ok(self)
    }

    /// Record a validated buffer-to-buffer copy (`vkCmdCopyBuffer`).
    ///
    /// Zero-length copies (`size == 0`) are validated and treated as safe no-ops
    /// without emitting an invalid 0-byte `VkBufferCopy`.
    pub fn copy_buffer(
        &mut self,
        src: &VkBuffer,
        dst: &VkBuffer,
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    ) -> VkResult<&mut Self> {
        let cb = self.command_buffer()?;
        src.validate_device("cmd_copy_buffer.src", self.executor.core.device_id)?;
        dst.validate_device("cmd_copy_buffer.dst", self.executor.core.device_id)?;
        src.validate_usage("cmd_copy_buffer.src", VkBufferUsage::TRANSFER_SRC)?;
        dst.validate_usage("cmd_copy_buffer.dst", VkBufferUsage::TRANSFER_DST)?;
        src.validate_range("cmd_copy_buffer.src", src_offset, size)?;
        dst.validate_range("cmd_copy_buffer.dst", dst_offset, size)?;

        if size == 0 {
            return Ok(self);
        }

        let src_raw = src
            .raw_handle()
            .ok_or_else(|| VkBackendError::InvalidBufferRange {
                op: "cmd_copy_buffer",
                message: "source buffer is empty".into(),
            })?;
        let dst_raw = dst
            .raw_handle()
            .ok_or_else(|| VkBackendError::InvalidBufferRange {
                op: "cmd_copy_buffer",
                message: "destination buffer is empty".into(),
            })?;

        self.retained_buffers
            .push(VkRecordedBufferRetention::retain_recorded(src));
        self.retained_buffers
            .push(VkRecordedBufferRetention::retain_recorded(dst));

        let region = vk::BufferCopy::default()
            .src_offset(src_offset)
            .dst_offset(dst_offset)
            .size(size);
        // SAFETY: `cb` is in `Recording` state; `src_raw` and `dst_raw` are valid,
        // range-checked, usage-checked, and retained in `self.retained_buffers`.
        #[allow(unsafe_code)]
        unsafe {
            self.executor
                .core
                .device
                .cmd_copy_buffer(cb, src_raw, dst_raw, &[region]);
        }
        Ok(self)
    }

    /// Record a global Vulkan memory dependency barrier (`vkCmdPipelineBarrier`).
    pub fn memory_barrier(&mut self, kind: VkBarrierKind) -> VkResult<&mut Self> {
        let cb = self.command_buffer()?;
        let (src_stage, dst_stage, src_access, dst_access) = kind.stages_and_access();
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access);
        // SAFETY: `cb` is in `Recording` state; stages and access masks are spec-valid for Vulkan 1.2.
        #[allow(unsafe_code)]
        unsafe {
            self.executor.core.device.cmd_pipeline_barrier(
                cb,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
        self.barriers += 1;
        Ok(self)
    }

    /// Record a buffer-scoped Vulkan memory dependency barrier (`vkCmdPipelineBarrier`).
    pub fn buffer_barrier(
        &mut self,
        buffer: &VkBuffer,
        offset: u64,
        size: u64,
        kind: VkBarrierKind,
    ) -> VkResult<&mut Self> {
        let cb = self.command_buffer()?;
        buffer.validate_device("cmd_buffer_barrier", self.executor.core.device_id)?;
        buffer.validate_range("cmd_buffer_barrier", offset, size)?;
        if size == 0 {
            return Ok(self);
        }
        let raw_buf = buffer
            .raw_handle()
            .ok_or_else(|| VkBackendError::InvalidBufferRange {
                op: "cmd_buffer_barrier",
                message: "empty buffer has no Vulkan handle".into(),
            })?;
        self.retained_buffers
            .push(VkRecordedBufferRetention::retain_recorded(buffer));

        let (src_stage, dst_stage, src_access, dst_access) = kind.stages_and_access();
        let barrier = vk::BufferMemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(raw_buf)
            .offset(offset)
            .size(size);
        // SAFETY: `cb` is in `Recording` state; `raw_buf` is valid, range-checked, and retained.
        #[allow(unsafe_code)]
        unsafe {
            self.executor.core.device.cmd_pipeline_barrier(
                cb,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[barrier],
                &[],
            );
        }
        self.barriers += 1;
        Ok(self)
    }

    /// Bind compute pipeline, allocate & update an immutable descriptor set,
    /// push constants, and record `vkCmdDispatch`.
    pub fn dispatch_compute(
        &mut self,
        pipeline: &VkComputePipeline,
        bindings: &[VkStorageBinding],
        push_constants: &VkPushConstants,
        workgroup_counts: [u32; 3],
    ) -> VkResult<&mut Self> {
        let cb = self.command_buffer()?;
        if pipeline.device_id() != self.executor.core.device_id {
            return Err(VkBackendError::CrossDeviceResource {
                op: "dispatch_compute",
                expected_device: self.executor.core.device_id.raw(),
                actual_device: pipeline.device_id().raw(),
            });
        }
        let limits = &self.executor.core.info.capabilities.limits;
        validate_dispatch_groups(workgroup_counts, limits.max_compute_work_group_count)?;
        validate_push_constants(
            push_constants.as_bytes(),
            pipeline.push_constant_bytes(),
            limits.max_push_constants_size,
        )?;

        let desc_lease = self.executor.descriptors.acquire_and_update(
            pipeline.inner.descriptor_set_layout,
            pipeline.storage_buffer_count(),
            bindings,
        )?;

        for b in bindings {
            self.retained_buffers
                .push(VkRecordedBufferRetention::retain_recorded(&b.buffer));
        }

        let raw_set = desc_lease.raw();
        let raw_pipeline = pipeline.inner.pipeline;
        let raw_layout = pipeline.inner.pipeline_layout;

        self.retained_descriptors.push(desc_lease);
        self.retained_pipelines.push(pipeline.clone());

        // SAFETY:
        // - `cb` is in `Recording` state.
        // - `raw_pipeline`, `raw_layout`, `raw_set`, and all bound storage buffers are
        //   valid, belong to `self.executor.core.device`, and are retained in `self`
        //   until GPU execution completes.
        // - `workgroup_counts` and `push_constants` were validated against device limits.
        #[allow(unsafe_code)]
        unsafe {
            self.executor.core.device.cmd_bind_pipeline(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                raw_pipeline,
            );
            self.executor.core.device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                raw_layout,
                0,
                &[raw_set],
                &[],
            );
            if !push_constants.is_empty() {
                self.executor.core.device.cmd_push_constants(
                    cb,
                    raw_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants.as_bytes(),
                );
            }
            self.executor.core.device.cmd_dispatch(
                cb,
                workgroup_counts[0],
                workgroup_counts[1],
                workgroup_counts[2],
            );
        }
        self.dispatches += 1;
        Ok(self)
    }

    /// Finish recording, submit to the compute queue with fence (+ optional timeline
    /// semaphore), and return an explicit [`VkSubmission`] completion handle.
    pub fn submit(self) -> VkResult<VkSubmission> {
        self.submit_with_wait(None)
    }

    /// Finish recording and submit with an optional explicit cross-submission
    /// dependency on a prior timeline semaphore value (`wait_timeline`).
    ///
    /// When `wait_timeline` is `Some(val)` and timeline semaphores are unavailable,
    /// drains prior active submissions first to guarantee cross-submission memory visibility.
    pub fn submit_with_wait(mut self, wait_timeline: Option<u64>) -> VkResult<VkSubmission> {
        self.executor.core.ensure_usable("submit")?;

        // Reclaim completed submissions before checking in-flight budget pressure.
        let _ = self.executor.reclaim_completed()?;

        // Compute deduplicated new transient, resident-weight, and KV cache bytes introduced by this batch.
        let mut seen_keys: HashSet<usize> = HashSet::new();
        let mut new_transient_bytes = 0u64;
        let mut new_weight_bytes = 0u64;
        let mut new_kv_bytes = 0u64;
        let mut has_resident_weight = false;
        let mut max_single_weight_bytes = 0u64;
        for ret in &self.retained_buffers {
            let key = ret.buffer_ptr_key();
            if seen_keys.insert(key) && !ret.is_already_in_flight() {
                let b = ret.tracked_bytes();
                match ret.role() {
                    VkBufferRole::ResidentWeight => {
                        has_resident_weight = true;
                        new_weight_bytes = new_weight_bytes.saturating_add(b);
                        max_single_weight_bytes = max_single_weight_bytes.max(b);
                    }
                    VkBufferRole::KvCache => {
                        // Persistent device-local KV cache already admitted under KV & device-local budgets.
                        new_kv_bytes = new_kv_bytes.saturating_add(b);
                    }
                    _ => {
                        new_transient_bytes = new_transient_bytes.saturating_add(b);
                    }
                }
            }
        }

        let in_flight_budget = self.executor.memory.config().max_in_flight_bytes;
        if new_transient_bytes > in_flight_budget {
            let cur = self.executor.memory.stats().in_flight_bytes;
            return Err(VkBackendError::BudgetExceeded {
                category: "in_flight",
                requested_bytes: new_transient_bytes,
                current_bytes: cur,
                budget_bytes: in_flight_budget,
            });
        }

        let mut allow_isolated_oversized_weight = false;
        let mut cur_stats = self.executor.memory.stats();
        let mut projected_transient = cur_stats
            .in_flight_transient_bytes
            .saturating_add(new_transient_bytes);
        if max_single_weight_bytes > in_flight_budget || projected_transient > in_flight_budget {
            // Drain prior in-flight submissions whenever a single resident weight exceeds
            // `max_in_flight_bytes` OR cumulative pipelined transient bytes from earlier
            // batches would exceed `max_in_flight_bytes`.
            self.executor.wait_all_idle()?;
            cur_stats = self.executor.memory.stats();
            projected_transient = cur_stats
                .in_flight_transient_bytes
                .saturating_add(new_transient_bytes);
        }
        if projected_transient <= in_flight_budget && has_resident_weight {
            let projected_total = cur_stats
                .in_flight_bytes
                .saturating_add(new_transient_bytes)
                .saturating_add(new_weight_bytes)
                .saturating_add(new_kv_bytes);
            if max_single_weight_bytes > in_flight_budget || projected_total > in_flight_budget {
                allow_isolated_oversized_weight = true;
            }
        }

        // If caller requested a cross-submission dependency and timeline semaphores
        // are unavailable, drain prior work cleanly before submitting.
        if wait_timeline.is_some() && self.executor.timeline.is_none() {
            self.executor.wait_all_idle()?;
        }

        // Atomically promote recorded buffer retentions -> in-flight buffer retentions
        // before calling `vkQueueSubmit` (rolling back cleanly on any budget error).
        let recorded_list = std::mem::take(&mut self.retained_buffers);
        let mut promoted_buffers = Vec::with_capacity(recorded_list.len());
        for rec in recorded_list {
            match rec.promote_to_in_flight(allow_isolated_oversized_weight) {
                Ok(in_flight) => promoted_buffers.push(in_flight),
                Err(err) => {
                    drop(promoted_buffers);
                    return Err(err);
                }
            }
        }

        let mut slot = self.slot.take().ok_or_else(|| {
            VkBackendError::InternalState("command batch already consumed".into())
        })?;

        if self.timestamps_started {
            if let Some(ts) = &slot.timestamps {
                // SAFETY: `slot.command_buffer` is in `Recording` state and query 1 is valid.
                #[allow(unsafe_code)]
                unsafe {
                    self.executor.core.device.cmd_write_timestamp(
                        slot.command_buffer,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        ts.raw(),
                        1,
                    );
                }
            }
        }

        // SAFETY: `slot.command_buffer` is in `Recording` state.
        #[allow(unsafe_code)]
        if let Err(e) = unsafe {
            self.executor
                .core
                .device
                .end_command_buffer(slot.command_buffer)
        } {
            let _ = self.executor.return_failed_slot(slot);
            drop(promoted_buffers);
            return Err(self.executor.map_recording_err("end_command_buffer", e));
        }
        slot.state = slot.state.transition(VkCommandState::Executable)?;
        let recording_ns = self
            .recording_start
            .elapsed()
            .as_nanos()
            .min(u64::MAX as u128) as u64;

        let submit_start = Instant::now();
        let cbs = [slot.command_buffer];
        let mut tl_signal_value = None;
        let mut tl_sig_handles = Vec::new();
        let mut tl_sig_values = Vec::new();
        let mut tl_wait_handles = Vec::new();
        let mut tl_wait_values = Vec::new();
        let mut tl_wait_stages = Vec::new();

        if let Some(tl) = &self.executor.timeline {
            let val = tl.next_signal_value();
            tl_signal_value = Some(val);
            tl_sig_handles.push(tl.raw());
            tl_sig_values.push(val);
            if let Some(prev_val) = wait_timeline {
                if prev_val > 0 {
                    tl_wait_handles.push(tl.raw());
                    tl_wait_values.push(prev_val);
                    tl_wait_stages.push(
                        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    );
                }
            }
        }

        let mut tl_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&tl_wait_values)
            .signal_semaphore_values(&tl_sig_values);
        let mut submit_info = vk::SubmitInfo::default().command_buffers(&cbs);
        if !tl_sig_handles.is_empty() {
            submit_info = submit_info.signal_semaphores(&tl_sig_handles);
        }
        if !tl_wait_handles.is_empty() {
            submit_info = submit_info
                .wait_semaphores(&tl_wait_handles)
                .wait_dst_stage_mask(&tl_wait_stages);
        }
        if !tl_sig_handles.is_empty() || !tl_wait_handles.is_empty() {
            submit_info = submit_info.push_next(&mut tl_info);
        }

        let submit_result =
            {
                let queue =
                    self.executor.core.queue.lock().map_err(|_| {
                        VkBackendError::InternalState("queue mutex poisoned".into())
                    })?;
                // SAFETY:
                // - Queue access is externally synchronized by `self.executor.core.queue` mutex.
                // - `slot.command_buffer` is in `Executable` state and `slot.fence` is unsignaled.
                // - All resources referenced by `slot.command_buffer` are moved into `RetainedResources`
                //   owned by `InFlightSubmission` until `slot.fence` signals.
                #[allow(unsafe_code)]
                unsafe {
                    self.executor
                        .core
                        .device
                        .queue_submit(*queue, &[submit_info], slot.fence)
                }
            };

        if let Err(e) = submit_result {
            let _ = self.executor.return_failed_slot(slot);
            drop(promoted_buffers);
            return Err(self.executor.core.map_vk_result(
                "queue_submit",
                e,
                "vkQueueSubmit failed",
            ));
        }

        slot.state = slot.state.transition(VkCommandState::Submitted)?;
        let submission_ns = submit_start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let submission_id = self
            .executor
            .next_submission_id
            .fetch_add(1, Ordering::Relaxed);

        let retained = RetainedResources {
            _buffers: promoted_buffers,
            _pipelines: std::mem::take(&mut self.retained_pipelines),
            _descriptors: std::mem::take(&mut self.retained_descriptors),
            _staging: std::mem::take(&mut self.retained_staging),
        };

        let entry = Arc::new(Mutex::new(InFlightSubmission {
            submission_id,
            timeline_value: tl_signal_value,
            state: VkSubmissionState::Submitted,
            slot: Some(slot),
            retained: Some(retained),
            timestamps_recorded: self.timestamps_started,
            recording_ns,
            submission_ns,
            dispatches: self.dispatches,
            barriers: self.barriers,
            completed_timing: None,
        }));

        {
            let mut guard = self
                .executor
                .inner
                .lock()
                .map_err(|_| VkBackendError::InternalState("executor mutex poisoned".into()))?;
            guard.total_submissions += 1;
            guard.active_submissions.push_back(Arc::clone(&entry));
        }

        self.executor.profiler.record_submission(
            recording_ns,
            submission_ns,
            self.dispatches,
            self.barriers,
        );
        self.submitted = true;

        Ok(VkSubmission {
            executor: Arc::clone(&self.executor),
            entry,
            submission_id,
        })
    }
}

impl Drop for VkCommandBatch {
    fn drop(&mut self) {
        // If a caller abandons an unsubmitted command batch (e.g., on recording error),
        // cleanly reset and recycle the command slot without leaking!
        if !self.submitted {
            if let Some(slot) = self.slot.take() {
                let _ = self.executor.return_failed_slot(slot);
            }
        }
    }
}

/// Handle to one submitted GPU command batch.
///
/// Dropping `VkSubmission` before GPU completion is SAFE: [`VkCommandExecutor`]
/// continues holding the `InFlightSubmission` entry and all referenced GPU
/// resources until completion is polled or waited on (or during context teardown).
#[derive(Clone)]
pub struct VkSubmission {
    executor: Arc<VkCommandExecutor>,
    entry: Arc<Mutex<InFlightSubmission>>,
    submission_id: u64,
}

impl VkSubmission {
    #[inline]
    pub fn submission_id(&self) -> u64 {
        self.submission_id
    }

    pub fn state(&self) -> VkSubmissionState {
        self.entry
            .lock()
            .map(|g| g.state)
            .unwrap_or(VkSubmissionState::Failed)
    }

    pub fn timeline_value(&self) -> Option<u64> {
        self.entry.lock().ok().and_then(|g| g.timeline_value)
    }

    /// Non-blocking completion poll; reclaims retained GPU resources if finished.
    pub fn poll_complete(&self) -> VkResult<bool> {
        self.executor.poll_entry(&self.entry)
    }

    /// Wait up to the executor's configured default timeout for GPU completion.
    pub fn wait(&self) -> VkResult<VkSubmissionTiming> {
        self.executor
            .wait_entry(&self.entry, self.executor.default_timeout())
    }

    /// Wait up to `timeout` for GPU completion.
    ///
    /// On [`VkBackendError::Timeout`], all in-flight resources remain safely retained.
    pub fn wait_timeout(&self, timeout: Duration) -> VkResult<VkSubmissionTiming> {
        self.executor.wait_entry(&self.entry, timeout)
    }
}
