//! Low-overhead GPU execution profiler with Vulkan timestamp query support.
//!
//! Strictly distinguishes:
//! - Measured GPU execution time (from queue timestamp queries, `None` when unsupported)
//! - CPU command recording time
//! - CPU queue submission time
//! - CPU completion wait time
//! - End-to-end wall time

use crate::device::VkDeviceCore;
use crate::error::VkResult;
use ash::vk;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Compute elapsed nanoseconds between two raw Vulkan GPU timestamps while
/// respecting `timestamp_valid_bits` wrap-around and `timestamp_period_ns`.
///
/// Returns `None` if `timestamp_valid_bits == 0` or `timestamp_period_ns <= 0.0`
/// or non-finite.
pub fn compute_gpu_timestamp_delta_ns(
    start_raw: u64,
    end_raw: u64,
    timestamp_valid_bits: u32,
    timestamp_period_ns: f32,
) -> Option<u64> {
    if timestamp_valid_bits == 0 || !timestamp_period_ns.is_finite() || timestamp_period_ns <= 0.0 {
        return None;
    }
    let mask = if timestamp_valid_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << timestamp_valid_bits) - 1
    };
    let delta_ticks = end_raw.wrapping_sub(start_raw) & mask;
    let ns = (delta_ticks as f64) * f64::from(timestamp_period_ns);
    if !ns.is_finite() || ns < 0.0 {
        return None;
    }
    Some(ns.round().min(u64::MAX as f64) as u64)
}

/// Per-submission timing breakdown returned when a submission completes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkSubmissionTiming {
    pub submission_id: u64,
    pub command_recording_ns: u64,
    pub queue_submission_ns: u64,
    pub completion_wait_ns: u64,
    /// Measured GPU execution time from Vulkan timestamp queries, or `None` if
    /// timestamps were unavailable or not recorded for this submission.
    pub gpu_execution_ns: Option<u64>,
    pub dispatches: u64,
    pub barriers: u64,
}

/// Cumulative execution and transfer profiling snapshot for one `VkDeviceContext`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VkExecutionStats {
    pub instance_init_ns: u64,
    pub device_selection_ns: u64,
    pub device_creation_ns: u64,
    pub total_allocation_ns: u64,
    pub allocation_calls: u64,
    pub total_pipeline_creation_ns: u64,
    pub pipelines_created: u64,
    pub pipeline_reuse_count: u64,
    pub total_command_recording_ns: u64,
    pub total_queue_submission_ns: u64,
    pub total_completion_wait_ns: u64,
    /// Cumulative measured GPU execution duration across timestamped submissions,
    /// or `None` if GPU timestamps are unavailable on the selected queue.
    pub total_gpu_execution_ns: Option<u64>,
    pub gpu_timestamped_submissions: u64,
    pub gpu_timestamps_supported: bool,
    pub gpu_timestamp_valid_bits: u32,
    pub gpu_timestamp_period_ns: f32,
    pub uploaded_bytes: u64,
    pub downloaded_bytes: u64,
    pub device_copy_bytes: u64,
    pub upload_duration_ns: u64,
    pub download_duration_ns: u64,
    pub device_copy_duration_ns: u64,
    pub upload_submissions: u64,
    pub download_submissions: u64,
    pub device_copy_submissions: u64,
    pub dispatch_count: u64,
    pub submission_count: u64,
    pub barrier_count: u64,
    pub command_buffer_reuses: u64,
    pub descriptor_set_reuses: u64,
    pub staging_allocations: u64,
    pub staging_reuses: u64,
}

/// Atomic cumulative execution & transfer counters owned by `VkDeviceContext`.
pub struct VkProfiler {
    core: Arc<VkDeviceCore>,
    recording_ns: AtomicU64,
    submission_ns: AtomicU64,
    wait_ns: AtomicU64,
    gpu_exec_ns: AtomicU64,
    gpu_timestamped_subs: AtomicU64,
    uploaded_bytes: AtomicU64,
    downloaded_bytes: AtomicU64,
    device_copy_bytes: AtomicU64,
    upload_ns: AtomicU64,
    download_ns: AtomicU64,
    device_copy_ns: AtomicU64,
    upload_subs: AtomicU64,
    download_subs: AtomicU64,
    device_copy_subs: AtomicU64,
    dispatches: AtomicU64,
    submissions: AtomicU64,
    barriers: AtomicU64,
}

impl VkProfiler {
    pub(crate) fn new(core: Arc<VkDeviceCore>) -> Self {
        Self {
            core,
            recording_ns: AtomicU64::new(0),
            submission_ns: AtomicU64::new(0),
            wait_ns: AtomicU64::new(0),
            gpu_exec_ns: AtomicU64::new(0),
            gpu_timestamped_subs: AtomicU64::new(0),
            uploaded_bytes: AtomicU64::new(0),
            downloaded_bytes: AtomicU64::new(0),
            device_copy_bytes: AtomicU64::new(0),
            upload_ns: AtomicU64::new(0),
            download_ns: AtomicU64::new(0),
            device_copy_ns: AtomicU64::new(0),
            upload_subs: AtomicU64::new(0),
            download_subs: AtomicU64::new(0),
            device_copy_subs: AtomicU64::new(0),
            dispatches: AtomicU64::new(0),
            submissions: AtomicU64::new(0),
            barriers: AtomicU64::new(0),
        }
    }

    pub(crate) fn record_submission(
        &self,
        recording_ns: u64,
        submission_ns: u64,
        dispatches: u64,
        barriers: u64,
    ) {
        self.recording_ns.fetch_add(recording_ns, Ordering::Relaxed);
        self.submission_ns
            .fetch_add(submission_ns, Ordering::Relaxed);
        self.dispatches.fetch_add(dispatches, Ordering::Relaxed);
        self.barriers.fetch_add(barriers, Ordering::Relaxed);
        self.submissions.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_completion(&self, wait_ns: u64, gpu_exec_ns: Option<u64>) {
        self.wait_ns.fetch_add(wait_ns, Ordering::Relaxed);
        if let Some(ns) = gpu_exec_ns {
            self.gpu_exec_ns.fetch_add(ns, Ordering::Relaxed);
            self.gpu_timestamped_subs.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_upload(&self, bytes: u64, duration_ns: u64, submissions: u64) {
        self.uploaded_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.upload_ns.fetch_add(duration_ns, Ordering::Relaxed);
        self.upload_subs.fetch_add(submissions, Ordering::Relaxed);
    }

    pub(crate) fn record_download(&self, bytes: u64, duration_ns: u64, submissions: u64) {
        self.downloaded_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.download_ns.fetch_add(duration_ns, Ordering::Relaxed);
        self.download_subs.fetch_add(submissions, Ordering::Relaxed);
    }

    pub(crate) fn record_device_copy(&self, bytes: u64, duration_ns: u64, submissions: u64) {
        self.device_copy_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.device_copy_ns
            .fetch_add(duration_ns, Ordering::Relaxed);
        self.device_copy_subs
            .fetch_add(submissions, Ordering::Relaxed);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn snapshot(
        &self,
        total_allocation_ns: u64,
        allocation_calls: u64,
        total_pipeline_creation_ns: u64,
        pipelines_created: u64,
        pipeline_reuse_count: u64,
        command_buffer_reuses: u64,
        descriptor_set_reuses: u64,
        staging_allocations: u64,
        staging_reuses: u64,
    ) -> VkExecutionStats {
        let timestamps_supported = self.core.enabled_features.timestamp_queries;
        let ts_subs = self.gpu_timestamped_subs.load(Ordering::Relaxed);
        VkExecutionStats {
            instance_init_ns: self.core.instance.init_duration_ns,
            device_selection_ns: self.core.device_selection_duration_ns,
            device_creation_ns: self.core.device_creation_duration_ns,
            total_allocation_ns,
            allocation_calls,
            total_pipeline_creation_ns,
            pipelines_created,
            pipeline_reuse_count,
            total_command_recording_ns: self.recording_ns.load(Ordering::Relaxed),
            total_queue_submission_ns: self.submission_ns.load(Ordering::Relaxed),
            total_completion_wait_ns: self.wait_ns.load(Ordering::Relaxed),
            total_gpu_execution_ns: if timestamps_supported && ts_subs > 0 {
                Some(self.gpu_exec_ns.load(Ordering::Relaxed))
            } else {
                None
            },
            gpu_timestamped_submissions: ts_subs,
            gpu_timestamps_supported: timestamps_supported,
            gpu_timestamp_valid_bits: self.core.queue_timestamp_valid_bits,
            gpu_timestamp_period_ns: self.core.info.capabilities.limits.timestamp_period_ns,
            uploaded_bytes: self.uploaded_bytes.load(Ordering::Relaxed),
            downloaded_bytes: self.downloaded_bytes.load(Ordering::Relaxed),
            device_copy_bytes: self.device_copy_bytes.load(Ordering::Relaxed),
            upload_duration_ns: self.upload_ns.load(Ordering::Relaxed),
            download_duration_ns: self.download_ns.load(Ordering::Relaxed),
            device_copy_duration_ns: self.device_copy_ns.load(Ordering::Relaxed),
            upload_submissions: self.upload_subs.load(Ordering::Relaxed),
            download_submissions: self.download_subs.load(Ordering::Relaxed),
            device_copy_submissions: self.device_copy_subs.load(Ordering::Relaxed),
            dispatch_count: self.dispatches.load(Ordering::Relaxed),
            submission_count: self.submissions.load(Ordering::Relaxed),
            barrier_count: self.barriers.load(Ordering::Relaxed),
            command_buffer_reuses,
            descriptor_set_reuses,
            staging_allocations,
            staging_reuses,
        }
    }
}

/// Pair of GPU timestamps (start, end) backed by a small `vk::QueryPool`.
pub(crate) struct TimestampQueryPair {
    core: Arc<VkDeviceCore>,
    pool: vk::QueryPool,
}

impl TimestampQueryPair {
    pub(crate) fn try_create(core: Arc<VkDeviceCore>) -> VkResult<Option<Self>> {
        if !core.enabled_features.timestamp_queries {
            return Ok(None);
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2);
        // SAFETY: `core.device` is valid and `query_count == 2`.
        #[allow(unsafe_code)]
        let pool = unsafe { core.device.create_query_pool(&info, None) }.map_err(|e| {
            core.map_vk_result(
                "create_query_pool",
                e,
                "vkCreateQueryPool(TIMESTAMP) failed",
            )
        })?;
        Ok(Some(Self { core, pool }))
    }

    pub(crate) fn raw(&self) -> vk::QueryPool {
        self.pool
    }

    /// Read both 64-bit timestamps AFTER the owning submission fence has signaled.
    pub(crate) fn read_elapsed_ns(&self) -> Option<u64> {
        let mut results = [0u64; 2];
        // SAFETY: `self.core.device` and `self.pool` are valid, query range `0..2`
        // matches `query_count = 2`, and caller verified fence completion before reading.
        #[allow(unsafe_code)]
        let res = unsafe {
            self.core.device.get_query_pool_results(
                self.pool,
                0,
                &mut results,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        };
        if res.is_err() {
            return None;
        }
        compute_gpu_timestamp_delta_ns(
            results[0],
            results[1],
            self.core.queue_timestamp_valid_bits,
            self.core.info.capabilities.limits.timestamp_period_ns,
        )
    }
}

impl Drop for TimestampQueryPair {
    fn drop(&mut self) {
        // SAFETY: `self.core.device` and `self.pool` are valid and no in-flight
        // command buffer references `self.pool`.
        #[allow(unsafe_code)]
        unsafe {
            self.core.device.destroy_query_pool(self.pool, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_timestamp_delta_handles_64bit_36bit_wrap_and_unavailable() {
        // NVIDIA GTX 1650 Ti: 64-bit counter, 1.0 ns/tick
        assert_eq!(
            compute_gpu_timestamp_delta_ns(1_000, 3_500, 64, 1.0),
            Some(2_500)
        );
        // Intel UHD Graphics: 36-bit counter wrap-around, 83.333 ns/tick
        let max36 = (1u64 << 36) - 1;
        let wrapped = compute_gpu_timestamp_delta_ns(max36 - 9, 10, 36, 83.333).unwrap();
        // Delta = 20 ticks * 83.333 = 1666.66 -> 1667 ns
        assert_eq!(wrapped, 1667);
        // Unavailable timestamps return None (never fabricated).
        assert_eq!(compute_gpu_timestamp_delta_ns(0, 100, 0, 1.0), None);
        assert_eq!(compute_gpu_timestamp_delta_ns(0, 100, 64, 0.0), None);
    }
}
