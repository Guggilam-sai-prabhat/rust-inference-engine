//! Explicit, validated host-to-device, device-to-host, and device-to-device
//! transfer engine with bounded chunked staging and streaming `Read` support.

use crate::buffer::{VkBuffer, VkBufferUsage};
use crate::command::VkCommandExecutor;
use crate::device::VkDeviceCore;
use crate::error::{VkBackendError, VkResult};
use crate::profiler::VkProfiler;
use crate::staging::{VkStagingKind, VkStagingPool};
use crate::sync::VkBarrierKind;
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::sync::Arc;
use std::time::Instant;

/// Structured receipt returned for each explicit transfer operation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkTransferReceipt {
    pub bytes_transferred: u64,
    pub chunks: usize,
    pub submissions: u64,
    pub wall_duration_ns: u64,
    pub gpu_duration_ns: Option<u64>,
    pub staging_wait_ns: u64,
}

/// Safe Vulkan host/device transfer engine.
///
/// All host<->device transfers are explicit, bounded by `staging_chunk_bytes` and
/// `max_staging_bytes`, and preserve RIF 1.1 payload bytes verbatim.
pub struct VkTransferEngine {
    core: Arc<VkDeviceCore>,
    staging: Arc<VkStagingPool>,
    executor: Arc<VkCommandExecutor>,
    profiler: Arc<VkProfiler>,
}

impl VkTransferEngine {
    pub(crate) fn new(
        core: Arc<VkDeviceCore>,
        staging: Arc<VkStagingPool>,
        executor: Arc<VkCommandExecutor>,
        profiler: Arc<VkProfiler>,
    ) -> Self {
        Self {
            core,
            staging,
            executor,
            profiler,
        }
    }

    /// Upload `data` into `dst` at `dst_offset` using bounded reusable staging chunks.
    pub fn upload_bytes(
        &self,
        dst: &VkBuffer,
        dst_offset: u64,
        data: &[u8],
    ) -> VkResult<VkTransferReceipt> {
        self.upload_bytes_impl(dst, dst_offset, data, true)
    }

    /// Upload `data` using a freshly allocated staging buffer (for cold-staging benchmarks).
    pub fn upload_bytes_fresh_staging(
        &self,
        dst: &VkBuffer,
        dst_offset: u64,
        data: &[u8],
    ) -> VkResult<VkTransferReceipt> {
        self.upload_bytes_impl(dst, dst_offset, data, false)
    }

    /// Stream exactly `byte_len` bytes from any `std::io::Read` (such as a future
    /// `WeightSource` chunk reader) into `dst` at `dst_offset` using a single bounded
    /// host-visible staging chunk at a time (zero full-tensor host heap copy!).
    pub fn upload_from_reader<R: Read>(
        &self,
        dst: &VkBuffer,
        dst_offset: u64,
        byte_len: u64,
        reader: &mut R,
    ) -> VkResult<VkTransferReceipt> {
        self.core.ensure_usable("upload_from_reader")?;
        dst.validate_device("upload_from_reader", self.core.device_id)?;
        dst.validate_usage("upload_from_reader", VkBufferUsage::TRANSFER_DST)?;
        dst.validate_range("upload_from_reader", dst_offset, byte_len)?;

        if byte_len == 0 {
            return Ok(VkTransferReceipt::default());
        }

        let start = Instant::now();
        let chunk_cap = self.staging.chunk_bytes().min(byte_len).max(1);
        let mut host_chunk = Vec::new();
        let chunk_usize =
            usize::try_from(chunk_cap).map_err(|_| VkBackendError::ArithmeticOverflow {
                op: "upload_from_reader",
            })?;
        host_chunk
            .try_reserve_exact(chunk_usize)
            .map_err(|_| VkBackendError::BudgetExceeded {
                category: "host_chunk_scratch",
                requested_bytes: chunk_cap,
                current_bytes: 0,
                budget_bytes: chunk_cap,
            })?;
        host_chunk.resize(chunk_usize, 0);

        let mut remaining = byte_len;
        let mut cur_dst = dst_offset;
        let mut chunks = 0usize;
        let mut submissions = 0u64;
        let mut wait_ns = 0u64;
        let mut gpu_ns_sum = 0u64;
        let mut has_gpu_ns = false;

        while remaining > 0 {
            let take = remaining.min(chunk_cap) as usize;
            reader.read_exact(&mut host_chunk[..take]).map_err(|e| {
                VkBackendError::InvalidArgument {
                    op: "upload_from_reader",
                    message: format!(
                        "source reader failed after {} bytes: {e}",
                        byte_len - remaining
                    ),
                }
            })?;

            let staging = self.staging.acquire(VkStagingKind::Upload, take as u64)?;
            staging.write_bytes(0, &host_chunk[..take])?;

            let mut batch = self.executor.begin_batch()?;
            batch.copy_buffer(staging.buffer(), dst, 0, cur_dst, take as u64)?;
            batch.memory_barrier(VkBarrierKind::UploadToCompute)?;
            batch.retain_staging(staging)?;
            let sub = batch.submit()?;
            let timing = sub.wait()?;

            wait_ns = wait_ns.saturating_add(timing.completion_wait_ns);
            if let Some(g) = timing.gpu_execution_ns {
                gpu_ns_sum = gpu_ns_sum.saturating_add(g);
                has_gpu_ns = true;
            }
            cur_dst += take as u64;
            remaining -= take as u64;
            chunks += 1;
            submissions += 1;
        }

        let wall_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.profiler.record_upload(byte_len, wall_ns, submissions);
        Ok(VkTransferReceipt {
            bytes_transferred: byte_len,
            chunks,
            submissions,
            wall_duration_ns: wall_ns,
            gpu_duration_ns: has_gpu_ns.then_some(gpu_ns_sum),
            staging_wait_ns: wait_ns,
        })
    }

    /// Download `out.len()` bytes from `src` at `src_offset` into `out` using
    /// bounded reusable readback staging chunks.
    pub fn download_bytes(
        &self,
        src: &VkBuffer,
        src_offset: u64,
        out: &mut [u8],
    ) -> VkResult<VkTransferReceipt> {
        self.download_bytes_impl(src, src_offset, out, true)
    }

    /// Download bytes using freshly allocated staging (for cold-staging benchmarks).
    pub fn download_bytes_fresh_staging(
        &self,
        src: &VkBuffer,
        src_offset: u64,
        out: &mut [u8],
    ) -> VkResult<VkTransferReceipt> {
        self.download_bytes_impl(src, src_offset, out, false)
    }

    /// Device-to-device copy from `src[src_offset..src_offset+size]` to
    /// `dst[dst_offset..dst_offset+size]`, waiting for completion.
    pub fn copy_buffer(
        &self,
        src: &VkBuffer,
        dst: &VkBuffer,
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    ) -> VkResult<VkTransferReceipt> {
        self.core.ensure_usable("copy_buffer")?;
        src.validate_device("copy_buffer.src", self.core.device_id)?;
        dst.validate_device("copy_buffer.dst", self.core.device_id)?;
        src.validate_usage("copy_buffer.src", VkBufferUsage::TRANSFER_SRC)?;
        dst.validate_usage("copy_buffer.dst", VkBufferUsage::TRANSFER_DST)?;
        src.validate_range("copy_buffer.src", src_offset, size)?;
        dst.validate_range("copy_buffer.dst", dst_offset, size)?;

        if size == 0 {
            return Ok(VkTransferReceipt::default());
        }

        let start = Instant::now();
        let mut batch = self.executor.begin_batch()?;
        batch.copy_buffer(src, dst, src_offset, dst_offset, size)?;
        batch.memory_barrier(VkBarrierKind::CopyToCompute)?;
        let sub = batch.submit()?;
        let timing = sub.wait()?;

        let wall_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.profiler.record_device_copy(size, wall_ns, 1);
        Ok(VkTransferReceipt {
            bytes_transferred: size,
            chunks: 1,
            submissions: 1,
            wall_duration_ns: wall_ns,
            gpu_duration_ns: timing.gpu_execution_ns,
            staging_wait_ns: timing.completion_wait_ns,
        })
    }

    fn upload_bytes_impl(
        &self,
        dst: &VkBuffer,
        dst_offset: u64,
        data: &[u8],
        reuse_staging: bool,
    ) -> VkResult<VkTransferReceipt> {
        self.core.ensure_usable("upload_bytes")?;
        dst.validate_device("upload_bytes", self.core.device_id)?;
        dst.validate_usage("upload_bytes", VkBufferUsage::TRANSFER_DST)?;
        let total = data.len() as u64;
        dst.validate_range("upload_bytes", dst_offset, total)?;

        if data.is_empty() {
            return Ok(VkTransferReceipt::default());
        }

        let start = Instant::now();
        let chunk_cap = if reuse_staging {
            self.staging.chunk_bytes().max(1)
        } else {
            self.staging.max_staging_bytes().min(total).max(1)
        };

        let mut offset_in_data = 0usize;
        let mut chunks = 0usize;
        let mut submissions = 0u64;
        let mut wait_ns = 0u64;
        let mut gpu_ns_sum = 0u64;
        let mut has_gpu_ns = false;

        while offset_in_data < data.len() {
            let remaining = data.len() - offset_in_data;
            let take = remaining.min(chunk_cap as usize);
            let slice = &data[offset_in_data..offset_in_data + take];

            let staging = if reuse_staging {
                self.staging.acquire(VkStagingKind::Upload, take as u64)?
            } else {
                self.staging
                    .allocate_fresh(VkStagingKind::Upload, take as u64)?
            };
            staging.write_bytes(0, slice)?;

            let mut batch = self.executor.begin_batch()?;
            batch.copy_buffer(
                staging.buffer(),
                dst,
                0,
                dst_offset + offset_in_data as u64,
                take as u64,
            )?;
            batch.memory_barrier(VkBarrierKind::UploadToCompute)?;
            batch.retain_staging(staging)?;
            let sub = batch.submit()?;
            let timing = sub.wait()?;

            wait_ns = wait_ns.saturating_add(timing.completion_wait_ns);
            if let Some(g) = timing.gpu_execution_ns {
                gpu_ns_sum = gpu_ns_sum.saturating_add(g);
                has_gpu_ns = true;
            }
            offset_in_data += take;
            chunks += 1;
            submissions += 1;
        }

        let wall_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.profiler.record_upload(total, wall_ns, submissions);
        Ok(VkTransferReceipt {
            bytes_transferred: total,
            chunks,
            submissions,
            wall_duration_ns: wall_ns,
            gpu_duration_ns: has_gpu_ns.then_some(gpu_ns_sum),
            staging_wait_ns: wait_ns,
        })
    }

    fn download_bytes_impl(
        &self,
        src: &VkBuffer,
        src_offset: u64,
        out: &mut [u8],
        reuse_staging: bool,
    ) -> VkResult<VkTransferReceipt> {
        self.core.ensure_usable("download_bytes")?;
        src.validate_device("download_bytes", self.core.device_id)?;
        src.validate_usage("download_bytes", VkBufferUsage::TRANSFER_SRC)?;
        let total = out.len() as u64;
        src.validate_range("download_bytes", src_offset, total)?;

        if out.is_empty() {
            return Ok(VkTransferReceipt::default());
        }

        let start = Instant::now();
        let chunk_cap = if reuse_staging {
            self.staging.chunk_bytes().max(1)
        } else {
            self.staging.max_staging_bytes().min(total).max(1)
        };

        let mut offset_in_out = 0usize;
        let mut chunks = 0usize;
        let mut submissions = 0u64;
        let mut wait_ns = 0u64;
        let mut gpu_ns_sum = 0u64;
        let mut has_gpu_ns = false;

        while offset_in_out < out.len() {
            let remaining = out.len() - offset_in_out;
            let take = remaining.min(chunk_cap as usize);

            let staging = if reuse_staging {
                self.staging.acquire(VkStagingKind::Readback, take as u64)?
            } else {
                self.staging
                    .allocate_fresh(VkStagingKind::Readback, take as u64)?
            };

            let mut batch = self.executor.begin_batch()?;
            batch.copy_buffer(
                src,
                staging.buffer(),
                src_offset + offset_in_out as u64,
                0,
                take as u64,
            )?;
            batch.memory_barrier(VkBarrierKind::TransferToHost)?;
            let sub = batch.submit()?;
            let timing = sub.wait()?;

            // GPU copy has completed and fence signaled; now safe to read staging bytes.
            staging.read_bytes(0, &mut out[offset_in_out..offset_in_out + take])?;

            wait_ns = wait_ns.saturating_add(timing.completion_wait_ns);
            if let Some(g) = timing.gpu_execution_ns {
                gpu_ns_sum = gpu_ns_sum.saturating_add(g);
                has_gpu_ns = true;
            }
            offset_in_out += take;
            chunks += 1;
            submissions += 1;
        }

        let wall_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.profiler.record_download(total, wall_ns, submissions);
        Ok(VkTransferReceipt {
            bytes_transferred: total,
            chunks,
            submissions,
            wall_duration_ns: wall_ns,
            gpu_duration_ns: has_gpu_ns.then_some(gpu_ns_sum),
            staging_wait_ns: wait_ns,
        })
    }
}
