//! High-level safe [`VkDeviceContext`], GPU device inspection reports, and
//! end-to-end chained compute self-test verification (`0` unsafe blocks).

use crate::allocator::VkMemoryManager;
use crate::buffer::{VkBuffer, VkBufferUsage};
use crate::capabilities::{
    VkApiVersion, VkDeviceCapabilities, VkDeviceInfo, VkDeviceKind, VkEnabledRuntimeFeatures,
    VkImplementedCapabilities, VkMemoryHeapInfo, VkMemoryTypeInfo, VkOptionalHardwareFeatures,
    VkQueueFamilyInfo,
};
use crate::command::{VkCommandBatch, VkCommandExecutor, VkCommandExecutorStats};
use crate::config::{VkBackendConfig, VkMemoryBudgetConfig};
use crate::descriptor::{VkDescriptorManager, VkDescriptorStats, VkStorageBinding};
use crate::device::{VkDeviceCore, VkDeviceId};
use crate::error::{VkBackendError, VkResult};
use crate::instance::{VkInstanceContext, VkValidationMessage};
use crate::memory::{VkBufferRole, VkMemoryLocation, VkMemoryStats};
use crate::pipeline::{
    compute_dispatch_groups_1d, VkComputePipeline, VkPipelineRegistry, VkPipelineStats,
    VkPushConstants,
};
use crate::profiler::{VkExecutionStats, VkProfiler};
use crate::shader::{AttentionShader, DenseShader, FoundationShader, ShaderArtifactInfo};
use crate::staging::{VkStagingPool, VkStagingStats};
use crate::sync::VkBarrierKind;
use crate::transfer::{VkTransferEngine, VkTransferReceipt};
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::sync::Arc;
use std::time::Instant;

/// High-level safe RAII handle to an initialized headless Vulkan 1.2 compute device
/// with bounded memory management, staging pool, pipeline registry, command executor,
/// transfer engine, and profiler.
pub struct VkDeviceContext {
    pub(crate) core: Arc<VkDeviceCore>,
    pub(crate) memory: Arc<VkMemoryManager>,
    pub(crate) staging: Arc<VkStagingPool>,
    pub(crate) descriptors: Arc<VkDescriptorManager>,
    pub(crate) pipelines: Arc<VkPipelineRegistry>,
    pub(crate) executor: Arc<VkCommandExecutor>,
    pub(crate) profiler: Arc<VkProfiler>,
    pub(crate) transfers: VkTransferEngine,
    config: VkBackendConfig,
}

impl VkDeviceContext {
    /// Initialize a headless Vulkan 1.2 instance, select a physical device per `config`,
    /// and construct a compute-ready logical device context.
    pub fn new(config: VkBackendConfig) -> VkResult<Self> {
        config.validate()?;
        let instance = VkInstanceContext::new(&config.validation)?;
        Self::from_instance(&instance, config)
    }

    /// Construct a compute device context from an existing [`VkInstanceContext`].
    pub fn from_instance(instance: &VkInstanceContext, config: VkBackendConfig) -> VkResult<Self> {
        config.validate()?;
        let core = VkDeviceCore::create(instance, &config)?;
        let memory = Arc::new(VkMemoryManager::new(
            Arc::clone(&core),
            config.memory_budget.clone(),
            config.max_scratch_bytes,
        ));
        let staging = Arc::new(VkStagingPool::new(
            Arc::clone(&core),
            Arc::clone(&memory),
            config.memory_budget.max_staging_bytes,
            config.memory_budget.staging_chunk_bytes,
        ));
        let descriptors = Arc::new(VkDescriptorManager::new(
            Arc::clone(&core),
            config.descriptor_pool_sets,
        ));
        let pipelines = Arc::new(VkPipelineRegistry::new(
            Arc::clone(&core),
            Arc::clone(&descriptors),
            config.max_cached_pipelines,
        ));
        let profiler = Arc::new(VkProfiler::new(Arc::clone(&core)));
        let executor = VkCommandExecutor::new(
            Arc::clone(&core),
            Arc::clone(&memory),
            Arc::clone(&descriptors),
            Arc::clone(&profiler),
            config.max_in_flight_submissions,
            config.submission_timeout,
        )?;
        let transfers = VkTransferEngine::new(
            Arc::clone(&core),
            Arc::clone(&staging),
            Arc::clone(&executor),
            Arc::clone(&profiler),
        );

        Ok(Self {
            core,
            memory,
            staging,
            descriptors,
            pipelines,
            executor,
            profiler,
            transfers,
            config,
        })
    }

    #[inline]
    pub fn device_id(&self) -> VkDeviceId {
        self.core.device_id
    }

    #[inline]
    pub fn device_info(&self) -> &VkDeviceInfo {
        &self.core.info
    }

    #[inline]
    pub fn capabilities(&self) -> &VkDeviceCapabilities {
        &self.core.info.capabilities
    }

    #[inline]
    pub fn enabled_features(&self) -> VkEnabledRuntimeFeatures {
        self.core.enabled_features
    }

    #[inline]
    pub fn config(&self) -> &VkBackendConfig {
        &self.config
    }

    #[inline]
    pub fn is_device_lost(&self) -> bool {
        self.core.is_device_lost()
    }

    /// Controlled test helper simulating a `VK_ERROR_DEVICE_LOST` state transition
    /// without crashing the physical GPU driver.
    #[doc(hidden)]
    pub fn inject_simulated_device_lost_for_test(&self) {
        self.core.mark_device_lost();
    }

    pub fn loader_api_version(&self) -> VkApiVersion {
        self.core.instance.loader_api_version
    }

    pub fn validation_messages(&self) -> Vec<VkValidationMessage> {
        self.core.instance.validation_log.snapshot()
    }

    pub fn validation_error_count(&self) -> usize {
        self.core.instance.validation_log.error_count()
    }

    pub fn validation_warning_count(&self) -> usize {
        self.core.instance.validation_log.warning_count()
    }

    pub fn clear_validation_messages(&self) {
        self.core.instance.validation_log.clear();
    }

    pub fn check_validation_errors(&self) -> VkResult<()> {
        self.core.instance.validation_log.check_no_errors()
    }

    // ---- Buffer allocation ----

    pub fn create_buffer(
        &self,
        logical_size: u64,
        usage: VkBufferUsage,
        location: VkMemoryLocation,
    ) -> VkResult<VkBuffer> {
        VkBuffer::create(
            Arc::clone(&self.core),
            Arc::clone(&self.memory),
            logical_size,
            usage,
            location,
        )
    }

    /// Allocate a validated buffer tagged with a semantic memory role for budget & telemetry accounting.
    pub fn create_buffer_with_role(
        &self,
        logical_size: u64,
        usage: VkBufferUsage,
        location: VkMemoryLocation,
        role: VkBufferRole,
    ) -> VkResult<VkBuffer> {
        VkBuffer::create_with_role(
            Arc::clone(&self.core),
            Arc::clone(&self.memory),
            logical_size,
            usage,
            location,
            role,
        )
    }

    /// Allocate a device-local compute storage buffer supporting transfers in both directions.
    pub fn create_device_local_buffer(&self, logical_size: u64) -> VkResult<VkBuffer> {
        self.create_buffer(
            logical_size,
            VkBufferUsage::compute_storage(),
            VkMemoryLocation::DeviceLocal,
        )
    }

    /// Allocate a device-local compute storage buffer tagged with a semantic role.
    pub fn create_device_local_buffer_with_role(
        &self,
        logical_size: u64,
        role: VkBufferRole,
    ) -> VkResult<VkBuffer> {
        self.create_buffer_with_role(
            logical_size,
            VkBufferUsage::compute_storage(),
            VkMemoryLocation::DeviceLocal,
            role,
        )
    }

    // ---- Explicit Transfers ----

    pub fn transfer_engine(&self) -> &VkTransferEngine {
        &self.transfers
    }

    pub fn staging_pool(&self) -> &Arc<VkStagingPool> {
        &self.staging
    }

    pub fn upload_bytes(
        &self,
        dst: &VkBuffer,
        dst_offset: u64,
        data: &[u8],
    ) -> VkResult<VkTransferReceipt> {
        self.transfers.upload_bytes(dst, dst_offset, data)
    }

    pub fn upload_from_reader<R: Read>(
        &self,
        dst: &VkBuffer,
        dst_offset: u64,
        byte_len: u64,
        reader: &mut R,
    ) -> VkResult<VkTransferReceipt> {
        self.transfers
            .upload_from_reader(dst, dst_offset, byte_len, reader)
    }

    pub fn download_bytes(
        &self,
        src: &VkBuffer,
        src_offset: u64,
        out: &mut [u8],
    ) -> VkResult<VkTransferReceipt> {
        self.transfers.download_bytes(src, src_offset, out)
    }

    pub fn copy_buffer(
        &self,
        src: &VkBuffer,
        dst: &VkBuffer,
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    ) -> VkResult<VkTransferReceipt> {
        self.transfers
            .copy_buffer(src, dst, src_offset, dst_offset, size)
    }

    pub fn upload_f32_slice(
        &self,
        dst: &VkBuffer,
        dst_offset_bytes: u64,
        values: &[f32],
    ) -> VkResult<VkTransferReceipt> {
        let mut bytes = Vec::with_capacity(values.len().saturating_mul(4));
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.upload_bytes(dst, dst_offset_bytes, &bytes)
    }

    pub fn download_f32_vec(
        &self,
        src: &VkBuffer,
        src_offset_bytes: u64,
        element_count: usize,
    ) -> VkResult<(Vec<f32>, VkTransferReceipt)> {
        let byte_len = element_count
            .checked_mul(4)
            .ok_or(VkBackendError::ArithmeticOverflow {
                op: "download_f32_vec",
            })?;
        let mut bytes = vec![0u8; byte_len];
        let receipt = self.download_bytes(src, src_offset_bytes, &mut bytes)?;
        let out: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok((out, receipt))
    }

    // ---- Pipelines & Command Recording ----

    pub fn pipeline_registry(&self) -> &Arc<VkPipelineRegistry> {
        &self.pipelines
    }

    pub fn foundation_pipeline(&self, shader: FoundationShader) -> VkResult<VkComputePipeline> {
        self.pipelines.get_foundation_pipeline(shader)
    }

    pub fn dense_pipeline(&self, shader: DenseShader) -> VkResult<VkComputePipeline> {
        self.pipelines.get_dense_pipeline(shader)
    }

    pub fn attention_pipeline(&self, shader: AttentionShader) -> VkResult<VkComputePipeline> {
        self.pipelines.get_attention_pipeline(shader)
    }

    pub fn begin_batch(&self) -> VkResult<VkCommandBatch> {
        self.executor.begin_batch()
    }

    /// Record Shader A (`output[i] = input_a[i] + input_b[i]`) into `batch`.
    pub fn record_vector_add(
        &self,
        batch: &mut VkCommandBatch,
        input_a: &VkBuffer,
        input_b: &VkBuffer,
        output: &VkBuffer,
        element_count: u32,
    ) -> VkResult<()> {
        if element_count == 0 {
            return Ok(());
        }
        let byte_len = u64::from(element_count) * 4;
        input_a.validate_range("record_vector_add.a", 0, byte_len)?;
        input_b.validate_range("record_vector_add.b", 0, byte_len)?;
        output.validate_range("record_vector_add.out", 0, byte_len)?;

        let pipeline = self.foundation_pipeline(FoundationShader::VectorAddF32)?;
        let groups_x = compute_dispatch_groups_1d(
            u64::from(element_count),
            pipeline.workgroup_size()[0],
            self.core
                .info
                .capabilities
                .limits
                .max_compute_work_group_count[0],
        )?;
        let mut pc = VkPushConstants::new();
        pc.push_u32(element_count);
        let bindings = [
            VkStorageBinding::range(0, input_a.clone(), 0, byte_len),
            VkStorageBinding::range(1, input_b.clone(), 0, byte_len),
            VkStorageBinding::range(2, output.clone(), 0, byte_len),
        ];
        batch.dispatch_compute(&pipeline, &bindings, &pc, [groups_x, 1, 1])?;
        Ok(())
    }

    /// Record Shader B (`output[i] = input[i] * scale`) into `batch`.
    pub fn record_vector_scale(
        &self,
        batch: &mut VkCommandBatch,
        input: &VkBuffer,
        output: &VkBuffer,
        element_count: u32,
        scale: f32,
    ) -> VkResult<()> {
        if element_count == 0 {
            return Ok(());
        }
        let byte_len = u64::from(element_count) * 4;
        input.validate_range("record_vector_scale.in", 0, byte_len)?;
        output.validate_range("record_vector_scale.out", 0, byte_len)?;

        let pipeline = self.foundation_pipeline(FoundationShader::VectorScaleF32)?;
        let groups_x = compute_dispatch_groups_1d(
            u64::from(element_count),
            pipeline.workgroup_size()[0],
            self.core
                .info
                .capabilities
                .limits
                .max_compute_work_group_count[0],
        )?;
        let mut pc = VkPushConstants::new();
        pc.push_u32(element_count).push_f32(scale);
        let bindings = [
            VkStorageBinding::range(0, input.clone(), 0, byte_len),
            VkStorageBinding::range(1, output.clone(), 0, byte_len),
        ];
        batch.dispatch_compute(&pipeline, &bindings, &pc, [groups_x, 1, 1])?;
        Ok(())
    }

    /// Record Shader C (`dst[i] = src[i] ^ xor_mask`) into `batch`.
    pub fn record_copy_words(
        &self,
        batch: &mut VkCommandBatch,
        src: &VkBuffer,
        dst: &VkBuffer,
        word_count: u32,
        xor_mask: u32,
    ) -> VkResult<()> {
        if word_count == 0 {
            return Ok(());
        }
        let byte_len = u64::from(word_count) * 4;
        src.validate_range("record_copy_words.src", 0, byte_len)?;
        dst.validate_range("record_copy_words.dst", 0, byte_len)?;

        let pipeline = self.foundation_pipeline(FoundationShader::CopyWordsU32)?;
        let groups_x = compute_dispatch_groups_1d(
            u64::from(word_count),
            pipeline.workgroup_size()[0],
            self.core
                .info
                .capabilities
                .limits
                .max_compute_work_group_count[0],
        )?;
        let mut pc = VkPushConstants::new();
        pc.push_u32(word_count).push_u32(xor_mask);
        let bindings = [
            VkStorageBinding::range(0, src.clone(), 0, byte_len),
            VkStorageBinding::range(1, dst.clone(), 0, byte_len),
        ];
        batch.dispatch_compute(&pipeline, &bindings, &pc, [groups_x, 1, 1])?;
        Ok(())
    }

    // ---- Completion & Reclamation ----

    pub fn reclaim_completed(&self) -> VkResult<usize> {
        self.executor.reclaim_completed()
    }

    pub fn wait_all_idle(&self) -> VkResult<()> {
        self.executor.wait_all_idle()
    }

    pub fn reclaim_idle_memory(&self) {
        self.staging.clear_idle();
        self.memory.reclaim_empty_slabs();
    }

    // ---- Diagnostics & Profiling ----

    pub fn memory_stats(&self) -> VkMemoryStats {
        self.memory.stats()
    }

    pub fn command_stats(&self) -> VkCommandExecutorStats {
        self.executor.stats()
    }

    pub fn descriptor_stats(&self) -> VkDescriptorStats {
        self.descriptors.stats()
    }

    pub fn pipeline_stats(&self) -> VkPipelineStats {
        self.pipelines.stats()
    }

    pub fn staging_stats(&self) -> VkStagingStats {
        self.staging.stats()
    }

    pub fn execution_stats(&self) -> VkExecutionStats {
        let p = self.pipelines.stats();
        let c = self.executor.stats();
        let d = self.descriptors.stats();
        let s = self.staging.stats();
        self.profiler.snapshot(
            self.memory.total_allocation_time_ns(),
            self.memory.total_allocation_calls(),
            p.total_creation_ns,
            p.pipelines_created,
            p.pipeline_cache_hits,
            c.command_buffer_reuses,
            d.sets_reused,
            s.staging_allocations,
            s.staging_reuses,
        )
    }

    /// Build a structured GPU inspection report distinguishing hardware-supported,
    /// runtime-enabled, and engine-implemented capabilities.
    pub fn inspect_report(&self) -> VkDeviceInspectionReport {
        let info = &self.core.info;
        let mem = self.memory_stats();
        VkDeviceInspectionReport {
            loader_api_version: self.loader_api_version(),
            device_index: info.index,
            device_name: info.name.clone(),
            device_kind: info.kind,
            vendor_id: format!("0x{:04x}", info.vendor_id),
            device_id: format!("0x{:04x}", info.device_id),
            api_version: info.api_version,
            driver_version_raw: info.driver_version_raw,
            driver_name: info.driver_name.clone(),
            driver_info: info.driver_info.clone(),
            device_uuid: info.device_uuid_string.clone(),
            selected_compute_queue_family: self.core.queue_family_index,
            queue_families: info.queue_families.clone(),
            unified_memory_architecture: info.capabilities.unified_memory_architecture,
            has_non_coherent_host_visible_memory: info
                .capabilities
                .has_non_coherent_host_visible_memory,
            memory_heaps: info.memory_heaps.clone(),
            memory_types: info.memory_types.clone(),
            memory_budget_extension_supported: info
                .capabilities
                .hardware_supported
                .memory_budget_ext,
            configured_engine_budgets: self.config.memory_budget.clone(),
            memory_stats: mem,
            hardware_supported: info.capabilities.hardware_supported,
            runtime_enabled: self.core.enabled_features,
            engine_implemented: info.capabilities.engine_implemented,
            full_llm_inference_available: info.capabilities.engine_implemented.full_llm_inference,
            validation_layers_enabled: self.core.instance.validation_enabled,
            synchronization_validation_enabled: self.core.instance.sync_validation_enabled,
            timestamp_queries_enabled: self.core.enabled_features.timestamp_queries,
            timestamp_valid_bits: self.core.queue_timestamp_valid_bits,
            timestamp_period_ns: info.capabilities.limits.timestamp_period_ns,
        }
    }

    /// Execute the end-to-end Runtime 6A GPU self-test:
    /// `upload(a, b) -> GPU vector_add(a + b -> mid) -> GPU barrier -> GPU vector_scale(mid * scale -> out) -> download(out)`
    /// with ZERO intermediate host readback, verified against an independent CPU reference.
    pub fn run_self_test(&self, cfg: &VkSelfTestConfig) -> VkResult<VkSelfTestReport> {
        if cfg.elements == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "gpu_self_test",
                message: "element count must be positive".into(),
            });
        }
        if !cfg.scale.is_finite() {
            return Err(VkBackendError::InvalidArgument {
                op: "gpu_self_test",
                message: "scale must be finite".into(),
            });
        }
        let byte_len =
            u64::from(cfg.elements)
                .checked_mul(4)
                .ok_or(VkBackendError::ArithmeticOverflow {
                    op: "gpu_self_test",
                })?;

        let wall_start = Instant::now();
        let pre_exec = self.execution_stats();
        let pre_val_errors = self.validation_error_count();

        // Deterministic finite FP32 inputs covering 0, +/- normals, mixed signs, small/large values.
        let (input_a, input_b) = generate_deterministic_self_test_inputs(cfg.elements as usize);

        // Allocate device-local buffers (inputs, intermediate kept strictly on GPU, final output).
        let buf_a = self.create_device_local_buffer(byte_len)?;
        let buf_b = self.create_device_local_buffer(byte_len)?;
        let buf_mid = self.create_device_local_buffer(byte_len)?;
        let buf_out = self.create_device_local_buffer(byte_len)?;

        // Upload only input_a and input_b.
        let up_a = self.upload_f32_slice(&buf_a, 0, &input_a)?;
        let up_b = self.upload_f32_slice(&buf_b, 0, &input_b)?;

        // Record chained compute (add -> barrier -> scale) in ONE submission, keeping `buf_mid`
        // strictly device-resident with ZERO intermediate CPU readback!
        let mut batch = self.begin_batch()?;
        self.record_vector_add(&mut batch, &buf_a, &buf_b, &buf_mid, cfg.elements)?;
        batch.buffer_barrier(&buf_mid, 0, byte_len, VkBarrierKind::ComputeToCompute)?;
        self.record_vector_scale(&mut batch, &buf_mid, &buf_out, cfg.elements, cfg.scale)?;
        batch.buffer_barrier(&buf_out, 0, byte_len, VkBarrierKind::ComputeToReadback)?;
        let sub = batch.submit()?;
        let compute_timing = sub.wait()?;

        // Read back ONLY final output buffer `buf_out`.
        let (gpu_output, down_out) = self.download_f32_vec(&buf_out, 0, cfg.elements as usize)?;

        // Snapshot peak memory while buffers are still alive, then release all temporary buffers.
        let peak_mem_during_run = self.memory_stats();
        drop(buf_a);
        drop(buf_b);
        drop(buf_mid);
        drop(buf_out);
        let _ = self.reclaim_completed()?;
        let post_mem = self.memory_stats();
        let post_staging = self.staging_stats();
        let post_exec = self.execution_stats();
        let total_wall_ns = wall_start.elapsed().as_nanos().min(u64::MAX as u128) as u64;

        // Independent CPU reference: expected[i] = (a[i] + b[i]) * scale
        let numerical =
            verify_chained_add_scale_reference(&input_a, &input_b, cfg.scale, &gpu_output);

        let uploaded_bytes_delta = post_exec
            .uploaded_bytes
            .saturating_sub(pre_exec.uploaded_bytes);
        let downloaded_bytes_delta = post_exec
            .downloaded_bytes
            .saturating_sub(pre_exec.downloaded_bytes);
        let expected_upload_bytes = byte_len * 2;
        let expected_download_bytes = byte_len;
        let no_intermediate_readback_proven = uploaded_bytes_delta == expected_upload_bytes
            && downloaded_bytes_delta == expected_download_bytes;

        let new_val_errors = self.validation_error_count().saturating_sub(pre_val_errors);
        let passed = numerical.non_finite_count == 0
            && numerical.max_abs_error <= cfg.max_abs_tolerance
            && no_intermediate_readback_proven
            && new_val_errors == 0;

        let report = VkSelfTestReport {
            passed,
            device_index: self.core.info.index,
            device_name: self.core.info.name.clone(),
            device_kind: self.core.info.kind,
            api_version: self.core.info.api_version,
            driver_info: self.core.info.driver_info.clone(),
            elements: cfg.elements,
            scale: cfg.scale,
            uploaded_bytes: uploaded_bytes_delta,
            downloaded_bytes: downloaded_bytes_delta,
            no_intermediate_readback_proven,
            upload_wall_ns: up_a.wall_duration_ns.saturating_add(up_b.wall_duration_ns),
            compute_recording_ns: compute_timing.command_recording_ns,
            compute_submission_ns: compute_timing.queue_submission_ns,
            compute_wait_ns: compute_timing.completion_wait_ns,
            compute_gpu_ns: compute_timing.gpu_execution_ns,
            download_wall_ns: down_out.wall_duration_ns,
            total_wall_ns,
            dispatches_executed: compute_timing.dispatches,
            barriers_executed: compute_timing.barriers,
            numerical,
            shaders_used: vec![
                FoundationShader::VectorAddF32.artifact_info(),
                FoundationShader::VectorScaleF32.artifact_info(),
            ],
            validation_enabled: self.core.instance.validation_enabled,
            validation_errors: new_val_errors,
            validation_warnings: self.validation_warning_count(),
            peak_live_allocation_bytes: peak_mem_during_run.peak_live_allocation_bytes,
            post_device_local_bytes: post_mem.device_local_bytes,
            post_reusable_staging_bytes: post_staging.pooled_bytes,
            post_live_allocation_bytes: post_mem.live_allocation_bytes,
            post_in_flight_bytes: post_mem.in_flight_bytes,
            post_deferred_release_bytes: post_mem.deferred_release_bytes,
            memory_stats_post: post_mem,
            execution_stats_post: post_exec,
        };

        if !passed {
            if new_val_errors > 0 {
                self.check_validation_errors()?;
            }
            return Err(VkBackendError::InternalState(format!(
                "GPU self-test failed: max_abs_err={}, non_finite={}, no_intermediate_readback={}",
                report.numerical.max_abs_error,
                report.numerical.non_finite_count,
                report.no_intermediate_readback_proven
            )));
        }
        Ok(report)
    }
}

impl Drop for VkDeviceContext {
    fn drop(&mut self) {
        if !self.core.is_device_lost() {
            let _ = self.executor.wait_all_idle();
        }
        self.staging.clear_idle();
        self.pipelines.clear_cache();
        self.memory.reclaim_empty_slabs();
    }
}

/// Configuration for [`VkDeviceContext::run_self_test`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VkSelfTestConfig {
    pub elements: u32,
    pub scale: f32,
    pub max_abs_tolerance: f32,
}

impl Default for VkSelfTestConfig {
    fn default() -> Self {
        Self {
            elements: 65_536,
            scale: 1.5,
            max_abs_tolerance: 1e-5,
        }
    }
}

/// Numerical verification summary comparing GPU output against independent CPU FP32 reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VkNumericalComparison {
    pub tested_elements: usize,
    pub exact_match_count: usize,
    pub non_finite_count: usize,
    pub max_abs_error: f32,
    pub max_rel_error: f32,
}

/// Full structured report returned by `engine gpu inspect`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VkDeviceInspectionReport {
    pub loader_api_version: VkApiVersion,
    pub device_index: usize,
    pub device_name: String,
    pub device_kind: VkDeviceKind,
    pub vendor_id: String,
    pub device_id: String,
    pub api_version: VkApiVersion,
    pub driver_version_raw: u32,
    pub driver_name: Option<String>,
    pub driver_info: Option<String>,
    pub device_uuid: Option<String>,
    pub selected_compute_queue_family: u32,
    pub queue_families: Vec<VkQueueFamilyInfo>,
    pub unified_memory_architecture: bool,
    pub has_non_coherent_host_visible_memory: bool,
    pub memory_heaps: Vec<VkMemoryHeapInfo>,
    pub memory_types: Vec<VkMemoryTypeInfo>,
    pub memory_budget_extension_supported: bool,
    pub configured_engine_budgets: VkMemoryBudgetConfig,
    pub memory_stats: VkMemoryStats,
    pub hardware_supported: VkOptionalHardwareFeatures,
    pub runtime_enabled: VkEnabledRuntimeFeatures,
    pub engine_implemented: VkImplementedCapabilities,
    pub full_llm_inference_available: bool,
    pub validation_layers_enabled: bool,
    pub synchronization_validation_enabled: bool,
    pub timestamp_queries_enabled: bool,
    pub timestamp_valid_bits: u32,
    pub timestamp_period_ns: f32,
}

/// Full structured report returned by `engine gpu self-test`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VkSelfTestReport {
    pub passed: bool,
    pub device_index: usize,
    pub device_name: String,
    pub device_kind: VkDeviceKind,
    pub api_version: VkApiVersion,
    pub driver_info: Option<String>,
    pub elements: u32,
    pub scale: f32,
    pub uploaded_bytes: u64,
    pub downloaded_bytes: u64,
    pub no_intermediate_readback_proven: bool,
    pub upload_wall_ns: u64,
    pub compute_recording_ns: u64,
    pub compute_submission_ns: u64,
    pub compute_wait_ns: u64,
    pub compute_gpu_ns: Option<u64>,
    pub download_wall_ns: u64,
    pub total_wall_ns: u64,
    pub dispatches_executed: u64,
    pub barriers_executed: u64,
    pub numerical: VkNumericalComparison,
    pub shaders_used: Vec<ShaderArtifactInfo>,
    pub validation_enabled: bool,
    pub validation_errors: usize,
    pub validation_warnings: usize,
    pub peak_live_allocation_bytes: u64,
    pub post_device_local_bytes: u64,
    pub post_reusable_staging_bytes: u64,
    pub post_live_allocation_bytes: u64,
    pub post_in_flight_bytes: u64,
    pub post_deferred_release_bytes: u64,
    pub memory_stats_post: VkMemoryStats,
    pub execution_stats_post: VkExecutionStats,
}

/// Generate deterministic finite FP32 inputs covering edge categories (zero, positive,
/// negative, mixed signs, small normal, large finite without overflow, pseudo-random).
pub fn generate_deterministic_self_test_inputs(count: usize) -> (Vec<f32>, Vec<f32>) {
    let mut a = Vec::with_capacity(count);
    let mut b = Vec::with_capacity(count);
    let seed_cases: [(f32, f32); 12] = [
        (0.0, 0.0),
        (1.0, 2.0),
        (-3.5, 1.5),
        (-4.25, -2.75),
        (1e-6, 2e-6),
        (-1e-6, 3e-6),
        (1024.0, 2048.0),
        (-65536.0, 32768.0),
        (1e12, -5e11),
        (0.125, 0.375),
        (std::f32::consts::PI, -std::f32::consts::E),
        (123.456, 789.012),
    ];

    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for i in 0..count {
        if i < seed_cases.len() {
            a.push(seed_cases[i].0);
            b.push(seed_cases[i].1);
        } else {
            // SplitMix64 deterministic generator into bounded finite [-64.0, +64.0].
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let lo = (z & 0xFFFF_FFFF) as u32;
            let hi = (z >> 32) as u32;
            let fa = ((lo as f32) / (u32::MAX as f32)) * 128.0 - 64.0;
            let fb = ((hi as f32) / (u32::MAX as f32)) * 128.0 - 64.0;
            a.push(fa);
            b.push(fb);
        }
    }
    (a, b)
}

/// Independent CPU FP32 reference check for `(a[i] + b[i]) * scale`.
pub fn verify_chained_add_scale_reference(
    input_a: &[f32],
    input_b: &[f32],
    scale: f32,
    gpu_output: &[f32],
) -> VkNumericalComparison {
    assert_eq!(input_a.len(), input_b.len());
    assert_eq!(input_a.len(), gpu_output.len());

    let mut exact_match_count = 0usize;
    let mut non_finite_count = 0usize;
    let mut max_abs_error = 0.0f32;
    let mut max_rel_error = 0.0f32;

    for i in 0..input_a.len() {
        let expected = (input_a[i] + input_b[i]) * scale;
        let actual = gpu_output[i];
        if !actual.is_finite() {
            non_finite_count += 1;
            continue;
        }
        if actual.to_bits() == expected.to_bits() {
            exact_match_count += 1;
        }
        let abs_err = (actual - expected).abs();
        if abs_err > max_abs_error {
            max_abs_error = abs_err;
        }
        let denom = expected.abs();
        if denom > 1e-6 {
            let rel = abs_err / denom;
            if rel > max_rel_error {
                max_rel_error = rel;
            }
        }
    }

    VkNumericalComparison {
        tested_elements: input_a.len(),
        exact_match_count,
        non_finite_count,
        max_abs_error,
        max_rel_error,
    }
}
