//! Compute pipeline creation, bounded in-memory pipeline registry, push constant
//! serialization, and checked dispatch geometry helpers.

use crate::descriptor::VkDescriptorManager;
use crate::device::{VkDeviceCore, VkDeviceId};
use crate::error::{VkBackendError, VkResult};
use crate::shader::{AttentionShader, DenseShader, FoundationShader, VkShaderModule};
use ash::vk;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::CString;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Safe, validated little-endian push constant byte buffer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkPushConstants {
    bytes: Vec<u8>,
}

impl VkPushConstants {
    pub fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    pub fn push_u32(&mut self, value: u32) -> &mut Self {
        self.bytes.extend_from_slice(&value.to_le_bytes());
        self
    }

    pub fn push_f32(&mut self, value: f32) -> &mut Self {
        self.bytes.extend_from_slice(&value.to_le_bytes());
        self
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// Validate push constant payload length and 4-byte alignment against pipeline
/// expectation and device `maxPushConstantsSize`.
pub fn validate_push_constants(
    bytes: &[u8],
    expected_bytes: u32,
    device_max_push_constants_size: u32,
) -> VkResult<()> {
    if bytes.len() % 4 != 0 {
        return Err(VkBackendError::InvalidArgument {
            op: "push_constants",
            message: format!(
                "push constant byte length {} is not 4-byte aligned",
                bytes.len()
            ),
        });
    }
    if expected_bytes > device_max_push_constants_size {
        return Err(VkBackendError::InvalidArgument {
            op: "push_constants",
            message: format!(
                "pipeline push constant size ({expected_bytes}) exceeds device maxPushConstantsSize ({device_max_push_constants_size})"
            ),
        });
    }
    if bytes.len() != expected_bytes as usize {
        return Err(VkBackendError::InvalidArgument {
            op: "push_constants",
            message: format!(
                "push constant length mismatch: expected {expected_bytes} bytes, got {}",
                bytes.len()
            ),
        });
    }
    Ok(())
}

/// Checked 1D compute workgroup dispatch count calculation (`ceil(elements / local_size_x)`).
///
/// - Returns `Ok(0)` when `element_count == 0` (caller skips empty dispatch cleanly).
/// - Rejects `local_size_x == 0`, arithmetic overflow, and counts exceeding `max_workgroup_count_x`.
pub fn compute_dispatch_groups_1d(
    element_count: u64,
    local_size_x: u32,
    max_workgroup_count_x: u32,
) -> VkResult<u32> {
    if local_size_x == 0 {
        return Err(VkBackendError::InvalidArgument {
            op: "dispatch_geometry",
            message: "workgroup local_size_x must be positive".into(),
        });
    }
    if element_count == 0 {
        return Ok(0);
    }
    let ls = u64::from(local_size_x);
    let groups_u64 = element_count.div_ceil(ls);
    let groups = u32::try_from(groups_u64).map_err(|_| VkBackendError::ArithmeticOverflow {
        op: "dispatch_geometry",
    })?;
    if groups > max_workgroup_count_x {
        return Err(VkBackendError::InvalidArgument {
            op: "dispatch_geometry",
            message: format!(
                "required 1D dispatch workgroups ({groups}) for {element_count} elements (local_size_x={local_size_x}) exceeds device maxComputeWorkGroupCount[0] ({max_workgroup_count_x})"
            ),
        });
    }
    Ok(groups)
}

/// Checked 2D workgroup grid calculation splitting `total_workgroups` across `(grid_x, grid_y, 1)`
/// so large dispatches (e.g., 150K vocabulary output rows on devices with `maxComputeWorkGroupCount[0] = 65536`)
/// stay strictly within device dispatch limits without silent truncation.
///
/// Returns `Ok([0, 0, 0])` when `total_workgroups == 0`.
pub fn compute_dispatch_grid_2d(total_workgroups: u64, max_counts: [u32; 3]) -> VkResult<[u32; 3]> {
    if total_workgroups == 0 {
        return Ok([0, 0, 0]);
    }
    let max_x = u64::from(max_counts[0]);
    let max_y = u64::from(max_counts[1]);
    if max_x == 0 || max_y == 0 {
        return Err(VkBackendError::InvalidArgument {
            op: "dispatch_geometry_2d",
            message: format!("invalid device maxComputeWorkGroupCount: {max_counts:?}"),
        });
    }
    // Cap X at min(max_x, 65535) when wrapping into Y so grid_x * grid_y fits cleanly in u32.
    let (gx, gy) = if total_workgroups <= max_x && total_workgroups <= u64::from(u32::MAX) {
        (total_workgroups as u32, 1u32)
    } else {
        let cap_x = max_x.min(65_535);
        let gy_u64 = total_workgroups.div_ceil(cap_x);
        if gy_u64 > max_y {
            return Err(VkBackendError::InvalidArgument {
                op: "dispatch_geometry_2d",
                message: format!(
                    "required 2D dispatch workgroups ({total_workgroups}) exceed device 2D limit ({cap_x} x {max_y})"
                ),
            });
        }
        let gx = cap_x as u32;
        let gy = u32::try_from(gy_u64).map_err(|_| VkBackendError::ArithmeticOverflow {
            op: "dispatch_geometry_2d",
        })?;
        // Verify shader `gl_WorkGroupID.y * grid_x + gl_WorkGroupID.x` cannot overflow u32.
        let _ = gx
            .checked_mul(gy)
            .ok_or(VkBackendError::ArithmeticOverflow {
                op: "dispatch_geometry_2d",
            })?;
        (gx, gy)
    };
    validate_dispatch_groups([gx, gy, 1], max_counts)?;
    Ok([gx, gy, 1])
}

/// Validate 3D compute dispatch dimensions against `maxComputeWorkGroupCount`.
pub fn validate_dispatch_groups(groups: [u32; 3], max_counts: [u32; 3]) -> VkResult<()> {
    for (axis, (&g, &limit)) in groups.iter().zip(max_counts.iter()).enumerate() {
        if g == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "dispatch_geometry",
                message: format!("dispatch group dimension axis {axis} must be > 0"),
            });
        }
        if g > limit {
            return Err(VkBackendError::InvalidArgument {
                op: "dispatch_geometry",
                message: format!(
                    "dispatch group dimension axis {axis} ({g}) exceeds device limit ({limit})"
                ),
            });
        }
    }
    Ok(())
}

/// Validate workgroup local dimensions against device `maxComputeWorkGroupSize` and
/// `maxComputeWorkGroupInvocations`.
pub fn validate_workgroup_size(
    local_size: [u32; 3],
    max_size: [u32; 3],
    max_invocations: u32,
) -> VkResult<()> {
    for (axis, (&l, &limit)) in local_size.iter().zip(max_size.iter()).enumerate() {
        if l == 0 || l > limit {
            return Err(VkBackendError::InvalidArgument {
                op: "workgroup_size",
                message: format!("workgroup local_size[{axis}] ({l}) must be in 1..={limit}"),
            });
        }
    }
    let total = local_size[0]
        .checked_mul(local_size[1])
        .and_then(|v| v.checked_mul(local_size[2]))
        .ok_or(VkBackendError::ArithmeticOverflow {
            op: "workgroup_size",
        })?;
    if total > max_invocations {
        return Err(VkBackendError::InvalidArgument {
            op: "workgroup_size",
            message: format!(
                "workgroup invocations ({total}) exceed device maxComputeWorkGroupInvocations ({max_invocations})"
            ),
        });
    }
    Ok(())
}

/// Descriptor of a compute pipeline layout (set 0 storage buffers + push constants).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VkComputePipelineDesc {
    pub name: String,
    pub entry_point: String,
    pub storage_buffer_count: u32,
    pub push_constant_bytes: u32,
    pub workgroup_size: [u32; 3],
}

pub(crate) struct VkComputePipelineInner {
    pub(crate) core: Arc<VkDeviceCore>,
    /// Keeps canonical `descriptor_set_layout` alive for the pipeline's full lifetime.
    pub(crate) _descriptors: Arc<VkDescriptorManager>,
    pub(crate) desc: VkComputePipelineDesc,
    pub(crate) descriptor_set_layout: vk::DescriptorSetLayout,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) creation_duration_ns: u64,
}

impl Drop for VkComputePipelineInner {
    fn drop(&mut self) {
        // SAFETY:
        // - Ordering: destroy `vk::Pipeline`, then `vk::PipelineLayout`, strictly
        //   before `Arc<VkDescriptorManager>` (which owns `descriptor_set_layout`)
        //   and `Arc<VkDeviceCore>` drop.
        // - In-flight safety: `VkSubmission` retains a `VkComputePipeline` clone
        //   until completion, so this `Drop` cannot run while GPU work executes it.
        #[allow(unsafe_code)]
        unsafe {
            self.core.device.destroy_pipeline(self.pipeline, None);
            self.core
                .device
                .destroy_pipeline_layout(self.pipeline_layout, None);
        }
    }
}

/// Safe RAII handle to a compiled Vulkan compute pipeline.
///
/// Cloning is `O(1)` via `Arc` without recreating the pipeline.
#[derive(Clone)]
pub struct VkComputePipeline {
    pub(crate) inner: Arc<VkComputePipelineInner>,
}

impl VkComputePipeline {
    #[inline]
    pub fn device_id(&self) -> VkDeviceId {
        self.inner.core.device_id
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.inner.desc.name
    }

    #[inline]
    pub fn storage_buffer_count(&self) -> u32 {
        self.inner.desc.storage_buffer_count
    }

    #[inline]
    pub fn push_constant_bytes(&self) -> u32 {
        self.inner.desc.push_constant_bytes
    }

    #[inline]
    pub fn workgroup_size(&self) -> [u32; 3] {
        self.inner.desc.workgroup_size
    }

    #[inline]
    pub fn creation_duration_ns(&self) -> u64 {
        self.inner.creation_duration_ns
    }

    /// Returns `true` if two handles reference the exact same underlying pipeline.
    #[inline]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

/// Telemetry snapshot for the bounded in-memory compute pipeline registry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkPipelineStats {
    pub cached_pipelines: usize,
    pub pipelines_created: u64,
    pub pipeline_cache_hits: u64,
    pub total_creation_ns: u64,
    pub max_cached_pipelines: usize,
}

struct RegistryInner {
    cache: HashMap<String, VkComputePipeline>,
    pipelines_created: u64,
    pipeline_cache_hits: u64,
    total_creation_ns: u64,
    max_cached: usize,
}

/// Bounded in-memory compute pipeline registry preventing redundant pipeline
/// recreation across repeated dispatches.
pub struct VkPipelineRegistry {
    core: Arc<VkDeviceCore>,
    descriptors: Arc<VkDescriptorManager>,
    inner: Mutex<RegistryInner>,
}

impl VkPipelineRegistry {
    pub(crate) fn new(
        core: Arc<VkDeviceCore>,
        descriptors: Arc<VkDescriptorManager>,
        max_cached: usize,
    ) -> Self {
        Self {
            core,
            descriptors,
            inner: Mutex::new(RegistryInner {
                cache: HashMap::new(),
                pipelines_created: 0,
                pipeline_cache_hits: 0,
                total_creation_ns: 0,
                max_cached: max_cached.max(1),
            }),
        }
    }

    pub fn stats(&self) -> VkPipelineStats {
        let guard = self.inner.lock().expect("pipeline registry mutex poisoned");
        VkPipelineStats {
            cached_pipelines: guard.cache.len(),
            pipelines_created: guard.pipelines_created,
            pipeline_cache_hits: guard.pipeline_cache_hits,
            total_creation_ns: guard.total_creation_ns,
            max_cached_pipelines: guard.max_cached,
        }
    }

    /// Get or lazily create one of the embedded Runtime 6A foundation compute pipelines.
    pub fn get_foundation_pipeline(&self, shader: FoundationShader) -> VkResult<VkComputePipeline> {
        let key = format!("foundation::{}", shader.name());
        if let Some(existing) = self.lookup_cached(&key) {
            return Ok(existing);
        }
        let desc = VkComputePipelineDesc {
            name: key.clone(),
            entry_point: "main".into(),
            storage_buffer_count: shader.storage_buffer_count(),
            push_constant_bytes: shader.push_constant_bytes(),
            workgroup_size: shader.workgroup_size(),
        };
        let pipeline = self.create_uncached(&desc, shader.spv_bytes())?;
        self.insert_cached(key, pipeline.clone());
        Ok(pipeline)
    }

    /// Get or lazily create one of the embedded Runtime 6B dense compute pipelines,
    /// enforcing explicit capability gating for optional subgroup-assisted shaders.
    pub fn get_dense_pipeline(&self, shader: DenseShader) -> VkResult<VkComputePipeline> {
        if shader.requires_subgroup_arithmetic()
            && !self.core.enabled_features.subgroup_arithmetic_compute
        {
            return Err(VkBackendError::UnsupportedFeature {
                feature: "subgroup_arithmetic_compute".into(),
                reason: format!(
                    "shader {:?} requires enabled compute subgroup arithmetic (subgroup_size==32), which is not active on this device context",
                    shader.name()
                ),
            });
        }
        let key = format!("dense::{}", shader.name());
        if let Some(existing) = self.lookup_cached(&key) {
            return Ok(existing);
        }
        let desc = VkComputePipelineDesc {
            name: key.clone(),
            entry_point: "main".into(),
            storage_buffer_count: shader.storage_buffer_count(),
            push_constant_bytes: shader.push_constant_bytes(),
            workgroup_size: shader.workgroup_size(),
        };
        let pipeline = self.create_uncached(&desc, shader.spv_bytes())?;
        self.insert_cached(key, pipeline.clone());
        Ok(pipeline)
    }

    /// Get or lazily create one of the embedded Runtime 6C portable attention / KV cache pipelines.
    pub fn get_attention_pipeline(&self, shader: AttentionShader) -> VkResult<VkComputePipeline> {
        let shared_limit = self
            .core
            .info
            .capabilities
            .limits
            .max_compute_shared_memory_size;
        if shader.shared_memory_bytes() > shared_limit {
            return Err(VkBackendError::UnsupportedFeature {
                feature: "compute_shared_memory".into(),
                reason: format!(
                    "attention shader {:?} requires {} B shared memory, exceeding device maxComputeSharedMemorySize ({} B)",
                    shader.name(),
                    shader.shared_memory_bytes(),
                    shared_limit
                ),
            });
        }
        let key = format!("attn::{}", shader.name());
        if let Some(existing) = self.lookup_cached(&key) {
            return Ok(existing);
        }
        let desc = VkComputePipelineDesc {
            name: key.clone(),
            entry_point: "main".into(),
            storage_buffer_count: shader.storage_buffer_count(),
            push_constant_bytes: shader.push_constant_bytes(),
            workgroup_size: shader.workgroup_size(),
        };
        let pipeline = self.create_uncached(&desc, shader.spv_bytes())?;
        self.insert_cached(key, pipeline.clone());
        Ok(pipeline)
    }

    /// Create an uncached compute pipeline directly from validated SPIR-V bytes
    /// (also useful for benchmarking pipeline creation overhead or custom shaders).
    pub fn create_uncached(
        &self,
        desc: &VkComputePipelineDesc,
        spirv_bytes: &[u8],
    ) -> VkResult<VkComputePipeline> {
        self.core.ensure_usable("create_compute_pipeline")?;
        let limits = &self.core.info.capabilities.limits;
        validate_workgroup_size(
            desc.workgroup_size,
            limits.max_compute_work_group_size,
            limits.max_compute_work_group_invocations,
        )?;
        if desc.push_constant_bytes % 4 != 0
            || desc.push_constant_bytes > limits.max_push_constants_size
        {
            return Err(VkBackendError::InvalidArgument {
                op: "create_compute_pipeline",
                message: format!(
                    "invalid push_constant_bytes {} (must be 4-byte aligned and <= {})",
                    desc.push_constant_bytes, limits.max_push_constants_size
                ),
            });
        }
        if desc.storage_buffer_count > limits.max_per_stage_descriptor_storage_buffers {
            return Err(VkBackendError::InvalidArgument {
                op: "create_compute_pipeline",
                message: format!(
                    "storage_buffer_count ({}) exceeds device limit ({})",
                    desc.storage_buffer_count, limits.max_per_stage_descriptor_storage_buffers
                ),
            });
        }

        let entry_c = CString::new(desc.entry_point.as_str()).map_err(|_| {
            VkBackendError::InvalidArgument {
                op: "create_compute_pipeline",
                message: "entry point name contains interior NUL byte".into(),
            }
        })?;

        let start = Instant::now();
        let shader_module = VkShaderModule::from_spirv_bytes(Arc::clone(&self.core), spirv_bytes)?;

        // 1. Canonical descriptor set layout owned by `VkDescriptorManager` (set 0, bindings 0..storage_buffer_count).
        let descriptor_set_layout = self
            .descriptors
            .get_or_create_layout(desc.storage_buffer_count)?;

        // 2. Pipeline layout (+ optional push constants).
        let set_layouts = [descriptor_set_layout];
        let pc_ranges = if desc.push_constant_bytes > 0 {
            vec![vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(desc.push_constant_bytes)]
        } else {
            Vec::new()
        };
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&pc_ranges);
        // SAFETY: `self.core.device` and `descriptor_set_layout` (owned by `self.descriptors`) are valid.
        #[allow(unsafe_code)]
        let pipeline_layout = unsafe { self.core.device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| self.map_pipeline_err("create_pipeline_layout", e))?;

        // 3. Compute pipeline creation.
        let stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module.raw())
            .name(&entry_c);
        let cp_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(pipeline_layout);

        // SAFETY: `self.core.device`, `shader_module`, and `pipeline_layout` are valid.
        // Partial cleanup: destroy `pipeline_layout` on failure (`descriptor_set_layout` stays owned by `self.descriptors`).
        #[allow(unsafe_code)]
        let pipeline = match unsafe {
            self.core
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None)
        } {
            Ok(mut pipelines) => {
                pipelines
                    .pop()
                    .ok_or_else(|| VkBackendError::PipelineCreationFailed {
                        code: -1,
                        message: "vkCreateComputePipelines returned empty vector".into(),
                    })?
            }
            Err((_, e)) => {
                // SAFETY: `pipeline_layout` was just created and never submitted.
                #[allow(unsafe_code)]
                unsafe {
                    self.core
                        .device
                        .destroy_pipeline_layout(pipeline_layout, None);
                }
                return Err(self.map_pipeline_err("create_compute_pipelines", e));
            }
        };

        // `shader_module` drops safely here after pipeline compilation completes.
        drop(shader_module);
        let creation_duration_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;

        if let Ok(mut guard) = self.inner.lock() {
            guard.pipelines_created += 1;
            guard.total_creation_ns = guard.total_creation_ns.saturating_add(creation_duration_ns);
        }

        Ok(VkComputePipeline {
            inner: Arc::new(VkComputePipelineInner {
                core: Arc::clone(&self.core),
                _descriptors: Arc::clone(&self.descriptors),
                desc: desc.clone(),
                descriptor_set_layout,
                pipeline_layout,
                pipeline,
                creation_duration_ns,
            }),
        })
    }

    pub fn clear_cache(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.cache.clear();
        }
    }

    fn lookup_cached(&self, key: &str) -> Option<VkComputePipeline> {
        let mut guard = self.inner.lock().ok()?;
        let found = guard.cache.get(key).cloned();
        if found.is_some() {
            guard.pipeline_cache_hits += 1;
        }
        found
    }

    fn insert_cached(&self, key: String, pipeline: VkComputePipeline) {
        if let Ok(mut guard) = self.inner.lock() {
            if guard.cache.len() >= guard.max_cached && !guard.cache.contains_key(&key) {
                if let Some(evict_key) = guard.cache.keys().next().cloned() {
                    guard.cache.remove(&evict_key);
                }
            }
            guard.cache.insert(key, pipeline);
        }
    }

    fn map_pipeline_err(&self, op: &'static str, err: vk::Result) -> VkBackendError {
        if err == vk::Result::ERROR_DEVICE_LOST {
            self.core.mark_device_lost();
            VkBackendError::DeviceLost {
                op,
                message: format!("device lost during {op}"),
            }
        } else {
            VkBackendError::PipelineCreationFailed {
                code: err.as_raw(),
                message: format!("{op} failed: {err:?}"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_geometry_handles_odd_counts_boundaries_and_overflow() {
        assert_eq!(compute_dispatch_groups_1d(0, 256, 65535).unwrap(), 0);
        assert_eq!(compute_dispatch_groups_1d(1, 256, 65535).unwrap(), 1);
        assert_eq!(compute_dispatch_groups_1d(255, 256, 65535).unwrap(), 1);
        assert_eq!(compute_dispatch_groups_1d(256, 256, 65535).unwrap(), 1);
        assert_eq!(compute_dispatch_groups_1d(257, 256, 65535).unwrap(), 2);
        assert_eq!(
            compute_dispatch_groups_1d(1_048_576, 256, 65535).unwrap(),
            4096
        );
        assert_eq!(
            compute_dispatch_groups_1d(1_000_003, 256, 65535).unwrap(),
            3907
        );
        // Zero local size rejected.
        assert!(matches!(
            compute_dispatch_groups_1d(10, 0, 65535),
            Err(VkBackendError::InvalidArgument { .. })
        ));
        // Exceeding device workgroup count rejected.
        assert!(matches!(
            compute_dispatch_groups_1d(256 * 65536, 256, 65535),
            Err(VkBackendError::InvalidArgument { .. })
        ));
        // u32 overflow rejected.
        assert!(matches!(
            compute_dispatch_groups_1d(u64::MAX, 256, u32::MAX),
            Err(VkBackendError::ArithmeticOverflow { .. })
        ));
    }

    #[test]
    fn push_constant_serialization_and_validation() {
        let mut pc = VkPushConstants::new();
        pc.push_u32(1024).push_f32(2.5);
        assert_eq!(pc.len(), 8);
        assert!(validate_push_constants(pc.as_bytes(), 8, 128).is_ok());
        assert!(validate_push_constants(pc.as_bytes(), 4, 128).is_err());
        assert!(validate_push_constants(&[1, 2, 3], 3, 128).is_err());
        assert!(validate_push_constants(pc.as_bytes(), 8, 4).is_err());
    }
}
