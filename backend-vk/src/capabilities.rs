//! Vulkan device capability registry, feature admission, and deterministic device selection.
//!
//! Pure safe Rust (`0` unsafe blocks): cleanly separates:
//! 1. **Hardware supported** (queried from the physical device without name inference)
//! 2. **Runtime enabled** (actually enabled at `vkCreateDevice`)
//! 3. **Engine implemented** (compute kernels/operators actually implemented in this milestone)
//! 4. **Hardware qualified** (empirically verified status, never inferred from hardware flags)

use crate::config::{VkBackendConfig, VkDeviceSelector};
use crate::error::{VkBackendError, VkResult};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Minimum Vulkan API version required by the portable Runtime 6A baseline (1.2.0).
pub const MIN_REQUIRED_VULKAN_API: VkApiVersion = VkApiVersion::new(1, 2, 0);

/// Minimum workgroup size required by the Runtime 6A foundation compute shaders (`local_size_x = 256`).
pub const FOUNDATION_WORKGROUP_SIZE_X: u32 = 256;

/// Minimum push constant capacity required by the Runtime 6A foundation compute shaders.
pub const FOUNDATION_MIN_PUSH_CONSTANT_BYTES: u32 = 16;

/// Structured Vulkan API version (`major.minor.patch`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct VkApiVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl VkApiVersion {
    pub const fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }

    pub const fn from_raw(raw: u32) -> Self {
        Self {
            major: ash::vk::api_version_major(raw),
            minor: ash::vk::api_version_minor(raw),
            patch: ash::vk::api_version_patch(raw),
        }
    }

    pub const fn to_raw(self) -> u32 {
        ash::vk::make_api_version(0, self.major, self.minor, self.patch)
    }

    pub const fn meets(self, required: Self) -> bool {
        if self.major != required.major {
            self.major > required.major
        } else if self.minor != required.minor {
            self.minor > required.minor
        } else {
            self.patch >= required.patch
        }
    }
}

impl fmt::Display for VkApiVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Classification of a Vulkan physical device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VkDeviceKind {
    DiscreteGpu,
    IntegratedGpu,
    VirtualGpu,
    SoftwareCpu,
    Other,
}

impl VkDeviceKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DiscreteGpu => "discrete_gpu",
            Self::IntegratedGpu => "integrated_gpu",
            Self::VirtualGpu => "virtual_gpu",
            Self::SoftwareCpu => "software_cpu",
            Self::Other => "other",
        }
    }

    pub const fn is_software(self) -> bool {
        matches!(self, Self::SoftwareCpu)
    }

    pub const fn is_physical_gpu(self) -> bool {
        matches!(self, Self::DiscreteGpu | Self::IntegratedGpu)
    }

    pub(crate) fn from_vk(ty: ash::vk::PhysicalDeviceType) -> Self {
        match ty {
            ash::vk::PhysicalDeviceType::DISCRETE_GPU => Self::DiscreteGpu,
            ash::vk::PhysicalDeviceType::INTEGRATED_GPU => Self::IntegratedGpu,
            ash::vk::PhysicalDeviceType::VIRTUAL_GPU => Self::VirtualGpu,
            ash::vk::PhysicalDeviceType::CPU => Self::SoftwareCpu,
            _ => Self::Other,
        }
    }

    /// Priority rank for deterministic `VkDeviceSelector::Auto` selection (lower is preferred).
    const fn auto_priority(self) -> u8 {
        match self {
            Self::DiscreteGpu => 0,
            Self::IntegratedGpu => 1,
            Self::VirtualGpu => 2,
            Self::Other => 3,
            Self::SoftwareCpu => 4,
        }
    }
}

impl fmt::Display for VkDeviceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Optional PCI bus topology exposed via `VK_EXT_pci_bus_info`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkPciBusInfo {
    pub domain: u32,
    pub bus: u32,
    pub device: u32,
    pub function: u32,
}

/// Queue family properties enumerated from a physical device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkQueueFamilyInfo {
    pub index: u32,
    pub queue_count: u32,
    pub graphics: bool,
    pub compute: bool,
    pub transfer: bool,
    pub sparse_binding: bool,
    pub timestamp_valid_bits: u32,
}

impl VkQueueFamilyInfo {
    /// Per Vulkan 1.2 section 4.1, any queue family supporting `COMPUTE` or `GRAPHICS`
    /// implicitly supports `TRANSFER` operations even if `VK_QUEUE_TRANSFER_BIT` is not set.
    pub const fn supports_compute_and_transfer(&self) -> bool {
        self.queue_count > 0 && self.compute
    }

    /// Returns `true` for a dedicated transfer-only queue family.
    pub const fn is_dedicated_transfer(&self) -> bool {
        self.queue_count > 0 && self.transfer && !self.compute && !self.graphics
    }

    /// Returns `true` for a dedicated async compute queue family (compute without graphics).
    pub const fn is_dedicated_compute(&self) -> bool {
        self.queue_count > 0 && self.compute && !self.graphics
    }
}

/// Physical device memory heap descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkMemoryHeapInfo {
    pub index: u32,
    pub size_bytes: u64,
    pub device_local: bool,
    /// Advisory current heap budget from `VK_EXT_memory_budget` when available.
    pub advisory_budget_bytes: Option<u64>,
    /// Advisory current heap usage from `VK_EXT_memory_budget` when available.
    pub advisory_usage_bytes: Option<u64>,
}

/// Physical device memory type descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkMemoryTypeInfo {
    pub index: u32,
    pub heap_index: u32,
    pub device_local: bool,
    pub host_visible: bool,
    pub host_coherent: bool,
    pub host_cached: bool,
}

impl VkMemoryTypeInfo {
    pub const fn is_non_coherent_host_visible(&self) -> bool {
        self.host_visible && !self.host_coherent
    }
}

/// Core compute and memory limits queried from `VkPhysicalDeviceLimits`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VkDeviceLimits {
    pub max_storage_buffer_range: u32,
    pub max_push_constants_size: u32,
    pub max_bound_descriptor_sets: u32,
    pub max_per_stage_descriptor_storage_buffers: u32,
    pub max_descriptor_set_storage_buffers: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub max_compute_work_group_invocations: u32,
    pub max_compute_work_group_size: [u32; 3],
    pub max_compute_shared_memory_size: u32,
    pub min_storage_buffer_offset_alignment: u64,
    pub min_memory_map_alignment: u64,
    pub non_coherent_atom_size: u64,
    pub max_memory_allocation_count: u32,
    pub max_memory_allocation_size: u64,
    pub timestamp_compute_and_graphics: bool,
    pub timestamp_period_ns: f32,
}

/// Optional numerical and execution capabilities exposed by the physical GPU hardware.
///
/// Hardware support NEVER implies that the runtime enabled the feature or that
/// inference kernels using it are implemented.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct VkOptionalHardwareFeatures {
    // Numerical capabilities
    pub storage_buffer_16bit_access: bool,
    pub storage_buffer_8bit_access: bool,
    pub shader_float16: bool,
    pub shader_int8: bool,
    pub shader_int16: bool,
    pub shader_bfloat16: bool,
    pub shader_integer_dot_product: bool,
    pub shader_integer_dot_product_accelerated_4x8: bool,
    pub subgroup_size: u32,
    pub subgroup_compute_supported: bool,
    pub subgroup_basic: bool,
    pub subgroup_arithmetic: bool,
    pub subgroup_shuffle: bool,
    pub subgroup_ballot: bool,
    pub cooperative_matrix_khr: bool,
    pub cooperative_matrix_nv: bool,
    // Execution capabilities
    pub timeline_semaphore: bool,
    pub synchronization2: bool,
    pub timestamp_queries: bool,
    pub memory_budget_ext: bool,
    pub pci_bus_info_ext: bool,
    pub dedicated_transfer_queue: bool,
    pub dedicated_compute_queue: bool,
}

/// Features ACTUALLY enabled on the logical device at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct VkEnabledRuntimeFeatures {
    pub baseline_vulkan_1_2_compute: bool,
    pub timeline_semaphore: bool,
    pub synchronization2: bool,
    pub timestamp_queries: bool,
    pub memory_budget_query: bool,
    pub validation_layers: bool,
    pub synchronization_validation: bool,
    pub gpu_assisted_validation: bool,
    /// Opt-in Vulkan 1.1+ compute subgroup arithmetic (`subgroupAdd`, `subgroup_size == 32`).
    pub subgroup_arithmetic_compute: bool,
    // Explicitly false in Runtime 6B baseline (portable FP32 compute + packed u32 16-bit weights)
    pub storage_buffer_16bit_access: bool,
    pub storage_buffer_8bit_access: bool,
    pub shader_float16: bool,
    pub shader_int8: bool,
    pub shader_int16: bool,
    pub shader_bfloat16: bool,
    pub shader_integer_dot_product: bool,
    pub cooperative_matrix: bool,
}

/// Compute shaders and inference operators genuinely implemented in this engine build.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkImplementedCapabilities {
    pub foundation_vector_add_f32: bool,
    pub foundation_vector_scale_f32: bool,
    pub foundation_copy_words_u32: bool,
    pub dense_weight_upload: bool,
    pub dense_embedding_lookup: bool,
    pub dense_matvec: bool,
    pub dense_matmul: bool,
    pub dense_linear_f32: bool,
    pub dense_linear_f16: bool,
    pub dense_linear_bf16: bool,
    pub dense_linear_grouped: bool,
    pub dense_linear_batch: bool,
    pub rms_norm: bool,
    pub rope_split_half: bool,
    pub swiglu: bool,
    pub residual_add: bool,
    pub metadata_reshape: bool,
    pub slice_last_row: bool,
    pub zeros_fill: bool,
    pub explicit_host_readback: bool,
    pub optional_subgroup_matvec: bool,
    pub quantized_linear: bool,
    pub attention_gqa: bool,
    pub gpu_kv_cache: bool,
    pub moe_routing_and_experts: bool,
    pub streaming_weight_residency: bool,
    pub full_llm_inference: bool,
}

impl VkImplementedCapabilities {
    /// Historical Runtime Milestone 6A implementation matrix (foundation shaders only).
    pub const fn runtime_6a() -> Self {
        Self {
            foundation_vector_add_f32: true,
            foundation_vector_scale_f32: true,
            foundation_copy_words_u32: true,
            dense_weight_upload: false,
            dense_embedding_lookup: false,
            dense_matvec: false,
            dense_matmul: false,
            dense_linear_f32: false,
            dense_linear_f16: false,
            dense_linear_bf16: false,
            dense_linear_grouped: false,
            dense_linear_batch: false,
            rms_norm: false,
            rope_split_half: false,
            swiglu: false,
            residual_add: false,
            metadata_reshape: false,
            slice_last_row: false,
            zeros_fill: false,
            explicit_host_readback: false,
            optional_subgroup_matvec: false,
            quantized_linear: false,
            attention_gqa: false,
            gpu_kv_cache: false,
            moe_routing_and_experts: false,
            streaming_weight_residency: false,
            full_llm_inference: false,
        }
    }

    /// Exact Runtime Milestone 6B implementation matrix: dense FP32-activation operators
    /// over F32/F16/BF16 dense weights are implemented; attention, GPU KV cache,
    /// quantized block shaders, MoE, streaming residency, and full LLM inference remain
    /// explicitly unimplemented (`false`).
    pub const fn runtime_6b() -> Self {
        Self {
            foundation_vector_add_f32: true,
            foundation_vector_scale_f32: true,
            foundation_copy_words_u32: true,
            dense_weight_upload: true,
            dense_embedding_lookup: true,
            dense_matvec: true,
            dense_matmul: true,
            dense_linear_f32: true,
            dense_linear_f16: true,
            dense_linear_bf16: true,
            dense_linear_grouped: true,
            dense_linear_batch: true,
            rms_norm: true,
            rope_split_half: true,
            swiglu: true,
            residual_add: true,
            metadata_reshape: true,
            slice_last_row: true,
            zeros_fill: true,
            explicit_host_readback: true,
            optional_subgroup_matvec: true,
            quantized_linear: false,
            attention_gqa: false,
            gpu_kv_cache: false,
            moe_routing_and_experts: false,
            streaming_weight_residency: false,
            full_llm_inference: false,
        }
    }

    /// Exact Runtime Milestone 6C implementation matrix: native Vulkan 1.2 dense
    /// transformer inference (F32/F16/BF16 resident weights, FP32 activations,
    /// bounded-memory online-softmax causal GQA, device-local FP32 GPU KV cache,
    /// transactional commit/rollback). Packed quantized block shaders, GPU MoE,
    /// and GPU streaming residency remain explicitly fail-closed (`false`).
    pub const fn runtime_6c() -> Self {
        Self {
            foundation_vector_add_f32: true,
            foundation_vector_scale_f32: true,
            foundation_copy_words_u32: true,
            dense_weight_upload: true,
            dense_embedding_lookup: true,
            dense_matvec: true,
            dense_matmul: true,
            dense_linear_f32: true,
            dense_linear_f16: true,
            dense_linear_bf16: true,
            dense_linear_grouped: true,
            dense_linear_batch: true,
            rms_norm: true,
            rope_split_half: true,
            swiglu: true,
            residual_add: true,
            metadata_reshape: true,
            slice_last_row: true,
            zeros_fill: true,
            explicit_host_readback: true,
            optional_subgroup_matvec: true,
            quantized_linear: false,
            attention_gqa: true,
            gpu_kv_cache: true,
            moe_routing_and_experts: false,
            streaming_weight_residency: false,
            full_llm_inference: true,
        }
    }
}

/// Explicit qualification status vocabulary matching Runtime 6A reporting rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum VkQualificationStatus {
    Pass,
    Fail,
    Blocked,
    Unsupported,
    NotTested,
    CompileOnly,
    Experimental,
}

/// Complete capability bundle attached to a physical or logical Vulkan device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VkDeviceCapabilities {
    pub api_version: VkApiVersion,
    pub meets_vulkan_1_2_baseline: bool,
    pub has_compute_queue: bool,
    pub selected_compute_queue_family: Option<u32>,
    pub unified_memory_architecture: bool,
    pub has_non_coherent_host_visible_memory: bool,
    pub limits: VkDeviceLimits,
    pub hardware_supported: VkOptionalHardwareFeatures,
    pub runtime_enabled: VkEnabledRuntimeFeatures,
    pub engine_implemented: VkImplementedCapabilities,
    pub hardware_qualification_note: String,
}

/// Complete enumerated description of one physical Vulkan device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VkDeviceInfo {
    pub index: usize,
    pub name: String,
    pub kind: VkDeviceKind,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version_raw: u32,
    pub driver_name: Option<String>,
    pub driver_info: Option<String>,
    pub api_version: VkApiVersion,
    pub device_uuid: Option<[u8; 16]>,
    pub device_uuid_string: Option<String>,
    pub pci_bus_info: Option<VkPciBusInfo>,
    pub queue_families: Vec<VkQueueFamilyInfo>,
    pub memory_heaps: Vec<VkMemoryHeapInfo>,
    pub memory_types: Vec<VkMemoryTypeInfo>,
    pub device_extensions: Vec<String>,
    pub capabilities: VkDeviceCapabilities,
}

impl VkDeviceInfo {
    /// Total bytes across distinct `DEVICE_LOCAL` memory heaps (never double-counted).
    pub fn total_device_local_heap_bytes(&self) -> u64 {
        self.memory_heaps
            .iter()
            .filter(|h| h.device_local)
            .fold(0u64, |acc, h| acc.saturating_add(h.size_bytes))
    }

    /// Total bytes across distinct heaps that back at least one `HOST_VISIBLE` memory type.
    pub fn total_host_visible_heap_bytes(&self) -> u64 {
        let mut seen = [false; 32];
        let mut total = 0u64;
        for mt in &self.memory_types {
            let hi = mt.heap_index as usize;
            if mt.host_visible && hi < self.memory_heaps.len() && hi < seen.len() && !seen[hi] {
                seen[hi] = true;
                total = total.saturating_add(self.memory_heaps[hi].size_bytes);
            }
        }
        total
    }

    /// Returns `true` if this device satisfies the Runtime 6A portable compute baseline
    /// (excluding software opt-in policy).
    pub fn meets_compute_baseline(&self) -> bool {
        self.capabilities.meets_vulkan_1_2_baseline
            && self.capabilities.has_compute_queue
            && self.capabilities.limits.max_compute_work_group_size[0]
                >= FOUNDATION_WORKGROUP_SIZE_X
            && self.capabilities.limits.max_compute_work_group_invocations
                >= FOUNDATION_WORKGROUP_SIZE_X
            && self.capabilities.limits.max_push_constants_size
                >= FOUNDATION_MIN_PUSH_CONSTANT_BYTES
            && self
                .capabilities
                .limits
                .max_per_stage_descriptor_storage_buffers
                >= 3
            && self.memory_types.iter().any(|m| m.host_visible)
            && !self.memory_heaps.is_empty()
    }
}

/// Detect whether all device-local heaps are simultaneously host-visible (UMA / shared memory).
pub fn is_unified_memory_architecture(
    heaps: &[VkMemoryHeapInfo],
    types: &[VkMemoryTypeInfo],
) -> bool {
    let device_local_heaps: Vec<u32> = heaps
        .iter()
        .filter(|h| h.device_local)
        .map(|h| h.index)
        .collect();
    if device_local_heaps.is_empty() {
        return false;
    }
    let has_host_only_heap = heaps.iter().any(|h| !h.device_local);
    if has_host_only_heap {
        return false;
    }
    device_local_heaps.iter().all(|&hi| {
        types
            .iter()
            .any(|t| t.heap_index == hi && t.device_local && t.host_visible)
    })
}

/// Returns `true` if the device exposes at least one `HOST_VISIBLE && !HOST_COHERENT` memory type.
pub fn has_non_coherent_host_visible_memory(types: &[VkMemoryTypeInfo]) -> bool {
    types.iter().any(|t| t.is_non_coherent_host_visible())
}

/// Deterministically select a single compute+transfer queue family.
///
/// Preference order:
/// 1. Compute queue with explicit `transfer` + non-zero `timestamp_valid_bits` (preferring
///    general graphics+compute+transfer or dedicated compute deterministically by lowest index
///    among compute+transfer queues with timestamps; we prefer dedicated compute when it also
///    supports transfer & timestamps, else the lowest-index compute queue with timestamps).
/// 2. Any compute queue (`COMPUTE` implicitly supports `TRANSFER` in Vulkan 1.2).
pub fn select_compute_queue_family(families: &[VkQueueFamilyInfo]) -> Option<u32> {
    // Prefer a compute-capable queue family with timestamp support and explicit transfer bit.
    // Between dedicated compute and graphics+compute, prefer the lowest-index queue that
    // supports compute+transfer+timestamps (on NVIDIA GTX 1650 Ti queue 0 supports
    // GRAPHICS|COMPUTE|TRANSFER with 64-bit timestamps and queue 2 is COMPUTE|TRANSFER with
    // 64-bit timestamps; selecting dedicated compute queue 2 avoids contending with desktop
    // display graphics on Windows WDDM while keeping single-queue simplicity!).
    if let Some(q) = families
        .iter()
        .find(|f| f.is_dedicated_compute() && f.transfer && f.timestamp_valid_bits > 0)
    {
        return Some(q.index);
    }
    if let Some(q) = families
        .iter()
        .find(|f| f.supports_compute_and_transfer() && f.timestamp_valid_bits > 0)
    {
        return Some(q.index);
    }
    families
        .iter()
        .find(|f| f.supports_compute_and_transfer())
        .map(|f| f.index)
}

/// Validate that a chosen physical device satisfies baseline requirements and policy.
pub fn validate_selected_device(device: &VkDeviceInfo, allow_software: bool) -> VkResult<()> {
    if device.kind.is_software() && !allow_software {
        return Err(VkBackendError::SoftwareDeviceDisallowed {
            device_index: device.index,
            device_name: device.name.clone(),
        });
    }
    if !device.api_version.meets(MIN_REQUIRED_VULKAN_API) {
        return Err(VkBackendError::UnsupportedApiVersion {
            component: "physical_device",
            required: MIN_REQUIRED_VULKAN_API.to_string(),
            found: device.api_version.to_string(),
        });
    }
    if !device.capabilities.has_compute_queue
        || device.capabilities.selected_compute_queue_family.is_none()
    {
        return Err(VkBackendError::NoCompatibleDevice(format!(
            "device #{} ({:?}) exposes no compute-capable queue family",
            device.index, device.name
        )));
    }
    if !device.meets_compute_baseline() {
        return Err(VkBackendError::UnsupportedFeature {
            feature: "vulkan_1_2_compute_baseline".into(),
            reason: format!(
                "device #{} ({:?}) does not meet minimum compute limits (workgroup_size_x={}, invocations={}, push_constants={}, ssbo_descriptors={})",
                device.index,
                device.name,
                device.capabilities.limits.max_compute_work_group_size[0],
                device.capabilities.limits.max_compute_work_group_invocations,
                device.capabilities.limits.max_push_constants_size,
                device.capabilities.limits.max_per_stage_descriptor_storage_buffers,
            ),
        });
    }
    Ok(())
}

/// Deterministically select a physical device index from enumerated devices.
///
/// - Never silently falls back to another device when an explicit `Index` or `Uuid` fails.
/// - Never silently selects a software (`CPU`) Vulkan device unless `allow_software == true`.
pub fn select_physical_device(
    devices: &[VkDeviceInfo],
    selector: &VkDeviceSelector,
    allow_software: bool,
) -> VkResult<usize> {
    if devices.is_empty() {
        return Err(VkBackendError::NoCompatibleDevice(
            "Vulkan instance enumerated zero physical devices".into(),
        ));
    }

    match selector {
        VkDeviceSelector::Index(idx) => {
            let device = devices.get(*idx).ok_or_else(|| {
                VkBackendError::InvalidDeviceSelection(format!(
                    "requested device index {idx}, but only {} physical device(s) were enumerated",
                    devices.len()
                ))
            })?;
            validate_selected_device(device, allow_software)?;
            Ok(*idx)
        }
        VkDeviceSelector::Uuid(uuid) => {
            let (pos, device) = devices
                .iter()
                .enumerate()
                .find(|(_, d)| d.device_uuid == Some(*uuid))
                .ok_or_else(|| {
                    VkBackendError::InvalidDeviceSelection(format!(
                        "no physical Vulkan device matched UUID {}",
                        format_uuid(*uuid)
                    ))
                })?;
            validate_selected_device(device, allow_software)?;
            Ok(pos)
        }
        VkDeviceSelector::Auto => {
            let mut candidates: Vec<(usize, &VkDeviceInfo)> = devices
                .iter()
                .enumerate()
                .filter(|(_, d)| validate_selected_device(d, allow_software).is_ok())
                .collect();

            if candidates.is_empty() {
                let software_only = devices.iter().any(|d| d.kind.is_software());
                if software_only && !allow_software {
                    return Err(VkBackendError::NoCompatibleDevice(
                        "only software Vulkan device(s) were found (or hardware devices do not meet Vulkan 1.2 baseline); pass allow_software_device / --allow-software-vulkan to opt in explicitly".into(),
                    ));
                }
                return Err(VkBackendError::NoCompatibleDevice(format!(
                    "none of the {} enumerated Vulkan device(s) satisfy the Vulkan 1.2 compute baseline",
                    devices.len()
                )));
            }

            // Deterministic ordering:
            // 1. Device kind priority (DiscreteGpu < IntegratedGpu < VirtualGpu < Other < SoftwareCpu)
            // 2. Larger total device-local heap bytes
            // 3. Lower enumerated physical device index
            candidates.sort_by(|(idx_a, a), (idx_b, b)| {
                a.kind
                    .auto_priority()
                    .cmp(&b.kind.auto_priority())
                    .then_with(|| {
                        b.total_device_local_heap_bytes()
                            .cmp(&a.total_device_local_heap_bytes())
                    })
                    .then_with(|| idx_a.cmp(idx_b))
            });
            Ok(candidates[0].0)
        }
    }
}

/// Compute which optional features will actually be enabled at logical device creation.
///
/// Only enables capabilities genuinely supported by hardware AND requested by `config`.
pub fn admit_runtime_features(
    device: &VkDeviceInfo,
    config: &VkBackendConfig,
    validation_active: bool,
    sync_validation_active: bool,
    gpu_assisted_active: bool,
) -> VkResult<VkEnabledRuntimeFeatures> {
    validate_selected_device(device, config.allow_software_device)?;

    let queue_idx = device
        .capabilities
        .selected_compute_queue_family
        .ok_or_else(|| {
            VkBackendError::NoCompatibleDevice("selected device has no compute queue".into())
        })?;
    let queue_supports_timestamps = device
        .queue_families
        .iter()
        .find(|q| q.index == queue_idx)
        .is_some_and(|q| q.timestamp_valid_bits > 0)
        && device.capabilities.limits.timestamp_period_ns > 0.0;

    let subgroup_arithmetic_compute = config.enable_subgroup_ops_if_supported
        && device
            .capabilities
            .hardware_supported
            .subgroup_compute_supported
        && device.capabilities.hardware_supported.subgroup_arithmetic
        && device.capabilities.hardware_supported.subgroup_size == 32;

    Ok(VkEnabledRuntimeFeatures {
        baseline_vulkan_1_2_compute: true,
        timeline_semaphore: config.enable_timeline_semaphore_if_supported
            && device.capabilities.hardware_supported.timeline_semaphore,
        synchronization2: false,
        timestamp_queries: config.enable_timestamps && queue_supports_timestamps,
        memory_budget_query: device.capabilities.hardware_supported.memory_budget_ext,
        validation_layers: validation_active,
        synchronization_validation: sync_validation_active,
        gpu_assisted_validation: gpu_assisted_active,
        subgroup_arithmetic_compute,
        storage_buffer_16bit_access: false,
        storage_buffer_8bit_access: false,
        shader_float16: false,
        shader_int8: false,
        shader_int16: false,
        shader_bfloat16: false,
        shader_integer_dot_product: false,
        cooperative_matrix: false,
    })
}

/// Format a 16-byte Vulkan UUID in canonical lowercase 8-4-4-4-12 hyphenated form.
pub fn format_uuid(bytes: [u8; 16]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0], bytes[1], bytes[2], bytes[3],
        bytes[4], bytes[5],
        bytes[6], bytes[7],
        bytes[8], bytes[9],
        bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]
    )
}

/// Parse a canonical 16-byte Vulkan UUID (with or without hyphens).
pub fn parse_uuid(raw: &str) -> Option<[u8; 16]> {
    let hex: String = raw.chars().filter(|&c| c != '-').collect();
    if hex.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_device(
        index: usize,
        name: &str,
        kind: VkDeviceKind,
        api: VkApiVersion,
        vram_bytes: u64,
        uuid_byte: u8,
    ) -> VkDeviceInfo {
        let queue_families = vec![VkQueueFamilyInfo {
            index: 0,
            queue_count: 1,
            graphics: true,
            compute: true,
            transfer: true,
            sparse_binding: false,
            timestamp_valid_bits: 64,
        }];
        let memory_heaps = vec![
            VkMemoryHeapInfo {
                index: 0,
                size_bytes: vram_bytes,
                device_local: true,
                advisory_budget_bytes: None,
                advisory_usage_bytes: None,
            },
            VkMemoryHeapInfo {
                index: 1,
                size_bytes: 4 * 1024 * 1024 * 1024,
                device_local: false,
                advisory_budget_bytes: None,
                advisory_usage_bytes: None,
            },
        ];
        let memory_types = vec![
            VkMemoryTypeInfo {
                index: 0,
                heap_index: 0,
                device_local: true,
                host_visible: false,
                host_coherent: false,
                host_cached: false,
            },
            VkMemoryTypeInfo {
                index: 1,
                heap_index: 1,
                device_local: false,
                host_visible: true,
                host_coherent: true,
                host_cached: true,
            },
        ];
        let selected_queue = select_compute_queue_family(&queue_families);
        let uuid = [uuid_byte; 16];
        VkDeviceInfo {
            index,
            name: name.into(),
            kind,
            vendor_id: 0x10de,
            device_id: 0x1f95,
            driver_version_raw: 1,
            driver_name: Some("Synthetic".into()),
            driver_info: Some("1.0".into()),
            api_version: api,
            device_uuid: Some(uuid),
            device_uuid_string: Some(format_uuid(uuid)),
            pci_bus_info: None,
            queue_families,
            memory_heaps: memory_heaps.clone(),
            memory_types: memory_types.clone(),
            device_extensions: Vec::new(),
            capabilities: VkDeviceCapabilities {
                api_version: api,
                meets_vulkan_1_2_baseline: api.meets(MIN_REQUIRED_VULKAN_API),
                has_compute_queue: selected_queue.is_some(),
                selected_compute_queue_family: selected_queue,
                unified_memory_architecture: is_unified_memory_architecture(
                    &memory_heaps,
                    &memory_types,
                ),
                has_non_coherent_host_visible_memory: has_non_coherent_host_visible_memory(
                    &memory_types,
                ),
                limits: VkDeviceLimits {
                    max_storage_buffer_range: 1 << 30,
                    max_push_constants_size: 128,
                    max_bound_descriptor_sets: 4,
                    max_per_stage_descriptor_storage_buffers: 16,
                    max_descriptor_set_storage_buffers: 16,
                    max_compute_work_group_count: [65535, 65535, 65535],
                    max_compute_work_group_invocations: 256,
                    max_compute_work_group_size: [256, 256, 64],
                    max_compute_shared_memory_size: 16384,
                    min_storage_buffer_offset_alignment: 64,
                    min_memory_map_alignment: 64,
                    non_coherent_atom_size: 64,
                    max_memory_allocation_count: 4096,
                    max_memory_allocation_size: vram_bytes,
                    timestamp_compute_and_graphics: true,
                    timestamp_period_ns: 1.0,
                },
                hardware_supported: VkOptionalHardwareFeatures {
                    shader_float16: true,
                    shader_integer_dot_product: true,
                    timeline_semaphore: true,
                    ..VkOptionalHardwareFeatures::default()
                },
                runtime_enabled: VkEnabledRuntimeFeatures::default(),
                engine_implemented: VkImplementedCapabilities::runtime_6a(),
                hardware_qualification_note: "synthetic test".into(),
            },
        }
    }

    #[test]
    fn deterministic_device_selection_prefers_discrete_and_rejects_software() {
        let igpu = synthetic_device(
            0,
            "Integrated",
            VkDeviceKind::IntegratedGpu,
            VkApiVersion::new(1, 3, 0),
            4 << 30,
            0x11,
        );
        let dgpu = synthetic_device(
            1,
            "Discrete",
            VkDeviceKind::DiscreteGpu,
            VkApiVersion::new(1, 2, 133),
            4 << 30,
            0x22,
        );
        let sw = synthetic_device(
            2,
            "Lavapipe",
            VkDeviceKind::SoftwareCpu,
            VkApiVersion::new(1, 2, 0),
            8 << 30,
            0x33,
        );
        let devices = vec![igpu, dgpu, sw];

        // Auto chooses discrete GPU even when integrated GPU is at index 0 with newer API.
        assert_eq!(
            select_physical_device(&devices, &VkDeviceSelector::Auto, false).unwrap(),
            1
        );

        // Explicit index 0 selects integrated GPU deterministically.
        assert_eq!(
            select_physical_device(&devices, &VkDeviceSelector::Index(0), false).unwrap(),
            0
        );

        // Explicit software device rejected without allow_software.
        assert!(matches!(
            select_physical_device(&devices, &VkDeviceSelector::Index(2), false),
            Err(VkBackendError::SoftwareDeviceDisallowed {
                device_index: 2,
                ..
            })
        ));
        // Explicit opt-in permits software device.
        assert_eq!(
            select_physical_device(&devices, &VkDeviceSelector::Index(2), true).unwrap(),
            2
        );

        // UUID selection works and fails closed on mismatch.
        assert_eq!(
            select_physical_device(&devices, &VkDeviceSelector::Uuid([0x22; 16]), false).unwrap(),
            1
        );
        assert!(matches!(
            select_physical_device(&devices, &VkDeviceSelector::Uuid([0x99; 16]), false),
            Err(VkBackendError::InvalidDeviceSelection(_))
        ));
    }

    #[test]
    fn rejects_vulkan_1_1_device_and_keeps_hardware_support_distinct_from_enabled() {
        let old = synthetic_device(
            0,
            "Legacy11",
            VkDeviceKind::DiscreteGpu,
            VkApiVersion::new(1, 1, 107),
            2 << 30,
            0xaa,
        );
        assert!(matches!(
            select_physical_device(&[old], &VkDeviceSelector::Index(0), false),
            Err(VkBackendError::UnsupportedApiVersion { .. })
        ));

        let modern = synthetic_device(
            0,
            "Modern12",
            VkDeviceKind::DiscreteGpu,
            VkApiVersion::new(1, 2, 133),
            4 << 30,
            0xbb,
        );
        let enabled =
            admit_runtime_features(&modern, &VkBackendConfig::default(), false, false, false)
                .unwrap();
        // Hardware supports FP16 & integer dot product, but Runtime 6A does NOT enable or advertise them.
        assert!(modern.capabilities.hardware_supported.shader_float16);
        assert!(
            modern
                .capabilities
                .hardware_supported
                .shader_integer_dot_product
        );
        assert!(!enabled.shader_float16);
        assert!(!enabled.shader_integer_dot_product);
        assert!(!modern.capabilities.engine_implemented.full_llm_inference);
        assert!(enabled.baseline_vulkan_1_2_compute);
        assert!(enabled.timeline_semaphore);
    }

    #[test]
    fn uma_detection_avoids_double_counting_shared_heaps() {
        let uma_heaps = vec![VkMemoryHeapInfo {
            index: 0,
            size_bytes: 4 << 30,
            device_local: true,
            advisory_budget_bytes: None,
            advisory_usage_bytes: None,
        }];
        let uma_types = vec![
            VkMemoryTypeInfo {
                index: 0,
                heap_index: 0,
                device_local: true,
                host_visible: false,
                host_coherent: false,
                host_cached: false,
            },
            VkMemoryTypeInfo {
                index: 1,
                heap_index: 0,
                device_local: true,
                host_visible: true,
                host_coherent: true,
                host_cached: true,
            },
        ];
        assert!(is_unified_memory_architecture(&uma_heaps, &uma_types));
        assert!(!has_non_coherent_host_visible_memory(&uma_types));
    }
}
