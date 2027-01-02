//! Vulkan-private backend configuration types.
//!
//! Keeps GPU-specific device selection, validation, memory budget, staging, and
//! submission policies isolated inside `engine-backend-vk` without reusing CPU
//! backend concepts (`CpuExecutionMode`, `SimdTier`, `CpuThreadPool`).

use crate::capabilities::{format_uuid, parse_uuid};
use crate::error::{VkBackendError, VkResult};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::time::Duration;

/// Default device-local budget ceiling (2 GiB; clamped safely against actual device heap
/// unless explicit override exceeds device capacity during allocation admission).
pub const DEFAULT_MAX_DEVICE_LOCAL_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Default host-visible Vulkan memory budget (512 MiB).
pub const DEFAULT_MAX_HOST_VISIBLE_BYTES: u64 = 512 * 1024 * 1024;
/// Default bounded staging pool memory budget (64 MiB).
pub const DEFAULT_MAX_STAGING_BYTES: u64 = 64 * 1024 * 1024;
/// Default bounded in-flight memory budget across submitted commands (256 MiB).
pub const DEFAULT_MAX_IN_FLIGHT_BYTES: u64 = 256 * 1024 * 1024;
/// Default maximum active engine allocation count.
pub const DEFAULT_MAX_ALLOCATION_COUNT: u32 = 1024;
/// Default bounded suballocator slab size (16 MiB).
pub const DEFAULT_SLAB_SIZE_BYTES: u64 = 16 * 1024 * 1024;
/// Default bounded staging chunk size for chunked host<->device transfers (4 MiB).
pub const DEFAULT_STAGING_CHUNK_BYTES: u64 = 4 * 1024 * 1024;
/// Default maximum concurrent in-flight submissions.
pub const DEFAULT_MAX_IN_FLIGHT_SUBMISSIONS: usize = 8;
/// Default per-submission completion wait timeout.
pub const DEFAULT_SUBMISSION_TIMEOUT: Duration = Duration::from_secs(30);
/// Default bounded in-memory compute pipeline cache capacity.
pub const DEFAULT_MAX_CACHED_PIPELINES: usize = 64;
/// Default bounded descriptor set capacity for the device context.
pub const DEFAULT_DESCRIPTOR_POOL_SETS: u32 = 2048;
/// Default maximum compute dispatches recorded in one command batch before automatic flush.
pub const DEFAULT_MAX_BATCH_DISPATCHES: usize = 128;
/// Default scratch memory budget for transient operator inputs/buffers (32 MiB).
pub const DEFAULT_MAX_SCRATCH_BYTES: u64 = 32 * 1024 * 1024;
/// Default bounded pool capacity for recycled post-completion activation buffers (32 MiB).
pub const DEFAULT_MAX_ACTIVATION_POOL_BYTES: u64 = 32 * 1024 * 1024;
/// Default maximum admitted context length for native Vulkan dense inference.
pub const DEFAULT_MAX_CONTEXT_LEN: usize = 32_768;
/// Default maximum aggregate GPU KV cache budget per sequence (512 MiB).
pub const DEFAULT_MAX_KV_CACHE_BYTES_VK: u64 = 512 * 1024 * 1024;

/// Deterministic physical Vulkan device selection policy.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum VkDeviceSelector {
    /// Deterministic hardware selection: discrete GPU -> integrated GPU -> virtual GPU
    /// (tie-broken by largest device-local heap, then lowest index). Never selects a
    /// software Vulkan implementation unless `allow_software_device` is explicitly set.
    #[default]
    Auto,
    /// Explicit 0-based index into enumerated physical devices. Never silently
    /// substitutes another device on failure.
    Index(usize),
    /// Stable 16-byte Vulkan `deviceUUID`. Never silently substitutes another device.
    Uuid([u8; 16]),
}

impl VkDeviceSelector {
    /// Parse `"auto"`, a non-negative device index (`"0"`), or a hyphenated/hex
    /// 16-byte UUID (`"ba8da594-142b-4ad3-84a7-2b54e6b34808"`).
    pub fn parse_str(raw: &str) -> VkResult<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if let Ok(index) = trimmed.parse::<usize>() {
            return Ok(Self::Index(index));
        }
        if let Some(uuid) = parse_uuid(trimmed) {
            return Ok(Self::Uuid(uuid));
        }
        Err(VkBackendError::InvalidDeviceSelection(format!(
            "expected 'auto', a physical device index, or a 16-byte Vulkan UUID, got {raw:?}"
        )))
    }
}

impl fmt::Display for VkDeviceSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Index(i) => write!(f, "index:{i}"),
            Self::Uuid(u) => write!(f, "uuid:{}", format_uuid(*u)),
        }
    }
}

/// Optional Vulkan validation layer configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkValidationConfig {
    /// Enable `VK_LAYER_KHRONOS_validation` and `VK_EXT_debug_utils`.
    pub enabled: bool,
    /// Request synchronization validation via `VK_EXT_validation_features` when
    /// supported by the installed validation layer.
    pub enable_synchronization_validation: bool,
    /// Request GPU-assisted validation when supported (opt-in; higher overhead).
    pub enable_gpu_assisted: bool,
    /// Treat captured validation errors as hard operation failures in qualification checks.
    pub fail_on_validation_error: bool,
}

impl Default for VkValidationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            enable_synchronization_validation: true,
            enable_gpu_assisted: false,
            fail_on_validation_error: true,
        }
    }
}

impl VkValidationConfig {
    /// Enable Khronos validation layers with synchronization validation.
    pub fn enabled_with_sync() -> Self {
        Self {
            enabled: true,
            enable_synchronization_validation: true,
            enable_gpu_assisted: false,
            fail_on_validation_error: true,
        }
    }
}

/// Explicit, bounded GPU memory budget configuration.
///
/// Budgets are enforced as hard admission constraints BEFORE calling `vkAllocateMemory`.
/// Driver-reported budgets (`VK_EXT_memory_budget`) are additionally queried as advisory
/// observability telemetry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkMemoryBudgetConfig {
    /// Hard engine ceiling on device-local backing allocations (bytes).
    pub max_device_local_bytes: u64,
    /// Hard engine ceiling on host-visible backing allocations (bytes).
    pub max_host_visible_bytes: u64,
    /// Hard engine ceiling on staging allocations (bytes; subset of host-visible).
    pub max_staging_bytes: u64,
    /// Hard engine ceiling on memory retained in flight across submitted commands (bytes).
    pub max_in_flight_bytes: u64,
    /// Hard engine ceiling on concurrent live allocations (clamped to device limit).
    pub max_allocation_count: u32,
    /// Default backing slab size for pooled suballocations (bytes).
    pub slab_size_bytes: u64,
    /// Default bounded staging chunk size for chunked transfers (bytes).
    pub staging_chunk_bytes: u64,
}

impl Default for VkMemoryBudgetConfig {
    fn default() -> Self {
        Self {
            max_device_local_bytes: DEFAULT_MAX_DEVICE_LOCAL_BYTES,
            max_host_visible_bytes: DEFAULT_MAX_HOST_VISIBLE_BYTES,
            max_staging_bytes: DEFAULT_MAX_STAGING_BYTES,
            max_in_flight_bytes: DEFAULT_MAX_IN_FLIGHT_BYTES,
            max_allocation_count: DEFAULT_MAX_ALLOCATION_COUNT,
            slab_size_bytes: DEFAULT_SLAB_SIZE_BYTES,
            staging_chunk_bytes: DEFAULT_STAGING_CHUNK_BYTES,
        }
    }
}

impl VkMemoryBudgetConfig {
    pub fn validate(&self) -> VkResult<()> {
        if self.max_device_local_bytes == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "memory_budget_config",
                message: "max_device_local_bytes must be positive".into(),
            });
        }
        if self.max_host_visible_bytes == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "memory_budget_config",
                message: "max_host_visible_bytes must be positive".into(),
            });
        }
        if self.max_staging_bytes == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "memory_budget_config",
                message: "max_staging_bytes must be positive".into(),
            });
        }
        if self.max_staging_bytes > self.max_host_visible_bytes {
            return Err(VkBackendError::InvalidArgument {
                op: "memory_budget_config",
                message: format!(
                    "max_staging_bytes ({}) cannot exceed max_host_visible_bytes ({})",
                    self.max_staging_bytes, self.max_host_visible_bytes
                ),
            });
        }
        if self.max_in_flight_bytes == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "memory_budget_config",
                message: "max_in_flight_bytes must be positive".into(),
            });
        }
        if self.max_allocation_count == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "memory_budget_config",
                message: "max_allocation_count must be positive".into(),
            });
        }
        if self.slab_size_bytes == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "memory_budget_config",
                message: "slab_size_bytes must be positive".into(),
            });
        }
        if self.staging_chunk_bytes == 0 || self.staging_chunk_bytes > self.max_staging_bytes {
            return Err(VkBackendError::InvalidArgument {
                op: "memory_budget_config",
                message: format!(
                    "staging_chunk_bytes ({}) must be in 1..=max_staging_bytes ({})",
                    self.staging_chunk_bytes, self.max_staging_bytes
                ),
            });
        }
        Ok(())
    }
}

/// Top-level native Vulkan compute backend configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkBackendConfig {
    /// Physical device selection policy.
    pub device_selector: VkDeviceSelector,
    /// Optional validation layer configuration.
    pub validation: VkValidationConfig,
    /// Explicit opt-in required to select a software (`PHYSICAL_DEVICE_TYPE_CPU`) Vulkan ICD.
    pub allow_software_device: bool,
    /// Enable Vulkan 1.2 timeline semaphores if exposed by the device (fences remain baseline).
    pub enable_timeline_semaphore_if_supported: bool,
    /// Enable GPU timestamp queries for profiling when supported by the compute queue.
    pub enable_timestamps: bool,
    /// Explicit GPU memory budgets.
    pub memory_budget: VkMemoryBudgetConfig,
    /// Maximum concurrent in-flight submissions tracked by the command executor.
    pub max_in_flight_submissions: usize,
    /// Timeout used when waiting for GPU completion on fences/semaphores.
    pub submission_timeout: Duration,
    /// Maximum number of compute pipelines retained in the in-memory pipeline registry.
    pub max_cached_pipelines: usize,
    /// Descriptor sets provisioned per descriptor pool chunk.
    pub descriptor_pool_sets: u32,
    /// Maximum compute dispatches recorded in one bounded command batch before automatic flush.
    pub max_batch_dispatches: usize,
    /// Hard budget for transient scratch allocations (e.g., token IDs, temporary copies).
    pub max_scratch_bytes: u64,
    /// Bounded post-completion activation buffer recycling pool capacity (`0` disables pooling).
    pub max_activation_pool_bytes: u64,
    /// Opt-in: enable subgroup-assisted matvec reduction kernels when hardware supports
    /// compute subgroup arithmetic with `subgroup_size == 32` (default `false`: portable baseline).
    pub enable_subgroup_ops_if_supported: bool,
    /// Maximum context length admitted by `VkBackend::capabilities()`.
    pub max_context_len: usize,
    /// Hard aggregate GPU KV cache byte budget per sequence (clamped to `max_device_local_bytes`).
    pub max_kv_cache_bytes: u64,
}

impl Default for VkBackendConfig {
    fn default() -> Self {
        Self {
            device_selector: VkDeviceSelector::Auto,
            validation: VkValidationConfig::default(),
            allow_software_device: false,
            enable_timeline_semaphore_if_supported: true,
            enable_timestamps: true,
            memory_budget: VkMemoryBudgetConfig::default(),
            max_in_flight_submissions: DEFAULT_MAX_IN_FLIGHT_SUBMISSIONS,
            submission_timeout: DEFAULT_SUBMISSION_TIMEOUT,
            max_cached_pipelines: DEFAULT_MAX_CACHED_PIPELINES,
            descriptor_pool_sets: DEFAULT_DESCRIPTOR_POOL_SETS,
            max_batch_dispatches: DEFAULT_MAX_BATCH_DISPATCHES,
            max_scratch_bytes: DEFAULT_MAX_SCRATCH_BYTES,
            max_activation_pool_bytes: DEFAULT_MAX_ACTIVATION_POOL_BYTES,
            enable_subgroup_ops_if_supported: false,
            max_context_len: DEFAULT_MAX_CONTEXT_LEN,
            max_kv_cache_bytes: DEFAULT_MAX_KV_CACHE_BYTES_VK,
        }
    }
}

impl VkBackendConfig {
    pub fn with_device(mut self, selector: VkDeviceSelector) -> Self {
        self.device_selector = selector;
        self
    }

    pub fn with_validation(mut self, enabled: bool) -> Self {
        self.validation.enabled = enabled;
        self
    }

    pub fn with_allow_software_device(mut self, allow: bool) -> Self {
        self.allow_software_device = allow;
        self
    }

    pub fn with_memory_budget(mut self, memory_budget: VkMemoryBudgetConfig) -> Self {
        self.memory_budget = memory_budget;
        self
    }

    pub fn with_submission_timeout(mut self, timeout: Duration) -> Self {
        self.submission_timeout = timeout;
        self
    }

    pub fn with_max_batch_dispatches(mut self, max_batch_dispatches: usize) -> Self {
        self.max_batch_dispatches = max_batch_dispatches;
        self
    }

    pub fn with_max_scratch_bytes(mut self, max_scratch_bytes: u64) -> Self {
        self.max_scratch_bytes = max_scratch_bytes;
        self
    }

    pub fn with_max_activation_pool_bytes(mut self, max_activation_pool_bytes: u64) -> Self {
        self.max_activation_pool_bytes = max_activation_pool_bytes;
        self
    }

    pub fn with_subgroup_ops(mut self, enabled: bool) -> Self {
        self.enable_subgroup_ops_if_supported = enabled;
        self
    }

    pub fn with_max_context_len(mut self, max_context_len: usize) -> Self {
        self.max_context_len = max_context_len;
        self
    }

    pub fn with_max_kv_cache_bytes(mut self, max_kv_cache_bytes: u64) -> Self {
        self.max_kv_cache_bytes = max_kv_cache_bytes;
        self
    }

    pub fn validate(&self) -> VkResult<()> {
        self.memory_budget.validate()?;
        if self.max_in_flight_submissions == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "vk_backend_config",
                message: "max_in_flight_submissions must be positive".into(),
            });
        }
        if self.submission_timeout.is_zero() {
            return Err(VkBackendError::InvalidArgument {
                op: "vk_backend_config",
                message: "submission_timeout must be non-zero".into(),
            });
        }
        if self.max_cached_pipelines == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "vk_backend_config",
                message: "max_cached_pipelines must be positive".into(),
            });
        }
        if self.descriptor_pool_sets == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "vk_backend_config",
                message: "descriptor_pool_sets must be positive".into(),
            });
        }
        if self.max_batch_dispatches == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "vk_backend_config",
                message: "max_batch_dispatches must be positive".into(),
            });
        }
        if self.max_scratch_bytes == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "vk_backend_config",
                message: "max_scratch_bytes must be positive".into(),
            });
        }
        if self.max_context_len == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "vk_backend_config",
                message: "max_context_len must be positive".into(),
            });
        }
        if self.max_kv_cache_bytes == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "vk_backend_config",
                message: "max_kv_cache_bytes must be positive".into(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_selector_parsing_handles_auto_index_and_uuid() {
        assert_eq!(
            VkDeviceSelector::parse_str("auto").unwrap(),
            VkDeviceSelector::Auto
        );
        assert_eq!(
            VkDeviceSelector::parse_str("0").unwrap(),
            VkDeviceSelector::Index(0)
        );
        let parsed = VkDeviceSelector::parse_str("ba8da594-142b-4ad3-84a7-2b54e6b34808").unwrap();
        assert_eq!(
            parsed.to_string(),
            "uuid:ba8da594-142b-4ad3-84a7-2b54e6b34808"
        );
        assert!(VkDeviceSelector::parse_str("not-a-device").is_err());
    }

    #[test]
    fn memory_budget_config_rejects_inconsistent_bounds() {
        let mut cfg = VkMemoryBudgetConfig::default();
        assert!(cfg.validate().is_ok());

        cfg.max_staging_bytes = cfg.max_host_visible_bytes + 1;
        assert!(matches!(
            cfg.validate(),
            Err(VkBackendError::InvalidArgument { .. })
        ));

        let zero_cfg = VkMemoryBudgetConfig {
            max_device_local_bytes: 0,
            ..VkMemoryBudgetConfig::default()
        };
        assert!(zero_cfg.validate().is_err());
    }
}
