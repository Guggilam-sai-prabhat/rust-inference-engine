//! Runtime Milestones 6A, 6B & 6C: Native Vulkan 1.2 headless compute backend
//! foundation, dense tensor operators, portable online-softmax causal GQA
//! attention, device-resident FP32 KV cache, and end-to-end dense LLM inference
//! (`F32`/`F16`/`BF16` weights, `FP32` activations, accumulation, and KV storage).
//!
//! # Safety Boundary
//! - This crate enforces `#![deny(unsafe_code)]`, `unsafe_op_in_unsafe_fn = "deny"`,
//!   and `clippy::undocumented_unsafe_blocks = "deny"`.
//! - All `unsafe` Vulkan FFI operations are isolated strictly inside private
//!   low-level wrappers (`instance`, `device`, `allocator`, `buffer`, `shader`,
//!   `descriptor`, `pipeline`, `sync`, `profiler`, `command`) with explicit
//!   `// SAFETY:` invariants covering handle validity, parent lifetime, bounds,
//!   alignment, external synchronization, in-flight retention, and destruction order.
//! - Public APIs expose safe RAII Rust handles only; no raw Vulkan handles leak
//!   into `engine-backend`, `engine-models`, `engine-format`, `engine-kvcache`,
//!   or `engine-cli`.
//! - Native packed quantized GPU operators (Runtime 6D), GPU weight streaming
//!   (Runtime 6F), and sparse GPU MoE execution (Runtime 6G) remain fail-closed
//!   through [`VkBackend`].
#![deny(unsafe_code)]

pub mod allocator;
pub mod backend;
pub mod benchmark;
pub mod buffer;
pub mod capabilities;
pub mod command;
pub mod config;
pub mod descriptor;
pub mod device;
pub mod diagnostics;
pub mod error;
pub mod instance;
pub mod kvcache;
pub mod memory;
pub mod pipeline;
pub mod profiler;
pub mod resource;
pub mod scope;
pub mod shader;
pub mod staging;
pub mod sync;
pub mod tensor;
pub mod transfer;

pub use allocator::{VkAllocation, VkMemoryManager};
pub use backend::{
    VkAttentionDispatchStats, VkBackend, VkDenseSelfTestReport, VkModelMemoryEstimate,
};
pub use benchmark::{VkBenchmarkOperator, VkDenseBenchmarkConfig, VkDenseBenchmarkReport};
pub use buffer::{
    validate_byte_range, validate_device_match, validate_storage_descriptor_range, VkBuffer,
    VkBufferUsage,
};
pub use capabilities::{
    admit_runtime_features, format_uuid, has_non_coherent_host_visible_memory,
    is_unified_memory_architecture, parse_uuid, select_compute_queue_family,
    select_physical_device, validate_selected_device, VkApiVersion, VkDeviceCapabilities,
    VkDeviceInfo, VkDeviceKind, VkDeviceLimits, VkEnabledRuntimeFeatures,
    VkImplementedCapabilities, VkMemoryHeapInfo, VkMemoryTypeInfo, VkOptionalHardwareFeatures,
    VkPciBusInfo, VkQualificationStatus, VkQueueFamilyInfo, FOUNDATION_MIN_PUSH_CONSTANT_BYTES,
    FOUNDATION_WORKGROUP_SIZE_X, MIN_REQUIRED_VULKAN_API,
};
pub use command::{VkCommandBatch, VkCommandExecutor, VkCommandExecutorStats, VkSubmission};
pub use config::{
    VkBackendConfig, VkDeviceSelector, VkMemoryBudgetConfig, VkValidationConfig,
    DEFAULT_DESCRIPTOR_POOL_SETS, DEFAULT_MAX_ACTIVATION_POOL_BYTES, DEFAULT_MAX_ALLOCATION_COUNT,
    DEFAULT_MAX_BATCH_DISPATCHES, DEFAULT_MAX_CACHED_PIPELINES, DEFAULT_MAX_CONTEXT_LEN,
    DEFAULT_MAX_DEVICE_LOCAL_BYTES, DEFAULT_MAX_HOST_VISIBLE_BYTES, DEFAULT_MAX_IN_FLIGHT_BYTES,
    DEFAULT_MAX_IN_FLIGHT_SUBMISSIONS, DEFAULT_MAX_KV_CACHE_BYTES_VK, DEFAULT_MAX_SCRATCH_BYTES,
    DEFAULT_MAX_STAGING_BYTES, DEFAULT_SLAB_SIZE_BYTES, DEFAULT_STAGING_CHUNK_BYTES,
    DEFAULT_SUBMISSION_TIMEOUT,
};
pub use descriptor::{VkDescriptorManager, VkDescriptorStats, VkStorageBinding};
pub use device::VkDeviceId;
pub use diagnostics::{
    generate_deterministic_self_test_inputs, verify_chained_add_scale_reference, VkDeviceContext,
    VkDeviceInspectionReport, VkNumericalComparison, VkSelfTestConfig, VkSelfTestReport,
};
pub use error::{VkBackendError, VkResult};
pub use instance::{
    VkInstanceContext, VkValidationLog, VkValidationMessage, VkValidationSeverity,
    KHRONOS_VALIDATION_LAYER,
};
pub use kvcache::{
    checked_kv_head_byte_offset, checked_kv_layer_buffer_bytes, VkKvCache, VkKvCacheMemoryDetails,
    VkKvTransactionState, ATTN_PREFILL_TILE_BQ, ATTN_STATUS_FLAG_BOUNDS,
    ATTN_STATUS_FLAG_INVALID_DENOM, ATTN_STATUS_FLAG_NON_FINITE, ATTN_TILE_BC, MAX_ATTN_HEAD_DIM,
};
pub use memory::{
    align_non_coherent_range, align_up, lcm_alignment, select_memory_type, AlignedNonCoherentRange,
    BackingReservation, VkBudgetLedger, VkBufferRole, VkHeapAccounting, VkMemoryLocation,
    VkMemoryStats,
};
pub use pipeline::{
    compute_dispatch_grid_2d, compute_dispatch_groups_1d, validate_dispatch_groups,
    validate_push_constants, validate_workgroup_size, VkComputePipeline, VkComputePipelineDesc,
    VkPipelineRegistry, VkPipelineStats, VkPushConstants,
};
pub use profiler::{
    compute_gpu_timestamp_delta_ns, VkExecutionStats, VkProfiler, VkSubmissionTiming,
};
pub use resource::DeferredReleaseQueue;
pub use scope::{VkExecutionScopeGuard, VkExecutionScopeStats};
pub use shader::{
    validate_spirv_bytes, AttentionShader, DenseShader, FoundationShader, ShaderArtifactInfo,
    SpirvHeaderInfo, VkShaderModule, SPIRV_MAGIC,
};
pub use staging::{VkStagingBuffer, VkStagingKind, VkStagingPool, VkStagingStats};
pub use sync::{VkBarrierKind, VkCommandState, VkSubmissionState};
pub use tensor::{
    checked_f32_byte_len, checked_tensor_numel, compute_aligned_f32_view_binding,
    compute_dense_weight_physical_bytes, VkActivationPool, VkActivationPoolStats, VkTensor,
    VkTensorLayout, VkTensorReadiness, VkWeight,
};
pub use transfer::{VkTransferEngine, VkTransferReceipt};
