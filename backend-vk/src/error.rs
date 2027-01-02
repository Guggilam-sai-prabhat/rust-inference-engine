//! Structured error types for the native Vulkan compute backend (`#![forbid(unsafe_code)]`).

use engine_backend::BackendError;
use thiserror::Error;

/// Structured errors returned by native Vulkan compute operations.
///
/// All initialization, allocation, validation, transfer, submission, timeout,
/// and device-lost failures propagate as explicit Rust errors rather than
/// panicking or silently falling back to CPU execution.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum VkBackendError {
    #[error("Vulkan loader unavailable: {0}")]
    LoaderUnavailable(String),

    #[error("Vulkan instance creation failed (VkResult={code}): {message}")]
    InstanceCreationFailed { code: i32, message: String },

    #[error(
        "unsupported Vulkan API version for {component}: required >= {required}, found {found}"
    )]
    UnsupportedApiVersion {
        component: &'static str,
        required: String,
        found: String,
    },

    #[error("no compatible Vulkan compute device found: {0}")]
    NoCompatibleDevice(String),

    #[error("invalid Vulkan device selection: {0}")]
    InvalidDeviceSelection(String),

    #[error(
        "selected Vulkan device #{device_index} ({device_name:?}) is a software Vulkan implementation; pass allow_software_device / --allow-software-vulkan to opt in explicitly"
    )]
    SoftwareDeviceDisallowed {
        device_index: usize,
        device_name: String,
    },

    #[error("unsupported Vulkan feature {feature:?}: {reason}")]
    UnsupportedFeature { feature: String, reason: String },

    #[error("requested Vulkan validation layer {layer:?} is not installed or unavailable")]
    ValidationLayerUnavailable { layer: String },

    #[error("Vulkan logical device creation failed (VkResult={code}): {message}")]
    DeviceCreationFailed { code: i32, message: String },

    #[error("{op}: invalid buffer range: {message}")]
    InvalidBufferRange { op: &'static str, message: String },

    #[error("{op}: invalid argument: {message}")]
    InvalidArgument { op: &'static str, message: String },

    #[error(
        "{op}: cross-device Vulkan resource mismatch (expected device id {expected_device}, got {actual_device})"
    )]
    CrossDeviceResource {
        op: &'static str,
        expected_device: u64,
        actual_device: u64,
    },

    #[error("{op}: checked arithmetic overflow")]
    ArithmeticOverflow { op: &'static str },

    #[error(
        "Vulkan {category} memory budget exceeded: requested {requested_bytes} bytes with {current_bytes} bytes active (budget {budget_bytes} bytes)"
    )]
    BudgetExceeded {
        category: &'static str,
        requested_bytes: u64,
        current_bytes: u64,
        budget_bytes: u64,
    },

    #[error("Vulkan allocation count limit exceeded: {current} active allocations (max {max})")]
    AllocationCountExceeded { current: u32, max: u32 },

    #[error(
        "Vulkan driver allocation failed (VkResult={code}, memory_type={memory_type_index}, bytes={requested_bytes}): {message}"
    )]
    DriverAllocationFailed {
        code: i32,
        requested_bytes: u64,
        memory_type_index: u32,
        message: String,
    },

    #[error("SPIR-V shader validation failed: {0}")]
    ShaderValidationFailed(String),

    #[error("Vulkan shader module creation failed (VkResult={code}): {message}")]
    ShaderCreationFailed { code: i32, message: String },

    #[error("Vulkan compute pipeline creation failed (VkResult={code}): {message}")]
    PipelineCreationFailed { code: i32, message: String },

    #[error("Vulkan descriptor allocation or update failed (VkResult={code}): {message}")]
    DescriptorAllocationFailed { code: i32, message: String },

    #[error("invalid command buffer state transition: expected {expected}, found {actual}")]
    CommandStateViolation {
        expected: &'static str,
        actual: &'static str,
    },

    #[error("Vulkan command recording failed (VkResult={code}): {message}")]
    CommandRecordingFailed { code: i32, message: String },

    #[error("Vulkan queue submission failed (VkResult={code}): {message}")]
    SubmissionFailed { code: i32, message: String },

    #[error("{op}: GPU completion timed out after {timeout_ms} ms (in-flight resources retained)")]
    Timeout { op: &'static str, timeout_ms: u64 },

    #[error("{op}: Vulkan device lost (VK_ERROR_DEVICE_LOST): {message}")]
    DeviceLost { op: &'static str, message: String },

    #[error("Vulkan validation layer reported {message_count} error(s); first: {first_message}")]
    ValidationError {
        message_count: usize,
        first_message: String,
    },

    #[error("Vulkan inference operation {op:?} is not yet implemented: {detail}")]
    UnsupportedInferenceOperation { op: &'static str, detail: String },

    #[error("Vulkan execution scope conflict: {0}")]
    ExecutionScopeConflict(String),

    #[error("{op}: invalid tensor state: {message}")]
    InvalidTensorState { op: &'static str, message: String },

    #[error("Vulkan backend internal synchronization error: {0}")]
    InternalState(String),
}

pub type VkResult<T> = std::result::Result<T, VkBackendError>;

impl VkBackendError {
    /// Returns `true` if this error represents `VK_ERROR_DEVICE_LOST`.
    #[inline]
    pub const fn is_device_lost(&self) -> bool {
        matches!(self, Self::DeviceLost { .. })
    }

    /// Map a raw `ash::vk::Result` into a structured [`VkBackendError`],
    /// preserving `VK_ERROR_DEVICE_LOST` explicitly.
    pub(crate) fn from_vk_result(
        op: &'static str,
        result: ash::vk::Result,
        context: impl Into<String>,
    ) -> Self {
        let message = context.into();
        if result == ash::vk::Result::ERROR_DEVICE_LOST {
            Self::DeviceLost { op, message }
        } else {
            Self::SubmissionFailed {
                code: result.as_raw(),
                message: format!("{op}: {message} ({result:?})"),
            }
        }
    }
}

impl From<VkBackendError> for BackendError {
    fn from(err: VkBackendError) -> Self {
        match err {
            VkBackendError::BudgetExceeded { .. }
            | VkBackendError::AllocationCountExceeded { .. }
            | VkBackendError::DriverAllocationFailed { .. } => {
                BackendError::ResourceLimit(err.to_string())
            }
            VkBackendError::InvalidArgument { op, message }
            | VkBackendError::InvalidBufferRange { op, message } => {
                BackendError::InvalidArgument { op, message }
            }
            VkBackendError::UnsupportedInferenceOperation { op, detail } => {
                BackendError::Execution {
                    op,
                    message: format!("unsupported Vulkan inference operation: {detail}"),
                }
            }
            VkBackendError::InvalidTensorState { op, message } => {
                BackendError::Execution { op, message }
            }
            VkBackendError::ExecutionScopeConflict(message) => BackendError::Execution {
                op: "vulkan.execution_scope",
                message,
            },
            other => BackendError::Execution {
                op: "vulkan",
                message: other.to_string(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_formatting_and_device_lost_classification() {
        let lost = VkBackendError::from_vk_result(
            "queue_submit",
            ash::vk::Result::ERROR_DEVICE_LOST,
            "simulated loss",
        );
        assert!(lost.is_device_lost());
        assert!(lost.to_string().contains("VK_ERROR_DEVICE_LOST"));

        let budget = VkBackendError::BudgetExceeded {
            category: "device_local",
            requested_bytes: 1024,
            current_bytes: 512,
            budget_bytes: 1024,
        };
        assert!(!budget.is_device_lost());
        let backend_err: BackendError = budget.into();
        assert!(matches!(backend_err, BackendError::ResourceLimit(_)));
    }
}
