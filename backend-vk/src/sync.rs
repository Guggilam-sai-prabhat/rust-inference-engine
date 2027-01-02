//! Synchronization primitives, explicit memory barriers, submission state machine,
//! and optional Vulkan 1.2 timeline semaphore progression.

use crate::device::VkDeviceCore;
use crate::error::{VkBackendError, VkResult};
use ash::vk;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Explicit memory dependency patterns enforced between Vulkan commands.
///
/// Never relies on recording order alone and never uses `vkDeviceWaitIdle` as
/// a routine inter-operation barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VkBarrierKind {
    /// Host/staging transfer write -> Compute shader read.
    UploadToCompute,
    /// Compute shader write -> Subsequent compute shader read/write.
    ComputeToCompute,
    /// Compute shader read -> Subsequent compute shader write (WAR hazard).
    ComputeReadToWrite,
    /// Compute shader write -> Transfer read (for GPU->host readback or D2D copy).
    ComputeToReadback,
    /// Device-to-device transfer write -> Compute shader read.
    CopyToCompute,
    /// Transfer write -> Transfer read/write.
    TransferToTransfer,
    /// Transfer write into readback staging buffer -> Host read after fence completion.
    TransferToHost,
    /// Transfer fill (`vkCmdFillBuffer`) -> Compute shader read or Transfer read.
    FillToComputeAndTransfer,
    /// Compute shader write -> Subsequent compute read/write OR transfer read (batch split boundary).
    ComputeToComputeAndTransfer,
    /// Compute shader write to host-visible status buffer -> Host read after fence completion.
    ComputeToHost,
}

impl VkBarrierKind {
    /// Convert into portable Vulkan 1.2 baseline pipeline stages and memory access masks.
    pub(crate) fn stages_and_access(
        self,
    ) -> (
        vk::PipelineStageFlags,
        vk::PipelineStageFlags,
        vk::AccessFlags,
        vk::AccessFlags,
    ) {
        match self {
            Self::UploadToCompute | Self::CopyToCompute => (
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
            ),
            Self::ComputeToCompute => (
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            ),
            Self::ComputeReadToWrite => (
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ,
                vk::AccessFlags::SHADER_WRITE,
            ),
            Self::ComputeToReadback => (
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            ),
            Self::TransferToTransfer => (
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
            ),
            Self::TransferToHost => (
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::HOST_READ,
            ),
            Self::FillToComputeAndTransfer => (
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
            ),
            Self::ComputeToComputeAndTransfer => (
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ,
            ),
            Self::ComputeToHost => (
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::HOST_READ,
            ),
        }
    }
}

/// Lifecycle state of one GPU submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VkSubmissionState {
    Submitted,
    Completed,
    TimedOutStillInFlight,
    Failed,
}

impl VkSubmissionState {
    /// Validate legal state transitions for a submission record.
    pub fn transition(self, next: Self) -> VkResult<Self> {
        let valid = matches!(
            (self, next),
            (Self::Submitted, Self::Completed)
                | (Self::Submitted, Self::TimedOutStillInFlight)
                | (Self::Submitted, Self::Failed)
                | (Self::TimedOutStillInFlight, Self::Completed)
                | (Self::TimedOutStillInFlight, Self::TimedOutStillInFlight)
                | (Self::TimedOutStillInFlight, Self::Failed)
                | (Self::Completed, Self::Completed)
        );
        if valid {
            Ok(next)
        } else {
            Err(VkBackendError::InternalState(format!(
                "invalid submission state transition: {self:?} -> {next:?}"
            )))
        }
    }
}

/// Lifecycle state of a pooled command buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VkCommandState {
    Available,
    Recording,
    Executable,
    Submitted,
    Completed,
    Recycled,
}

impl VkCommandState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Available => "available",
            Self::Recording => "recording",
            Self::Executable => "executable",
            Self::Submitted => "submitted",
            Self::Completed => "completed",
            Self::Recycled => "recycled",
        }
    }

    /// Enforce strict Vulkan command buffer lifecycle transitions.
    pub fn transition(self, next: Self) -> VkResult<Self> {
        let valid = matches!(
            (self, next),
            (Self::Available, Self::Recording)
                | (Self::Recording, Self::Executable)
                | (Self::Recording, Self::Recycled)
                | (Self::Executable, Self::Submitted)
                | (Self::Executable, Self::Recycled)
                | (Self::Submitted, Self::Completed)
                | (Self::Completed, Self::Recycled)
                | (Self::Recycled, Self::Available)
        );
        if valid {
            Ok(next)
        } else {
            Err(VkBackendError::CommandStateViolation {
                expected: next.as_str(),
                actual: self.as_str(),
            })
        }
    }
}

/// Optional Vulkan 1.2 timeline semaphore accompanying baseline fences when enabled.
pub(crate) struct VkTimelineSemaphore {
    core: Arc<VkDeviceCore>,
    semaphore: vk::Semaphore,
    next_value: AtomicU64,
}

impl VkTimelineSemaphore {
    pub(crate) fn try_create(core: Arc<VkDeviceCore>) -> VkResult<Option<Self>> {
        if !core.enabled_features.timeline_semaphore {
            return Ok(None);
        }
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        // SAFETY: `core.device` is valid and `timelineSemaphore` feature was enabled on it.
        #[allow(unsafe_code)]
        let semaphore =
            unsafe { core.device.create_semaphore(&create_info, None) }.map_err(|e| {
                core.map_vk_result(
                    "create_timeline_semaphore",
                    e,
                    "vkCreateSemaphore(TIMELINE) failed",
                )
            })?;
        Ok(Some(Self {
            core,
            semaphore,
            next_value: AtomicU64::new(1),
        }))
    }

    pub(crate) fn raw(&self) -> vk::Semaphore {
        self.semaphore
    }

    pub(crate) fn next_signal_value(&self) -> u64 {
        self.next_value.fetch_add(1, Ordering::AcqRel)
    }

    pub(crate) fn current_completed_value(&self) -> VkResult<u64> {
        // SAFETY: `self.core.device` and `self.semaphore` are valid timeline handles.
        #[allow(unsafe_code)]
        unsafe { self.core.device.get_semaphore_counter_value(self.semaphore) }.map_err(|e| {
            self.core.map_vk_result(
                "get_semaphore_counter_value",
                e,
                "vkGetSemaphoreCounterValue failed",
            )
        })
    }
}

impl Drop for VkTimelineSemaphore {
    fn drop(&mut self) {
        // SAFETY: `self.core.device` and `self.semaphore` are valid; `VkCommandExecutor`
        // waits for all active submissions before dropping `VkTimelineSemaphore`.
        #[allow(unsafe_code)]
        unsafe {
            self.core.device.destroy_semaphore(self.semaphore, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_state_machine_enforces_valid_transitions_only() {
        let mut st = VkCommandState::Available;
        st = st.transition(VkCommandState::Recording).unwrap();
        // Cannot submit while still recording.
        assert!(matches!(
            st.transition(VkCommandState::Submitted),
            Err(VkBackendError::CommandStateViolation { .. })
        ));
        st = st.transition(VkCommandState::Executable).unwrap();
        st = st.transition(VkCommandState::Submitted).unwrap();
        // Cannot recycle before completion!
        assert!(matches!(
            st.transition(VkCommandState::Recycled),
            Err(VkBackendError::CommandStateViolation { .. })
        ));
        st = st.transition(VkCommandState::Completed).unwrap();
        st = st.transition(VkCommandState::Recycled).unwrap();
        st = st.transition(VkCommandState::Available).unwrap();
        assert_eq!(st, VkCommandState::Available);
    }

    #[test]
    fn submission_state_machine_handles_timeout_then_completion() {
        let st = VkSubmissionState::Submitted;
        let st = st
            .transition(VkSubmissionState::TimedOutStillInFlight)
            .unwrap();
        // Timeout does NOT finalize; later completion is valid.
        let st = st.transition(VkSubmissionState::Completed).unwrap();
        // Completed cannot regress to Failed or TimedOut.
        assert!(st
            .transition(VkSubmissionState::TimedOutStillInFlight)
            .is_err());
        assert!(st.transition(VkSubmissionState::Failed).is_err());
    }
}
