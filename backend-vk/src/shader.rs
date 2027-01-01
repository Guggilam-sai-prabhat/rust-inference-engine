//! Native SPIR-V shader validation, embedded foundation compute modules, and
//! RAII `VkShaderModule` ownership.
//!
//! Runtime execution loads offline-compiled, `spirv-val`-verified SPIR-V bytes
//! directly with zero runtime GLSL compiler dependency.

use crate::capabilities::{VkApiVersion, FOUNDATION_WORKGROUP_SIZE_X};
use crate::device::VkDeviceCore;
use crate::error::{VkBackendError, VkResult};
use ash::vk;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Standard SPIR-V binary magic number (`0x07230203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Embedded offline-compiled, `spirv-val`-validated SPIR-V binaries for Runtime 6A.
const VECTOR_ADD_SPV: &[u8] = include_bytes!("../shaders/spv/vector_add.comp.spv");
const VECTOR_SCALE_SPV: &[u8] = include_bytes!("../shaders/spv/vector_scale.comp.spv");
const COPY_BYTES_SPV: &[u8] = include_bytes!("../shaders/spv/copy_bytes.comp.spv");

/// Embedded foundation compute shaders used to validate the Vulkan backend infrastructure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoundationShader {
    /// Shader A: `output[i] = input_a[i] + input_b[i]` (3 storage buffers, 4 B push constant).
    VectorAddF32,
    /// Shader B: `output[i] = input[i] * scale` (2 storage buffers, 8 B push constant).
    VectorScaleF32,
    /// Shader C: `dst_words[i] = src_words[i] ^ xor_mask` (2 storage buffers, 8 B push constant).
    CopyWordsU32,
}

/// Metadata & reproducible provenance for an embedded foundation shader.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShaderArtifactInfo {
    pub name: String,
    pub entry_point: String,
    pub workgroup_size: [u32; 3],
    pub storage_buffer_count: u32,
    pub push_constant_bytes: u32,
    pub source_file: String,
    pub source_sha256: String,
    pub spv_file: String,
    pub spv_bytes: usize,
    pub spv_sha256: String,
    pub target_vulkan_env: String,
    pub target_spv: String,
}

impl FoundationShader {
    pub const ALL: [Self; 3] = [Self::VectorAddF32, Self::VectorScaleF32, Self::CopyWordsU32];

    pub const fn name(self) -> &'static str {
        match self {
            Self::VectorAddF32 => "vector_add",
            Self::VectorScaleF32 => "vector_scale",
            Self::CopyWordsU32 => "copy_bytes",
        }
    }

    pub const fn spv_bytes(self) -> &'static [u8] {
        match self {
            Self::VectorAddF32 => VECTOR_ADD_SPV,
            Self::VectorScaleF32 => VECTOR_SCALE_SPV,
            Self::CopyWordsU32 => COPY_BYTES_SPV,
        }
    }

    pub const fn storage_buffer_count(self) -> u32 {
        match self {
            Self::VectorAddF32 => 3,
            Self::VectorScaleF32 | Self::CopyWordsU32 => 2,
        }
    }

    pub const fn push_constant_bytes(self) -> u32 {
        match self {
            Self::VectorAddF32 => 4,
            Self::VectorScaleF32 | Self::CopyWordsU32 => 8,
        }
    }

    pub const fn workgroup_size(self) -> [u32; 3] {
        [FOUNDATION_WORKGROUP_SIZE_X, 1, 1]
    }

    pub fn artifact_info(self) -> ShaderArtifactInfo {
        match self {
            Self::VectorAddF32 => ShaderArtifactInfo {
                name: "vector_add".into(),
                entry_point: "main".into(),
                workgroup_size: [256, 1, 1],
                storage_buffer_count: 3,
                push_constant_bytes: 4,
                source_file: "backend-vk/shaders/vector_add.comp".into(),
                source_sha256: "edf1205ee506b2aff628abf036bcdc79e0538ccf1369da2e7afd048a5aca6632"
                    .into(),
                spv_file: "backend-vk/shaders/spv/vector_add.comp.spv".into(),
                spv_bytes: VECTOR_ADD_SPV.len(),
                spv_sha256: "c933f211fa3a93d6fc4fd977bb6a93ffac1d1715f62f9a80499c03c64f4f0342"
                    .into(),
                target_vulkan_env: "vulkan1.2".into(),
                target_spv: "spv1.5".into(),
            },
            Self::VectorScaleF32 => ShaderArtifactInfo {
                name: "vector_scale".into(),
                entry_point: "main".into(),
                workgroup_size: [256, 1, 1],
                storage_buffer_count: 2,
                push_constant_bytes: 8,
                source_file: "backend-vk/shaders/vector_scale.comp".into(),
                source_sha256: "6aca753d540e21d70da44736dcb3ce29ee9e4d0dd8e838e02909e5b4df4f8396"
                    .into(),
                spv_file: "backend-vk/shaders/spv/vector_scale.comp.spv".into(),
                spv_bytes: VECTOR_SCALE_SPV.len(),
                spv_sha256: "10cdb5fddf693aa5d07228b828730fad8ed07d049fe7352b34ded02790ee656c"
                    .into(),
                target_vulkan_env: "vulkan1.2".into(),
                target_spv: "spv1.5".into(),
            },
            Self::CopyWordsU32 => ShaderArtifactInfo {
                name: "copy_bytes".into(),
                entry_point: "main".into(),
                workgroup_size: [256, 1, 1],
                storage_buffer_count: 2,
                push_constant_bytes: 8,
                source_file: "backend-vk/shaders/copy_bytes.comp".into(),
                source_sha256: "20c73c413909e1223ea3972c11c262576e5e2496d152badf59c4c961bcbf37d6"
                    .into(),
                spv_file: "backend-vk/shaders/spv/copy_bytes.comp.spv".into(),
                spv_bytes: COPY_BYTES_SPV.len(),
                spv_sha256: "ec32fcdf55b157dd8d3e5d9ad46068c345644e7c52637893367f7a26779a20f0"
                    .into(),
                target_vulkan_env: "vulkan1.2".into(),
                target_spv: "spv1.5".into(),
            },
        }
    }
}

/// Parsed SPIR-V binary header summary returned by [`validate_spirv_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpirvHeaderInfo {
    pub spv_major: u8,
    pub spv_minor: u8,
    pub id_bound: u32,
    pub word_count: usize,
    pub instruction_count: usize,
}

/// Validate SPIR-V binary framing, alignment, header, instruction boundaries, and
/// target Vulkan API version compatibility BEFORE calling `vkCreateShaderModule`.
///
/// Note: Framing validation catches malformed/corrupted/incompatible binaries at
/// runtime; full semantic SPIR-V validation is performed offline via `spirv-val`.
pub fn validate_spirv_bytes(
    bytes: &[u8],
    device_api_version: VkApiVersion,
) -> VkResult<(Vec<u32>, SpirvHeaderInfo)> {
    if bytes.is_empty() {
        return Err(VkBackendError::ShaderValidationFailed(
            "SPIR-V binary is empty".into(),
        ));
    }
    if bytes.len() % 4 != 0 {
        return Err(VkBackendError::ShaderValidationFailed(format!(
            "SPIR-V byte length {} is not 4-byte word aligned",
            bytes.len()
        )));
    }
    if bytes.len() < 20 {
        return Err(VkBackendError::ShaderValidationFailed(format!(
            "SPIR-V binary length {} is shorter than the 20-byte header",
            bytes.len()
        )));
    }

    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();

    if words[0] != SPIRV_MAGIC {
        return Err(VkBackendError::ShaderValidationFailed(format!(
            "invalid SPIR-V magic 0x{:08x}, expected 0x{:08x}",
            words[0], SPIRV_MAGIC
        )));
    }

    let version_word = words[1];
    if (version_word & 0xFF00_00FF) != 0 {
        return Err(VkBackendError::ShaderValidationFailed(format!(
            "invalid SPIR-V version word 0x{version_word:08x} (reserved bits non-zero)"
        )));
    }
    let spv_major = ((version_word >> 16) & 0xFF) as u8;
    let spv_minor = ((version_word >> 8) & 0xFF) as u8;
    if spv_major != 1 || spv_minor > 6 {
        return Err(VkBackendError::ShaderValidationFailed(format!(
            "unsupported SPIR-V version {spv_major}.{spv_minor}"
        )));
    }
    // Vulkan 1.2 supports up to SPIR-V 1.5; SPIR-V 1.6 requires Vulkan 1.3+.
    let max_spv_minor = if device_api_version.meets(VkApiVersion::new(1, 3, 0)) {
        6
    } else if device_api_version.meets(VkApiVersion::new(1, 2, 0)) {
        5
    } else {
        3
    };
    if spv_minor > max_spv_minor {
        return Err(VkBackendError::ShaderValidationFailed(format!(
            "SPIR-V {spv_major}.{spv_minor} exceeds maximum SPIR-V 1.{max_spv_minor} supported by device Vulkan {device_api_version}"
        )));
    }

    let id_bound = words[3];
    if id_bound == 0 {
        return Err(VkBackendError::ShaderValidationFailed(
            "SPIR-V ID bound must be positive".into(),
        ));
    }
    if words[4] != 0 {
        return Err(VkBackendError::ShaderValidationFailed(format!(
            "SPIR-V reserved schema word must be 0, got {}",
            words[4]
        )));
    }

    // Walk instruction framing to ensure no truncated or zero-length instructions exist.
    let mut cursor = 5usize;
    let mut instruction_count = 0usize;
    while cursor < words.len() {
        let word_count = (words[cursor] >> 16) as usize;
        if word_count == 0 {
            return Err(VkBackendError::ShaderValidationFailed(format!(
                "SPIR-V instruction at word offset {cursor} has zero word count"
            )));
        }
        let next = cursor.checked_add(word_count).ok_or_else(|| {
            VkBackendError::ShaderValidationFailed("instruction offset overflow".into())
        })?;
        if next > words.len() {
            return Err(VkBackendError::ShaderValidationFailed(format!(
                "truncated SPIR-V instruction at word {cursor} (declared {word_count} words, only {} remaining)",
                words.len() - cursor
            )));
        }
        cursor = next;
        instruction_count += 1;
    }

    if instruction_count == 0 {
        return Err(VkBackendError::ShaderValidationFailed(
            "SPIR-V module contains zero instructions".into(),
        ));
    }

    let info = SpirvHeaderInfo {
        spv_major,
        spv_minor,
        id_bound,
        word_count: words.len(),
        instruction_count,
    };
    Ok((words, info))
}

/// Safe RAII wrapper over a validated `vk::ShaderModule`.
pub struct VkShaderModule {
    core: Arc<VkDeviceCore>,
    module: vk::ShaderModule,
    header: SpirvHeaderInfo,
}

impl VkShaderModule {
    /// Validate SPIR-V binary framing and create a Vulkan shader module on `core`.
    pub(crate) fn from_spirv_bytes(core: Arc<VkDeviceCore>, bytes: &[u8]) -> VkResult<Self> {
        core.ensure_usable("create_shader_module")?;
        let (words, header) = validate_spirv_bytes(bytes, core.info.api_version)?;
        let create_info = vk::ShaderModuleCreateInfo::default().code(&words);

        // SAFETY:
        // - `core.device` is valid.
        // - `words` is a validated, 4-byte-aligned SPIR-V word buffer compatible with `core.info.api_version`.
        #[allow(unsafe_code)]
        let module =
            unsafe { core.device.create_shader_module(&create_info, None) }.map_err(|e| {
                if e == vk::Result::ERROR_DEVICE_LOST {
                    core.mark_device_lost();
                    VkBackendError::DeviceLost {
                        op: "create_shader_module",
                        message: "device lost during vkCreateShaderModule".into(),
                    }
                } else {
                    VkBackendError::ShaderCreationFailed {
                        code: e.as_raw(),
                        message: format!("vkCreateShaderModule failed: {e:?}"),
                    }
                }
            })?;

        Ok(Self {
            core,
            module,
            header,
        })
    }

    pub fn header_info(&self) -> SpirvHeaderInfo {
        self.header
    }

    pub(crate) fn raw(&self) -> vk::ShaderModule {
        self.module
    }
}

impl Drop for VkShaderModule {
    fn drop(&mut self) {
        // SAFETY:
        // - `self.core.device` and `self.module` are valid; shader modules may be
        //   destroyed safely after `vkCreateComputePipelines` returns.
        #[allow(unsafe_code)]
        unsafe {
            self.core.device.destroy_shader_module(self.module, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_foundation_shaders_pass_spirv_framing_validation() {
        for shader in FoundationShader::ALL {
            let (words, hdr) =
                validate_spirv_bytes(shader.spv_bytes(), VkApiVersion::new(1, 2, 0)).unwrap();
            assert_eq!(words[0], SPIRV_MAGIC);
            assert_eq!((hdr.spv_major, hdr.spv_minor), (1, 5));
            assert!(hdr.instruction_count > 10);
            assert_eq!(shader.artifact_info().spv_bytes, shader.spv_bytes().len());
        }
    }

    #[test]
    fn malformed_spirv_inputs_are_rejected_before_driver_call() {
        let vk12 = VkApiVersion::new(1, 2, 0);
        // Empty
        assert!(matches!(
            validate_spirv_bytes(&[], vk12),
            Err(VkBackendError::ShaderValidationFailed(_))
        ));
        // Unaligned length
        assert!(matches!(
            validate_spirv_bytes(&[1, 2, 3, 4, 5], vk12),
            Err(VkBackendError::ShaderValidationFailed(_))
        ));
        // Wrong magic
        assert!(matches!(
            validate_spirv_bytes(&[0u8; 24], vk12),
            Err(VkBackendError::ShaderValidationFailed(_))
        ));
        // SPIR-V 1.6 rejected on Vulkan 1.2 device
        let mut spv16 = Vec::new();
        for w in [SPIRV_MAGIC, 0x0001_0600, 0, 10, 0, (1u32 << 16)] {
            spv16.extend_from_slice(&w.to_le_bytes());
        }
        assert!(matches!(
            validate_spirv_bytes(&spv16, vk12),
            Err(VkBackendError::ShaderValidationFailed(_))
        ));
        assert!(validate_spirv_bytes(&spv16, VkApiVersion::new(1, 3, 0)).is_ok());

        // Truncated instruction rejected
        let mut trunc = Vec::new();
        for w in [SPIRV_MAGIC, 0x0001_0500, 0, 10, 0, (8u32 << 16)] {
            trunc.extend_from_slice(&w.to_le_bytes());
        }
        assert!(matches!(
            validate_spirv_bytes(&trunc, vk12),
            Err(VkBackendError::ShaderValidationFailed(_))
        ));
    }
}
