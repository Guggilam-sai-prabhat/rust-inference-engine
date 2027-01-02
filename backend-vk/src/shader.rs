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

/// Embedded offline-compiled, `spirv-val`-validated SPIR-V binaries for Runtime 6B dense operators.
const DENSE_DECODE_VERIFY_SPV: &[u8] =
    include_bytes!("../shaders/spv/dense_decode_verify.comp.spv");
const DENSE_EMBEDDING_F32_SPV: &[u8] =
    include_bytes!("../shaders/spv/dense_embedding_f32.comp.spv");
const DENSE_EMBEDDING_F16_SPV: &[u8] =
    include_bytes!("../shaders/spv/dense_embedding_f16.comp.spv");
const DENSE_EMBEDDING_BF16_SPV: &[u8] =
    include_bytes!("../shaders/spv/dense_embedding_bf16.comp.spv");
const DENSE_MATVEC_F32_SPV: &[u8] = include_bytes!("../shaders/spv/dense_matvec_f32.comp.spv");
const DENSE_MATVEC_F16_SPV: &[u8] = include_bytes!("../shaders/spv/dense_matvec_f16.comp.spv");
const DENSE_MATVEC_BF16_SPV: &[u8] = include_bytes!("../shaders/spv/dense_matvec_bf16.comp.spv");
const DENSE_MATMUL_16X64_F32_SPV: &[u8] =
    include_bytes!("../shaders/spv/dense_matmul_16x64_f32.comp.spv");
const DENSE_MATMUL_16X64_F16_SPV: &[u8] =
    include_bytes!("../shaders/spv/dense_matmul_16x64_f16.comp.spv");
const DENSE_MATMUL_16X64_BF16_SPV: &[u8] =
    include_bytes!("../shaders/spv/dense_matmul_16x64_bf16.comp.spv");
const DENSE_MATMUL_64X64_F32_SPV: &[u8] =
    include_bytes!("../shaders/spv/dense_matmul_64x64_f32.comp.spv");
const DENSE_MATMUL_64X64_F16_SPV: &[u8] =
    include_bytes!("../shaders/spv/dense_matmul_64x64_f16.comp.spv");
const DENSE_MATMUL_64X64_BF16_SPV: &[u8] =
    include_bytes!("../shaders/spv/dense_matmul_64x64_bf16.comp.spv");
const DENSE_RMSNORM_F32_SPV: &[u8] = include_bytes!("../shaders/spv/dense_rmsnorm_f32.comp.spv");
const DENSE_RMSNORM_F16_SPV: &[u8] = include_bytes!("../shaders/spv/dense_rmsnorm_f16.comp.spv");
const DENSE_RMSNORM_BF16_SPV: &[u8] = include_bytes!("../shaders/spv/dense_rmsnorm_bf16.comp.spv");
const DENSE_ROPE_SPLIT_HALF_SPV: &[u8] =
    include_bytes!("../shaders/spv/dense_rope_split_half.comp.spv");
const DENSE_SWIGLU_SPV: &[u8] = include_bytes!("../shaders/spv/dense_swiglu.comp.spv");
const DENSE_ADD_SPV: &[u8] = include_bytes!("../shaders/spv/dense_add.comp.spv");
const OPT_MATVEC_SUBGROUP_F32_SPV: &[u8] =
    include_bytes!("../shaders/spv/opt_matvec_subgroup_f32.comp.spv");
const OPT_MATVEC_SUBGROUP_F16_SPV: &[u8] =
    include_bytes!("../shaders/spv/opt_matvec_subgroup_f16.comp.spv");
const OPT_MATVEC_SUBGROUP_BF16_SPV: &[u8] =
    include_bytes!("../shaders/spv/opt_matvec_subgroup_bf16.comp.spv");

/// Embedded offline-compiled, `spirv-val`-validated SPIR-V binaries for Runtime 6C attention & KV cache.
const ATTN_KV_APPEND_SPV: &[u8] = include_bytes!("../shaders/spv/attn_kv_append.comp.spv");
const ATTN_DECODE_GQA_SPV: &[u8] = include_bytes!("../shaders/spv/attn_decode_gqa.comp.spv");
const ATTN_PREFILL_TOKEN_MAJOR_SPV: &[u8] =
    include_bytes!("../shaders/spv/attn_prefill_token_major.comp.spv");
const ATTN_PREFILL_HEAD_MAJOR_SPV: &[u8] =
    include_bytes!("../shaders/spv/attn_prefill_head_major.comp.spv");

/// Embedded Runtime 6C portable Vulkan 1.2 attention and GPU KV cache compute shaders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionShader {
    KvAppend,
    DecodeGqa,
    PrefillTokenMajor,
    PrefillHeadMajor,
}

impl AttentionShader {
    pub const ALL: [Self; 4] = [
        Self::KvAppend,
        Self::DecodeGqa,
        Self::PrefillTokenMajor,
        Self::PrefillHeadMajor,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::KvAppend => "attn_kv_append",
            Self::DecodeGqa => "attn_decode_gqa",
            Self::PrefillTokenMajor => "attn_prefill_token_major",
            Self::PrefillHeadMajor => "attn_prefill_head_major",
        }
    }

    pub const fn spv_bytes(self) -> &'static [u8] {
        match self {
            Self::KvAppend => ATTN_KV_APPEND_SPV,
            Self::DecodeGqa => ATTN_DECODE_GQA_SPV,
            Self::PrefillTokenMajor => ATTN_PREFILL_TOKEN_MAJOR_SPV,
            Self::PrefillHeadMajor => ATTN_PREFILL_HEAD_MAJOR_SPV,
        }
    }

    pub const fn storage_buffer_count(self) -> u32 {
        match self {
            Self::KvAppend => 4,
            Self::DecodeGqa | Self::PrefillTokenMajor | Self::PrefillHeadMajor => 5,
        }
    }

    pub const fn push_constant_bytes(self) -> u32 {
        match self {
            Self::KvAppend => 32,
            Self::DecodeGqa => 44,
            Self::PrefillTokenMajor | Self::PrefillHeadMajor => 48,
        }
    }

    pub const fn workgroup_size(self) -> [u32; 3] {
        match self {
            Self::KvAppend => [FOUNDATION_WORKGROUP_SIZE_X, 1, 1],
            Self::DecodeGqa | Self::PrefillTokenMajor | Self::PrefillHeadMajor => [64, 1, 1],
        }
    }

    pub const fn shared_memory_bytes(self) -> u32 {
        match self {
            Self::KvAppend => 0,
            Self::DecodeGqa => 9_552,
            Self::PrefillTokenMajor | Self::PrefillHeadMajor => 12_720,
        }
    }

    pub const fn spv_sha256(self) -> &'static str {
        match self {
            Self::KvAppend => "7bda5c0fe5432412b2cc88e85ce7a8b8395ce0578598dc7796834c879ee45144",
            Self::DecodeGqa => "5d29ca2679ce53a30a3ca3a10a6f32e5887756ebd8892dcda465196505d426a3",
            Self::PrefillTokenMajor => {
                "e55d6e94a91af6b55679eab6e373b0842bf9c5ad378b7d10cb91e800ef882204"
            }
            Self::PrefillHeadMajor => {
                "3830345236294e5554303db8771fc4ccf24227523c5d167cc6724d586488bce1"
            }
        }
    }
}

/// Embedded Runtime 6B dense tensor compute shaders (portable Vulkan 1.2 baseline
/// plus explicitly capability-gated optional subgroup-assisted matvec kernels).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenseShader {
    DecodeVerify,
    EmbeddingF32,
    EmbeddingF16,
    EmbeddingBf16,
    MatvecF32,
    MatvecF16,
    MatvecBf16,
    Matmul16x64F32,
    Matmul16x64F16,
    Matmul16x64Bf16,
    Matmul64x64F32,
    Matmul64x64F16,
    Matmul64x64Bf16,
    RmsNormF32,
    RmsNormF16,
    RmsNormBf16,
    RopeSplitHalf,
    Swiglu,
    Add,
    OptMatvecSubgroupF32,
    OptMatvecSubgroupF16,
    OptMatvecSubgroupBf16,
}

impl DenseShader {
    pub const ALL: [Self; 22] = [
        Self::DecodeVerify,
        Self::EmbeddingF32,
        Self::EmbeddingF16,
        Self::EmbeddingBf16,
        Self::MatvecF32,
        Self::MatvecF16,
        Self::MatvecBf16,
        Self::Matmul16x64F32,
        Self::Matmul16x64F16,
        Self::Matmul16x64Bf16,
        Self::Matmul64x64F32,
        Self::Matmul64x64F16,
        Self::Matmul64x64Bf16,
        Self::RmsNormF32,
        Self::RmsNormF16,
        Self::RmsNormBf16,
        Self::RopeSplitHalf,
        Self::Swiglu,
        Self::Add,
        Self::OptMatvecSubgroupF32,
        Self::OptMatvecSubgroupF16,
        Self::OptMatvecSubgroupBf16,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::DecodeVerify => "dense_decode_verify",
            Self::EmbeddingF32 => "dense_embedding_f32",
            Self::EmbeddingF16 => "dense_embedding_f16",
            Self::EmbeddingBf16 => "dense_embedding_bf16",
            Self::MatvecF32 => "dense_matvec_f32",
            Self::MatvecF16 => "dense_matvec_f16",
            Self::MatvecBf16 => "dense_matvec_bf16",
            Self::Matmul16x64F32 => "dense_matmul_16x64_f32",
            Self::Matmul16x64F16 => "dense_matmul_16x64_f16",
            Self::Matmul16x64Bf16 => "dense_matmul_16x64_bf16",
            Self::Matmul64x64F32 => "dense_matmul_64x64_f32",
            Self::Matmul64x64F16 => "dense_matmul_64x64_f16",
            Self::Matmul64x64Bf16 => "dense_matmul_64x64_bf16",
            Self::RmsNormF32 => "dense_rmsnorm_f32",
            Self::RmsNormF16 => "dense_rmsnorm_f16",
            Self::RmsNormBf16 => "dense_rmsnorm_bf16",
            Self::RopeSplitHalf => "dense_rope_split_half",
            Self::Swiglu => "dense_swiglu",
            Self::Add => "dense_add",
            Self::OptMatvecSubgroupF32 => "opt_matvec_subgroup_f32",
            Self::OptMatvecSubgroupF16 => "opt_matvec_subgroup_f16",
            Self::OptMatvecSubgroupBf16 => "opt_matvec_subgroup_bf16",
        }
    }

    pub const fn spv_bytes(self) -> &'static [u8] {
        match self {
            Self::DecodeVerify => DENSE_DECODE_VERIFY_SPV,
            Self::EmbeddingF32 => DENSE_EMBEDDING_F32_SPV,
            Self::EmbeddingF16 => DENSE_EMBEDDING_F16_SPV,
            Self::EmbeddingBf16 => DENSE_EMBEDDING_BF16_SPV,
            Self::MatvecF32 => DENSE_MATVEC_F32_SPV,
            Self::MatvecF16 => DENSE_MATVEC_F16_SPV,
            Self::MatvecBf16 => DENSE_MATVEC_BF16_SPV,
            Self::Matmul16x64F32 => DENSE_MATMUL_16X64_F32_SPV,
            Self::Matmul16x64F16 => DENSE_MATMUL_16X64_F16_SPV,
            Self::Matmul16x64Bf16 => DENSE_MATMUL_16X64_BF16_SPV,
            Self::Matmul64x64F32 => DENSE_MATMUL_64X64_F32_SPV,
            Self::Matmul64x64F16 => DENSE_MATMUL_64X64_F16_SPV,
            Self::Matmul64x64Bf16 => DENSE_MATMUL_64X64_BF16_SPV,
            Self::RmsNormF32 => DENSE_RMSNORM_F32_SPV,
            Self::RmsNormF16 => DENSE_RMSNORM_F16_SPV,
            Self::RmsNormBf16 => DENSE_RMSNORM_BF16_SPV,
            Self::RopeSplitHalf => DENSE_ROPE_SPLIT_HALF_SPV,
            Self::Swiglu => DENSE_SWIGLU_SPV,
            Self::Add => DENSE_ADD_SPV,
            Self::OptMatvecSubgroupF32 => OPT_MATVEC_SUBGROUP_F32_SPV,
            Self::OptMatvecSubgroupF16 => OPT_MATVEC_SUBGROUP_F16_SPV,
            Self::OptMatvecSubgroupBf16 => OPT_MATVEC_SUBGROUP_BF16_SPV,
        }
    }

    pub const fn storage_buffer_count(self) -> u32 {
        match self {
            Self::DecodeVerify => 2,
            Self::EmbeddingF32
            | Self::EmbeddingF16
            | Self::EmbeddingBf16
            | Self::RmsNormF32
            | Self::RmsNormF16
            | Self::RmsNormBf16
            | Self::RopeSplitHalf
            | Self::Swiglu
            | Self::Add => 3,
            Self::MatvecF32
            | Self::MatvecF16
            | Self::MatvecBf16
            | Self::Matmul16x64F32
            | Self::Matmul16x64F16
            | Self::Matmul16x64Bf16
            | Self::Matmul64x64F32
            | Self::Matmul64x64F16
            | Self::Matmul64x64Bf16
            | Self::OptMatvecSubgroupF32
            | Self::OptMatvecSubgroupF16
            | Self::OptMatvecSubgroupBf16 => 4,
        }
    }

    pub const fn push_constant_bytes(self) -> u32 {
        match self {
            Self::DecodeVerify
            | Self::EmbeddingF32
            | Self::EmbeddingF16
            | Self::EmbeddingBf16
            | Self::Swiglu
            | Self::Add => 16,
            Self::RmsNormF32 | Self::RmsNormF16 | Self::RmsNormBf16 => 20,
            Self::MatvecF32
            | Self::MatvecF16
            | Self::MatvecBf16
            | Self::Matmul16x64F32
            | Self::Matmul16x64F16
            | Self::Matmul16x64Bf16
            | Self::Matmul64x64F32
            | Self::Matmul64x64F16
            | Self::Matmul64x64Bf16
            | Self::RopeSplitHalf
            | Self::OptMatvecSubgroupF32
            | Self::OptMatvecSubgroupF16
            | Self::OptMatvecSubgroupBf16 => 24,
        }
    }

    pub const fn workgroup_size(self) -> [u32; 3] {
        match self {
            Self::MatvecF32
            | Self::MatvecF16
            | Self::MatvecBf16
            | Self::OptMatvecSubgroupF32
            | Self::OptMatvecSubgroupF16
            | Self::OptMatvecSubgroupBf16 => [64, 4, 1],
            Self::Matmul16x64F32
            | Self::Matmul16x64F16
            | Self::Matmul16x64Bf16
            | Self::Matmul64x64F32
            | Self::Matmul64x64F16
            | Self::Matmul64x64Bf16 => [16, 16, 1],
            _ => [FOUNDATION_WORKGROUP_SIZE_X, 1, 1],
        }
    }

    /// Returns `true` for optional shaders requiring compute subgroup arithmetic.
    pub const fn requires_subgroup_arithmetic(self) -> bool {
        matches!(
            self,
            Self::OptMatvecSubgroupF32 | Self::OptMatvecSubgroupF16 | Self::OptMatvecSubgroupBf16
        )
    }

    pub const fn spv_sha256(self) -> &'static str {
        match self {
            Self::DecodeVerify => {
                "326b78b160af1e683f8ca2543b7755484440d7ac0f29972ce9d15a10aad47426"
            }
            Self::EmbeddingF32 => {
                "bec57a503991c34969f05b5867d831c387cd3b97022d5b301283eab18797bc3b"
            }
            Self::EmbeddingF16 => {
                "d4edcfdb5705e852671caa3510e85e94590c60c7736c524be66e05888f0803b3"
            }
            Self::EmbeddingBf16 => {
                "642ceac7cbac4f61d8199782c4d11906c1e771fd81f05bed641ffa04dfdf4b76"
            }
            Self::MatvecF32 => "ee9935c9c8168816b5b2bf405e52dd35dd94b4697af0d0bf3c4391a43ebdda93",
            Self::MatvecF16 => "6e3f93483a35ec1088c828f0e3b6885346c2c46e197693f74571a390c842e3bb",
            Self::MatvecBf16 => "ca677d50eef23474725783dfe2333ae3d25d98f4934aec5d40e09f46a805639d",
            Self::Matmul16x64F32 => {
                "4a420841620b15e260fdb2834fc132c4e62a6759a2f911c2edb6bf834f5915bf"
            }
            Self::Matmul16x64F16 => {
                "b0caffb481aaef5a81be819a94d4a7fee842c1a3df87fff821767b39347714cd"
            }
            Self::Matmul16x64Bf16 => {
                "f1848b58f04f6d3680087ef653281d50313dceb897e0f96bc288a7d94c9f738f"
            }
            Self::Matmul64x64F32 => {
                "8fcfefa1840818838c08a785a75669177f71c7cff358922ab6d044276c14ebbb"
            }
            Self::Matmul64x64F16 => {
                "4074517eee1380cb4fbc68f251c6418d3bbd1d56c19d9cc1f90ac28a2ac05365"
            }
            Self::Matmul64x64Bf16 => {
                "9693d3167e3e1b9d99a69d4a73099664fe004dc5c3877c7f9d634c58095be204"
            }
            Self::RmsNormF32 => "5ed71924f6ab1b680f95f75323442ece1055e21e2a895e144d62ea69a8150e64",
            Self::RmsNormF16 => "7588a4127ee2b52e868cb125ad5a351801e924601606d7c2270dcc4267690870",
            Self::RmsNormBf16 => "4d4df5add5ea1572ba339ef7283599c35061d9e5c122d86b10218476e07e02f1",
            Self::RopeSplitHalf => {
                "d227c8d0b3de175116c76e7015b4c195464c2f33fa45909446718fcc4add3851"
            }
            Self::Swiglu => "3f23000ec3a471ba881f96db5ee54d941eeb2640b5dd9ae389c53cdd385e23dd",
            Self::Add => "2125ad27338d257abfd6d3af2f0e3b113271f205f177ee38fc905d262f3a122e",
            Self::OptMatvecSubgroupF32 => {
                "048045b374c99a08b7dc5f8912b4391f234221774005798568975089cd3aed8e"
            }
            Self::OptMatvecSubgroupF16 => {
                "95555d34cc327f0cb0f16c74a10dbc44b4bf831a05e8e6a144d60cfc6c9a0d23"
            }
            Self::OptMatvecSubgroupBf16 => {
                "228fe0b230263eaaa2bf27dff15216b7c924d8ddecc21fb5cccdb42d4f80fc28"
            }
        }
    }
}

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
    fn embedded_dense_shaders_pass_spirv_framing_validation() {
        for shader in DenseShader::ALL {
            let (words, hdr) =
                validate_spirv_bytes(shader.spv_bytes(), VkApiVersion::new(1, 2, 0)).unwrap();
            assert_eq!(words[0], SPIRV_MAGIC);
            assert_eq!((hdr.spv_major, hdr.spv_minor), (1, 5));
            assert!(hdr.instruction_count > 10);
            assert!(shader.storage_buffer_count() >= 2);
            assert!(shader.push_constant_bytes() >= 16);
            assert_eq!(shader.push_constant_bytes() % 4, 0);
        }
    }

    #[test]
    fn embedded_attention_shaders_pass_spirv_framing_validation() {
        for shader in AttentionShader::ALL {
            let (words, hdr) =
                validate_spirv_bytes(shader.spv_bytes(), VkApiVersion::new(1, 2, 0)).unwrap();
            assert_eq!(words[0], SPIRV_MAGIC);
            assert_eq!((hdr.spv_major, hdr.spv_minor), (1, 5));
            assert!(hdr.instruction_count > 10);
            assert!(shader.storage_buffer_count() >= 4);
            assert!(shader.push_constant_bytes() >= 32);
            assert_eq!(shader.push_constant_bytes() % 4, 0);
            assert!(shader.shared_memory_bytes() <= 16_384);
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
