//! Hardware-neutral [`engine_backend::Backend`] adapter for Runtime Milestone 6A (`0` unsafe blocks).
//!
//! Explicitly advertises **ZERO** supported LLM inference dense dtypes and **ZERO**
//! supported block encodings so `DecoderPreflight` fails closed cleanly when full
//! GPU model inference is requested prematurely (e.g. `engine generate --backend vulkan`).
//!
//! Never panics on unimplemented operators and NEVER silently falls back to CPU.

use crate::config::VkBackendConfig;
use crate::diagnostics::VkDeviceContext;
use crate::error::VkResult;
use engine_backend::{
    Backend, BackendError, ExecutionCapabilities, KvCache, KvCacheConfig, KvCacheMemoryStats,
    KvCacheSpec, Result as BackendResult, SequenceId, WeightEncoding,
};
use engine_tensor::{BlockEncoding, DType};
use std::sync::Arc;

/// Placeholder opaque GPU weight handle (Runtime 6B+ will attach device-local RIF buffers).
#[derive(Clone)]
pub struct VkWeight {
    encoding: WeightEncoding,
    shape: Vec<usize>,
    byte_len: usize,
}

/// Placeholder opaque GPU activation tensor handle (Runtime 6B+ will attach device-local FP32 buffers).
pub struct VkTensor {
    shape: Vec<usize>,
}

/// Placeholder opaque GPU KV cache handle (Runtime 6C+ will attach device-private GPU buffers).
pub struct VkKvCache {
    sequence_id: SequenceId,
    spec: KvCacheSpec,
    config: KvCacheConfig,
    max_capacity_tokens: usize,
}

impl KvCache for VkKvCache {
    fn sequence_id(&self) -> SequenceId {
        self.sequence_id
    }

    fn spec(&self) -> KvCacheSpec {
        self.spec
    }

    fn config(&self) -> KvCacheConfig {
        self.config
    }

    fn seq_len(&self) -> usize {
        0
    }

    fn capacity_tokens(&self) -> usize {
        0
    }

    fn max_capacity_tokens(&self) -> usize {
        self.max_capacity_tokens
    }

    fn memory_stats(&self) -> KvCacheMemoryStats {
        KvCacheMemoryStats {
            seq_len: 0,
            capacity_tokens: 0,
            max_capacity_tokens: self.max_capacity_tokens,
            utilized_bytes: 0,
            allocated_bytes: 0,
            budget_bytes: self.config.max_memory_bytes,
            max_possible_bytes: 0,
        }
    }

    fn reset(&mut self) {}

    fn reset_for_sequence(&mut self, sequence_id: SequenceId) {
        self.sequence_id = sequence_id;
    }
}

/// Fail-closed Runtime 6A [`Backend`] adapter backed by a live [`VkDeviceContext`].
///
/// Proves hardware-neutral integration with `engine-backend` and `DecoderPreflight`
/// without advertising unimplemented transformer operators.
pub struct VkBackend {
    context: Arc<VkDeviceContext>,
}

impl VkBackend {
    /// Initialize Vulkan and create a fail-closed Runtime 6A [`VkBackend`].
    pub fn try_new(config: VkBackendConfig) -> VkResult<Self> {
        let context = Arc::new(VkDeviceContext::new(config)?);
        Ok(Self { context })
    }

    /// Wrap an existing initialized [`VkDeviceContext`].
    pub fn from_context(context: Arc<VkDeviceContext>) -> Self {
        Self { context }
    }

    pub fn context(&self) -> &Arc<VkDeviceContext> {
        &self.context
    }

    fn unsupported(&self, op: &'static str) -> BackendError {
        let info = self.context.device_info();
        BackendError::Execution {
            op,
            message: format!(
                "Vulkan compute infrastructure (Runtime 6A) is available on device #{} ({:?}, Vulkan {}), \
                 but full GPU LLM inference operator {op:?} is not yet implemented (scheduled for Runtime 6B+). \
                 Refusing silent CPU fallback; use `--backend cpu` for full model generation.",
                info.index, info.name, info.api_version
            ),
        }
    }
}

impl Backend for VkBackend {
    type Weight = VkWeight;
    type Tensor = VkTensor;
    type KvCache = VkKvCache;

    fn capabilities(&self) -> ExecutionCapabilities {
        // CRITICAL INVARIANT (Section 35): Hardware FP32/FP16/Int8 support does NOT
        // mean LLM inference operators are implemented. Advertise EMPTY slices so
        // `DecoderPreflight` rejects full model execution fail-closed.
        ExecutionCapabilities {
            supported_dense_dtypes: &[],
            supported_embedding_block_encodings: &[],
            supported_linear_block_encodings: &[],
            supported_norm_block_encodings: &[],
            max_weight_bytes: self.context.config().memory_budget.max_device_local_bytes,
            max_context_len: 0,
            max_kv_cache_bytes: 0,
        }
    }

    fn create_kv_cache(
        &self,
        _spec: KvCacheSpec,
        _config: KvCacheConfig,
    ) -> BackendResult<Self::KvCache> {
        Err(self.unsupported("create_kv_cache"))
    }

    fn reserve_kv_cache(
        &self,
        _cache: &mut Self::KvCache,
        _target_tokens: usize,
    ) -> BackendResult<()> {
        Err(self.unsupported("reserve_kv_cache"))
    }

    fn cached_causal_gqa(
        &self,
        _cache: &mut Self::KvCache,
        _layer: usize,
        _q: &Self::Tensor,
        _k: &Self::Tensor,
        _v: &Self::Tensor,
        _start_pos: usize,
        _scale: f32,
    ) -> BackendResult<Self::Tensor> {
        Err(self.unsupported("cached_causal_gqa"))
    }

    fn commit_kv_cache(
        &self,
        _cache: &mut Self::KvCache,
        _new_seq_len: usize,
    ) -> BackendResult<()> {
        Err(self.unsupported("commit_kv_cache"))
    }

    fn rollback_kv_cache(&self, _cache: &mut Self::KvCache) {
        // No-op while GPU KV cache execution is unimplemented.
    }

    fn upload_dense_weight(
        &self,
        dtype: DType,
        _shape: Vec<usize>,
        _raw_le_bytes: Vec<u8>,
    ) -> BackendResult<Self::Weight> {
        Err(BackendError::UnsupportedDType {
            op: "vulkan.upload_dense_weight",
            dtype,
        })
    }

    fn upload_quantized_weight(
        &self,
        encoding: BlockEncoding,
        _shape: Vec<usize>,
        _packed_bytes: Vec<u8>,
    ) -> BackendResult<Self::Weight> {
        Err(BackendError::UnsupportedEncoding {
            op: "vulkan.upload_quantized_weight",
            encoding: WeightEncoding::Block(encoding),
        })
    }

    fn weight_encoding(&self, weight: &Self::Weight) -> WeightEncoding {
        weight.encoding
    }

    fn weight_shape<'a>(&self, weight: &'a Self::Weight) -> &'a [usize] {
        &weight.shape
    }

    fn weight_byte_len(&self, weight: &Self::Weight) -> usize {
        weight.byte_len
    }

    fn tensor_shape<'a>(&self, tensor: &'a Self::Tensor) -> &'a [usize] {
        &tensor.shape
    }

    fn tensor_to_f32_vec(&self, _tensor: &Self::Tensor) -> BackendResult<Vec<f32>> {
        Err(self.unsupported("tensor_to_f32_vec"))
    }

    fn embedding_lookup(
        &self,
        _table: &Self::Weight,
        _token_ids: &[u32],
    ) -> BackendResult<Self::Tensor> {
        Err(self.unsupported("embedding_lookup"))
    }

    fn rms_norm(
        &self,
        _input: &Self::Tensor,
        _weight: &Self::Weight,
        _eps: f32,
    ) -> BackendResult<Self::Tensor> {
        Err(self.unsupported("rms_norm"))
    }

    fn matvec(&self, _input: &Self::Tensor, _weight: &Self::Weight) -> BackendResult<Self::Tensor> {
        Err(self.unsupported("matvec"))
    }

    fn matmul(&self, _input: &Self::Tensor, _weight: &Self::Weight) -> BackendResult<Self::Tensor> {
        Err(self.unsupported("matmul"))
    }

    fn linear(
        &self,
        _input: &Self::Tensor,
        _weight: &Self::Weight,
        _bias: Option<&Self::Weight>,
    ) -> BackendResult<Self::Tensor> {
        Err(self.unsupported("linear"))
    }

    fn reshape(&self, _input: &Self::Tensor, _shape: Vec<usize>) -> BackendResult<Self::Tensor> {
        Err(self.unsupported("reshape"))
    }

    fn rope_split_half(
        &self,
        _input: &Self::Tensor,
        _theta: f32,
        _start_pos: usize,
    ) -> BackendResult<Self::Tensor> {
        Err(self.unsupported("rope_split_half"))
    }

    fn causal_gqa(
        &self,
        _q: &Self::Tensor,
        _k: &Self::Tensor,
        _v: &Self::Tensor,
        _scale: f32,
    ) -> BackendResult<Self::Tensor> {
        Err(self.unsupported("causal_gqa"))
    }

    fn add(&self, _a: &Self::Tensor, _b: &Self::Tensor) -> BackendResult<Self::Tensor> {
        Err(self.unsupported("add"))
    }

    fn swiglu(&self, _gate: &Self::Tensor, _up: &Self::Tensor) -> BackendResult<Self::Tensor> {
        Err(self.unsupported("swiglu"))
    }

    fn slice_last_row(&self, _input: &Self::Tensor) -> BackendResult<Self::Tensor> {
        Err(self.unsupported("slice_last_row"))
    }
}
