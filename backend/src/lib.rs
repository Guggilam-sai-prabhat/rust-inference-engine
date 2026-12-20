//! Typed, hardware-neutral operator boundary for model execution.
//!
//! Model code depends only on this trait and never on CPU- or GPU-specific
//! kernels or storage layouts.
#![forbid(unsafe_code)]

pub use engine_kvcache::{
    KvCache, KvCacheConfig, KvCacheError, KvCacheMemoryStats, KvCacheSpec, SequenceId,
    DEFAULT_GROWTH_CHUNK_TOKENS, DEFAULT_MAX_KV_CACHE_BYTES,
};
use engine_tensor::DType;

/// Hardware-neutral execution capabilities and resource budgets exposed by a
/// backend for runtime preflight admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionCapabilities {
    /// Dense raw floating-point dtypes supported natively by this backend.
    pub supported_dense_dtypes: &'static [DType],
    /// Whether this backend can execute packed block-quantized tensors directly.
    pub supports_block_encodings: bool,
    /// Maximum total unique weight payload bytes permitted for one model.
    pub max_weight_bytes: u64,
    /// Maximum sequence length permitted for a single forward execution.
    pub max_context_len: usize,
    /// Maximum aggregate KV cache bytes permitted for a single sequence cache.
    pub max_kv_cache_bytes: u64,
}

impl ExecutionCapabilities {
    pub fn supports_dense_dtype(&self, dtype: DType) -> bool {
        self.supported_dense_dtypes.contains(&dtype)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum BackendError {
    #[error("{op}: unsupported dtype {dtype}")]
    UnsupportedDType { op: &'static str, dtype: DType },
    #[error("{op}: shape mismatch: {message}")]
    ShapeMismatch { op: &'static str, message: String },
    #[error("{op}: invalid argument: {message}")]
    InvalidArgument { op: &'static str, message: String },
    #[error("token id {token_id} out of bounds for vocab size {vocab_size}")]
    TokenOutOfBounds { token_id: u32, vocab_size: usize },
    #[error("backend resource limit exceeded: {0}")]
    ResourceLimit(String),
    #[error(transparent)]
    KvCache(#[from] KvCacheError),
}

pub type Result<T> = std::result::Result<T, BackendError>;

/// Common compute backend interface for dense transformer forward execution.
pub trait Backend {
    /// Immutable weight handle owned by the backend.
    ///
    /// Cloning a weight handle shares the underlying immutable storage (for
    /// example via `Arc`) so tied logical roles such as `token_embedding.weight`
    /// and `output.weight` do not duplicate weight payloads.
    type Weight: Clone;

    /// Contiguous row-major FP32 activation tensor owned by the backend.
    type Tensor;

    /// Mutable per-sequence KV cache owned by the backend.
    ///
    /// Device-specific storage layouts remain private behind this type so model
    /// execution code stays completely independent of CPU or GPU buffer layouts.
    type KvCache: KvCache;

    /// Describe execution capabilities and budgets for runtime preflight.
    fn capabilities(&self) -> ExecutionCapabilities;

    /// Allocate a backend-owned KV cache for one sequence after validating
    /// geometry, context limits, and memory budgets.
    fn create_kv_cache(&self, spec: KvCacheSpec, config: KvCacheConfig) -> Result<Self::KvCache>;

    /// Ensure `cache` has allocated backing storage for at least `target_tokens`
    /// across all layers without exceeding `spec.max_seq_len` or memory budgets.
    fn reserve_kv_cache(&self, cache: &mut Self::KvCache, target_tokens: usize) -> Result<()>;

    /// Append newly projected (and post-QK-norm, post-RoPE) `k` and `v` tensors
    /// for `layer` at absolute position `start_pos` and execute causal
    /// grouped-query attention over the valid cached prefix `0..start_pos + q_seq`.
    ///
    /// - `q`: `[q_seq, query_heads, head_dim]`
    /// - `k`: `[q_seq, kv_heads, head_dim]`
    /// - `v`: `[q_seq, kv_heads, head_dim]`
    /// - `start_pos`: absolute position of `q[0]`; must equal the cache's committed length
    /// - `scale`: attention score scaling factor (`1 / sqrt(head_dim)`)
    ///
    /// Returns `[q_seq, query_heads, head_dim]`.
    ///
    /// Committed cache length is not advanced until [`Self::commit_kv_cache`]
    /// succeeds across all layers; call [`Self::rollback_kv_cache`] on failure so
    /// partial layer writes can never leave inconsistent cache lengths.
    #[allow(clippy::too_many_arguments)]
    fn cached_causal_gqa(
        &self,
        cache: &mut Self::KvCache,
        layer: usize,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        start_pos: usize,
        scale: f32,
    ) -> Result<Self::Tensor>;

    /// Verify every layer reached `new_seq_len` and commit the new valid cache length.
    fn commit_kv_cache(&self, cache: &mut Self::KvCache, new_seq_len: usize) -> Result<()>;

    /// Roll back any uncommitted layer writes to the last committed sequence length.
    fn rollback_kv_cache(&self, cache: &mut Self::KvCache);

    /// Prepare an immutable dense weight tensor from canonical little-endian
    /// row-major bytes without requiring whole-model expansion to FP32.
    fn upload_dense_weight(
        &self,
        dtype: DType,
        shape: Vec<usize>,
        raw_le_bytes: Vec<u8>,
    ) -> Result<Self::Weight>;

    /// Return the logical shape of an activation tensor.
    fn tensor_shape<'a>(&self, tensor: &'a Self::Tensor) -> &'a [usize];

    /// Copy an activation tensor into a host-side row-major `Vec<f32>`.
    fn tensor_to_f32_vec(&self, tensor: &Self::Tensor) -> Result<Vec<f32>>;

    /// Look up rows `[vocab_size, hidden_size]` for `token_ids`, returning
    /// `[seq_len, hidden_size]`.
    fn embedding_lookup(&self, table: &Self::Weight, token_ids: &[u32]) -> Result<Self::Tensor>;

    /// Apply RMSNorm along the innermost dimension of `input` using 1D `weight`
    /// of shape `[last_dim]` and epsilon `eps`.
    fn rms_norm(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        eps: f32,
    ) -> Result<Self::Tensor>;

    /// Dense matrix-vector product: `input` `[1, k]` times `weight^T` (`weight`
    /// `[n, k]`) -> `[1, n]`.
    fn matvec(&self, input: &Self::Tensor, weight: &Self::Weight) -> Result<Self::Tensor>;

    /// Dense matrix-matrix product: `input` `[m, k]` times `weight^T` (`weight`
    /// `[n, k]`) -> `[m, n]`.
    fn matmul(&self, input: &Self::Tensor, weight: &Self::Weight) -> Result<Self::Tensor>;

    /// Dense linear projection `input * weight^T (+ bias)`, dispatching to
    /// `matvec` for single-row inputs and `matmul` for multi-row inputs.
    fn linear(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        bias: Option<&Self::Weight>,
    ) -> Result<Self::Tensor>;

    /// Return a tensor with the same elements viewed under a new shape.
    fn reshape(&self, input: &Self::Tensor, shape: Vec<usize>) -> Result<Self::Tensor>;

    /// Apply split-half rotary position embeddings (RoPE) to `input` of shape
    /// `[seq_len, num_heads, head_dim]` starting at position `start_pos`.
    fn rope_split_half(
        &self,
        input: &Self::Tensor,
        theta: f32,
        start_pos: usize,
    ) -> Result<Self::Tensor>;

    /// Causal grouped-query attention with softmax.
    ///
    /// - `q`: `[seq_len, query_heads, head_dim]`
    /// - `k`: `[seq_len, kv_heads, head_dim]`
    /// - `v`: `[seq_len, kv_heads, head_dim]`
    /// - `scale`: attention score scaling factor (typically `1 / sqrt(head_dim)`)
    ///
    /// Returns `[seq_len, query_heads, head_dim]`.
    fn causal_gqa(
        &self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        scale: f32,
    ) -> Result<Self::Tensor>;

    /// Elementwise addition `a + b` for same-shape activation tensors.
    fn add(&self, a: &Self::Tensor, b: &Self::Tensor) -> Result<Self::Tensor>;

    /// Elementwise SiLU-gated product `silu(gate) * up` for same-shape tensors.
    fn swiglu(&self, gate: &Self::Tensor, up: &Self::Tensor) -> Result<Self::Tensor>;

    /// Extract the final row `[1, width]` from a rank-2 activation tensor `[rows, width]`.
    fn slice_last_row(&self, input: &Self::Tensor) -> Result<Self::Tensor>;
}
