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
pub use engine_tensor::{BlockEncoding, WeightEncoding};
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

/// Architecture-independent operator class for which a logical weight role is
/// consumed during model execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightOp {
    /// Row lookup from a rank-2 embedding table (`Backend::embedding_lookup`).
    EmbeddingLookup,
    /// Rank-2 matrix projection (`Backend::matvec`, `Backend::matmul`, `Backend::linear`),
    /// including attention projections, MLP projections, and vocabulary output head.
    LinearProjection,
    /// 1D RMSNorm scale vector (`Backend::rms_norm`).
    RmsNorm,
    /// 1D additive bias vector (`Backend::linear` with `bias = Some(...)`).
    LinearBias,
}

impl WeightOp {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EmbeddingLookup => "embedding_lookup",
            Self::LinearProjection => "linear_projection",
            Self::RmsNorm => "rms_norm",
            Self::LinearBias => "linear_bias",
        }
    }
}

impl fmt::Display for WeightOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Hardware-neutral execution capabilities and resource budgets exposed by a
/// backend for runtime preflight admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionCapabilities {
    /// Dense raw floating-point dtypes supported natively by this backend.
    pub supported_dense_dtypes: &'static [DType],
    /// Canonical block quantization encodings supported for embedding lookups.
    pub supported_embedding_block_encodings: &'static [BlockEncoding],
    /// Canonical block quantization encodings supported for linear projections
    /// (`matvec`, `matmul`, `linear`, including vocabulary output projections).
    pub supported_linear_block_encodings: &'static [BlockEncoding],
    /// Canonical block quantization encodings supported for 1D RMSNorm gain weights.
    pub supported_norm_block_encodings: &'static [BlockEncoding],
    /// Maximum total unique weight payload bytes permitted for one model.
    pub max_weight_bytes: u64,
    /// Maximum sequence length permitted for a single forward execution.
    pub max_context_len: usize,
    /// Maximum aggregate KV cache bytes permitted for a single sequence cache.
    pub max_kv_cache_bytes: u64,
    /// Whether this backend implements full sparse Mixture-of-Experts execution
    /// (router + row gather/scatter + expert FFN orchestration).
    pub supports_moe: bool,
    /// Whether this backend supports non-resident streaming / hybrid / mapped weight residency.
    pub supports_streaming_residency: bool,
    /// Maximum attention `head_dim` supported by this backend's attention kernels.
    pub max_head_dim: usize,
    /// Maximum single weight/storage buffer payload bytes addressable by this backend.
    pub max_storage_buffer_bytes: u64,
}

impl ExecutionCapabilities {
    pub fn supports_dense_dtype(&self, dtype: DType) -> bool {
        self.supported_dense_dtypes.contains(&dtype)
    }

    /// Returns `true` if `encoding` is supported natively for `op`.
    pub fn supports_block_encoding(&self, op: WeightOp, encoding: BlockEncoding) -> bool {
        match op {
            WeightOp::EmbeddingLookup => {
                self.supported_embedding_block_encodings.contains(&encoding)
            }
            WeightOp::LinearProjection => self.supported_linear_block_encodings.contains(&encoding),
            WeightOp::RmsNorm => self.supported_norm_block_encodings.contains(&encoding),
            WeightOp::LinearBias => false,
        }
    }

    /// Returns `true` if a dense or block-quantized `encoding` is supported for `op`.
    pub fn supports_weight_encoding(&self, op: WeightOp, encoding: WeightEncoding) -> bool {
        match encoding {
            WeightEncoding::Dense(dtype) => self.supports_dense_dtype(dtype),
            WeightEncoding::Block(block) => self.supports_block_encoding(op, block),
        }
    }

    /// Returns `true` if this backend supports any block quantization encoding.
    pub fn supports_any_block_encodings(&self) -> bool {
        !self.supported_embedding_block_encodings.is_empty()
            || !self.supported_linear_block_encodings.is_empty()
            || !self.supported_norm_block_encodings.is_empty()
    }

    /// Returns `true` when this backend advertises full decoder model execution
    /// readiness (including attention and KV-cache context support, not merely
    /// partial standalone tensor operators).
    pub const fn supports_full_model_execution(&self) -> bool {
        self.max_context_len > 0
    }
}

#[derive(Debug, thiserror::Error)]
pub enum BackendError {
    #[error("{op}: unsupported dtype {dtype}")]
    UnsupportedDType { op: &'static str, dtype: DType },
    #[error("{op}: unsupported weight encoding {encoding}")]
    UnsupportedEncoding {
        op: &'static str,
        encoding: WeightEncoding,
    },
    #[error("{op}: shape mismatch: {message}")]
    ShapeMismatch { op: &'static str, message: String },
    #[error("{op}: invalid argument: {message}")]
    InvalidArgument { op: &'static str, message: String },
    #[error("token id {token_id} out of bounds for vocab size {vocab_size}")]
    TokenOutOfBounds { token_id: u32, vocab_size: usize },
    #[error("backend resource limit exceeded: {0}")]
    ResourceLimit(String),
    #[error("{op}: execution error: {message}")]
    Execution { op: &'static str, message: String },
    #[error(transparent)]
    KvCache(#[from] KvCacheError),
}

pub type Result<T> = std::result::Result<T, BackendError>;

/// Shared immutable weight payload bytes backed either by a heap-owned `Vec<u8>`
/// or a validated sub-range of a shared immutable backing (such as a read-only
/// memory-mapped private snapshot).
///
/// Cloning is `O(1)` via `Arc` reference counting without copying payload bytes.
#[derive(Clone)]
pub struct SharedWeightBytes {
    repr: SharedWeightBytesRepr,
}

#[derive(Clone)]
enum SharedWeightBytesRepr {
    Owned(Arc<Vec<u8>>),
    Shared {
        backing: Arc<dyn AsRef<[u8]> + Send + Sync>,
        range: Range<usize>,
    },
}

impl fmt::Debug for SharedWeightBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.repr {
            SharedWeightBytesRepr::Owned(buf) => f
                .debug_struct("SharedWeightBytes::Owned")
                .field("len", &buf.len())
                .finish(),
            SharedWeightBytesRepr::Shared { range, .. } => f
                .debug_struct("SharedWeightBytes::Shared")
                .field("range", range)
                .field("len", &(range.end - range.start))
                .finish(),
        }
    }
}

impl SharedWeightBytes {
    /// Wrap an owned `Vec<u8>` without copying its payload bytes.
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self {
            repr: SharedWeightBytesRepr::Owned(Arc::new(bytes)),
        }
    }

    /// Borrow a validated sub-range of a shared immutable byte backing without
    /// copying bytes into the heap. Returns `None` if `range` is inverted or
    /// exceeds the backing slice length.
    pub fn from_shared_range(
        backing: Arc<dyn AsRef<[u8]> + Send + Sync>,
        range: Range<usize>,
    ) -> Option<Self> {
        let slice: &[u8] = backing.as_ref().as_ref();
        if range.start > range.end || range.end > slice.len() {
            return None;
        }
        Some(Self {
            repr: SharedWeightBytesRepr::Shared { backing, range },
        })
    }

    /// Read-only byte slice of the validated payload.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match &self.repr {
            SharedWeightBytesRepr::Owned(buf) => buf.as_slice(),
            SharedWeightBytesRepr::Shared { backing, range } => {
                let slice: &[u8] = backing.as_ref().as_ref();
                &slice[range.start..range.end]
            }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match &self.repr {
            SharedWeightBytesRepr::Owned(buf) => buf.len(),
            SharedWeightBytesRepr::Shared { range, .. } => range.end - range.start,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` when backed by shared/mapped immutable storage rather than
    /// a dedicated heap-owned `Vec<u8>` buffer.
    #[inline]
    pub fn is_shared_backing(&self) -> bool {
        matches!(self.repr, SharedWeightBytesRepr::Shared { .. })
    }
}

/// Descriptor for one independent linear projection inside [`Backend::linear_grouped`].
#[derive(Debug, Clone, Copy)]
pub struct LinearProjection<'a, W> {
    pub weight: &'a W,
    pub bias: Option<&'a W>,
}

impl<'a, W> LinearProjection<'a, W> {
    pub const fn new(weight: &'a W, bias: Option<&'a W>) -> Self {
        Self { weight, bias }
    }
}

/// Descriptor for one independent `(input, weight, bias)` linear projection
/// inside [`Backend::linear_batch`].
#[derive(Debug, Clone, Copy)]
pub struct BatchLinearOp<'a, T, W> {
    pub input: &'a T,
    pub weight: &'a W,
    pub bias: Option<&'a W>,
}

impl<'a, T, W> BatchLinearOp<'a, T, W> {
    pub const fn new(input: &'a T, weight: &'a W, bias: Option<&'a W>) -> Self {
        Self {
            input,
            weight,
            bias,
        }
    }
}

/// Common compute backend interface for dense and block-quantized transformer
/// forward execution.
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

    /// Prepare an immutable block-quantized weight tensor from canonical RIF 1.1
    /// packed row-major block bytes without expanding the tensor to FP32.
    fn upload_quantized_weight(
        &self,
        encoding: BlockEncoding,
        shape: Vec<usize>,
        packed_bytes: Vec<u8>,
    ) -> Result<Self::Weight>;

    /// Prepare an immutable dense or block-quantized weight tensor from its
    /// canonical encoded payload bytes.
    fn upload_weight(
        &self,
        encoding: WeightEncoding,
        shape: Vec<usize>,
        payload_bytes: Vec<u8>,
    ) -> Result<Self::Weight> {
        match encoding {
            WeightEncoding::Dense(dtype) => self.upload_dense_weight(dtype, shape, payload_bytes),
            WeightEncoding::Block(block) => {
                self.upload_quantized_weight(block, shape, payload_bytes)
            }
        }
    }

    /// Prepare an immutable dense or block-quantized weight handle from shared
    /// immutable storage (such as a validated read-only memory-mapped snapshot
    /// range) without copying bytes into the heap when supported by the backend.
    ///
    /// Default implementation copies the slice into a `Vec<u8>` and delegates to
    /// [`Self::upload_weight`].
    fn upload_shared_weight(
        &self,
        encoding: WeightEncoding,
        shape: Vec<usize>,
        payload_bytes: SharedWeightBytes,
    ) -> Result<Self::Weight> {
        let mut owned = Vec::new();
        owned.try_reserve_exact(payload_bytes.len()).map_err(|_| {
            BackendError::ResourceLimit(format!(
                "failed to allocate {} bytes for weight upload",
                payload_bytes.len()
            ))
        })?;
        owned.extend_from_slice(payload_bytes.as_slice());
        self.upload_weight(encoding, shape, owned)
    }

    /// Returns `true` when [`Self::upload_shared_weight`] consumes shared/mapped
    /// immutable weight slices directly without heap-copying the payload.
    fn supports_zero_copy_shared_weights(&self) -> bool {
        false
    }

    /// Return the canonical storage encoding preserved by a backend weight handle.
    fn weight_encoding(&self, weight: &Self::Weight) -> WeightEncoding;

    /// Return the logical shape of a backend weight handle.
    fn weight_shape<'a>(&self, weight: &'a Self::Weight) -> &'a [usize];

    /// Return the encoded payload byte length retained by a backend weight handle.
    fn weight_byte_len(&self, weight: &Self::Weight) -> usize;

    /// Return the logical shape of an activation tensor.
    fn tensor_shape<'a>(&self, tensor: &'a Self::Tensor) -> &'a [usize];

    /// Copy an activation tensor into a host-side row-major `Vec<f32>`.
    fn tensor_to_f32_vec(&self, tensor: &Self::Tensor) -> Result<Vec<f32>>;

    /// Look up rows `[vocab_size, hidden_size]` for `token_ids`, returning
    /// `[seq_len, hidden_size]`. Supports dense and admitted block-quantized tables.
    fn embedding_lookup(&self, table: &Self::Weight, token_ids: &[u32]) -> Result<Self::Tensor>;

    /// Apply RMSNorm along the innermost dimension of `input` using 1D `weight`
    /// of shape `[last_dim]` and epsilon `eps`.
    fn rms_norm(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        eps: f32,
    ) -> Result<Self::Tensor>;

    /// Matrix-vector product: `input` `[1, k]` times `weight^T` (`weight`
    /// `[n, k]`) -> `[1, n]`. Supports dense and admitted block-quantized weights.
    fn matvec(&self, input: &Self::Tensor, weight: &Self::Weight) -> Result<Self::Tensor>;

    /// Matrix-matrix product: `input` `[m, k]` times `weight^T` (`weight`
    /// `[n, k]`) -> `[m, n]`. Supports dense and admitted block-quantized weights.
    fn matmul(&self, input: &Self::Tensor, weight: &Self::Weight) -> Result<Self::Tensor>;

    /// Linear projection `input * weight^T (+ bias)`, dispatching to `matvec`
    /// for single-row inputs and `matmul` for multi-row inputs.
    fn linear(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        bias: Option<&Self::Weight>,
    ) -> Result<Self::Tensor>;

    /// Execute a linear projection strictly on the backend's exact floating-point
    /// path (disabling approximate temporary activation quantization if active).
    ///
    /// Used for numerically sensitive gating layers such as MoE routers. Backends
    /// without approximate integer execution paths simply delegate to [`Self::linear`].
    fn linear_exact(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        bias: Option<&Self::Weight>,
    ) -> Result<Self::Tensor> {
        self.linear(input, weight, bias)
    }

    /// Execute multiple independent linear projections sharing the same rank-2
    /// input activation `[m, k]` in one coordinated call, returning one `[m, n_i]`
    /// output tensor per entry in `projections`.
    ///
    /// Projections may have distinct output widths `n_i`, optional per-projection
    /// biases, and mixed dense or block-quantized encodings. No weights are
    /// concatenated, duplicated, or repacked.
    ///
    /// The default implementation executes each projection sequentially via
    /// [`Self::linear`]. Backends (such as CPU or future Vulkan backends) may
    /// override this to schedule tiles across all projections in one coordinated
    /// dispatch and reuse packed input activations.
    fn linear_grouped(
        &self,
        input: &Self::Tensor,
        projections: &[LinearProjection<'_, Self::Weight>],
    ) -> Result<Vec<Self::Tensor>> {
        let mut outputs = Vec::with_capacity(projections.len());
        for proj in projections {
            outputs.push(self.linear(input, proj.weight, proj.bias)?);
        }
        Ok(outputs)
    }

    /// Execute multiple independent `(input_i, weight_i, bias_i)` linear projections
    /// in one coordinated call, returning outputs in the exact order of `ops`.
    ///
    /// Each operation may have distinct row count `m_i`, widths `(n_i, k_i)`,
    /// optional bias, and mixed dense or quantized encodings. Used for independent
    /// sparse MoE expert projections (`down` in decode, concurrent selected experts
    /// in prefill). Default implementation runs [`Self::linear`] sequentially.
    fn linear_batch(
        &self,
        ops: &[BatchLinearOp<'_, Self::Tensor, Self::Weight>],
    ) -> Result<Vec<Self::Tensor>> {
        let mut outputs = Vec::with_capacity(ops.len());
        for op in ops {
            outputs.push(self.linear(op.input, op.weight, op.bias)?);
        }
        Ok(outputs)
    }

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

    /// Allocate a zero-initialized FP32 activation tensor of logical `shape`.
    fn zeros(&self, _shape: Vec<usize>) -> Result<Self::Tensor> {
        Err(BackendError::Execution {
            op: "zeros",
            message: "zeros is not implemented by this backend".into(),
        })
    }

    /// Gather selected rows `row_indices` from a rank-2 tensor `[rows, width]`
    /// into a contiguous `[row_indices.len(), width]` activation tensor.
    fn gather_rows(&self, _input: &Self::Tensor, _row_indices: &[usize]) -> Result<Self::Tensor> {
        Err(BackendError::Execution {
            op: "gather_rows",
            message: "gather_rows is not implemented by this backend".into(),
        })
    }

    /// Accumulate weighted rows of `src` (`[m, width]`) into `dst` (`[rows, width]`)
    /// at the specified `row_indices`: `dst[row_indices[i], :] += weights[i] * src[i, :]`.
    ///
    /// Callers provide strictly validated, finite `weights` and in-bounds `row_indices`.
    fn scatter_add_weighted_rows(
        &self,
        _dst: &mut Self::Tensor,
        _src: &Self::Tensor,
        _row_indices: &[usize],
        _weights: &[f32],
    ) -> Result<()> {
        Err(BackendError::Execution {
            op: "scatter_add_weighted_rows",
            message: "scatter_add_weighted_rows is not implemented by this backend".into(),
        })
    }
}
