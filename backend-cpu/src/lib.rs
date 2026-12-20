//! Scalar CPU reference backend for dense FP32/FP16/BF16 weights with FP32 compute.
#![forbid(unsafe_code)]

mod kvcache;

pub use kvcache::CpuKvCache;

use engine_backend::{
    Backend, BackendError, ExecutionCapabilities, KvCacheConfig, KvCacheSpec, Result,
    DEFAULT_MAX_KV_CACHE_BYTES,
};
use engine_tensor::{bf16_bits_to_f32, f16_bits_to_f32, DType};
use std::sync::Arc;

const SUPPORTED_DENSE_DTYPES: &[DType] = &[DType::F32, DType::F16, DType::BF16];

/// Resource budgets for the scalar CPU reference backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuReferenceConfig {
    /// Maximum aggregate unique weight bytes permitted during preflight.
    pub max_weight_bytes: u64,
    /// Maximum sequence length permitted for a forward pass.
    pub max_context_len: usize,
    /// Maximum aggregate KV cache bytes permitted for a single sequence cache.
    pub max_kv_cache_bytes: u64,
}

impl Default for CpuReferenceConfig {
    fn default() -> Self {
        Self {
            max_weight_bytes: 8 << 30,
            max_context_len: 16_384,
            max_kv_cache_bytes: DEFAULT_MAX_KV_CACHE_BYTES,
        }
    }
}

/// Scalar CPU reference backend targeting dense `F32`, `F16`, and `BF16` weights
/// with `FP32` reference computation.
#[derive(Debug, Clone, Default)]
pub struct CpuReferenceBackend {
    config: CpuReferenceConfig,
}

impl CpuReferenceBackend {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_config(config: CpuReferenceConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> CpuReferenceConfig {
        self.config
    }
}

#[derive(Debug)]
struct DenseWeight {
    dtype: DType,
    shape: Vec<usize>,
    data: Vec<u8>,
}

/// Shared handle to an immutable dense weight stored in canonical little-endian
/// `F32`, `F16`, or `BF16` bytes without expanding the weight buffer to `FP32`.
#[derive(Debug, Clone)]
pub struct CpuWeight {
    inner: Arc<DenseWeight>,
}

impl CpuWeight {
    pub fn dtype(&self) -> DType {
        self.inner.dtype
    }

    pub fn shape(&self) -> &[usize] {
        &self.inner.shape
    }

    pub fn byte_len(&self) -> usize {
        self.inner.data.len()
    }

    /// Returns `true` when two weight handles point to the same underlying
    /// immutable weight allocation (e.g. tied embedding and output head).
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

/// Contiguous row-major FP32 activation tensor on the CPU.
#[derive(Debug, Clone, PartialEq)]
pub struct CpuTensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl CpuTensor {
    pub fn from_vec(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let expected = checked_numel(&shape, "CpuTensor::from_vec")?;
        if data.len() != expected {
            return Err(BackendError::ShapeMismatch {
                op: "CpuTensor::from_vec",
                message: format!(
                    "shape {shape:?} expects {expected} elements, got {}",
                    data.len()
                ),
            });
        }
        Ok(Self { shape, data })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }
}

impl Backend for CpuReferenceBackend {
    type Weight = CpuWeight;
    type Tensor = CpuTensor;
    type KvCache = CpuKvCache;

    fn capabilities(&self) -> ExecutionCapabilities {
        ExecutionCapabilities {
            supported_dense_dtypes: SUPPORTED_DENSE_DTYPES,
            supports_block_encodings: false,
            max_weight_bytes: self.config.max_weight_bytes,
            max_context_len: self.config.max_context_len,
            max_kv_cache_bytes: self.config.max_kv_cache_bytes,
        }
    }

    fn create_kv_cache(&self, spec: KvCacheSpec, config: KvCacheConfig) -> Result<Self::KvCache> {
        CpuKvCache::new(spec, config, self.config.max_kv_cache_bytes)
    }

    fn reserve_kv_cache(&self, cache: &mut Self::KvCache, target_tokens: usize) -> Result<()> {
        cache.reserve(target_tokens)
    }

    fn cached_causal_gqa(
        &self,
        cache: &mut Self::KvCache,
        layer: usize,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        start_pos: usize,
        scale: f32,
    ) -> Result<Self::Tensor> {
        cache.append_and_attend(layer, q, k, v, start_pos, scale)
    }

    fn commit_kv_cache(&self, cache: &mut Self::KvCache, new_seq_len: usize) -> Result<()> {
        cache.commit(new_seq_len)
    }

    fn rollback_kv_cache(&self, cache: &mut Self::KvCache) {
        cache.rollback();
    }

    fn upload_dense_weight(
        &self,
        dtype: DType,
        shape: Vec<usize>,
        raw_le_bytes: Vec<u8>,
    ) -> Result<Self::Weight> {
        if !dtype.is_dense_float() {
            return Err(BackendError::UnsupportedDType {
                op: "upload_dense_weight",
                dtype,
            });
        }
        let expected_bytes =
            dtype
                .checked_storage_bytes(&shape)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op: "upload_dense_weight",
                    message: format!("shape {shape:?} overflows byte size for {dtype}"),
                })?;
        if raw_le_bytes.len() != expected_bytes {
            return Err(BackendError::ShapeMismatch {
                op: "upload_dense_weight",
                message: format!(
                    "shape {shape:?} ({dtype}) expects {expected_bytes} bytes, got {}",
                    raw_le_bytes.len()
                ),
            });
        }
        Ok(CpuWeight {
            inner: Arc::new(DenseWeight {
                dtype,
                shape,
                data: raw_le_bytes,
            }),
        })
    }

    fn tensor_shape<'a>(&self, tensor: &'a Self::Tensor) -> &'a [usize] {
        &tensor.shape
    }

    fn tensor_to_f32_vec(&self, tensor: &Self::Tensor) -> Result<Vec<f32>> {
        Ok(tensor.data.clone())
    }

    fn embedding_lookup(&self, table: &Self::Weight, token_ids: &[u32]) -> Result<Self::Tensor> {
        let [vocab_size, hidden_size] = table.shape() else {
            return Err(BackendError::ShapeMismatch {
                op: "embedding_lookup",
                message: format!(
                    "expected rank-2 table [vocab, hidden], got {:?}",
                    table.shape()
                ),
            });
        };
        let (vocab_size, hidden_size) = (*vocab_size, *hidden_size);
        let elem_bytes = elem_byte_width(table.dtype(), "embedding_lookup")?;
        let row_bytes =
            hidden_size
                .checked_mul(elem_bytes)
                .ok_or_else(|| BackendError::ShapeMismatch {
                    op: "embedding_lookup",
                    message: "row byte stride overflow".into(),
                })?;
        let total = token_ids.len().checked_mul(hidden_size).ok_or_else(|| {
            BackendError::ShapeMismatch {
                op: "embedding_lookup",
                message: "output element count overflow".into(),
            }
        })?;
        let mut out = vec![0.0f32; total];
        for (pos, &token_id) in token_ids.iter().enumerate() {
            let idx = token_id as usize;
            if idx >= vocab_size {
                return Err(BackendError::TokenOutOfBounds {
                    token_id,
                    vocab_size,
                });
            }
            let src = &table.inner.data[idx * row_bytes..(idx + 1) * row_bytes];
            let dst = &mut out[pos * hidden_size..(pos + 1) * hidden_size];
            decode_slice(table.dtype(), src, dst);
        }
        Ok(CpuTensor {
            shape: vec![token_ids.len(), hidden_size],
            data: out,
        })
    }

    fn rms_norm(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        eps: f32,
    ) -> Result<Self::Tensor> {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(BackendError::InvalidArgument {
                op: "rms_norm",
                message: format!("eps must be positive and finite, got {eps}"),
            });
        }
        let Some(&last_dim) = input.shape.last() else {
            return Err(BackendError::ShapeMismatch {
                op: "rms_norm",
                message: "input must have rank >= 1".into(),
            });
        };
        if last_dim == 0 {
            return Err(BackendError::ShapeMismatch {
                op: "rms_norm",
                message: "innermost dimension must be nonzero".into(),
            });
        }
        if weight.shape() != [last_dim] {
            return Err(BackendError::ShapeMismatch {
                op: "rms_norm",
                message: format!(
                    "weight shape {:?} does not match input last dim [{last_dim}]",
                    weight.shape()
                ),
            });
        }
        let mut out = vec![0.0f32; input.data.len()];
        let w_bytes = &weight.inner.data;
        let dtype = weight.dtype();
        for (src_row, dst_row) in input
            .data
            .chunks_exact(last_dim)
            .zip(out.chunks_exact_mut(last_dim))
        {
            let mut sum_sq = 0.0f32;
            for &x in src_row {
                sum_sq += x * x;
            }
            let inv_rms = 1.0f32 / (sum_sq / (last_dim as f32) + eps).sqrt();
            match dtype {
                DType::F32 => {
                    for ((&x, w), y) in src_row
                        .iter()
                        .zip(w_bytes.chunks_exact(4))
                        .zip(dst_row.iter_mut())
                    {
                        let g = f32::from_le_bytes([w[0], w[1], w[2], w[3]]);
                        *y = (x * inv_rms) * g;
                    }
                }
                DType::F16 => {
                    for ((&x, w), y) in src_row
                        .iter()
                        .zip(w_bytes.chunks_exact(2))
                        .zip(dst_row.iter_mut())
                    {
                        let g = f16_bits_to_f32(u16::from_le_bytes([w[0], w[1]]));
                        *y = (x * inv_rms) * g;
                    }
                }
                DType::BF16 => {
                    for ((&x, w), y) in src_row
                        .iter()
                        .zip(w_bytes.chunks_exact(2))
                        .zip(dst_row.iter_mut())
                    {
                        let g = bf16_bits_to_f32(u16::from_le_bytes([w[0], w[1]]));
                        *y = (x * inv_rms) * g;
                    }
                }
                other => {
                    return Err(BackendError::UnsupportedDType {
                        op: "rms_norm",
                        dtype: other,
                    });
                }
            }
        }
        Ok(CpuTensor {
            shape: input.shape.clone(),
            data: out,
        })
    }

    fn matvec(&self, input: &Self::Tensor, weight: &Self::Weight) -> Result<Self::Tensor> {
        let [m, k] = input.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "matvec",
                message: format!("expected rank-2 input [1, k], got {:?}", input.shape),
            });
        };
        if *m != 1 {
            return Err(BackendError::ShapeMismatch {
                op: "matvec",
                message: format!("matvec requires m == 1, got [{m}, {k}]"),
            });
        }
        let [n, wk] = weight.shape() else {
            return Err(BackendError::ShapeMismatch {
                op: "matvec",
                message: format!("expected rank-2 weight [n, k], got {:?}", weight.shape()),
            });
        };
        if *k != *wk {
            return Err(BackendError::ShapeMismatch {
                op: "matvec",
                message: format!("inner dimension mismatch: input k={k}, weight k={wk}"),
            });
        }
        let (n, k) = (*n, *k);
        let elem_bytes = elem_byte_width(weight.dtype(), "matvec")?;
        let row_bytes = k
            .checked_mul(elem_bytes)
            .ok_or_else(|| BackendError::ShapeMismatch {
                op: "matvec",
                message: "weight row stride overflow".into(),
            })?;
        let mut out = vec![0.0f32; n];
        let x = &input.data;
        let w_data = &weight.inner.data;
        match weight.dtype() {
            DType::F32 => {
                for (row_idx, slot) in out.iter_mut().enumerate() {
                    let row = &w_data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                    *slot = dot_f32_row(row, x);
                }
            }
            DType::F16 => {
                for (row_idx, slot) in out.iter_mut().enumerate() {
                    let row = &w_data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                    *slot = dot_f16_row(row, x);
                }
            }
            DType::BF16 => {
                for (row_idx, slot) in out.iter_mut().enumerate() {
                    let row = &w_data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                    *slot = dot_bf16_row(row, x);
                }
            }
            other => {
                return Err(BackendError::UnsupportedDType {
                    op: "matvec",
                    dtype: other,
                });
            }
        }
        Ok(CpuTensor {
            shape: vec![1, n],
            data: out,
        })
    }

    fn matmul(&self, input: &Self::Tensor, weight: &Self::Weight) -> Result<Self::Tensor> {
        let [m, k] = input.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "matmul",
                message: format!("expected rank-2 input [m, k], got {:?}", input.shape),
            });
        };
        let [n, wk] = weight.shape() else {
            return Err(BackendError::ShapeMismatch {
                op: "matmul",
                message: format!("expected rank-2 weight [n, k], got {:?}", weight.shape()),
            });
        };
        if *k != *wk {
            return Err(BackendError::ShapeMismatch {
                op: "matmul",
                message: format!("inner dimension mismatch: input k={k}, weight k={wk}"),
            });
        }
        let (m, n, k) = (*m, *n, *k);
        let elem_bytes = elem_byte_width(weight.dtype(), "matmul")?;
        let row_bytes = k
            .checked_mul(elem_bytes)
            .ok_or_else(|| BackendError::ShapeMismatch {
                op: "matmul",
                message: "weight row stride overflow".into(),
            })?;
        let total = m
            .checked_mul(n)
            .ok_or_else(|| BackendError::ShapeMismatch {
                op: "matmul",
                message: "output size overflow".into(),
            })?;
        let mut out = vec![0.0f32; total];
        let w_data = &weight.inner.data;
        match weight.dtype() {
            DType::F32 => {
                for t in 0..m {
                    let x = &input.data[t * k..(t + 1) * k];
                    let y = &mut out[t * n..(t + 1) * n];
                    for (row_idx, slot) in y.iter_mut().enumerate() {
                        let row = &w_data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                        *slot = dot_f32_row(row, x);
                    }
                }
            }
            DType::F16 => {
                for t in 0..m {
                    let x = &input.data[t * k..(t + 1) * k];
                    let y = &mut out[t * n..(t + 1) * n];
                    for (row_idx, slot) in y.iter_mut().enumerate() {
                        let row = &w_data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                        *slot = dot_f16_row(row, x);
                    }
                }
            }
            DType::BF16 => {
                for t in 0..m {
                    let x = &input.data[t * k..(t + 1) * k];
                    let y = &mut out[t * n..(t + 1) * n];
                    for (row_idx, slot) in y.iter_mut().enumerate() {
                        let row = &w_data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                        *slot = dot_bf16_row(row, x);
                    }
                }
            }
            other => {
                return Err(BackendError::UnsupportedDType {
                    op: "matmul",
                    dtype: other,
                });
            }
        }
        Ok(CpuTensor {
            shape: vec![m, n],
            data: out,
        })
    }

    fn linear(
        &self,
        input: &Self::Tensor,
        weight: &Self::Weight,
        bias: Option<&Self::Weight>,
    ) -> Result<Self::Tensor> {
        let [m, _] = input.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "linear",
                message: format!("expected rank-2 input [m, k], got {:?}", input.shape),
            });
        };
        let mut out = if *m == 1 {
            self.matvec(input, weight)?
        } else {
            self.matmul(input, weight)?
        };
        if let Some(bias) = bias {
            let n = out.shape[1];
            if bias.shape() != [n] {
                return Err(BackendError::ShapeMismatch {
                    op: "linear",
                    message: format!(
                        "bias shape {:?} does not match output width [{n}]",
                        bias.shape()
                    ),
                });
            }
            let mut decoded_bias = vec![0.0f32; n];
            decode_slice(bias.dtype(), &bias.inner.data, &mut decoded_bias);
            for row in out.data.chunks_exact_mut(n) {
                for (y, &b) in row.iter_mut().zip(decoded_bias.iter()) {
                    *y += b;
                }
            }
        }
        Ok(out)
    }

    fn reshape(&self, input: &Self::Tensor, shape: Vec<usize>) -> Result<Self::Tensor> {
        let expected = checked_numel(&shape, "reshape")?;
        if expected != input.data.len() {
            return Err(BackendError::ShapeMismatch {
                op: "reshape",
                message: format!(
                    "cannot reshape {:?} ({} elements) to {shape:?} ({expected} elements)",
                    input.shape,
                    input.data.len()
                ),
            });
        }
        Ok(CpuTensor {
            shape,
            data: input.data.clone(),
        })
    }

    fn rope_split_half(
        &self,
        input: &Self::Tensor,
        theta: f32,
        start_pos: usize,
    ) -> Result<Self::Tensor> {
        if !theta.is_finite() || theta <= 0.0 {
            return Err(BackendError::InvalidArgument {
                op: "rope_split_half",
                message: format!("theta must be positive and finite, got {theta}"),
            });
        }
        let [seq_len, num_heads, head_dim] = input.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "rope_split_half",
                message: format!(
                    "expected rank-3 input [seq_len, num_heads, head_dim], got {:?}",
                    input.shape
                ),
            });
        };
        let (seq_len, num_heads, head_dim) = (*seq_len, *num_heads, *head_dim);
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(BackendError::ShapeMismatch {
                op: "rope_split_half",
                message: format!("head_dim must be positive and even, got {head_dim}"),
            });
        }
        start_pos
            .checked_add(seq_len)
            .ok_or_else(|| BackendError::InvalidArgument {
                op: "rope_split_half",
                message: format!("start_pos ({start_pos}) + seq_len ({seq_len}) overflows usize"),
            })?;
        let half = head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / theta.powf((2 * i) as f32 / (head_dim as f32)))
            .collect();
        let mut cos = vec![0.0f32; half];
        let mut sin = vec![0.0f32; half];
        let mut out = vec![0.0f32; input.data.len()];
        let token_stride = num_heads * head_dim;
        for t in 0..seq_len {
            let pos = (start_pos + t) as f32;
            for i in 0..half {
                let angle = pos * inv_freq[i];
                cos[i] = angle.cos();
                sin[i] = angle.sin();
            }
            for h in 0..num_heads {
                let base = t * token_stride + h * head_dim;
                let src = &input.data[base..base + head_dim];
                let dst = &mut out[base..base + head_dim];
                for i in 0..half {
                    let x0 = src[i];
                    let x1 = src[i + half];
                    let c = cos[i];
                    let s = sin[i];
                    dst[i] = x0 * c - x1 * s;
                    dst[i + half] = x1 * c + x0 * s;
                }
            }
        }
        Ok(CpuTensor {
            shape: input.shape.clone(),
            data: out,
        })
    }

    fn causal_gqa(
        &self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        scale: f32,
    ) -> Result<Self::Tensor> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(BackendError::InvalidArgument {
                op: "causal_gqa",
                message: format!("scale must be positive and finite, got {scale}"),
            });
        }
        let [seq_len, q_heads, head_dim] = q.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "causal_gqa",
                message: format!(
                    "expected rank-3 q [seq, q_heads, head_dim], got {:?}",
                    q.shape
                ),
            });
        };
        let [k_seq, kv_heads, k_dim] = k.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "causal_gqa",
                message: format!(
                    "expected rank-3 k [seq, kv_heads, head_dim], got {:?}",
                    k.shape
                ),
            });
        };
        let [v_seq, v_heads, v_dim] = v.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "causal_gqa",
                message: format!(
                    "expected rank-3 v [seq, kv_heads, head_dim], got {:?}",
                    v.shape
                ),
            });
        };
        let (seq_len, q_heads, kv_heads, head_dim) = (*seq_len, *q_heads, *kv_heads, *head_dim);
        if seq_len == 0 || q_heads == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(BackendError::ShapeMismatch {
                op: "causal_gqa",
                message: "attention dimensions must all be nonzero".into(),
            });
        }
        if *k_seq != seq_len
            || *v_seq != seq_len
            || *v_heads != kv_heads
            || *k_dim != head_dim
            || *v_dim != head_dim
        {
            return Err(BackendError::ShapeMismatch {
                op: "causal_gqa",
                message: format!(
                    "incompatible q={:?}, k={:?}, v={:?} shapes",
                    q.shape, k.shape, v.shape
                ),
            });
        }
        if q_heads % kv_heads != 0 {
            return Err(BackendError::ShapeMismatch {
                op: "causal_gqa",
                message: format!("q_heads ({q_heads}) must be divisible by kv_heads ({kv_heads})"),
            });
        }
        let group_size = q_heads / kv_heads;
        let q_stride = q_heads * head_dim;
        let kv_stride = kv_heads * head_dim;
        let mut out = vec![0.0f32; q.data.len()];
        let mut scores = vec![0.0f32; seq_len];

        for qh in 0..q_heads {
            let kvh = qh / group_size;
            for t in 0..seq_len {
                let q_vec =
                    &q.data[t * q_stride + qh * head_dim..t * q_stride + (qh + 1) * head_dim];
                let mut max_score = f32::NEG_INFINITY;
                for (s, score) in scores.iter_mut().enumerate().take(t + 1) {
                    let k_base = s * kv_stride + kvh * head_dim;
                    let k_vec = &k.data[k_base..k_base + head_dim];
                    let mut dot = 0.0f32;
                    for (&qv, &kv) in q_vec.iter().zip(k_vec.iter()) {
                        dot += qv * kv;
                    }
                    let scaled = dot * scale;
                    *score = scaled;
                    if scaled > max_score {
                        max_score = scaled;
                    }
                }
                let mut sum_exp = 0.0f32;
                for score in scores.iter_mut().take(t + 1) {
                    let w = (*score - max_score).exp();
                    *score = w;
                    sum_exp += w;
                }
                let inv_sum = 1.0f32 / sum_exp;
                let out_vec =
                    &mut out[t * q_stride + qh * head_dim..t * q_stride + (qh + 1) * head_dim];
                for (s, &weight) in scores.iter().enumerate().take(t + 1) {
                    let prob = weight * inv_sum;
                    let v_base = s * kv_stride + kvh * head_dim;
                    let v_vec = &v.data[v_base..v_base + head_dim];
                    for (dst, &vv) in out_vec.iter_mut().zip(v_vec.iter()) {
                        *dst += prob * vv;
                    }
                }
            }
        }
        Ok(CpuTensor {
            shape: q.shape.clone(),
            data: out,
        })
    }

    fn add(&self, a: &Self::Tensor, b: &Self::Tensor) -> Result<Self::Tensor> {
        if a.shape != b.shape {
            return Err(BackendError::ShapeMismatch {
                op: "add",
                message: format!("shape mismatch: {:?} vs {:?}", a.shape, b.shape),
            });
        }
        let data = a
            .data
            .iter()
            .zip(b.data.iter())
            .map(|(&x, &y)| x + y)
            .collect();
        Ok(CpuTensor {
            shape: a.shape.clone(),
            data,
        })
    }

    fn swiglu(&self, gate: &Self::Tensor, up: &Self::Tensor) -> Result<Self::Tensor> {
        if gate.shape != up.shape {
            return Err(BackendError::ShapeMismatch {
                op: "swiglu",
                message: format!("shape mismatch: {:?} vs {:?}", gate.shape, up.shape),
            });
        }
        let data = gate
            .data
            .iter()
            .zip(up.data.iter())
            .map(|(&g, &u)| {
                let silu = g / (1.0f32 + (-g).exp());
                silu * u
            })
            .collect();
        Ok(CpuTensor {
            shape: gate.shape.clone(),
            data,
        })
    }

    fn slice_last_row(&self, input: &Self::Tensor) -> Result<Self::Tensor> {
        let [rows, cols] = input.shape.as_slice() else {
            return Err(BackendError::ShapeMismatch {
                op: "slice_last_row",
                message: format!("expected rank-2 tensor [rows, cols], got {:?}", input.shape),
            });
        };
        if *rows == 0 {
            return Err(BackendError::ShapeMismatch {
                op: "slice_last_row",
                message: "cannot slice last row of an empty [0, cols] tensor".into(),
            });
        }
        let start = (*rows - 1) * (*cols);
        let data = input.data[start..start + *cols].to_vec();
        Ok(CpuTensor {
            shape: vec![1, *cols],
            data,
        })
    }
}

fn checked_numel(shape: &[usize], op: &'static str) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| BackendError::ShapeMismatch {
            op,
            message: format!("element count overflow for shape {shape:?}"),
        })
}

fn elem_byte_width(dtype: DType, op: &'static str) -> Result<usize> {
    match dtype {
        DType::F32 => Ok(4),
        DType::F16 | DType::BF16 => Ok(2),
        other => Err(BackendError::UnsupportedDType { op, dtype: other }),
    }
}

fn decode_slice(dtype: DType, src: &[u8], dst: &mut [f32]) {
    match dtype {
        DType::F32 => {
            for (chunk, out) in src.chunks_exact(4).zip(dst.iter_mut()) {
                *out = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        DType::F16 => {
            for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                *out = f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        DType::BF16 => {
            for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                *out = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        _ => unreachable!("upload_dense_weight restricts weights to F32/F16/BF16"),
    }
}

#[inline]
fn dot_f32_row(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (chunk, &xv) in row_bytes.chunks_exact(4).zip(x.iter()) {
        let w = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        acc += w * xv;
    }
    acc
}

#[inline]
fn dot_f16_row(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (chunk, &xv) in row_bytes.chunks_exact(2).zip(x.iter()) {
        let w = f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        acc += w * xv;
    }
    acc
}

#[inline]
fn dot_bf16_row(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (chunk, &xv) in row_bytes.chunks_exact(2).zip(x.iter()) {
        let w = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        acc += w * xv;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 4);
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 2);
        for &v in values {
            let bits = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    fn f16_bytes(bits: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(bits.len() * 2);
        for &b in bits {
            out.extend_from_slice(&b.to_le_bytes());
        }
        out
    }

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "index {i}: actual {a} vs expected {e} (diff {})",
                (a - e).abs()
            );
        }
    }

    #[test]
    fn embedding_lookup_handles_f32_f16_bf16_and_bounds() {
        let backend = CpuReferenceBackend::new();
        let w_f32 = backend
            .upload_dense_weight(
                DType::F32,
                vec![3, 2],
                f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            )
            .unwrap();
        let out = backend.embedding_lookup(&w_f32, &[2, 0]).unwrap();
        assert_eq!(out.shape(), &[2, 2]);
        assert_eq!(out.as_slice(), &[5.0, 6.0, 1.0, 2.0]);

        let w_f16 = backend
            .upload_dense_weight(
                DType::F16,
                vec![2, 2],
                f16_bytes(&[0x3c00, 0x4000, 0xc000, 0x3800]),
            )
            .unwrap();
        let out = backend.embedding_lookup(&w_f16, &[1, 0]).unwrap();
        assert_eq!(out.as_slice(), &[-2.0, 0.5, 1.0, 2.0]);

        let w_bf16 = backend
            .upload_dense_weight(DType::BF16, vec![2, 2], bf16_bytes(&[0.5, -1.5, 2.0, 4.0]))
            .unwrap();
        let out = backend.embedding_lookup(&w_bf16, &[0, 1]).unwrap();
        assert_eq!(out.as_slice(), &[0.5, -1.5, 2.0, 4.0]);

        assert!(matches!(
            backend.embedding_lookup(&w_f32, &[3]),
            Err(BackendError::TokenOutOfBounds {
                token_id: 3,
                vocab_size: 3
            })
        ));
    }

    #[test]
    fn matvec_and_matmul_agree_across_dense_dtypes() {
        let backend = CpuReferenceBackend::new();
        let w_vals = [1.0f32, -2.0, 0.5, 3.0, 0.0, 4.0]; // [2, 3]
        let w_f32 = backend
            .upload_dense_weight(DType::F32, vec![2, 3], f32_bytes(&w_vals))
            .unwrap();
        let w_bf16 = backend
            .upload_dense_weight(DType::BF16, vec![2, 3], bf16_bytes(&w_vals))
            .unwrap();
        // Exact F16 bits for [1.0, -2.0, 0.5, 3.0, 0.0, 4.0]
        let w_f16 = backend
            .upload_dense_weight(
                DType::F16,
                vec![2, 3],
                f16_bytes(&[0x3c00, 0xc000, 0x3800, 0x4200, 0x0000, 0x4400]),
            )
            .unwrap();

        let x1 = CpuTensor::from_vec(vec![1, 3], vec![2.0, 1.0, -4.0]).unwrap();
        // row0: 1*2 + (-2)*1 + 0.5*(-4) = -2.0
        // row1: 3*2 + 0*1 + 4*(-4) = -10.0
        for w in [&w_f32, &w_f16, &w_bf16] {
            let y_mv = backend.matvec(&x1, w).unwrap();
            let y_lin = backend.linear(&x1, w, None).unwrap();
            assert_eq!(y_mv.shape(), &[1, 2]);
            assert_close(y_mv.as_slice(), &[-2.0, -10.0], 1e-6);
            assert_eq!(y_mv, y_lin);
        }

        let x2 = CpuTensor::from_vec(vec![2, 3], vec![2.0, 1.0, -4.0, 0.5, -1.0, 2.0]).unwrap();
        // token1: row0 = 0.5 + 2.0 + 1.0 = 3.5; row1 = 1.5 + 0 + 8.0 = 9.5
        for w in [&w_f32, &w_f16, &w_bf16] {
            let y_mm = backend.matmul(&x2, w).unwrap();
            let y_lin = backend.linear(&x2, w, None).unwrap();
            assert_eq!(y_mm.shape(), &[2, 2]);
            assert_close(y_mm.as_slice(), &[-2.0, -10.0, 3.5, 9.5], 1e-6);
            assert_eq!(y_mm, y_lin);
        }
    }

    #[test]
    fn rms_norm_works_for_2d_and_per_head_3d() {
        let backend = CpuReferenceBackend::new();
        let w = backend
            .upload_dense_weight(DType::F32, vec![2], f32_bytes(&[2.0, 0.5]))
            .unwrap();
        // [3.0, 4.0]: mean_sq = 12.5, inv_rms = 1/sqrt(12.5 + 1e-6)
        let x = CpuTensor::from_vec(vec![1, 2, 2], vec![3.0, 4.0, 0.0, 2.0]).unwrap();
        let y = backend.rms_norm(&x, &w, 1e-6).unwrap();
        let inv0 = 1.0f32 / (12.5f32 + 1e-6).sqrt();
        let inv1 = 1.0f32 / (2.0f32 + 1e-6).sqrt();
        assert_close(
            y.as_slice(),
            &[3.0 * inv0 * 2.0, 4.0 * inv0 * 0.5, 0.0, 2.0 * inv1 * 0.5],
            1e-6,
        );
    }

    #[test]
    fn rope_split_half_rotates_halves_and_preserves_norm() {
        let backend = CpuReferenceBackend::new();
        let x = CpuTensor::from_vec(vec![2, 1, 4], vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0])
            .unwrap();
        let y = backend.rope_split_half(&x, 10_000.0, 0).unwrap();
        // Position 0: angle = 0 -> identity
        assert_close(&y.as_slice()[0..4], &[1.0, 2.0, 3.0, 4.0], 1e-6);
        // Position 1: inv_freq = [1.0, 1/100]
        let (c0, s0) = (1.0f32.cos(), 1.0f32.sin());
        let (c1, s1) = (0.01f32.cos(), 0.01f32.sin());
        let expected_p1 = [
            1.0 * c0 - 3.0 * s0,
            2.0 * c1 - 4.0 * s1,
            3.0 * c0 + 1.0 * s0,
            4.0 * c1 + 2.0 * s1,
        ];
        assert_close(&y.as_slice()[4..8], &expected_p1, 1e-6);
    }

    #[test]
    fn causal_gqa_respects_masking_and_head_grouping() {
        let backend = CpuReferenceBackend::new();
        // seq=2, q_heads=2, kv_heads=1, head_dim=2
        let q = CpuTensor::from_vec(
            vec![2, 2, 2],
            vec![
                1.0, 0.0, // t=0, qh=0
                0.0, 1.0, // t=0, qh=1
                1.0, 0.0, // t=1, qh=0
                0.0, 1.0, // t=1, qh=1
            ],
        )
        .unwrap();
        let k = CpuTensor::from_vec(vec![2, 1, 2], vec![1.0, 0.0, 0.0, 2.0]).unwrap();
        let v = CpuTensor::from_vec(vec![2, 1, 2], vec![10.0, 20.0, 30.0, 40.0]).unwrap();
        let scale = (2.0f32).powf(-0.5);
        let out = backend.causal_gqa(&q, &k, &v, scale).unwrap();
        // At t=0, causal mask forces 100% weight on s=0 for both query heads!
        assert_close(&out.as_slice()[0..4], &[10.0, 20.0, 10.0, 20.0], 1e-6);
        // At t=1, qh=0 has dots [1, 0]; qh=1 has dots [0, 2]
        let w0_0 = (1.0 * scale).exp();
        let w0_1 = 1.0f32;
        let p0_0 = w0_0 / (w0_0 + w0_1);
        let p0_1 = w0_1 / (w0_0 + w0_1);
        let w1_0 = 1.0f32;
        let w1_1 = (2.0 * scale).exp();
        let p1_0 = w1_0 / (w1_0 + w1_1);
        let p1_1 = w1_1 / (w1_0 + w1_1);
        assert_close(
            &out.as_slice()[4..8],
            &[
                p0_0 * 10.0 + p0_1 * 30.0,
                p0_0 * 20.0 + p0_1 * 40.0,
                p1_0 * 10.0 + p1_1 * 30.0,
                p1_0 * 20.0 + p1_1 * 40.0,
            ],
            1e-5,
        );
    }

    #[test]
    fn swiglu_and_add_and_weight_sharing() {
        let backend = CpuReferenceBackend::new();
        let g = CpuTensor::from_vec(vec![1, 2], vec![0.0, 1.0]).unwrap();
        let u = CpuTensor::from_vec(vec![1, 2], vec![5.0, 2.0]).unwrap();
        let out = backend.swiglu(&g, &u).unwrap();
        let expected_1 = (1.0f32 / (1.0f32 + (-1.0f32).exp())) * 2.0;
        assert_close(out.as_slice(), &[0.0, expected_1], 1e-6);

        let sum = backend.add(&g, &u).unwrap();
        assert_eq!(sum.as_slice(), &[5.0, 3.0]);

        let w = backend
            .upload_dense_weight(DType::F16, vec![2, 2], f16_bytes(&[0; 4]))
            .unwrap();
        let alias = w.clone();
        assert!(w.ptr_eq(&alias));
        assert!(matches!(
            backend.upload_dense_weight(DType::U8, vec![2], vec![0, 1]),
            Err(BackendError::UnsupportedDType {
                dtype: DType::U8,
                ..
            })
        ));
    }

    #[test]
    fn cached_causal_gqa_matches_uncached_and_enforces_invariants() {
        use engine_backend::{KvCache, KvCacheError, SequenceId};

        let backend = CpuReferenceBackend::new();
        // 2 layers, q_heads=4, kv_heads=2, head_dim=2, seq=3
        let spec = KvCacheSpec::f32(2, 2, 2, 8);
        let cfg = KvCacheConfig::for_sequence(SequenceId(7), 1024)
            .with_initial_capacity(2)
            .with_growth_chunk(2);
        let mut cache = backend.create_kv_cache(spec, cfg).unwrap();
        assert_eq!(cache.sequence_id(), SequenceId(7));
        assert_eq!(cache.capacity_tokens(), 2);
        assert_eq!(cache.seq_len(), 0);

        let q_full = CpuTensor::from_vec(
            vec![3, 4, 2],
            (0..24).map(|i| (i as f32 - 10.0) * 0.1).collect(),
        )
        .unwrap();
        let k_full = CpuTensor::from_vec(
            vec![3, 2, 2],
            (0..12).map(|i| (i as f32 - 5.0) * 0.2).collect(),
        )
        .unwrap();
        let v_full = CpuTensor::from_vec(
            vec![3, 2, 2],
            (0..12).map(|i| (i as f32 + 1.0) * 0.3).collect(),
        )
        .unwrap();
        let scale = (2.0f32).powf(-0.5);
        let expected = backend
            .causal_gqa(&q_full, &k_full, &v_full, scale)
            .unwrap();

        // Prefill first 2 tokens across both layers.
        let q_pre = CpuTensor::from_vec(vec![2, 4, 2], q_full.as_slice()[..16].to_vec()).unwrap();
        let k_pre = CpuTensor::from_vec(vec![2, 2, 2], k_full.as_slice()[..8].to_vec()).unwrap();
        let v_pre = CpuTensor::from_vec(vec![2, 2, 2], v_full.as_slice()[..8].to_vec()).unwrap();
        let out_pre_l0 = backend
            .cached_causal_gqa(&mut cache, 0, &q_pre, &k_pre, &v_pre, 0, scale)
            .unwrap();
        // Committing with only layer 0 updated must fail cleanly.
        assert!(matches!(
            backend.commit_kv_cache(&mut cache, 2),
            Err(BackendError::KvCache(KvCacheError::InconsistentState {
                layer: 1,
                layer_len: 0,
                expected_len: 2
            }))
        ));
        // Updating layer 1 completes the step.
        let _out_pre_l1 = backend
            .cached_causal_gqa(&mut cache, 1, &q_pre, &k_pre, &v_pre, 0, scale)
            .unwrap();
        backend.commit_kv_cache(&mut cache, 2).unwrap();
        assert_eq!(cache.seq_len(), 2);
        assert_eq!(out_pre_l0.as_slice(), &expected.as_slice()[..16]);

        // Decode 3rd token (triggers bounded growth from 2 -> 4 tokens).
        let q_dec = CpuTensor::from_vec(vec![1, 4, 2], q_full.as_slice()[16..].to_vec()).unwrap();
        let k_dec = CpuTensor::from_vec(vec![1, 2, 2], k_full.as_slice()[8..].to_vec()).unwrap();
        let v_dec = CpuTensor::from_vec(vec![1, 2, 2], v_full.as_slice()[8..].to_vec()).unwrap();

        // Wrong start_pos rejected.
        assert!(matches!(
            backend.cached_causal_gqa(&mut cache, 0, &q_dec, &k_dec, &v_dec, 1, scale),
            Err(BackendError::KvCache(KvCacheError::InvalidPosition {
                expected_pos: 2,
                actual_pos: 1
            }))
        ));
        // Out-of-bounds layer rejected.
        assert!(matches!(
            backend.cached_causal_gqa(&mut cache, 2, &q_dec, &k_dec, &v_dec, 2, scale),
            Err(BackendError::KvCache(KvCacheError::InvalidLayer {
                layer: 2,
                layer_count: 2
            }))
        ));

        let out_dec_l0 = backend
            .cached_causal_gqa(&mut cache, 0, &q_dec, &k_dec, &v_dec, 2, scale)
            .unwrap();
        // Simulate mid-step failure and rollback: layer 0 must revert to 2.
        backend.rollback_kv_cache(&mut cache);
        assert_eq!(cache.seq_len(), 2);
        assert_eq!(cache.layer_lens(), vec![2, 2]);
        assert_eq!(out_dec_l0.as_slice(), &expected.as_slice()[16..]);

        // Re-run step 2 across both layers and commit.
        let out_dec_l0 = backend
            .cached_causal_gqa(&mut cache, 0, &q_dec, &k_dec, &v_dec, 2, scale)
            .unwrap();
        let _out_dec_l1 = backend
            .cached_causal_gqa(&mut cache, 1, &q_dec, &k_dec, &v_dec, 2, scale)
            .unwrap();
        backend.commit_kv_cache(&mut cache, 3).unwrap();
        assert_eq!(cache.seq_len(), 3);
        assert_eq!(cache.capacity_tokens(), 4);
        assert_eq!(out_dec_l0.as_slice(), &expected.as_slice()[16..]);

        // Reset clears committed length while keeping allocated capacity.
        cache.reset_for_sequence(SequenceId(99));
        assert_eq!(cache.sequence_id(), SequenceId(99));
        assert_eq!(cache.seq_len(), 0);
        assert_eq!(cache.capacity_tokens(), 4);
        assert_eq!(cache.layer_lens(), vec![0, 0]);
    }
}
