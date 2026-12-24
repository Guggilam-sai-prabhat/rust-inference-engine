//! Native CPU reference FP32 KV cache implementation.
//!
//! Stores independent K and V buffers per decoder layer sized strictly by
//! `kv_heads` (not `query_heads`), using contiguous token-major layout
//! `[capacity_tokens, kv_heads, head_dim]`. This layout is private to the CPU
//! backend and never exposed to hardware-neutral model code.

use crate::profiler::{CpuProfiler, ProfileOp};
use crate::CpuTensor;
use engine_backend::{
    BackendError, KvCache, KvCacheConfig, KvCacheError, KvCacheMemoryStats, KvCacheSpec, Result,
    SequenceId,
};
use std::time::Instant;

#[derive(Debug, Clone)]
struct CpuKvLayer {
    keys: Vec<f32>,
    values: Vec<f32>,
    len: usize,
}

/// Native CPU FP32 KV cache owning independent per-layer K and V buffers for
/// one sequence.
#[derive(Debug, Clone)]
pub struct CpuKvCache {
    spec: KvCacheSpec,
    config: KvCacheConfig,
    kv_width: usize,
    max_capacity_tokens: usize,
    capacity_tokens: usize,
    committed_len: usize,
    layers: Vec<CpuKvLayer>,
}

impl CpuKvCache {
    pub(crate) fn new(
        spec: KvCacheSpec,
        config: KvCacheConfig,
        backend_max_bytes: u64,
    ) -> Result<Self> {
        let effective_config = KvCacheConfig {
            max_memory_bytes: config.max_memory_bytes.min(backend_max_bytes),
            ..config
        };
        let max_capacity_tokens = spec.validate_config(&effective_config)?;
        let kv_width = spec.kv_width()?;
        let initial_tokens = effective_config.initial_capacity_tokens;
        let initial_elems = initial_tokens
            .checked_mul(kv_width)
            .ok_or(KvCacheError::Overflow("initial layer elements"))?;

        let mut layers = Vec::with_capacity(spec.layer_count);
        for _ in 0..spec.layer_count {
            let mut keys = Vec::new();
            let mut values = Vec::new();
            keys.try_reserve_exact(initial_elems).map_err(|err| {
                BackendError::ResourceLimit(format!(
                    "failed to allocate CPU KV cache keys ({initial_elems} f32 elements): {err}"
                ))
            })?;
            values.try_reserve_exact(initial_elems).map_err(|err| {
                BackendError::ResourceLimit(format!(
                    "failed to allocate CPU KV cache values ({initial_elems} f32 elements): {err}"
                ))
            })?;
            keys.resize(initial_elems, 0.0f32);
            values.resize(initial_elems, 0.0f32);
            layers.push(CpuKvLayer {
                keys,
                values,
                len: 0,
            });
        }

        Ok(Self {
            spec,
            config: effective_config,
            kv_width,
            max_capacity_tokens,
            capacity_tokens: initial_tokens,
            committed_len: 0,
            layers,
        })
    }

    /// Ensure all layers have backing storage for at least `target_tokens`,
    /// growing in bounded chunks within `spec.max_seq_len` and `config.max_memory_bytes`.
    pub(crate) fn reserve(&mut self, target_tokens: usize) -> Result<()> {
        if target_tokens <= self.capacity_tokens {
            return Ok(());
        }
        let new_cap =
            self.spec
                .plan_growth_capacity(self.capacity_tokens, target_tokens, &self.config)?;
        let new_elems = new_cap
            .checked_mul(self.kv_width)
            .ok_or(KvCacheError::Overflow("layer buffer elements"))?;

        // Reserve memory across all layers first so OOM leaves lengths and
        // `capacity_tokens` unchanged.
        for layer in &mut self.layers {
            let k_add = new_elems.saturating_sub(layer.keys.len());
            let v_add = new_elems.saturating_sub(layer.values.len());
            layer.keys.try_reserve_exact(k_add).map_err(|err| {
                BackendError::ResourceLimit(format!(
                    "failed to grow CPU KV cache keys to {new_cap} tokens: {err}"
                ))
            })?;
            layer.values.try_reserve_exact(v_add).map_err(|err| {
                BackendError::ResourceLimit(format!(
                    "failed to grow CPU KV cache values to {new_cap} tokens: {err}"
                ))
            })?;
        }
        for layer in &mut self.layers {
            layer.keys.resize(new_elems, 0.0f32);
            layer.values.resize(new_elems, 0.0f32);
        }
        self.capacity_tokens = new_cap;
        Ok(())
    }

    /// Append post-QK-norm, post-RoPE `k` and `v` for `layer` at `start_pos`
    /// and execute causal grouped-query attention over `0..start_pos + q_seq`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_and_attend(
        &mut self,
        layer: usize,
        q: &CpuTensor,
        k: &CpuTensor,
        v: &CpuTensor,
        start_pos: usize,
        scale: f32,
        profiler: Option<&CpuProfiler>,
    ) -> Result<CpuTensor> {
        let t_total = profiler.map(|_| Instant::now());
        if !scale.is_finite() || scale <= 0.0 {
            return Err(BackendError::InvalidArgument {
                op: "cached_causal_gqa",
                message: format!("scale must be positive and finite, got {scale}"),
            });
        }
        if layer >= self.spec.layer_count {
            return Err(KvCacheError::InvalidLayer {
                layer,
                layer_count: self.spec.layer_count,
            }
            .into());
        }
        let [q_seq, q_heads, head_dim] = q.shape() else {
            return Err(BackendError::ShapeMismatch {
                op: "cached_causal_gqa",
                message: format!(
                    "expected rank-3 q [q_seq, q_heads, head_dim], got {:?}",
                    q.shape()
                ),
            });
        };
        let [k_seq, kv_heads, k_dim] = k.shape() else {
            return Err(BackendError::ShapeMismatch {
                op: "cached_causal_gqa",
                message: format!(
                    "expected rank-3 k [q_seq, kv_heads, head_dim], got {:?}",
                    k.shape()
                ),
            });
        };
        let [v_seq, v_heads, v_dim] = v.shape() else {
            return Err(BackendError::ShapeMismatch {
                op: "cached_causal_gqa",
                message: format!(
                    "expected rank-3 v [q_seq, kv_heads, head_dim], got {:?}",
                    v.shape()
                ),
            });
        };
        let (q_seq, q_heads, kv_heads, head_dim) = (*q_seq, *q_heads, *kv_heads, *head_dim);
        if q_seq == 0 || q_heads == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(BackendError::ShapeMismatch {
                op: "cached_causal_gqa",
                message: "attention dimensions must all be nonzero".into(),
            });
        }
        if *k_seq != q_seq
            || *v_seq != q_seq
            || *v_heads != kv_heads
            || *k_dim != head_dim
            || *v_dim != head_dim
        {
            return Err(BackendError::ShapeMismatch {
                op: "cached_causal_gqa",
                message: format!(
                    "incompatible q={:?}, k={:?}, v={:?} shapes",
                    q.shape(),
                    k.shape(),
                    v.shape()
                ),
            });
        }
        if kv_heads != self.spec.kv_heads || head_dim != self.spec.head_dim {
            return Err(KvCacheError::ShapeMismatch {
                expected: format!("[*, {}, {}]", self.spec.kv_heads, self.spec.head_dim),
                actual: format!("[{q_seq}, {kv_heads}, {head_dim}]"),
            }
            .into());
        }
        if q_heads % kv_heads != 0 {
            return Err(BackendError::ShapeMismatch {
                op: "cached_causal_gqa",
                message: format!("q_heads ({q_heads}) must be divisible by kv_heads ({kv_heads})"),
            });
        }
        if start_pos != self.committed_len {
            return Err(KvCacheError::InvalidPosition {
                expected_pos: self.committed_len,
                actual_pos: start_pos,
            }
            .into());
        }
        let layer_len = self.layers[layer].len;
        if layer_len != start_pos {
            return Err(KvCacheError::InvalidPosition {
                expected_pos: layer_len,
                actual_pos: start_pos,
            }
            .into());
        }

        let end_pos = start_pos
            .checked_add(q_seq)
            .ok_or(KvCacheError::Overflow("cached sequence length"))?;
        self.reserve(end_pos)?;

        let kv_stride = self.kv_width;
        let start_offset = start_pos
            .checked_mul(kv_stride)
            .ok_or(KvCacheError::Overflow("kv start offset"))?;
        let end_offset = end_pos
            .checked_mul(kv_stride)
            .ok_or(KvCacheError::Overflow("kv end offset"))?;

        let layer_buf = &mut self.layers[layer];
        let t_append = profiler.map(|_| Instant::now());
        layer_buf.keys[start_offset..end_offset].copy_from_slice(k.as_slice());
        layer_buf.values[start_offset..end_offset].copy_from_slice(v.as_slice());
        layer_buf.len = end_pos;
        let append_ns = t_append.map_or(0, |t| t.elapsed().as_nanos() as u64);

        let group_size = q_heads / kv_heads;
        let q_stride = q_heads
            .checked_mul(head_dim)
            .ok_or(KvCacheError::Overflow("q stride"))?;
        let q_data = q.as_slice();
        let k_cache = &layer_buf.keys[..end_offset];
        let v_cache = &layer_buf.values[..end_offset];

        let t_alloc = profiler.map(|_| Instant::now());
        let mut out = vec![0.0f32; q_data.len()];
        let mut scores = vec![0.0f32; end_pos];
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);

        let mut qk_ns = 0u64;
        let mut softmax_ns = 0u64;
        let mut pv_ns = 0u64;
        let mut total_score_elems = 0u64;
        let mut total_kv_read_bytes = 0u64;

        if profiler.is_some() {
            for qh in 0..q_heads {
                let kvh = qh / group_size;
                let kvh_offset = kvh * head_dim;
                let qh_offset = qh * head_dim;
                for t in 0..q_seq {
                    let attend_len = start_pos + t + 1;
                    total_score_elems += attend_len as u64;
                    total_kv_read_bytes += (attend_len * head_dim * 4 * 2) as u64;
                    let q_base = t * q_stride + qh_offset;
                    let q_vec = &q_data[q_base..q_base + head_dim];

                    let t_qk = Instant::now();
                    let mut max_score = f32::NEG_INFINITY;
                    for (s, score) in scores.iter_mut().enumerate().take(attend_len) {
                        let k_base = s * kv_stride + kvh_offset;
                        let k_vec = &k_cache[k_base..k_base + head_dim];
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
                    qk_ns += t_qk.elapsed().as_nanos() as u64;

                    let t_sm = Instant::now();
                    let mut sum_exp = 0.0f32;
                    for score in scores.iter_mut().take(attend_len) {
                        let w = (*score - max_score).exp();
                        *score = w;
                        sum_exp += w;
                    }
                    let inv_sum = 1.0f32 / sum_exp;
                    softmax_ns += t_sm.elapsed().as_nanos() as u64;

                    let t_pv = Instant::now();
                    let out_vec = &mut out[q_base..q_base + head_dim];
                    for (s, &weight) in scores.iter().enumerate().take(attend_len) {
                        let prob = weight * inv_sum;
                        let v_base = s * kv_stride + kvh_offset;
                        let v_vec = &v_cache[v_base..v_base + head_dim];
                        for (dst, &vv) in out_vec.iter_mut().zip(v_vec.iter()) {
                            *dst += prob * vv;
                        }
                    }
                    pv_ns += t_pv.elapsed().as_nanos() as u64;
                }
            }
        } else {
            for qh in 0..q_heads {
                let kvh = qh / group_size;
                let kvh_offset = kvh * head_dim;
                let qh_offset = qh * head_dim;
                for t in 0..q_seq {
                    let attend_len = start_pos + t + 1;
                    let q_base = t * q_stride + qh_offset;
                    let q_vec = &q_data[q_base..q_base + head_dim];

                    let mut max_score = f32::NEG_INFINITY;
                    for (s, score) in scores.iter_mut().enumerate().take(attend_len) {
                        let k_base = s * kv_stride + kvh_offset;
                        let k_vec = &k_cache[k_base..k_base + head_dim];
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
                    for score in scores.iter_mut().take(attend_len) {
                        let w = (*score - max_score).exp();
                        *score = w;
                        sum_exp += w;
                    }
                    let inv_sum = 1.0f32 / sum_exp;

                    let out_vec = &mut out[q_base..q_base + head_dim];
                    for (s, &weight) in scores.iter().enumerate().take(attend_len) {
                        let prob = weight * inv_sum;
                        let v_base = s * kv_stride + kvh_offset;
                        let v_vec = &v_cache[v_base..v_base + head_dim];
                        for (dst, &vv) in out_vec.iter_mut().zip(v_vec.iter()) {
                            *dst += prob * vv;
                        }
                    }
                }
            }
        }

        let res = CpuTensor::from_vec(q.shape().to_vec(), out)?;
        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let append_bytes = ((end_offset - start_offset) * 4 * 2) as u64;
            let alloc_bytes = ((q_data.len() + end_pos) * 4) as u64;
            let stage_calls = (q_heads * q_seq) as u64;
            p.record_substage(
                ProfileOp::KvCacheAppend,
                1,
                append_ns,
                ((end_offset - start_offset) * 2) as u64,
                append_bytes,
            );
            p.record_substage(
                ProfileOp::AttentionQkScores,
                stage_calls,
                qk_ns,
                total_score_elems * (head_dim as u64),
                total_kv_read_bytes / 2,
            );
            p.record_substage(
                ProfileOp::AttentionSoftmax,
                stage_calls,
                softmax_ns,
                total_score_elems,
                0,
            );
            p.record_substage(
                ProfileOp::AttentionPvAccum,
                stage_calls,
                pv_ns,
                total_score_elems * (head_dim as u64),
                total_kv_read_bytes / 2,
            );
            let child_ns = append_ns + qk_ns + softmax_ns + pv_ns;
            p.record_op(
                ProfileOp::CachedCausalGqa,
                inclusive_ns,
                child_ns,
                alloc_ns,
                2,
                alloc_bytes,
                q_data.len() as u64,
                append_bytes + total_kv_read_bytes,
            );
        }
        Ok(res)
    }

    pub(crate) fn commit(&mut self, new_seq_len: usize) -> Result<()> {
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if layer.len != new_seq_len {
                return Err(KvCacheError::InconsistentState {
                    layer: layer_idx,
                    layer_len: layer.len,
                    expected_len: new_seq_len,
                }
                .into());
            }
        }
        self.committed_len = new_seq_len;
        Ok(())
    }

    pub(crate) fn rollback(&mut self) {
        for layer in &mut self.layers {
            layer.len = self.committed_len;
        }
    }

    /// Inspect current per-layer written lengths (diagnostic helper for tests).
    pub fn layer_lens(&self) -> Vec<usize> {
        self.layers.iter().map(|l| l.len).collect()
    }

    /// Borrow committed FP32 key slice `[seq_len * kv_heads * head_dim]` for `layer`.
    pub fn layer_keys(&self, layer: usize) -> Option<&[f32]> {
        let l = self.layers.get(layer)?;
        Some(&l.keys[..self.committed_len * self.kv_width])
    }

    /// Borrow committed FP32 value slice `[seq_len * kv_heads * head_dim]` for `layer`.
    pub fn layer_values(&self, layer: usize) -> Option<&[f32]> {
        let l = self.layers.get(layer)?;
        Some(&l.values[..self.committed_len * self.kv_width])
    }
}

impl KvCache for CpuKvCache {
    fn sequence_id(&self) -> SequenceId {
        self.config.sequence_id
    }

    fn spec(&self) -> KvCacheSpec {
        self.spec
    }

    fn config(&self) -> KvCacheConfig {
        self.config
    }

    fn seq_len(&self) -> usize {
        self.committed_len
    }

    fn capacity_tokens(&self) -> usize {
        self.capacity_tokens
    }

    fn max_capacity_tokens(&self) -> usize {
        self.max_capacity_tokens
    }

    fn memory_stats(&self) -> KvCacheMemoryStats {
        KvCacheMemoryStats::compute(
            self.spec,
            self.config,
            self.committed_len,
            self.capacity_tokens,
            self.max_capacity_tokens,
        )
        .expect("validated CpuKvCache stats cannot overflow")
    }

    fn reset(&mut self) {
        self.committed_len = 0;
        for layer in &mut self.layers {
            layer.len = 0;
        }
    }

    fn reset_for_sequence(&mut self, sequence_id: SequenceId) {
        self.reset();
        self.config.sequence_id = sequence_id;
    }
}
