//! Native CPU reference FP32 KV cache implementation.
//!
//! Stores independent K and V buffers per decoder layer sized strictly by
//! `kv_heads` (not `query_heads`), using contiguous token-major layout
//! `[capacity_tokens, kv_heads, head_dim]`. This layout is private to the CPU
//! backend and never exposed to hardware-neutral model code.

use crate::buffer_pool::CpuBufferPool;
use crate::profiler::{CpuProfiler, ProfileOp};
use crate::thread_pool::{partition_range, CpuThreadPool};
use crate::CpuTensor;
use engine_backend::{
    BackendError, KvCache, KvCacheConfig, KvCacheError, KvCacheMemoryStats, KvCacheSpec, Result,
    SequenceId,
};
use std::sync::Arc;
use std::time::Instant;

/// Minimum attention MACs before parallelizing `cached_causal_gqa`.
const ATTN_MIN_PARALLEL_MACS: usize = 24_576;

#[derive(Debug, Clone)]
struct CpuKvLayer {
    /// Stored inside `Arc<Vec<f32>>` so `Arc::make_mut` provides zero-copy
    /// mutable appends when unshared, while `Arc::clone` shares read-only K/V
    /// slices across persistent worker threads with zero copying.
    keys: Arc<Vec<f32>>,
    values: Arc<Vec<f32>>,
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
                keys: Arc::new(keys),
                values: Arc::new(values),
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
            let k_vec = Arc::make_mut(&mut layer.keys);
            let v_vec = Arc::make_mut(&mut layer.values);
            let k_add = new_elems.saturating_sub(k_vec.len());
            let v_add = new_elems.saturating_sub(v_vec.len());
            k_vec.try_reserve_exact(k_add).map_err(|err| {
                BackendError::ResourceLimit(format!(
                    "failed to grow CPU KV cache keys to {new_cap} tokens: {err}"
                ))
            })?;
            v_vec.try_reserve_exact(v_add).map_err(|err| {
                BackendError::ResourceLimit(format!(
                    "failed to grow CPU KV cache values to {new_cap} tokens: {err}"
                ))
            })?;
        }
        for layer in &mut self.layers {
            Arc::make_mut(&mut layer.keys).resize(new_elems, 0.0f32);
            Arc::make_mut(&mut layer.values).resize(new_elems, 0.0f32);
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
        pool: &CpuThreadPool,
        max_workers: usize,
        buffer_pool: &Arc<CpuBufferPool>,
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
        Arc::make_mut(&mut layer_buf.keys)[start_offset..end_offset].copy_from_slice(k.as_slice());
        Arc::make_mut(&mut layer_buf.values)[start_offset..end_offset]
            .copy_from_slice(v.as_slice());
        layer_buf.len = end_pos;
        let append_ns = t_append.map_or(0, |t| t.elapsed().as_nanos() as u64);

        let group_size = q_heads / kv_heads;
        let q_stride = q_heads
            .checked_mul(head_dim)
            .ok_or(KvCacheError::Overflow("q stride"))?;
        let q_data = q.as_slice();

        let t_alloc = profiler.map(|_| Instant::now());
        let (mut out, alloc_fresh) = buffer_pool.checkout_zeroed(q_data.len());
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let mut extra_alloc_count = u64::from(alloc_fresh);
        let mut extra_alloc_bytes = if alloc_fresh {
            (q_data.len() * 4) as u64
        } else {
            0
        };

        let avg_attend = start_pos + q_seq.div_ceil(2);
        let attn_macs = q_heads
            .saturating_mul(q_seq)
            .saturating_mul(avg_attend)
            .saturating_mul(head_dim);
        let eff_workers = max_workers.min(pool.worker_count());
        let use_parallel =
            eff_workers >= 2 && attn_macs >= ATTN_MIN_PARALLEL_MACS && (q_heads >= 2 || q_seq >= 2);

        let mut qk_ns = 0u64;
        let mut softmax_ns = 0u64;
        let mut pv_ns = 0u64;
        let mut total_score_elems = 0u64;
        let mut total_kv_read_bytes = 0u64;
        let mut sync_ns = 0u64;

        if use_parallel {
            let k_arc = Arc::clone(&layer_buf.keys);
            let v_arc = Arc::clone(&layer_buf.values);
            let k_ref = &layer_buf.keys[..end_offset];
            let v_ref = &layer_buf.values[..end_offset];
            let q_arc = q.data_arc();

            if q_seq == 1 {
                // Single-token decode: group sibling query heads by `kv_head` when
                // `kv_heads` cleanly splits across cores so each core loads each
                // KV head once into L1/L2 cache.
                let attend_len = start_pos + 1;
                let (plan_workers, by_kv_group) =
                    if kv_heads >= 2 && (kv_heads <= eff_workers || kv_heads % eff_workers == 0) {
                        (eff_workers.min(kv_heads), true)
                    } else {
                        (eff_workers.min(q_heads), false)
                    };
                let head_range = move |wid: usize, actual_w: usize| -> (usize, usize) {
                    if by_kv_group {
                        let (kv0, kv1) = partition_range(kv_heads, wid, actual_w, 1);
                        (kv0 * group_size, kv1 * group_size)
                    } else {
                        partition_range(q_heads, wid, actual_w, 1)
                    }
                };
                let (_, s_ns) = pool.execute_split(
                    plan_workers,
                    profiler.is_some(),
                    out.as_mut_slice(),
                    |out, actual_w, scratch| {
                        let (qh0, qh1) = head_range(0, actual_w);
                        if scratch.scores_buf.len() < attend_len {
                            scratch.scores_buf.resize(attend_len, 0.0f32);
                        }
                        let scores = &mut scratch.scores_buf[..attend_len];
                        for qh in qh0..qh1 {
                            let kvh = qh / group_size;
                            let q_base = qh * head_dim;
                            attend_single_vector(
                                &q_data[q_base..q_base + head_dim],
                                k_ref,
                                v_ref,
                                kv_stride,
                                kvh * head_dim,
                                attend_len,
                                head_dim,
                                scale,
                                scores,
                                &mut out[q_base..q_base + head_dim],
                            );
                        }
                        Ok(())
                    },
                    move |wid, actual_w, scratch| {
                        let (qh0, qh1) = head_range(wid, actual_w);
                        let num_h = qh1 - qh0;
                        if num_h == 0 {
                            return Ok(());
                        }
                        if scratch.scores_buf.len() < attend_len {
                            scratch.scores_buf.resize(attend_len, 0.0f32);
                        }
                        scratch.out_buf.clear();
                        scratch.out_buf.resize(num_h * head_dim, 0.0f32);
                        let scores = &mut scratch.scores_buf[..attend_len];
                        let k_sl = &k_arc[..end_offset];
                        let v_sl = &v_arc[..end_offset];
                        let q_sl = q_arc.as_slice();
                        for (local_h, qh) in (qh0..qh1).enumerate() {
                            let kvh = qh / group_size;
                            let q_base = qh * head_dim;
                            let dst_base = local_h * head_dim;
                            attend_single_vector(
                                &q_sl[q_base..q_base + head_dim],
                                k_sl,
                                v_sl,
                                kv_stride,
                                kvh * head_dim,
                                attend_len,
                                head_dim,
                                scale,
                                scores,
                                &mut scratch.out_buf[dst_base..dst_base + head_dim],
                            );
                        }
                        Ok(())
                    },
                    |out, wid, actual_w, scratch| {
                        let (qh0, qh1) = head_range(wid, actual_w);
                        let num_h = qh1 - qh0;
                        if num_h > 0 {
                            out[qh0 * head_dim..qh1 * head_dim]
                                .copy_from_slice(&scratch.out_buf[..num_h * head_dim]);
                        }
                        Ok(())
                    },
                )?;
                sync_ns = s_ns;
                total_score_elems = (q_heads * attend_len) as u64;
                total_kv_read_bytes = (q_heads * attend_len * head_dim * 4 * 2) as u64;
            } else {
                // Multi-token prefill: balance causal triangle work across
                // `(qh, t)` pairs so every worker receives equal cumulative
                // `attend_len` regardless of `q_heads % workers`.
                let total_tasks = q_heads * q_seq;
                let plan_workers = eff_workers.min(total_tasks);
                let bounds = build_causal_task_bounds(q_heads, q_seq, start_pos, plan_workers);
                let bounds_bg = bounds.clone();

                let (_, s_ns) = pool.execute_split(
                    plan_workers,
                    profiler.is_some(),
                    out.as_mut_slice(),
                    |out, actual_w, scratch| {
                        let (task0, task1) = if actual_w == 1 {
                            (0, total_tasks)
                        } else {
                            (bounds[0], bounds[1])
                        };
                        if scratch.scores_buf.len() < end_pos {
                            scratch.scores_buf.resize(end_pos, 0.0f32);
                        }
                        let scores = &mut scratch.scores_buf[..end_pos];
                        for task_idx in task0..task1 {
                            let qh = task_idx / q_seq;
                            let t = task_idx % q_seq;
                            let kvh = qh / group_size;
                            let attend_len = start_pos + t + 1;
                            let q_base = t * q_stride + qh * head_dim;
                            attend_single_vector(
                                &q_data[q_base..q_base + head_dim],
                                k_ref,
                                v_ref,
                                kv_stride,
                                kvh * head_dim,
                                attend_len,
                                head_dim,
                                scale,
                                &mut scores[..attend_len],
                                &mut out[q_base..q_base + head_dim],
                            );
                        }
                        Ok(())
                    },
                    move |wid, _actual_w, scratch| {
                        let task0 = bounds_bg[wid];
                        let task1 = bounds_bg[wid + 1];
                        let count = task1 - task0;
                        if count == 0 {
                            return Ok(());
                        }
                        if scratch.scores_buf.len() < end_pos {
                            scratch.scores_buf.resize(end_pos, 0.0f32);
                        }
                        scratch.out_buf.clear();
                        scratch.out_buf.resize(count * head_dim, 0.0f32);
                        let scores = &mut scratch.scores_buf[..end_pos];
                        let k_sl = &k_arc[..end_offset];
                        let v_sl = &v_arc[..end_offset];
                        let q_sl = q_arc.as_slice();
                        for (local_idx, task_idx) in (task0..task1).enumerate() {
                            let qh = task_idx / q_seq;
                            let t = task_idx % q_seq;
                            let kvh = qh / group_size;
                            let attend_len = start_pos + t + 1;
                            let q_base = t * q_stride + qh * head_dim;
                            let dst_base = local_idx * head_dim;
                            attend_single_vector(
                                &q_sl[q_base..q_base + head_dim],
                                k_sl,
                                v_sl,
                                kv_stride,
                                kvh * head_dim,
                                attend_len,
                                head_dim,
                                scale,
                                &mut scores[..attend_len],
                                &mut scratch.out_buf[dst_base..dst_base + head_dim],
                            );
                        }
                        Ok(())
                    },
                    |out, wid, _actual_w, scratch| {
                        let task0 = bounds[wid];
                        let task1 = bounds[wid + 1];
                        for (local_idx, task_idx) in (task0..task1).enumerate() {
                            let qh = task_idx / q_seq;
                            let t = task_idx % q_seq;
                            let q_base = t * q_stride + qh * head_dim;
                            let src_base = local_idx * head_dim;
                            out[q_base..q_base + head_dim]
                                .copy_from_slice(&scratch.out_buf[src_base..src_base + head_dim]);
                        }
                        Ok(())
                    },
                )?;
                sync_ns = s_ns;
                for t in 0..q_seq {
                    let attend_len = start_pos + t + 1;
                    total_score_elems += (q_heads * attend_len) as u64;
                    total_kv_read_bytes += (q_heads * attend_len * head_dim * 4 * 2) as u64;
                }
            }
        } else {
            let k_cache = &layer_buf.keys[..end_offset];
            let v_cache = &layer_buf.values[..end_offset];
            let mut scores = vec![0.0f32; end_pos];
            extra_alloc_count += 1;
            extra_alloc_bytes += (end_pos * 4) as u64;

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
                        attend_single_vector(
                            &q_data[q_base..q_base + head_dim],
                            k_cache,
                            v_cache,
                            kv_stride,
                            kvh_offset,
                            attend_len,
                            head_dim,
                            scale,
                            &mut scores[..attend_len],
                            &mut out[q_base..q_base + head_dim],
                        );
                    }
                }
            }
        }

        let res = CpuTensor::from_pooled(q.shape().to_vec(), buffer_pool.wrap(out));
        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let append_bytes = ((end_offset - start_offset) * 4 * 2) as u64;
            let stage_calls = (q_heads * q_seq) as u64;
            p.record_substage(
                ProfileOp::KvCacheAppend,
                1,
                append_ns,
                ((end_offset - start_offset) * 2) as u64,
                append_bytes,
            );
            if !use_parallel {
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
            }
            if sync_ns > 0 {
                p.record_substage(
                    ProfileOp::ThreadPoolSync,
                    1,
                    sync_ns,
                    q_data.len() as u64,
                    0,
                );
            }
            let child_ns = append_ns + qk_ns + softmax_ns + pv_ns;
            p.record_op(
                ProfileOp::CachedCausalGqa,
                inclusive_ns,
                child_ns,
                alloc_ns,
                extra_alloc_count,
                extra_alloc_bytes,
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

/// Exact sequential binary32 single-query attention over `0..attend_len`.
///
/// Guarantees bit-for-bit identical numerical results between 1-thread and
/// N-thread execution.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_single_vector(
    q_vec: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    kv_stride: usize,
    kvh_offset: usize,
    attend_len: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out_vec: &mut [f32],
) {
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

    out_vec.fill(0.0);
    for (s, &weight) in scores.iter().enumerate().take(attend_len) {
        let prob = weight * inv_sum;
        let v_base = s * kv_stride + kvh_offset;
        let v_vec = &v_cache[v_base..v_base + head_dim];
        for (dst, &vv) in out_vec.iter_mut().zip(v_vec.iter()) {
            *dst += prob * vv;
        }
    }
}

/// Partition `q_heads * q_seq` causal attention pairs across `workers` so each
/// worker receives approximately equal cumulative `attend_len` work.
pub(crate) fn build_causal_task_bounds(
    q_heads: usize,
    q_seq: usize,
    start_pos: usize,
    workers: usize,
) -> Vec<usize> {
    let total_tasks = q_heads * q_seq;
    let mut bounds = Vec::with_capacity(workers + 1);
    bounds.push(0);
    if workers <= 1 || total_tasks == 0 {
        bounds.push(total_tasks);
        return bounds;
    }
    let per_head_work: u64 = (0..q_seq).map(|t| (start_pos + t + 1) as u64).sum();
    let total_work = per_head_work * (q_heads as u64);
    let mut cum_work = 0u64;
    let mut next_worker = 1usize;
    for idx in 0..total_tasks {
        let t = idx % q_seq;
        cum_work += (start_pos + t + 1) as u64;
        while next_worker < workers {
            let threshold = (total_work * (next_worker as u64)).div_ceil(workers as u64);
            if cum_work >= threshold {
                bounds.push(idx + 1);
                next_worker += 1;
            } else {
                break;
            }
        }
    }
    while bounds.len() <= workers {
        bounds.push(total_tasks);
    }
    bounds
}
