//! CPU-private FP32 KV cache and native SIMD / tiled grouped-query attention
//! (`#![forbid(unsafe_code)]`).
//!
//! # Layouts
//!
//! - [`CpuKvCacheLayout::HeadMajor`] (default for `Auto` / `Optimized`):
//!   Stores `kv_heads` independent contiguous `[len, head_dim]` buffers per
//!   decoder layer for keys and values (`Vec<Arc<Vec<f32>>>`). Every KV head
//!   streams at unit stride (`head_dim` floats per token), eliminating cross-head
//!   striding during attention and cross-head relocation during geometric growth.
//!   Vectors maintain `vec.len() == layer.len * head_dim` with pre-reserved
//!   capacity `>= capacity_tokens * head_dim`, avoiding redundant zero-fill on
//!   capacity expansion and providing instant `O(1)` `truncate` on rollback.
//! - [`CpuKvCacheLayout::TokenMajor`] (used for `ScalarReference` and A/B layout
//!   evaluation): preserves the original `[capacity_tokens, kv_heads, head_dim]`
//!   contiguous token-major layout.
//!
//! Both layouts remain completely private behind `Backend::KvCache`, use checked
//! arithmetic, enforce identical logical FP32 byte accounting (`layers * 2 *
//! capacity_tokens * kv_heads * head_dim * 4`), and preserve atomic commit /
//! rollback semantics.

use crate::buffer_pool::CpuBufferPool;
use crate::dispatch::{CpuExecutionMode, CpuKernelDispatcher};
use crate::profiler::{CpuProfiler, ProfileOp};
use crate::thread_pool::{partition_range, CpuThreadPool};
use crate::CpuTensor;
use engine_backend::{
    BackendError, KvCache, KvCacheConfig, KvCacheError, KvCacheMemoryStats, KvCacheSpec, Result,
    SequenceId,
};
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

/// Minimum attention MACs before parallelizing `cached_causal_gqa` / `causal_gqa`.
const ATTN_MIN_PARALLEL_MACS: usize = 24_576;

/// Default KV block tile length `BC` for online tiled softmax attention.
/// Empirically chosen from L1d cache sweep across `{16, 32, 64, 128}`: for `d=64`,
/// `BC = 32` keeps `K_tile + V_tile = 16 KiB` fully resident in 32 KiB L1d
/// alongside `BQ = 8` query/output tiles (`~21 KiB` total).
pub const DEFAULT_ATTENTION_TILE_SIZE: usize = 32;
/// Maximum supported KV block tile length `BC` (bounded stack tile buffer = 512 B).
pub const MAX_ATTENTION_TILE_SIZE: usize = 128;
/// Query token block size `BQ` for 2D `(BQ x BC)` KV-tiled prefill attention.
const TILED_PREFILL_BQ: usize = 8;

/// Private CPU KV cache storage layout (never exposed through `engine-backend`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CpuKvCacheLayout {
    /// Per-KV-head contiguous `[kv_heads][capacity_tokens, head_dim]` layout (5D default).
    #[default]
    HeadMajor,
    /// Legacy token-major `[capacity_tokens, kv_heads, head_dim]` layout (5C baseline / scalar).
    TokenMajor,
}

impl CpuKvCacheLayout {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HeadMajor => "head-major",
            Self::TokenMajor => "token-major",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "head-major" | "head_major" | "head" => Some(Self::HeadMajor),
            "token-major" | "token_major" | "token" => Some(Self::TokenMajor),
            _ => None,
        }
    }
}

impl fmt::Display for CpuKvCacheLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// CPU attention execution algorithm selection policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CpuAttentionAlgorithm {
    /// Select algorithm deterministically from `(mode, layout, q_seq, end_pos)`
    /// — never from thread count — using `SimdTiled` for longer contexts and
    /// `SimdStandard` for short contexts.
    #[default]
    Auto,
    /// Original Runtime 5C scalar attention loop (permanent correctness baseline).
    ScalarBaseline,
    /// SIMD `QK^T` + vectorized full-sequence stable softmax + register-blocked `PV`.
    SimdStandard,
    /// SIMD bounded-tile `(BQ x BC)` online softmax with fixed stack tile scores.
    SimdTiled,
}

impl CpuAttentionAlgorithm {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ScalarBaseline => "scalar-baseline",
            Self::SimdStandard => "simd-standard",
            Self::SimdTiled => "simd-tiled",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(Self::Auto),
            "scalar" | "scalar-baseline" | "baseline" => Some(Self::ScalarBaseline),
            "simd" | "simd-standard" | "standard" => Some(Self::SimdStandard),
            "tiled" | "simd-tiled" | "online-tiled" => Some(Self::SimdTiled),
            _ => None,
        }
    }
}

impl fmt::Display for CpuAttentionAlgorithm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Concrete resolved attention execution path (independent of thread count).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResolvedAttnAlgo {
    ScalarBaseline,
    SimdStandard,
    SimdTiled,
}

/// Resolve the concrete attention algorithm deterministically from workload
/// geometry and backend policy (strictly independent of thread count!).
pub(crate) fn resolve_attention_algorithm(
    configured: CpuAttentionAlgorithm,
    mode: CpuExecutionMode,
    layout: CpuKvCacheLayout,
    q_seq: usize,
    end_pos: usize,
) -> ResolvedAttnAlgo {
    if mode == CpuExecutionMode::ScalarReference {
        return ResolvedAttnAlgo::ScalarBaseline;
    }
    match configured {
        CpuAttentionAlgorithm::ScalarBaseline => ResolvedAttnAlgo::ScalarBaseline,
        CpuAttentionAlgorithm::SimdStandard => ResolvedAttnAlgo::SimdStandard,
        CpuAttentionAlgorithm::SimdTiled => match layout {
            CpuKvCacheLayout::HeadMajor => ResolvedAttnAlgo::SimdTiled,
            CpuKvCacheLayout::TokenMajor => ResolvedAttnAlgo::SimdStandard,
        },
        CpuAttentionAlgorithm::Auto => match layout {
            CpuKvCacheLayout::TokenMajor => ResolvedAttnAlgo::SimdStandard,
            CpuKvCacheLayout::HeadMajor => {
                // Prefill with >= 16 query tokens and >= 128 KV positions benefits
                // from 2D (BQ x BC) KV-tile L1/L2 reuse and bounded stack scores.
                // Long-context decode (>= 512 cached tokens) benefits from GQA-grouped
                // KV-tile L1/L2 reuse and avoids growing dynamic score buffers.
                if (q_seq >= 16 && end_pos >= 128) || (q_seq == 1 && end_pos >= 512) {
                    ResolvedAttnAlgo::SimdTiled
                } else {
                    ResolvedAttnAlgo::SimdStandard
                }
            }
        },
    }
}

/// Detailed CPU KV cache memory & growth accounting snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuKvCacheMemoryDetails {
    pub layout: CpuKvCacheLayout,
    pub committed_tokens: usize,
    pub allocated_capacity_tokens: usize,
    pub physical_padding_bytes: u64,
    pub key_allocated_bytes: u64,
    pub value_allocated_bytes: u64,
    pub total_logical_allocated_bytes: u64,
    pub actual_vec_capacity_bytes: u64,
    pub growth_count: u64,
    pub growth_copied_bytes: u64,
    pub growth_time_ns: u64,
}

#[derive(Debug, Clone)]
enum CpuKvLayerStorage {
    /// Independent contiguous `[len, head_dim]` buffer per KV head (`len == layer.len * head_dim`).
    HeadMajor {
        keys: Vec<Arc<Vec<f32>>>,
        values: Vec<Arc<Vec<f32>>>,
    },
    /// Legacy contiguous token-major `[capacity_tokens, kv_heads, head_dim]`.
    TokenMajor {
        keys: Arc<Vec<f32>>,
        values: Arc<Vec<f32>>,
    },
}

#[derive(Debug, Clone)]
struct CpuKvLayer {
    storage: CpuKvLayerStorage,
    len: usize,
}

/// Native CPU FP32 KV cache owning independent per-layer K and V buffers for
/// one sequence.
#[derive(Debug, Clone)]
pub struct CpuKvCache {
    spec: KvCacheSpec,
    config: KvCacheConfig,
    layout: CpuKvCacheLayout,
    kv_width: usize,
    max_capacity_tokens: usize,
    capacity_tokens: usize,
    committed_len: usize,
    layers: Vec<CpuKvLayer>,
    growth_count: u64,
    growth_copied_bytes: u64,
    growth_time_ns: u64,
}

impl CpuKvCache {
    pub(crate) fn new(
        spec: KvCacheSpec,
        config: KvCacheConfig,
        backend_max_bytes: u64,
        layout: CpuKvCacheLayout,
    ) -> Result<Self> {
        let effective_config = KvCacheConfig {
            max_memory_bytes: config.max_memory_bytes.min(backend_max_bytes),
            ..config
        };
        let max_capacity_tokens = spec.validate_config(&effective_config)?;
        let kv_width = spec.kv_width()?;
        let initial_tokens = effective_config.initial_capacity_tokens;

        let mut layers = Vec::with_capacity(spec.layer_count);
        match layout {
            CpuKvCacheLayout::HeadMajor => {
                let head_elems = initial_tokens
                    .checked_mul(spec.head_dim)
                    .ok_or(KvCacheError::Overflow("initial head elements"))?;
                for _ in 0..spec.layer_count {
                    let mut keys = Vec::with_capacity(spec.kv_heads);
                    let mut values = Vec::with_capacity(spec.kv_heads);
                    for _ in 0..spec.kv_heads {
                        let mut k_vec = Vec::new();
                        let mut v_vec = Vec::new();
                        k_vec.try_reserve_exact(head_elems).map_err(|err| {
                            BackendError::ResourceLimit(format!(
                                "failed to allocate head-major KV keys ({head_elems} f32s): {err}"
                            ))
                        })?;
                        v_vec.try_reserve_exact(head_elems).map_err(|err| {
                            BackendError::ResourceLimit(format!(
                                "failed to allocate head-major KV values ({head_elems} f32s): {err}"
                            ))
                        })?;
                        keys.push(Arc::new(k_vec));
                        values.push(Arc::new(v_vec));
                    }
                    layers.push(CpuKvLayer {
                        storage: CpuKvLayerStorage::HeadMajor { keys, values },
                        len: 0,
                    });
                }
            }
            CpuKvCacheLayout::TokenMajor => {
                let initial_elems = initial_tokens
                    .checked_mul(kv_width)
                    .ok_or(KvCacheError::Overflow("initial layer elements"))?;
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
                        storage: CpuKvLayerStorage::TokenMajor {
                            keys: Arc::new(keys),
                            values: Arc::new(values),
                        },
                        len: 0,
                    });
                }
            }
        }

        Ok(Self {
            spec,
            config: effective_config,
            layout,
            kv_width,
            max_capacity_tokens,
            capacity_tokens: initial_tokens,
            committed_len: 0,
            layers,
            growth_count: 0,
            growth_copied_bytes: 0,
            growth_time_ns: 0,
        })
    }

    pub fn layout(&self) -> CpuKvCacheLayout {
        self.layout
    }

    /// Detailed memory and growth accounting breakdown for this CPU KV cache.
    pub fn memory_details(&self) -> CpuKvCacheMemoryDetails {
        let total_logical = self
            .spec
            .required_bytes(self.capacity_tokens)
            .expect("validated capacity cannot overflow");
        let half = total_logical / 2;
        let mut actual_cap_elems = 0usize;
        for layer in &self.layers {
            match &layer.storage {
                CpuKvLayerStorage::HeadMajor { keys, values } => {
                    for (k, v) in keys.iter().zip(values.iter()) {
                        actual_cap_elems = actual_cap_elems
                            .saturating_add(k.capacity())
                            .saturating_add(v.capacity());
                    }
                }
                CpuKvLayerStorage::TokenMajor { keys, values } => {
                    actual_cap_elems = actual_cap_elems
                        .saturating_add(keys.capacity())
                        .saturating_add(values.capacity());
                }
            }
        }
        CpuKvCacheMemoryDetails {
            layout: self.layout,
            committed_tokens: self.committed_len,
            allocated_capacity_tokens: self.capacity_tokens,
            physical_padding_bytes: 0,
            key_allocated_bytes: half,
            value_allocated_bytes: half,
            total_logical_allocated_bytes: total_logical,
            actual_vec_capacity_bytes: (actual_cap_elems as u64).saturating_mul(4),
            growth_count: self.growth_count,
            growth_copied_bytes: self.growth_copied_bytes,
            growth_time_ns: self.growth_time_ns,
        }
    }

    /// Ensure all layers have backing storage for at least `target_tokens`,
    /// growing in bounded chunks within `spec.max_seq_len` and `config.max_memory_bytes`.
    ///
    /// Returns `(grew, copied_bytes, growth_ns)` for profiler attribution.
    pub(crate) fn reserve_tracked(&mut self, target_tokens: usize) -> Result<(bool, u64, u64)> {
        if target_tokens <= self.capacity_tokens {
            return Ok((false, 0, 0));
        }
        let t0 = Instant::now();
        let new_cap =
            self.spec
                .plan_growth_capacity(self.capacity_tokens, target_tokens, &self.config)?;

        let mut copied_bytes = 0u64;
        match self.layout {
            CpuKvCacheLayout::HeadMajor => {
                let new_head_elems = new_cap
                    .checked_mul(self.spec.head_dim)
                    .ok_or(KvCacheError::Overflow("head-major layer elements"))?;
                // Reserve all layers & heads first so OOM leaves `capacity_tokens` unchanged.
                for layer in &mut self.layers {
                    let CpuKvLayerStorage::HeadMajor { keys, values } = &mut layer.storage else {
                        unreachable!();
                    };
                    for (k_arc, v_arc) in keys.iter_mut().zip(values.iter_mut()) {
                        let k_vec = Arc::make_mut(k_arc);
                        let v_vec = Arc::make_mut(v_arc);
                        let k_prev_ptr = k_vec.as_ptr();
                        let v_prev_ptr = v_vec.as_ptr();
                        let k_add = new_head_elems.saturating_sub(k_vec.len());
                        let v_add = new_head_elems.saturating_sub(v_vec.len());
                        k_vec.try_reserve_exact(k_add).map_err(|err| {
                            BackendError::ResourceLimit(format!(
                                "failed to grow head-major KV keys to {new_cap} tokens: {err}"
                            ))
                        })?;
                        v_vec.try_reserve_exact(v_add).map_err(|err| {
                            BackendError::ResourceLimit(format!(
                                "failed to grow head-major KV values to {new_cap} tokens: {err}"
                            ))
                        })?;
                        if k_vec.as_ptr() != k_prev_ptr {
                            copied_bytes = copied_bytes.saturating_add((k_vec.len() * 4) as u64);
                        }
                        if v_vec.as_ptr() != v_prev_ptr {
                            copied_bytes = copied_bytes.saturating_add((v_vec.len() * 4) as u64);
                        }
                    }
                }
            }
            CpuKvCacheLayout::TokenMajor => {
                let new_elems = new_cap
                    .checked_mul(self.kv_width)
                    .ok_or(KvCacheError::Overflow("layer buffer elements"))?;
                for layer in &mut self.layers {
                    let CpuKvLayerStorage::TokenMajor { keys, values } = &mut layer.storage else {
                        unreachable!();
                    };
                    let k_vec = Arc::make_mut(keys);
                    let v_vec = Arc::make_mut(values);
                    let k_prev_ptr = k_vec.as_ptr();
                    let v_prev_ptr = v_vec.as_ptr();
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
                    if k_vec.as_ptr() != k_prev_ptr {
                        copied_bytes = copied_bytes.saturating_add((k_vec.len() * 4) as u64);
                    }
                    if v_vec.as_ptr() != v_prev_ptr {
                        copied_bytes = copied_bytes.saturating_add((v_vec.len() * 4) as u64);
                    }
                }
                for layer in &mut self.layers {
                    let CpuKvLayerStorage::TokenMajor { keys, values } = &mut layer.storage else {
                        unreachable!();
                    };
                    Arc::make_mut(keys).resize(new_elems, 0.0f32);
                    Arc::make_mut(values).resize(new_elems, 0.0f32);
                }
            }
        }

        let growth_ns = t0.elapsed().as_nanos() as u64;
        self.capacity_tokens = new_cap;
        self.growth_count = self.growth_count.saturating_add(1);
        self.growth_copied_bytes = self.growth_copied_bytes.saturating_add(copied_bytes);
        self.growth_time_ns = self.growth_time_ns.saturating_add(growth_ns);
        Ok((true, copied_bytes, growth_ns))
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
        dispatcher: &CpuKernelDispatcher,
        configured_algo: CpuAttentionAlgorithm,
        tile_size: usize,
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
        let (grew, growth_copied, growth_ns) = self.reserve_tracked(end_pos)?;
        if grew {
            if let Some(p) = profiler {
                p.record_substage(
                    ProfileOp::KvCacheGrowth,
                    1,
                    growth_ns,
                    end_pos as u64,
                    growth_copied,
                );
            }
        }

        let kv_stride = self.kv_width;
        let append_elems_per_tensor = q_seq
            .checked_mul(kv_stride)
            .ok_or(KvCacheError::Overflow("kv append elements"))?;

        let layer_buf = &mut self.layers[layer];
        let t_append = profiler.map(|_| Instant::now());
        match &mut layer_buf.storage {
            CpuKvLayerStorage::HeadMajor { keys, values } => {
                let k_in = k.as_slice();
                let v_in = v.as_slice();
                if q_seq == 1 {
                    // Fast single-token decode append: contiguous per-head push.
                    for kvh in 0..kv_heads {
                        let off = kvh * head_dim;
                        Arc::make_mut(&mut keys[kvh]).extend_from_slice(&k_in[off..off + head_dim]);
                        Arc::make_mut(&mut values[kvh])
                            .extend_from_slice(&v_in[off..off + head_dim]);
                    }
                } else {
                    // Multi-token prefill append: de-interleave token-major [q_seq, kv_heads, d]
                    // into head-major [kv_heads][len, d] sequentially per head.
                    for kvh in 0..kv_heads {
                        let k_dst = Arc::make_mut(&mut keys[kvh]);
                        let v_dst = Arc::make_mut(&mut values[kvh]);
                        let kvh_off = kvh * head_dim;
                        for t in 0..q_seq {
                            let src = t * kv_stride + kvh_off;
                            k_dst.extend_from_slice(&k_in[src..src + head_dim]);
                            v_dst.extend_from_slice(&v_in[src..src + head_dim]);
                        }
                    }
                }
            }
            CpuKvLayerStorage::TokenMajor { keys, values } => {
                let start_offset = start_pos
                    .checked_mul(kv_stride)
                    .ok_or(KvCacheError::Overflow("kv start offset"))?;
                let end_offset = end_pos
                    .checked_mul(kv_stride)
                    .ok_or(KvCacheError::Overflow("kv end offset"))?;
                Arc::make_mut(keys)[start_offset..end_offset].copy_from_slice(k.as_slice());
                Arc::make_mut(values)[start_offset..end_offset].copy_from_slice(v.as_slice());
            }
        }
        layer_buf.len = end_pos;
        let append_ns = t_append.map_or(0, |t| t.elapsed().as_nanos() as u64);

        let t_alloc = profiler.map(|_| Instant::now());
        let (mut out, alloc_fresh) = buffer_pool.checkout_overwrite(q.as_slice().len());
        let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);

        let algo = resolve_attention_algorithm(
            configured_algo,
            dispatcher.mode(),
            self.layout,
            q_seq,
            end_pos,
        );
        let tile_bc = tile_size.clamp(1, MAX_ATTENTION_TILE_SIZE);
        let eff_workers = if dispatcher.mode() == CpuExecutionMode::ScalarReference {
            1
        } else {
            max_workers.min(pool.worker_count())
        };

        let (stage_ns, sync_ns) = match &layer_buf.storage {
            CpuKvLayerStorage::HeadMajor { keys, values } => execute_head_major_attention(
                q,
                keys,
                values,
                q_seq,
                q_heads,
                kv_heads,
                head_dim,
                start_pos,
                end_pos,
                scale,
                algo,
                tile_bc,
                dispatcher,
                pool,
                eff_workers,
                profiler.is_some(),
                &mut out,
            )?,
            CpuKvLayerStorage::TokenMajor { keys, values } => execute_token_major_attention(
                q,
                keys,
                values,
                q_seq,
                q_heads,
                kv_heads,
                head_dim,
                start_pos,
                end_pos,
                scale,
                algo,
                dispatcher,
                pool,
                eff_workers,
                profiler.is_some(),
                &mut out,
            )?,
        };

        let res = CpuTensor::from_pooled(q.shape().to_vec(), buffer_pool.wrap(out));
        if let Some(p) = profiler {
            let inclusive_ns = t_total.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let append_bytes = (append_elems_per_tensor * 4 * 2) as u64;
            let stage_calls = (q_heads * q_seq) as u64;
            let mut total_score_elems = 0u64;
            for t in 0..q_seq {
                total_score_elems += (q_heads * (start_pos + t + 1)) as u64;
            }
            let total_kv_read_bytes = total_score_elems * (head_dim as u64) * 4 * 2;
            p.record_substage(
                ProfileOp::KvCacheAppend,
                1,
                append_ns,
                (append_elems_per_tensor * 2) as u64,
                append_bytes,
            );
            let [qk_ns, sm_ns, pv_ns] = stage_ns;
            if qk_ns > 0 || sm_ns > 0 || pv_ns > 0 {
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
                    sm_ns,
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
                    q.as_slice().len() as u64,
                    0,
                );
            }
            let child_ns = append_ns + qk_ns + sm_ns + pv_ns;
            p.record_op(
                ProfileOp::CachedCausalGqa,
                inclusive_ns,
                child_ns,
                alloc_ns,
                u64::from(alloc_fresh),
                if alloc_fresh {
                    (q.as_slice().len() * 4) as u64
                } else {
                    0
                },
                q.as_slice().len() as u64,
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

    /// Benchmark helper (CPU-private, not on `Backend`): append one token across
    /// all layers and commit, returning `(grew, growth_copied_bytes, growth_ns, append_ns)`.
    pub fn benchmark_append_token_all_layers(
        &mut self,
        k_token: &[f32],
        v_token: &[f32],
    ) -> Result<(bool, u64, u64, u64)> {
        if k_token.len() != self.kv_width || v_token.len() != self.kv_width {
            return Err(KvCacheError::ShapeMismatch {
                expected: format!("[{}]", self.kv_width),
                actual: format!("[{}, {}]", k_token.len(), v_token.len()),
            }
            .into());
        }
        let pos = self.committed_len;
        let end_pos = pos
            .checked_add(1)
            .ok_or(KvCacheError::Overflow("benchmark_append_token_all_layers"))?;
        let (grew, copied_bytes, growth_ns) = self.reserve_tracked(end_pos)?;

        let kv_heads = self.spec.kv_heads;
        let head_dim = self.spec.head_dim;
        let kv_stride = self.kv_width;
        let t_app = Instant::now();
        for layer in &mut self.layers {
            match &mut layer.storage {
                CpuKvLayerStorage::HeadMajor { keys, values } => {
                    for kvh in 0..kv_heads {
                        let off = kvh * head_dim;
                        Arc::make_mut(&mut keys[kvh])
                            .extend_from_slice(&k_token[off..off + head_dim]);
                        Arc::make_mut(&mut values[kvh])
                            .extend_from_slice(&v_token[off..off + head_dim]);
                    }
                }
                CpuKvLayerStorage::TokenMajor { keys, values } => {
                    let s = pos * kv_stride;
                    let e = end_pos * kv_stride;
                    Arc::make_mut(keys)[s..e].copy_from_slice(k_token);
                    Arc::make_mut(values)[s..e].copy_from_slice(v_token);
                }
            }
            layer.len = end_pos;
        }
        let append_ns = t_app.elapsed().as_nanos() as u64;
        self.committed_len = end_pos;
        Ok((grew, copied_bytes, growth_ns, append_ns))
    }

    pub(crate) fn rollback(&mut self) {
        let target_head_elems = self.committed_len * self.spec.head_dim;
        for layer in &mut self.layers {
            layer.len = self.committed_len;
            if let CpuKvLayerStorage::HeadMajor { keys, values } = &mut layer.storage {
                for (k, v) in keys.iter_mut().zip(values.iter_mut()) {
                    Arc::make_mut(k).truncate(target_head_elems);
                    Arc::make_mut(v).truncate(target_head_elems);
                }
            }
        }
    }

    /// Inspect current per-layer written lengths (diagnostic helper for tests).
    pub fn layer_lens(&self) -> Vec<usize> {
        self.layers.iter().map(|l| l.len).collect()
    }

    /// Return committed logical FP32 keys `[seq_len, kv_heads, head_dim]` (flattened
    /// token-major) for `layer`. Works identically across private CPU cache layouts.
    pub fn layer_keys(&self, layer: usize) -> Option<Vec<f32>> {
        let l = self.layers.get(layer)?;
        match &l.storage {
            CpuKvLayerStorage::TokenMajor { keys, .. } => {
                Some(keys[..self.committed_len * self.kv_width].to_vec())
            }
            CpuKvLayerStorage::HeadMajor { keys, .. } => {
                let d = self.spec.head_dim;
                let kv_h = self.spec.kv_heads;
                let mut out = vec![0.0f32; self.committed_len * self.kv_width];
                for t in 0..self.committed_len {
                    for (kvh, head_keys) in keys.iter().enumerate().take(kv_h) {
                        let dst = t * self.kv_width + kvh * d;
                        let src = t * d;
                        out[dst..dst + d].copy_from_slice(&head_keys[src..src + d]);
                    }
                }
                Some(out)
            }
        }
    }

    /// Return committed logical FP32 values `[seq_len, kv_heads, head_dim]` (flattened
    /// token-major) for `layer`. Works identically across private CPU cache layouts.
    pub fn layer_values(&self, layer: usize) -> Option<Vec<f32>> {
        let l = self.layers.get(layer)?;
        match &l.storage {
            CpuKvLayerStorage::TokenMajor { values, .. } => {
                Some(values[..self.committed_len * self.kv_width].to_vec())
            }
            CpuKvLayerStorage::HeadMajor { values, .. } => {
                let d = self.spec.head_dim;
                let kv_h = self.spec.kv_heads;
                let mut out = vec![0.0f32; self.committed_len * self.kv_width];
                for t in 0..self.committed_len {
                    for (kvh, head_vals) in values.iter().enumerate().take(kv_h) {
                        let dst = t * self.kv_width + kvh * d;
                        let src = t * d;
                        out[dst..dst + d].copy_from_slice(&head_vals[src..src + d]);
                    }
                }
                Some(out)
            }
        }
    }

    /// Borrow contiguous committed FP32 key slice `[seq_len * head_dim]` for one
    /// `(layer, kv_head)` when backed by [`CpuKvCacheLayout::HeadMajor`].
    pub fn layer_head_keys(&self, layer: usize, kv_head: usize) -> Option<&[f32]> {
        let l = self.layers.get(layer)?;
        match &l.storage {
            CpuKvLayerStorage::HeadMajor { keys, .. } => {
                let k = keys.get(kv_head)?;
                Some(&k[..self.committed_len * self.spec.head_dim])
            }
            CpuKvLayerStorage::TokenMajor { .. } => None,
        }
    }

    /// Borrow contiguous committed FP32 value slice `[seq_len * head_dim]` for one
    /// `(layer, kv_head)` when backed by [`CpuKvCacheLayout::HeadMajor`].
    pub fn layer_head_values(&self, layer: usize, kv_head: usize) -> Option<&[f32]> {
        let l = self.layers.get(layer)?;
        match &l.storage {
            CpuKvLayerStorage::HeadMajor { values, .. } => {
                let v = values.get(kv_head)?;
                Some(&v[..self.committed_len * self.spec.head_dim])
            }
            CpuKvLayerStorage::TokenMajor { .. } => None,
        }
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
            if let CpuKvLayerStorage::HeadMajor { keys, values } = &mut layer.storage {
                for (k, v) in keys.iter_mut().zip(values.iter_mut()) {
                    Arc::make_mut(k).clear();
                    Arc::make_mut(v).clear();
                }
            }
        }
    }

    fn reset_for_sequence(&mut self, sequence_id: SequenceId) {
        self.reset();
        self.config.sequence_id = sequence_id;
    }
}

// ============================================================================
// Uncached `causal_gqa` execution (reuses the exact same SIMD / tiled paths)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_uncached_causal_gqa(
    q: &CpuTensor,
    k: &CpuTensor,
    v: &CpuTensor,
    seq_len: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
    layout: CpuKvCacheLayout,
    configured_algo: CpuAttentionAlgorithm,
    tile_size: usize,
    dispatcher: &CpuKernelDispatcher,
    pool: &CpuThreadPool,
    max_workers: usize,
    measure_profile: bool,
    out: &mut [f32],
) -> Result<([u64; 3], u64)> {
    let algo =
        resolve_attention_algorithm(configured_algo, dispatcher.mode(), layout, seq_len, seq_len);
    let tile_bc = tile_size.clamp(1, MAX_ATTENTION_TILE_SIZE);
    let eff_workers = if dispatcher.mode() == CpuExecutionMode::ScalarReference {
        1
    } else {
        max_workers.min(pool.worker_count())
    };

    if layout == CpuKvCacheLayout::HeadMajor && algo != ResolvedAttnAlgo::ScalarBaseline {
        // Pack temporary head-major views so uncached `causal_gqa` executes the
        // exact same SIMD / tiled kernels as `cached_causal_gqa`.
        let kv_stride = kv_heads * head_dim;
        let k_in = k.as_slice();
        let v_in = v.as_slice();
        let mut keys = Vec::with_capacity(kv_heads);
        let mut values = Vec::with_capacity(kv_heads);
        for kvh in 0..kv_heads {
            let mut k_h = Vec::with_capacity(seq_len * head_dim);
            let mut v_h = Vec::with_capacity(seq_len * head_dim);
            let off = kvh * head_dim;
            for t in 0..seq_len {
                let s = t * kv_stride + off;
                k_h.extend_from_slice(&k_in[s..s + head_dim]);
                v_h.extend_from_slice(&v_in[s..s + head_dim]);
            }
            keys.push(Arc::new(k_h));
            values.push(Arc::new(v_h));
        }
        return execute_head_major_attention(
            q,
            &keys,
            &values,
            seq_len,
            q_heads,
            kv_heads,
            head_dim,
            0,
            seq_len,
            scale,
            algo,
            tile_bc,
            dispatcher,
            pool,
            eff_workers,
            measure_profile,
            out,
        );
    }

    // Token-major / ScalarReference path (no temporary transpose).
    let k_vec = Arc::new(k.as_slice().to_vec());
    let v_vec = Arc::new(v.as_slice().to_vec());
    execute_token_major_attention(
        q,
        &k_vec,
        &v_vec,
        seq_len,
        q_heads,
        kv_heads,
        head_dim,
        0,
        seq_len,
        scale,
        algo,
        dispatcher,
        pool,
        eff_workers,
        measure_profile,
        out,
    )
}

// ============================================================================
// Head-Major Attention Dispatcher (ScalarBaseline / SimdStandard / SimdTiled)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn execute_head_major_attention(
    q: &CpuTensor,
    keys: &[Arc<Vec<f32>>],
    values: &[Arc<Vec<f32>>],
    q_seq: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    start_pos: usize,
    end_pos: usize,
    scale: f32,
    algo: ResolvedAttnAlgo,
    tile_bc: usize,
    dispatcher: &CpuKernelDispatcher,
    pool: &CpuThreadPool,
    eff_workers: usize,
    measure_profile: bool,
    out: &mut [f32],
) -> Result<([u64; 3], u64)> {
    let group_size = q_heads / kv_heads;
    let q_stride = q_heads * head_dim;
    let avg_attend = start_pos + q_seq.div_ceil(2);
    let attn_macs = q_heads
        .saturating_mul(q_seq)
        .saturating_mul(avg_attend)
        .saturating_mul(head_dim);
    let use_parallel =
        eff_workers >= 2 && attn_macs >= ATTN_MIN_PARALLEL_MACS && (q_heads >= 2 || q_seq >= 2);
    let q_data = q.as_slice();
    let end_head_elems = end_pos * head_dim;

    if !use_parallel {
        // Serial execution via worker 0's reusable scratch (ZERO heap score allocation!).
        let mut stage_ns = [0u64; 3];
        let (_, _) = pool.execute_split(
            1,
            false,
            out,
            |out, _w, scratch| {
                if algo != ResolvedAttnAlgo::SimdTiled && scratch.scores_buf.len() < end_pos {
                    scratch.scores_buf.resize(end_pos, 0.0f32);
                }
                match algo {
                    ResolvedAttnAlgo::SimdTiled => {
                        if q_seq == 1 {
                            let attend_len = start_pos + 1;
                            for kvh in 0..kv_heads {
                                let k_head = &keys[kvh][..end_head_elems];
                                let v_head = &values[kvh][..end_head_elems];
                                attend_gqa_decode_tiled(
                                    q_data,
                                    k_head,
                                    v_head,
                                    kvh * group_size,
                                    group_size,
                                    head_dim,
                                    attend_len,
                                    scale,
                                    tile_bc,
                                    dispatcher,
                                    measure_profile.then_some(&mut stage_ns),
                                    out,
                                );
                            }
                        } else {
                            for kvh in 0..kv_heads {
                                let k_head = &keys[kvh][..end_head_elems];
                                let v_head = &values[kvh][..end_head_elems];
                                let mut q0 = 0usize;
                                while q0 < q_seq {
                                    let bq = (q_seq - q0).min(TILED_PREFILL_BQ);
                                    for local_q in 0..group_size {
                                        let qh = kvh * group_size + local_q;
                                        attend_prefill_block_tiled(
                                            q_data,
                                            k_head,
                                            v_head,
                                            q_stride,
                                            qh,
                                            q0,
                                            bq,
                                            start_pos,
                                            head_dim,
                                            scale,
                                            tile_bc,
                                            dispatcher,
                                            measure_profile.then_some(&mut stage_ns),
                                            out,
                                        );
                                    }
                                    q0 += bq;
                                }
                            }
                        }
                    }
                    ResolvedAttnAlgo::SimdStandard | ResolvedAttnAlgo::ScalarBaseline => {
                        let scores = &mut scratch.scores_buf[..end_pos];
                        for qh in 0..q_heads {
                            let kvh = qh / group_size;
                            let k_head = &keys[kvh][..end_head_elems];
                            let v_head = &values[kvh][..end_head_elems];
                            let qh_off = qh * head_dim;
                            for t in 0..q_seq {
                                let attend_len = start_pos + t + 1;
                                let q_base = t * q_stride + qh_off;
                                attend_head_major_standard(
                                    &q_data[q_base..q_base + head_dim],
                                    k_head,
                                    v_head,
                                    attend_len,
                                    head_dim,
                                    scale,
                                    algo == ResolvedAttnAlgo::SimdStandard,
                                    dispatcher,
                                    &mut scores[..attend_len],
                                    measure_profile.then_some(&mut stage_ns),
                                    &mut out[q_base..q_base + head_dim],
                                );
                            }
                        }
                    }
                }
                Ok(())
            },
            |_, _, _| unreachable!(),
            |_, _, _, _| unreachable!(),
        )?;
        return Ok((stage_ns, 0));
    }

    // Parallel execution across persistent worker pool (bit-exact vs 1T!).
    let keys_bg: Arc<Vec<Arc<Vec<f32>>>> = Arc::new(keys.to_vec());
    let values_bg: Arc<Vec<Arc<Vec<f32>>>> = Arc::new(values.to_vec());
    let q_arc = q.data_arc();
    let disp = dispatcher.clone();

    if q_seq == 1 {
        let attend_len = start_pos + 1;
        // Group sibling query heads by KV head when possible so each worker
        // loads each KV head once into L1/L2 cache.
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

        let mut total_stage_ns = [0u64; 3];
        let mut w0_stage_ns = [0u64; 3];
        let (_, sync_ns) = pool.execute_split(
            plan_workers,
            measure_profile,
            out,
            |out, actual_w, scratch| {
                let (qh0, qh1) = head_range(0, actual_w);
                if algo != ResolvedAttnAlgo::SimdTiled && scratch.scores_buf.len() < attend_len {
                    scratch.scores_buf.resize(attend_len, 0.0f32);
                }
                match algo {
                    ResolvedAttnAlgo::SimdTiled => {
                        if by_kv_group {
                            let kv0 = qh0 / group_size;
                            let kv1 = qh1 / group_size;
                            for kvh in kv0..kv1 {
                                attend_gqa_decode_tiled(
                                    q_data,
                                    &keys[kvh][..end_head_elems],
                                    &values[kvh][..end_head_elems],
                                    kvh * group_size,
                                    group_size,
                                    head_dim,
                                    attend_len,
                                    scale,
                                    tile_bc,
                                    dispatcher,
                                    measure_profile.then_some(&mut w0_stage_ns),
                                    out,
                                );
                            }
                        } else {
                            for qh in qh0..qh1 {
                                let kvh = qh / group_size;
                                let q_base = qh * head_dim;
                                attend_single_tiled(
                                    &q_data[q_base..q_base + head_dim],
                                    &keys[kvh][..end_head_elems],
                                    &values[kvh][..end_head_elems],
                                    attend_len,
                                    head_dim,
                                    scale,
                                    tile_bc,
                                    dispatcher,
                                    measure_profile.then_some(&mut w0_stage_ns),
                                    &mut out[q_base..q_base + head_dim],
                                );
                            }
                        }
                    }
                    ResolvedAttnAlgo::SimdStandard | ResolvedAttnAlgo::ScalarBaseline => {
                        let scores = &mut scratch.scores_buf[..attend_len];
                        for qh in qh0..qh1 {
                            let kvh = qh / group_size;
                            let q_base = qh * head_dim;
                            attend_head_major_standard(
                                &q_data[q_base..q_base + head_dim],
                                &keys[kvh][..end_head_elems],
                                &values[kvh][..end_head_elems],
                                attend_len,
                                head_dim,
                                scale,
                                algo == ResolvedAttnAlgo::SimdStandard,
                                dispatcher,
                                scores,
                                measure_profile.then_some(&mut w0_stage_ns),
                                &mut out[q_base..q_base + head_dim],
                            );
                        }
                    }
                }
                Ok(())
            },
            move |wid, actual_w, scratch| {
                scratch.attn_stage_ns = [0; 3];
                let (qh0, qh1) = head_range(wid, actual_w);
                let num_h = qh1 - qh0;
                if num_h == 0 {
                    return Ok(());
                }
                if algo != ResolvedAttnAlgo::SimdTiled && scratch.scores_buf.len() < attend_len {
                    scratch.scores_buf.resize(attend_len, 0.0f32);
                }
                scratch.ensure_out_len(num_h * head_dim);
                let q_sl = q_arc.as_slice();
                let mut local_stage = [0u64; 3];
                match algo {
                    ResolvedAttnAlgo::SimdTiled => {
                        if by_kv_group {
                            let kv0 = qh0 / group_size;
                            let kv1 = qh1 / group_size;
                            for kvh in kv0..kv1 {
                                let local_qh0 = (kvh - kv0) * group_size;
                                attend_gqa_decode_tiled_into(
                                    q_sl,
                                    &keys_bg[kvh][..end_head_elems],
                                    &values_bg[kvh][..end_head_elems],
                                    kvh * group_size,
                                    local_qh0,
                                    group_size,
                                    head_dim,
                                    attend_len,
                                    scale,
                                    tile_bc,
                                    &disp,
                                    measure_profile.then_some(&mut local_stage),
                                    &mut scratch.out_buf[..num_h * head_dim],
                                );
                            }
                        } else {
                            for (local_h, qh) in (qh0..qh1).enumerate() {
                                let kvh = qh / group_size;
                                let q_base = qh * head_dim;
                                let dst_base = local_h * head_dim;
                                attend_single_tiled(
                                    &q_sl[q_base..q_base + head_dim],
                                    &keys_bg[kvh][..end_head_elems],
                                    &values_bg[kvh][..end_head_elems],
                                    attend_len,
                                    head_dim,
                                    scale,
                                    tile_bc,
                                    &disp,
                                    measure_profile.then_some(&mut local_stage),
                                    &mut scratch.out_buf[dst_base..dst_base + head_dim],
                                );
                            }
                        }
                    }
                    ResolvedAttnAlgo::SimdStandard | ResolvedAttnAlgo::ScalarBaseline => {
                        let scores = &mut scratch.scores_buf[..attend_len];
                        for (local_h, qh) in (qh0..qh1).enumerate() {
                            let kvh = qh / group_size;
                            let q_base = qh * head_dim;
                            let dst_base = local_h * head_dim;
                            attend_head_major_standard(
                                &q_sl[q_base..q_base + head_dim],
                                &keys_bg[kvh][..end_head_elems],
                                &values_bg[kvh][..end_head_elems],
                                attend_len,
                                head_dim,
                                scale,
                                algo == ResolvedAttnAlgo::SimdStandard,
                                &disp,
                                scores,
                                measure_profile.then_some(&mut local_stage),
                                &mut scratch.out_buf[dst_base..dst_base + head_dim],
                            );
                        }
                    }
                }
                scratch.attn_stage_ns = local_stage;
                Ok(())
            },
            |out, wid, actual_w, scratch| {
                let (qh0, qh1) = head_range(wid, actual_w);
                let num_h = qh1 - qh0;
                if num_h > 0 {
                    out[qh0 * head_dim..qh1 * head_dim]
                        .copy_from_slice(&scratch.out_buf[..num_h * head_dim]);
                }
                if measure_profile {
                    for i in 0..3 {
                        total_stage_ns[i] = total_stage_ns[i].max(scratch.attn_stage_ns[i]);
                    }
                }
                Ok(())
            },
        )?;
        if measure_profile {
            for i in 0..3 {
                total_stage_ns[i] = total_stage_ns[i].max(w0_stage_ns[i]);
            }
        }
        return Ok((total_stage_ns, sync_ns));
    }

    // Multi-token prefill:
    if algo == ResolvedAttnAlgo::SimdTiled {
        // 2D (BQ x BC) KV-tiled prefill: build causal-weight-balanced `(qh, q_block)` tasks
        // ordered by `(kvh, q_block, local_q)` so sibling query heads reuse hot KV tiles.
        let num_q_blocks = q_seq.div_ceil(TILED_PREFILL_BQ);
        let total_blocks = q_heads * num_q_blocks;
        let plan_workers = eff_workers.min(total_blocks);
        let bounds =
            build_causal_block_bounds(q_heads, q_seq, TILED_PREFILL_BQ, start_pos, plan_workers);
        let bounds_bg = bounds.clone();

        let mut total_stage_ns = [0u64; 3];
        let mut w0_stage_ns = [0u64; 3];
        let (_, sync_ns) = pool.execute_split(
            plan_workers,
            measure_profile,
            out,
            |out, actual_w, _scratch| {
                let (b0, b1) = if actual_w == 1 {
                    (0, total_blocks)
                } else {
                    (bounds[0], bounds[1])
                };
                for task_idx in b0..b1 {
                    let qh = task_idx / num_q_blocks;
                    let qb = task_idx % num_q_blocks;
                    let kvh = qh / group_size;
                    let q0 = qb * TILED_PREFILL_BQ;
                    let bq = (q_seq - q0).min(TILED_PREFILL_BQ);
                    attend_prefill_block_tiled(
                        q_data,
                        &keys[kvh][..end_head_elems],
                        &values[kvh][..end_head_elems],
                        q_stride,
                        qh,
                        q0,
                        bq,
                        start_pos,
                        head_dim,
                        scale,
                        tile_bc,
                        dispatcher,
                        measure_profile.then_some(&mut w0_stage_ns),
                        out,
                    );
                }
                Ok(())
            },
            move |wid, _actual_w, scratch| {
                scratch.attn_stage_ns = [0; 3];
                let b0 = bounds_bg[wid];
                let b1 = bounds_bg[wid + 1];
                if b0 == b1 {
                    return Ok(());
                }
                let mut total_toks = 0usize;
                for task_idx in b0..b1 {
                    let qb = task_idx % num_q_blocks;
                    let q0 = qb * TILED_PREFILL_BQ;
                    total_toks += (q_seq - q0).min(TILED_PREFILL_BQ);
                }
                scratch.ensure_out_len(total_toks * head_dim);
                let q_sl = q_arc.as_slice();
                let mut cursor = 0usize;
                let mut local_stage = [0u64; 3];
                for task_idx in b0..b1 {
                    let qh = task_idx / num_q_blocks;
                    let qb = task_idx % num_q_blocks;
                    let kvh = qh / group_size;
                    let q0 = qb * TILED_PREFILL_BQ;
                    let bq = (q_seq - q0).min(TILED_PREFILL_BQ);
                    let dst_end = cursor + bq * head_dim;
                    attend_prefill_block_tiled_compact(
                        q_sl,
                        &keys_bg[kvh][..end_head_elems],
                        &values_bg[kvh][..end_head_elems],
                        q_stride,
                        qh,
                        q0,
                        bq,
                        start_pos,
                        head_dim,
                        scale,
                        tile_bc,
                        &disp,
                        measure_profile.then_some(&mut local_stage),
                        &mut scratch.out_buf[cursor..dst_end],
                    );
                    cursor = dst_end;
                }
                scratch.attn_stage_ns = local_stage;
                Ok(())
            },
            |out, wid, _actual_w, scratch| {
                let b0 = bounds[wid];
                let b1 = bounds[wid + 1];
                let mut cursor = 0usize;
                for task_idx in b0..b1 {
                    let qh = task_idx / num_q_blocks;
                    let qb = task_idx % num_q_blocks;
                    let q0 = qb * TILED_PREFILL_BQ;
                    let bq = (q_seq - q0).min(TILED_PREFILL_BQ);
                    for dt in 0..bq {
                        let t = q0 + dt;
                        let dst = t * q_stride + qh * head_dim;
                        out[dst..dst + head_dim]
                            .copy_from_slice(&scratch.out_buf[cursor..cursor + head_dim]);
                        cursor += head_dim;
                    }
                }
                if measure_profile {
                    for i in 0..3 {
                        total_stage_ns[i] = total_stage_ns[i].max(scratch.attn_stage_ns[i]);
                    }
                }
                Ok(())
            },
        )?;
        if measure_profile {
            for i in 0..3 {
                total_stage_ns[i] = total_stage_ns[i].max(w0_stage_ns[i]);
            }
        }
        return Ok((total_stage_ns, sync_ns));
    }

    // Standard / ScalarBaseline multi-token prefill with causal-weight-balanced `(qh, t)` tasks.
    let total_tasks = q_heads * q_seq;
    let plan_workers = eff_workers.min(total_tasks);
    let bounds = build_causal_task_bounds(q_heads, q_seq, start_pos, plan_workers);
    let bounds_bg = bounds.clone();
    let use_simd = algo == ResolvedAttnAlgo::SimdStandard;
    let mut total_stage_ns = [0u64; 3];
    let mut w0_stage_ns = [0u64; 3];

    let (_, sync_ns) = pool.execute_split(
        plan_workers,
        measure_profile,
        out,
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
                attend_head_major_standard(
                    &q_data[q_base..q_base + head_dim],
                    &keys[kvh][..end_head_elems],
                    &values[kvh][..end_head_elems],
                    attend_len,
                    head_dim,
                    scale,
                    use_simd,
                    dispatcher,
                    &mut scores[..attend_len],
                    measure_profile.then_some(&mut w0_stage_ns),
                    &mut out[q_base..q_base + head_dim],
                );
            }
            Ok(())
        },
        move |wid, _actual_w, scratch| {
            scratch.attn_stage_ns = [0; 3];
            let task0 = bounds_bg[wid];
            let task1 = bounds_bg[wid + 1];
            let count = task1 - task0;
            if count == 0 {
                return Ok(());
            }
            if scratch.scores_buf.len() < end_pos {
                scratch.scores_buf.resize(end_pos, 0.0f32);
            }
            scratch.ensure_out_len(count * head_dim);
            let scores = &mut scratch.scores_buf[..end_pos];
            let q_sl = q_arc.as_slice();
            let mut local_stage = [0u64; 3];
            for (local_idx, task_idx) in (task0..task1).enumerate() {
                let qh = task_idx / q_seq;
                let t = task_idx % q_seq;
                let kvh = qh / group_size;
                let attend_len = start_pos + t + 1;
                let q_base = t * q_stride + qh * head_dim;
                let dst_base = local_idx * head_dim;
                attend_head_major_standard(
                    &q_sl[q_base..q_base + head_dim],
                    &keys_bg[kvh][..end_head_elems],
                    &values_bg[kvh][..end_head_elems],
                    attend_len,
                    head_dim,
                    scale,
                    use_simd,
                    &disp,
                    &mut scores[..attend_len],
                    measure_profile.then_some(&mut local_stage),
                    &mut scratch.out_buf[dst_base..dst_base + head_dim],
                );
            }
            scratch.attn_stage_ns = local_stage;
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
            if measure_profile {
                for i in 0..3 {
                    total_stage_ns[i] = total_stage_ns[i].max(scratch.attn_stage_ns[i]);
                }
            }
            Ok(())
        },
    )?;
    if measure_profile {
        for i in 0..3 {
            total_stage_ns[i] = total_stage_ns[i].max(w0_stage_ns[i]);
        }
    }
    Ok((total_stage_ns, sync_ns))
}

// ============================================================================
// Token-Major Baseline Attention Dispatcher (ScalarReference & Layout A/B)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn execute_token_major_attention(
    q: &CpuTensor,
    keys: &Arc<Vec<f32>>,
    values: &Arc<Vec<f32>>,
    q_seq: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    start_pos: usize,
    end_pos: usize,
    scale: f32,
    algo: ResolvedAttnAlgo,
    dispatcher: &CpuKernelDispatcher,
    pool: &CpuThreadPool,
    eff_workers: usize,
    measure_profile: bool,
    out: &mut [f32],
) -> Result<([u64; 3], u64)> {
    let group_size = q_heads / kv_heads;
    let q_stride = q_heads * head_dim;
    let kv_stride = kv_heads * head_dim;
    let end_offset = end_pos * kv_stride;
    let q_data = q.as_slice();
    let use_simd = algo != ResolvedAttnAlgo::ScalarBaseline;

    let avg_attend = start_pos + q_seq.div_ceil(2);
    let attn_macs = q_heads
        .saturating_mul(q_seq)
        .saturating_mul(avg_attend)
        .saturating_mul(head_dim);
    let use_parallel =
        eff_workers >= 2 && attn_macs >= ATTN_MIN_PARALLEL_MACS && (q_heads >= 2 || q_seq >= 2);

    if !use_parallel {
        let mut stage_ns = [0u64; 3];
        let k_cache = &keys[..end_offset];
        let v_cache = &values[..end_offset];
        let (_, _) = pool.execute_split(
            1,
            false,
            out,
            |out, _w, scratch| {
                if scratch.scores_buf.len() < end_pos {
                    scratch.scores_buf.resize(end_pos, 0.0f32);
                }
                let scores = &mut scratch.scores_buf[..end_pos];
                for qh in 0..q_heads {
                    let kvh = qh / group_size;
                    let kvh_offset = kvh * head_dim;
                    let qh_offset = qh * head_dim;
                    for t in 0..q_seq {
                        let attend_len = start_pos + t + 1;
                        let q_base = t * q_stride + qh_offset;
                        attend_token_major_vector(
                            &q_data[q_base..q_base + head_dim],
                            k_cache,
                            v_cache,
                            kv_stride,
                            kvh_offset,
                            attend_len,
                            head_dim,
                            scale,
                            use_simd,
                            dispatcher,
                            &mut scores[..attend_len],
                            measure_profile.then_some(&mut stage_ns),
                            &mut out[q_base..q_base + head_dim],
                        );
                    }
                }
                Ok(())
            },
            |_, _, _| unreachable!(),
            |_, _, _, _| unreachable!(),
        )?;
        return Ok((stage_ns, 0));
    }

    let k_arc = Arc::clone(keys);
    let v_arc = Arc::clone(values);
    let k_ref = &keys[..end_offset];
    let v_ref = &values[..end_offset];
    let q_arc = q.data_arc();
    let disp = dispatcher.clone();
    let mut total_stage_ns = [0u64; 3];
    let mut w0_stage_ns = [0u64; 3];

    if q_seq == 1 {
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
        let (_, sync_ns) = pool.execute_split(
            plan_workers,
            measure_profile,
            out,
            |out, actual_w, scratch| {
                let (qh0, qh1) = head_range(0, actual_w);
                if scratch.scores_buf.len() < attend_len {
                    scratch.scores_buf.resize(attend_len, 0.0f32);
                }
                let scores = &mut scratch.scores_buf[..attend_len];
                for qh in qh0..qh1 {
                    let kvh = qh / group_size;
                    let q_base = qh * head_dim;
                    attend_token_major_vector(
                        &q_data[q_base..q_base + head_dim],
                        k_ref,
                        v_ref,
                        kv_stride,
                        kvh * head_dim,
                        attend_len,
                        head_dim,
                        scale,
                        use_simd,
                        dispatcher,
                        scores,
                        measure_profile.then_some(&mut w0_stage_ns),
                        &mut out[q_base..q_base + head_dim],
                    );
                }
                Ok(())
            },
            move |wid, actual_w, scratch| {
                scratch.attn_stage_ns = [0; 3];
                let (qh0, qh1) = head_range(wid, actual_w);
                let num_h = qh1 - qh0;
                if num_h == 0 {
                    return Ok(());
                }
                if scratch.scores_buf.len() < attend_len {
                    scratch.scores_buf.resize(attend_len, 0.0f32);
                }
                scratch.ensure_out_len(num_h * head_dim);
                let scores = &mut scratch.scores_buf[..attend_len];
                let k_sl = &k_arc[..end_offset];
                let v_sl = &v_arc[..end_offset];
                let q_sl = q_arc.as_slice();
                let mut local_stage = [0u64; 3];
                for (local_h, qh) in (qh0..qh1).enumerate() {
                    let kvh = qh / group_size;
                    let q_base = qh * head_dim;
                    let dst_base = local_h * head_dim;
                    attend_token_major_vector(
                        &q_sl[q_base..q_base + head_dim],
                        k_sl,
                        v_sl,
                        kv_stride,
                        kvh * head_dim,
                        attend_len,
                        head_dim,
                        scale,
                        use_simd,
                        &disp,
                        scores,
                        measure_profile.then_some(&mut local_stage),
                        &mut scratch.out_buf[dst_base..dst_base + head_dim],
                    );
                }
                scratch.attn_stage_ns = local_stage;
                Ok(())
            },
            |out, wid, actual_w, scratch| {
                let (qh0, qh1) = head_range(wid, actual_w);
                let num_h = qh1 - qh0;
                if num_h > 0 {
                    out[qh0 * head_dim..qh1 * head_dim]
                        .copy_from_slice(&scratch.out_buf[..num_h * head_dim]);
                }
                if measure_profile {
                    for i in 0..3 {
                        total_stage_ns[i] = total_stage_ns[i].max(scratch.attn_stage_ns[i]);
                    }
                }
                Ok(())
            },
        )?;
        if measure_profile {
            for i in 0..3 {
                total_stage_ns[i] = total_stage_ns[i].max(w0_stage_ns[i]);
            }
        }
        return Ok((total_stage_ns, sync_ns));
    }

    let total_tasks = q_heads * q_seq;
    let plan_workers = eff_workers.min(total_tasks);
    let bounds = build_causal_task_bounds(q_heads, q_seq, start_pos, plan_workers);
    let bounds_bg = bounds.clone();

    let (_, sync_ns) = pool.execute_split(
        plan_workers,
        measure_profile,
        out,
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
                attend_token_major_vector(
                    &q_data[q_base..q_base + head_dim],
                    k_ref,
                    v_ref,
                    kv_stride,
                    kvh * head_dim,
                    attend_len,
                    head_dim,
                    scale,
                    use_simd,
                    dispatcher,
                    &mut scores[..attend_len],
                    measure_profile.then_some(&mut w0_stage_ns),
                    &mut out[q_base..q_base + head_dim],
                );
            }
            Ok(())
        },
        move |wid, _actual_w, scratch| {
            scratch.attn_stage_ns = [0; 3];
            let task0 = bounds_bg[wid];
            let task1 = bounds_bg[wid + 1];
            let count = task1 - task0;
            if count == 0 {
                return Ok(());
            }
            if scratch.scores_buf.len() < end_pos {
                scratch.scores_buf.resize(end_pos, 0.0f32);
            }
            scratch.ensure_out_len(count * head_dim);
            let scores = &mut scratch.scores_buf[..end_pos];
            let k_sl = &k_arc[..end_offset];
            let v_sl = &v_arc[..end_offset];
            let q_sl = q_arc.as_slice();
            let mut local_stage = [0u64; 3];
            for (local_idx, task_idx) in (task0..task1).enumerate() {
                let qh = task_idx / q_seq;
                let t = task_idx % q_seq;
                let kvh = qh / group_size;
                let attend_len = start_pos + t + 1;
                let q_base = t * q_stride + qh * head_dim;
                let dst_base = local_idx * head_dim;
                attend_token_major_vector(
                    &q_sl[q_base..q_base + head_dim],
                    k_sl,
                    v_sl,
                    kv_stride,
                    kvh * head_dim,
                    attend_len,
                    head_dim,
                    scale,
                    use_simd,
                    &disp,
                    &mut scores[..attend_len],
                    measure_profile.then_some(&mut local_stage),
                    &mut scratch.out_buf[dst_base..dst_base + head_dim],
                );
            }
            scratch.attn_stage_ns = local_stage;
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
            if measure_profile {
                for i in 0..3 {
                    total_stage_ns[i] = total_stage_ns[i].max(scratch.attn_stage_ns[i]);
                }
            }
            Ok(())
        },
    )?;
    if measure_profile {
        for i in 0..3 {
            total_stage_ns[i] = total_stage_ns[i].max(w0_stage_ns[i]);
        }
    }
    Ok((total_stage_ns, sync_ns))
}

// ============================================================================
// Low-level Attention Kernels (Standard + Online Tiled Softmax + Scalar Baseline)
// ============================================================================

#[inline]
fn qk_scores_dispatch(
    dispatcher: &CpuKernelDispatcher,
    use_simd: bool,
    q_vec: &[f32],
    k_head: &[f32],
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
) -> f32 {
    if use_simd {
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = dispatcher.avx2_fma_token() {
            return engine_cpu_kernels::avx2::qk_scores_f32(
                tok, q_vec, k_head, head_dim, scale, scores,
            );
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(tok) = dispatcher.neon_token() {
            let mut max_score = f32::NEG_INFINITY;
            for (s, slot) in scores.iter_mut().enumerate() {
                let k_vec = &k_head[s * head_dim..(s + 1) * head_dim];
                let sc = engine_cpu_kernels::neon::dot_f32(tok, q_vec, k_vec) * scale;
                *slot = sc;
                if sc > max_score {
                    max_score = sc;
                }
            }
            return max_score;
        }
    }
    let mut max_score = f32::NEG_INFINITY;
    for (s, slot) in scores.iter_mut().enumerate() {
        let k_vec = &k_head[s * head_dim..(s + 1) * head_dim];
        let mut dot = 0.0f32;
        for (&qv, &kv) in q_vec.iter().zip(k_vec.iter()) {
            dot += qv * kv;
        }
        let sc = dot * scale;
        *slot = sc;
        if sc > max_score {
            max_score = sc;
        }
    }
    max_score
}

#[inline]
fn exp_sub_max_sum_dispatch(
    dispatcher: &CpuKernelDispatcher,
    use_simd: bool,
    scores: &mut [f32],
    max_score: f32,
) -> f32 {
    if use_simd {
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = dispatcher.avx2_fma_token() {
            return engine_cpu_kernels::avx2::exp_sub_max_sum_f32(tok, scores, max_score);
        }
    }
    if !max_score.is_finite() && max_score < 0.0 {
        scores.fill(0.0);
        return 0.0;
    }
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        let e = (*s - max_score).exp();
        *s = e;
        sum += e;
    }
    sum
}

#[inline]
fn scale_slice_dispatch(
    dispatcher: &CpuKernelDispatcher,
    use_simd: bool,
    data: &mut [f32],
    factor: f32,
) {
    if use_simd {
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = dispatcher.avx2_fma_token() {
            engine_cpu_kernels::avx2::scale_slice_f32(tok, data, factor);
            return;
        }
    }
    for v in data.iter_mut() {
        *v *= factor;
    }
}

#[inline]
fn pv_accum_dispatch(
    dispatcher: &CpuKernelDispatcher,
    use_simd: bool,
    weights: &[f32],
    v_head: &[f32],
    head_dim: usize,
    out: &mut [f32],
    zero_init: bool,
) {
    if use_simd {
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = dispatcher.avx2_fma_token() {
            engine_cpu_kernels::avx2::pv_accum_f32(tok, weights, v_head, head_dim, out, zero_init);
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(tok) = dispatcher.neon_token() {
            engine_cpu_kernels::neon::pv_accum_f32(tok, weights, v_head, head_dim, out, zero_init);
            return;
        }
    }
    if zero_init {
        out.fill(0.0);
    }
    for (s, &w) in weights.iter().enumerate() {
        let v_vec = &v_head[s * head_dim..(s + 1) * head_dim];
        for (dst, &vv) in out.iter_mut().zip(v_vec.iter()) {
            *dst += w * vv;
        }
    }
}

/// Conventional stable softmax attention on contiguous head-major K/V.
#[allow(clippy::too_many_arguments)]
fn attend_head_major_standard(
    q_vec: &[f32],
    k_head: &[f32],
    v_head: &[f32],
    attend_len: usize,
    head_dim: usize,
    scale: f32,
    use_simd: bool,
    dispatcher: &CpuKernelDispatcher,
    scores: &mut [f32],
    mut stage_ns: Option<&mut [u64; 3]>,
    out_vec: &mut [f32],
) {
    let t_qk = stage_ns.is_some().then(Instant::now);
    let max_score =
        qk_scores_dispatch(dispatcher, use_simd, q_vec, k_head, head_dim, scale, scores);
    if let (Some(t), Some(st)) = (t_qk, stage_ns.as_deref_mut()) {
        st[0] += t.elapsed().as_nanos() as u64;
    }

    let t_sm = stage_ns.is_some().then(Instant::now);
    let sum_exp = exp_sub_max_sum_dispatch(dispatcher, use_simd, scores, max_score);
    if sum_exp > 0.0 {
        scale_slice_dispatch(dispatcher, use_simd, scores, 1.0f32 / sum_exp);
    }
    if let (Some(t), Some(st)) = (t_sm, stage_ns.as_deref_mut()) {
        st[1] += t.elapsed().as_nanos() as u64;
    }

    let t_pv = stage_ns.is_some().then(Instant::now);
    pv_accum_dispatch(
        dispatcher,
        use_simd,
        &scores[..attend_len],
        v_head,
        head_dim,
        out_vec,
        true,
    );
    if let (Some(t), Some(st)) = (t_pv, stage_ns) {
        st[2] += t.elapsed().as_nanos() as u64;
    }
}

/// Single-query bounded-tile online softmax attention on head-major K/V.
#[allow(clippy::too_many_arguments)]
fn attend_single_tiled(
    q_vec: &[f32],
    k_head: &[f32],
    v_head: &[f32],
    attend_len: usize,
    head_dim: usize,
    scale: f32,
    tile_bc: usize,
    dispatcher: &CpuKernelDispatcher,
    mut stage_ns: Option<&mut [u64; 3]>,
    out_vec: &mut [f32],
) {
    let mut tile_scores = [0.0f32; MAX_ATTENTION_TILE_SIZE];
    let mut running_max = f32::NEG_INFINITY;
    let mut running_sum = 0.0f32;
    let mut initialized = false;

    let mut k0 = 0usize;
    while k0 < attend_len {
        let tile_len = (attend_len - k0).min(tile_bc);
        let k_tile = &k_head[k0 * head_dim..(k0 + tile_len) * head_dim];
        let v_tile = &v_head[k0 * head_dim..(k0 + tile_len) * head_dim];
        let scores = &mut tile_scores[..tile_len];

        let t_qk = stage_ns.is_some().then(Instant::now);
        let tile_max = qk_scores_dispatch(dispatcher, true, q_vec, k_tile, head_dim, scale, scores);
        if let (Some(t), Some(st)) = (t_qk, stage_ns.as_deref_mut()) {
            st[0] += t.elapsed().as_nanos() as u64;
        }

        if !tile_max.is_finite() && tile_max < 0.0 {
            k0 += tile_len;
            continue;
        }

        let t_sm = stage_ns.is_some().then(Instant::now);
        let new_max = running_max.max(tile_max);
        if initialized && running_sum > 0.0 && new_max > running_max {
            let alpha = (running_max - new_max).exp();
            running_sum *= alpha;
            scale_slice_dispatch(dispatcher, true, out_vec, alpha);
        }
        running_max = new_max;
        let tile_sum = exp_sub_max_sum_dispatch(dispatcher, true, scores, new_max);
        running_sum += tile_sum;
        if let (Some(t), Some(st)) = (t_sm, stage_ns.as_deref_mut()) {
            st[1] += t.elapsed().as_nanos() as u64;
        }

        let t_pv = stage_ns.is_some().then(Instant::now);
        pv_accum_dispatch(
            dispatcher,
            true,
            scores,
            v_tile,
            head_dim,
            out_vec,
            !initialized,
        );
        initialized = true;
        if let (Some(t), Some(st)) = (t_pv, stage_ns.as_deref_mut()) {
            st[2] += t.elapsed().as_nanos() as u64;
        }

        k0 += tile_len;
    }

    if !initialized || running_sum <= 0.0 {
        out_vec.fill(0.0);
    } else {
        scale_slice_dispatch(dispatcher, true, out_vec, 1.0f32 / running_sum);
    }
}

/// GQA-grouped single-token decode tiled online softmax: streams each KV tile
/// `K[kvh][k0..k0+BC]`, `V[kvh][k0..k0+BC]` once across all `group_size` sibling
/// query heads in L1d/L2 cache!
#[allow(clippy::too_many_arguments)]
fn attend_gqa_decode_tiled(
    q_data: &[f32],
    k_head: &[f32],
    v_head: &[f32],
    qh_start: usize,
    group_size: usize,
    head_dim: usize,
    attend_len: usize,
    scale: f32,
    tile_bc: usize,
    dispatcher: &CpuKernelDispatcher,
    stage_ns: Option<&mut [u64; 3]>,
    out_all: &mut [f32],
) {
    attend_gqa_decode_tiled_into(
        q_data, k_head, v_head, qh_start, qh_start, group_size, head_dim, attend_len, scale,
        tile_bc, dispatcher, stage_ns, out_all,
    );
}

#[allow(clippy::too_many_arguments)]
fn attend_gqa_decode_tiled_into(
    q_data: &[f32],
    k_head: &[f32],
    v_head: &[f32],
    qh_src_start: usize,
    qh_dst_start: usize,
    group_size: usize,
    head_dim: usize,
    attend_len: usize,
    scale: f32,
    tile_bc: usize,
    dispatcher: &CpuKernelDispatcher,
    mut stage_ns: Option<&mut [u64; 3]>,
    out_buf: &mut [f32],
) {
    if group_size == 1 {
        let q_base = qh_src_start * head_dim;
        let dst_base = qh_dst_start * head_dim;
        attend_single_tiled(
            &q_data[q_base..q_base + head_dim],
            k_head,
            v_head,
            attend_len,
            head_dim,
            scale,
            tile_bc,
            dispatcher,
            stage_ns,
            &mut out_buf[dst_base..dst_base + head_dim],
        );
        return;
    }

    // Process sibling query heads in fixed stack batches of up to 8 heads per KV tile.
    let mut tile_scores = [0.0f32; MAX_ATTENTION_TILE_SIZE];
    let mut g0 = 0usize;
    while g0 < group_size {
        let g_cnt = (group_size - g0).min(8);
        let mut running_max = [f32::NEG_INFINITY; 8];
        let mut running_sum = [0.0f32; 8];
        let mut initialized = [false; 8];

        let mut k0 = 0usize;
        while k0 < attend_len {
            let tile_len = (attend_len - k0).min(tile_bc);
            let k_tile = &k_head[k0 * head_dim..(k0 + tile_len) * head_dim];
            let v_tile = &v_head[k0 * head_dim..(k0 + tile_len) * head_dim];

            for gi in 0..g_cnt {
                let q_base = (qh_src_start + g0 + gi) * head_dim;
                let dst_base = (qh_dst_start + g0 + gi) * head_dim;
                let q_vec = &q_data[q_base..q_base + head_dim];
                let out_vec = &mut out_buf[dst_base..dst_base + head_dim];
                let scores = &mut tile_scores[..tile_len];

                let t_qk = stage_ns.is_some().then(Instant::now);
                let tile_max =
                    qk_scores_dispatch(dispatcher, true, q_vec, k_tile, head_dim, scale, scores);
                if let (Some(t), Some(st)) = (t_qk, stage_ns.as_deref_mut()) {
                    st[0] += t.elapsed().as_nanos() as u64;
                }
                if !tile_max.is_finite() && tile_max < 0.0 {
                    continue;
                }

                let t_sm = stage_ns.is_some().then(Instant::now);
                let new_max = running_max[gi].max(tile_max);
                if initialized[gi] && running_sum[gi] > 0.0 && new_max > running_max[gi] {
                    let alpha = (running_max[gi] - new_max).exp();
                    running_sum[gi] *= alpha;
                    scale_slice_dispatch(dispatcher, true, out_vec, alpha);
                }
                running_max[gi] = new_max;
                running_sum[gi] += exp_sub_max_sum_dispatch(dispatcher, true, scores, new_max);
                if let (Some(t), Some(st)) = (t_sm, stage_ns.as_deref_mut()) {
                    st[1] += t.elapsed().as_nanos() as u64;
                }

                let t_pv = stage_ns.is_some().then(Instant::now);
                pv_accum_dispatch(
                    dispatcher,
                    true,
                    scores,
                    v_tile,
                    head_dim,
                    out_vec,
                    !initialized[gi],
                );
                initialized[gi] = true;
                if let (Some(t), Some(st)) = (t_pv, stage_ns.as_deref_mut()) {
                    st[2] += t.elapsed().as_nanos() as u64;
                }
            }
            k0 += tile_len;
        }

        for gi in 0..g_cnt {
            let dst_base = (qh_dst_start + g0 + gi) * head_dim;
            let out_vec = &mut out_buf[dst_base..dst_base + head_dim];
            if !initialized[gi] || running_sum[gi] <= 0.0 {
                out_vec.fill(0.0);
            } else {
                scale_slice_dispatch(dispatcher, true, out_vec, 1.0f32 / running_sum[gi]);
            }
        }
        g0 += g_cnt;
    }
}

/// 2D `(BQ x BC)` KV-tiled causal online softmax for prefill, writing directly
/// into `out_all` at `[t * q_stride + qh * head_dim]`.
#[allow(clippy::too_many_arguments)]
fn attend_prefill_block_tiled(
    q_data: &[f32],
    k_head: &[f32],
    v_head: &[f32],
    q_stride: usize,
    qh: usize,
    q0: usize,
    bq: usize,
    start_pos: usize,
    head_dim: usize,
    scale: f32,
    tile_bc: usize,
    dispatcher: &CpuKernelDispatcher,
    mut stage_ns: Option<&mut [u64; 3]>,
    out_all: &mut [f32],
) {
    let mut tile_scores = [0.0f32; MAX_ATTENTION_TILE_SIZE];
    let mut running_max = [f32::NEG_INFINITY; TILED_PREFILL_BQ];
    let mut running_sum = [0.0f32; TILED_PREFILL_BQ];
    let mut initialized = [false; TILED_PREFILL_BQ];
    let max_attend = start_pos + q0 + bq;
    let qh_off = qh * head_dim;

    let mut k0 = 0usize;
    while k0 < max_attend {
        for dt in 0..bq {
            let t = q0 + dt;
            let attend_len = start_pos + t + 1;
            if k0 >= attend_len {
                continue;
            }
            let tile_len = (attend_len - k0).min(tile_bc);
            let k_tile = &k_head[k0 * head_dim..(k0 + tile_len) * head_dim];
            let v_tile = &v_head[k0 * head_dim..(k0 + tile_len) * head_dim];
            let q_base = t * q_stride + qh_off;
            let q_vec = &q_data[q_base..q_base + head_dim];
            let out_vec = &mut out_all[q_base..q_base + head_dim];
            let scores = &mut tile_scores[..tile_len];

            let t_qk = stage_ns.is_some().then(Instant::now);
            let tile_max =
                qk_scores_dispatch(dispatcher, true, q_vec, k_tile, head_dim, scale, scores);
            if let (Some(t), Some(st)) = (t_qk, stage_ns.as_deref_mut()) {
                st[0] += t.elapsed().as_nanos() as u64;
            }
            if !tile_max.is_finite() && tile_max < 0.0 {
                continue;
            }

            let t_sm = stage_ns.is_some().then(Instant::now);
            let new_max = running_max[dt].max(tile_max);
            if initialized[dt] && running_sum[dt] > 0.0 && new_max > running_max[dt] {
                let alpha = (running_max[dt] - new_max).exp();
                running_sum[dt] *= alpha;
                scale_slice_dispatch(dispatcher, true, out_vec, alpha);
            }
            running_max[dt] = new_max;
            running_sum[dt] += exp_sub_max_sum_dispatch(dispatcher, true, scores, new_max);
            if let (Some(t), Some(st)) = (t_sm, stage_ns.as_deref_mut()) {
                st[1] += t.elapsed().as_nanos() as u64;
            }

            let t_pv = stage_ns.is_some().then(Instant::now);
            pv_accum_dispatch(
                dispatcher,
                true,
                scores,
                v_tile,
                head_dim,
                out_vec,
                !initialized[dt],
            );
            initialized[dt] = true;
            if let (Some(t), Some(st)) = (t_pv, stage_ns.as_deref_mut()) {
                st[2] += t.elapsed().as_nanos() as u64;
            }
        }
        k0 += tile_bc;
    }

    for dt in 0..bq {
        let t = q0 + dt;
        let q_base = t * q_stride + qh_off;
        let out_vec = &mut out_all[q_base..q_base + head_dim];
        if !initialized[dt] || running_sum[dt] <= 0.0 {
            out_vec.fill(0.0);
        } else {
            scale_slice_dispatch(dispatcher, true, out_vec, 1.0f32 / running_sum[dt]);
        }
    }
}

/// Same 2D `(BQ x BC)` KV-tiled prefill block writing into a compact worker
/// scratch slice `[bq * head_dim]` (bit-exact with `attend_prefill_block_tiled`).
#[allow(clippy::too_many_arguments)]
fn attend_prefill_block_tiled_compact(
    q_data: &[f32],
    k_head: &[f32],
    v_head: &[f32],
    q_stride: usize,
    qh: usize,
    q0: usize,
    bq: usize,
    start_pos: usize,
    head_dim: usize,
    scale: f32,
    tile_bc: usize,
    dispatcher: &CpuKernelDispatcher,
    mut stage_ns: Option<&mut [u64; 3]>,
    out_compact: &mut [f32],
) {
    let mut tile_scores = [0.0f32; MAX_ATTENTION_TILE_SIZE];
    let mut running_max = [f32::NEG_INFINITY; TILED_PREFILL_BQ];
    let mut running_sum = [0.0f32; TILED_PREFILL_BQ];
    let mut initialized = [false; TILED_PREFILL_BQ];
    let max_attend = start_pos + q0 + bq;
    let qh_off = qh * head_dim;

    let mut k0 = 0usize;
    while k0 < max_attend {
        for dt in 0..bq {
            let t = q0 + dt;
            let attend_len = start_pos + t + 1;
            if k0 >= attend_len {
                continue;
            }
            let tile_len = (attend_len - k0).min(tile_bc);
            let k_tile = &k_head[k0 * head_dim..(k0 + tile_len) * head_dim];
            let v_tile = &v_head[k0 * head_dim..(k0 + tile_len) * head_dim];
            let q_base = t * q_stride + qh_off;
            let q_vec = &q_data[q_base..q_base + head_dim];
            let out_vec = &mut out_compact[dt * head_dim..(dt + 1) * head_dim];
            let scores = &mut tile_scores[..tile_len];

            let t_qk = stage_ns.is_some().then(Instant::now);
            let tile_max =
                qk_scores_dispatch(dispatcher, true, q_vec, k_tile, head_dim, scale, scores);
            if let (Some(t), Some(st)) = (t_qk, stage_ns.as_deref_mut()) {
                st[0] += t.elapsed().as_nanos() as u64;
            }
            if !tile_max.is_finite() && tile_max < 0.0 {
                continue;
            }

            let t_sm = stage_ns.is_some().then(Instant::now);
            let new_max = running_max[dt].max(tile_max);
            if initialized[dt] && running_sum[dt] > 0.0 && new_max > running_max[dt] {
                let alpha = (running_max[dt] - new_max).exp();
                running_sum[dt] *= alpha;
                scale_slice_dispatch(dispatcher, true, out_vec, alpha);
            }
            running_max[dt] = new_max;
            running_sum[dt] += exp_sub_max_sum_dispatch(dispatcher, true, scores, new_max);
            if let (Some(t), Some(st)) = (t_sm, stage_ns.as_deref_mut()) {
                st[1] += t.elapsed().as_nanos() as u64;
            }

            let t_pv = stage_ns.is_some().then(Instant::now);
            pv_accum_dispatch(
                dispatcher,
                true,
                scores,
                v_tile,
                head_dim,
                out_vec,
                !initialized[dt],
            );
            initialized[dt] = true;
            if let (Some(t), Some(st)) = (t_pv, stage_ns.as_deref_mut()) {
                st[2] += t.elapsed().as_nanos() as u64;
            }
        }
        k0 += tile_bc;
    }

    for dt in 0..bq {
        let out_vec = &mut out_compact[dt * head_dim..(dt + 1) * head_dim];
        if !initialized[dt] || running_sum[dt] <= 0.0 {
            out_vec.fill(0.0);
        } else {
            scale_slice_dispatch(dispatcher, true, out_vec, 1.0f32 / running_sum[dt]);
        }
    }
}

/// Token-major single-query attention (supports both exact Runtime 5C scalar
/// baseline and strided SIMD dot/softmax for isolated layout A/B comparisons).
#[allow(clippy::too_many_arguments)]
fn attend_token_major_vector(
    q_vec: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    kv_stride: usize,
    kvh_offset: usize,
    attend_len: usize,
    head_dim: usize,
    scale: f32,
    use_simd: bool,
    dispatcher: &CpuKernelDispatcher,
    scores: &mut [f32],
    mut stage_ns: Option<&mut [u64; 3]>,
    out_vec: &mut [f32],
) {
    let t_qk = stage_ns.is_some().then(Instant::now);
    let mut max_score = f32::NEG_INFINITY;
    for (s, score) in scores.iter_mut().enumerate().take(attend_len) {
        let k_base = s * kv_stride + kvh_offset;
        let k_vec = &k_cache[k_base..k_base + head_dim];
        let dot = if use_simd {
            #[cfg(target_arch = "x86_64")]
            {
                if let Some(tok) = dispatcher.avx2_fma_token() {
                    engine_cpu_kernels::avx2::dot_f32(tok, q_vec, k_vec)
                } else {
                    dot_scalar(q_vec, k_vec)
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if let Some(tok) = dispatcher.neon_token() {
                    engine_cpu_kernels::neon::dot_f32(tok, q_vec, k_vec)
                } else {
                    dot_scalar(q_vec, k_vec)
                }
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                dot_scalar(q_vec, k_vec)
            }
        } else {
            dot_scalar(q_vec, k_vec)
        };
        let scaled = dot * scale;
        *score = scaled;
        if scaled > max_score {
            max_score = scaled;
        }
    }
    if let (Some(t), Some(st)) = (t_qk, stage_ns.as_deref_mut()) {
        st[0] += t.elapsed().as_nanos() as u64;
    }

    let t_sm = stage_ns.is_some().then(Instant::now);
    let sum_exp =
        exp_sub_max_sum_dispatch(dispatcher, use_simd, &mut scores[..attend_len], max_score);
    let inv_sum = if sum_exp > 0.0 { 1.0f32 / sum_exp } else { 0.0 };
    if let (Some(t), Some(st)) = (t_sm, stage_ns.as_deref_mut()) {
        st[1] += t.elapsed().as_nanos() as u64;
    }

    let t_pv = stage_ns.is_some().then(Instant::now);
    out_vec.fill(0.0);
    for (s, &weight) in scores.iter().enumerate().take(attend_len) {
        let prob = weight * inv_sum;
        let v_base = s * kv_stride + kvh_offset;
        let v_vec = &v_cache[v_base..v_base + head_dim];
        for (dst, &vv) in out_vec.iter_mut().zip(v_vec.iter()) {
            *dst += prob * vv;
        }
    }
    if let (Some(t), Some(st)) = (t_pv, stage_ns) {
        st[2] += t.elapsed().as_nanos() as u64;
    }
}

#[inline]
fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
    }
    dot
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
    for task_idx in 0..total_tasks {
        let t = task_idx % q_seq;
        cum_work += (start_pos + t + 1) as u64;
        while next_worker < workers {
            let target = (total_work * (next_worker as u64)).div_ceil(workers as u64);
            if cum_work >= target {
                bounds.push(task_idx + 1);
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

/// Partition `q_heads * num_q_blocks` tiled prefill blocks across `workers`
/// balanced by cumulative causal token work.
fn build_causal_block_bounds(
    q_heads: usize,
    q_seq: usize,
    bq_size: usize,
    start_pos: usize,
    workers: usize,
) -> Vec<usize> {
    let num_q_blocks = q_seq.div_ceil(bq_size);
    let total_blocks = q_heads * num_q_blocks;
    let mut bounds = Vec::with_capacity(workers + 1);
    bounds.push(0);
    if workers <= 1 || total_blocks == 0 {
        bounds.push(total_blocks);
        return bounds;
    }
    let block_weight = |qb: usize| -> u64 {
        let q0 = qb * bq_size;
        let bq = (q_seq - q0).min(bq_size);
        (q0..q0 + bq).map(|t| (start_pos + t + 1) as u64).sum()
    };
    let per_head_work: u64 = (0..num_q_blocks).map(block_weight).sum();
    let total_work = per_head_work * (q_heads as u64);
    let mut cum_work = 0u64;
    let mut next_worker = 1usize;
    for task_idx in 0..total_blocks {
        let qb = task_idx % num_q_blocks;
        cum_work += block_weight(qb);
        while next_worker < workers {
            let target = (total_work * (next_worker as u64)).div_ceil(workers as u64);
            if cum_work >= target {
                bounds.push(task_idx + 1);
                next_worker += 1;
            } else {
                break;
            }
        }
    }
    while bounds.len() <= workers {
        bounds.push(total_blocks);
    }
    bounds
}
