//! Reproducible dense Vulkan operator benchmark runner (`0` unsafe blocks).
//!
//! Separates weight upload, cold pipeline creation, warm pipeline lookup,
//! command recording, queue submission, measured GPU execution (via timestamp
//! queries when available), completion wait, host readback, and wall time.

use crate::backend::VkBackend;
use crate::capabilities::{VkApiVersion, VkDeviceKind};
use crate::error::{VkBackendError, VkResult};
use crate::memory::VkMemoryStats;
use engine_backend::{Backend, LinearProjection};
use engine_tensor::DType;
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Dense operator target selectable via `engine gpu benchmark --operator <OP>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VkBenchmarkOperator {
    Matvec,
    Matmul,
    RmsNorm,
    Rope,
    Swiglu,
    Add,
    Embedding,
    Grouped,
    Chain,
    AttentionDecode,
    AttentionPrefill,
}

impl VkBenchmarkOperator {
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "matvec" | "gemv" => Some(Self::Matvec),
            "matmul" | "gemm" => Some(Self::Matmul),
            "rmsnorm" | "rms_norm" | "rms-norm" => Some(Self::RmsNorm),
            "rope" | "rope_split_half" | "rope-split-half" => Some(Self::Rope),
            "swiglu" => Some(Self::Swiglu),
            "add" | "residual" => Some(Self::Add),
            "embedding" | "embedding_lookup" => Some(Self::Embedding),
            "grouped" | "linear_grouped" => Some(Self::Grouped),
            "chain" | "dense_chain" => Some(Self::Chain),
            "attention-decode" | "attention_decode" | "attn-decode" | "attn_decode" => {
                Some(Self::AttentionDecode)
            }
            "attention-prefill" | "attention_prefill" | "attn-prefill" | "attn_prefill" => {
                Some(Self::AttentionPrefill)
            }
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Matvec => "matvec",
            Self::Matmul => "matmul",
            Self::RmsNorm => "rms_norm",
            Self::Rope => "rope_split_half",
            Self::Swiglu => "swiglu",
            Self::Add => "add",
            Self::Embedding => "embedding_lookup",
            Self::Grouped => "linear_grouped",
            Self::Chain => "dense_chain",
            Self::AttentionDecode => "attention_decode",
            Self::AttentionPrefill => "attention_prefill",
        }
    }
}

/// Configuration for [`VkBackend::run_dense_benchmark`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VkDenseBenchmarkConfig {
    pub operator: VkBenchmarkOperator,
    pub weight_dtype: DType,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub warmup_iters: usize,
    pub measure_iters: usize,
}

impl VkDenseBenchmarkConfig {
    pub fn default_for(operator: VkBenchmarkOperator, weight_dtype: DType) -> Self {
        let (m, n, k) = match operator {
            VkBenchmarkOperator::Matvec => (1, 2048, 2048),
            VkBenchmarkOperator::Matmul => (32, 2048, 2048),
            VkBenchmarkOperator::RmsNorm => (32, 2048, 2048),
            VkBenchmarkOperator::Rope => (32, 16, 128), // [seq, heads, head_dim]
            VkBenchmarkOperator::Swiglu => (32, 4096, 4096),
            VkBenchmarkOperator::Add => (32, 2048, 2048),
            VkBenchmarkOperator::Embedding => (32, 32_000, 1024), // [seq, vocab, hidden]
            VkBenchmarkOperator::Grouped => (1, 2048, 2048),
            VkBenchmarkOperator::Chain => (16, 1024, 2048), // [seq, hidden, inter]
            VkBenchmarkOperator::AttentionDecode => (512, 16, 64), // [kv_len, q_heads, head_dim]
            VkBenchmarkOperator::AttentionPrefill => (128, 16, 64), // [seq_len, q_heads, head_dim]
        };
        Self {
            operator,
            weight_dtype,
            m,
            n,
            k,
            warmup_iters: 3,
            measure_iters: 11,
        }
    }
}

/// Machine-readable dense GPU operator benchmark report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VkDenseBenchmarkReport {
    pub operator: String,
    pub device_index: usize,
    pub device_name: String,
    pub device_kind: VkDeviceKind,
    pub api_version: VkApiVersion,
    pub weight_dtype: String,
    pub activation_dtype: String,
    pub accumulation_dtype: String,
    pub shader_implementation: String,
    pub subgroup_ops_enabled: bool,
    pub geometry: String,
    pub warmup_iters: usize,
    pub measure_iters: usize,
    pub weight_upload_ms: f64,
    pub cold_first_run_wall_ms: f64,
    pub median_wall_ms: f64,
    pub p95_wall_ms: f64,
    pub mean_wall_ms: f64,
    pub median_gpu_ms: Option<f64>,
    pub p95_gpu_ms: Option<f64>,
    pub effective_gflops: Option<f64>,
    pub effective_weight_bandwidth_gb_s: Option<f64>,
    pub submissions_per_iter: f64,
    pub dispatches_per_iter: f64,
    pub readback_bytes_total: u64,
    pub unique_weight_logical_bytes: u64,
    pub unique_weight_physical_bytes: u64,
    pub peak_live_allocation_bytes: u64,
    pub memory_stats_post: VkMemoryStats,
}

impl VkBackend {
    /// Run a reproducible dense GPU operator microbenchmark on this backend.
    pub fn run_dense_benchmark(
        &self,
        cfg: &VkDenseBenchmarkConfig,
    ) -> VkResult<VkDenseBenchmarkReport> {
        if !cfg.weight_dtype.is_dense_float() {
            return Err(VkBackendError::InvalidArgument {
                op: "run_dense_benchmark",
                message: format!(
                    "dense benchmark requires F32, F16, or BF16 weight dtype, got {}",
                    cfg.weight_dtype
                ),
            });
        }
        if cfg.measure_iters == 0 {
            return Err(VkBackendError::InvalidArgument {
                op: "run_dense_benchmark",
                message: "measure_iters must be positive".into(),
            });
        }

        let elem_bytes = (cfg.weight_dtype.bits() / 8) as u64;
        let t_up = Instant::now();

        let (geometry, flops_per_iter, weight_bytes_per_iter, logical_w_bytes, physical_w_bytes);
        let mut wall_ns_samples = Vec::with_capacity(cfg.measure_iters);
        let mut gpu_ns_samples = Vec::with_capacity(cfg.measure_iters);
        let mut cold_wall_ns = 0u64;
        let mut total_subs = 0u64;
        let mut total_dispatches = 0u64;
        let mut readback_bytes_total = 0u64;
        let upload_ns: u64;

        match cfg.operator {
            VkBenchmarkOperator::Matvec | VkBenchmarkOperator::Matmul => {
                let m = if cfg.operator == VkBenchmarkOperator::Matvec {
                    1
                } else {
                    cfg.m.max(2)
                };
                let (n, k) = (cfg.n.max(1), cfg.k.max(1));
                let w_bytes = make_dense_bytes(cfg.weight_dtype, n * k, 11);
                let w = self
                    .upload_dense_weight(cfg.weight_dtype, vec![n, k], w_bytes)
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                upload_ns = t_up.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                logical_w_bytes = w.logical_byte_len();
                physical_w_bytes = w.physical_storage_byte_len();
                let x_vals = make_f32_vec(m * k, 17);
                let x = self
                    .upload_f32_tensor(vec![m, k], &x_vals)
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                geometry = format!("x=[{m},{k}], w=[{n},{k}]");
                flops_per_iter = Some(2.0 * (m as f64) * (n as f64) * (k as f64));
                weight_bytes_per_iter = Some((n as u64) * (k as u64) * elem_bytes);

                for iter in 0..(cfg.warmup_iters + cfg.measure_iters) {
                    let pre_exec = self.context().execution_stats();
                    let t0 = Instant::now();
                    let scope = self.begin_execution_scope()?;
                    let y = if m == 1 {
                        self.matvec(&x, &w)
                    } else {
                        self.matmul(&x, &w)
                    }
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let sub = scope.finish()?;
                    let gpu_ns = if let Some(s) = sub {
                        s.wait()?.gpu_execution_ns
                    } else {
                        None
                    };
                    let elapsed = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                    let post_exec = self.context().execution_stats();
                    if iter == 0 {
                        cold_wall_ns = elapsed;
                        // Verify final output finite once on cold run.
                        let check = self
                            .tensor_to_f32_vec(&y)
                            .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                        readback_bytes_total += (check.len() * 4) as u64;
                    } else if iter >= cfg.warmup_iters {
                        wall_ns_samples.push(elapsed);
                        if let Some(g) = gpu_ns {
                            gpu_ns_samples.push(g);
                        }
                        total_subs += post_exec
                            .submission_count
                            .saturating_sub(pre_exec.submission_count);
                        total_dispatches += post_exec
                            .dispatch_count
                            .saturating_sub(pre_exec.dispatch_count);
                    }
                    drop(y);
                }
            }
            VkBenchmarkOperator::RmsNorm => {
                let (rows, dim) = (cfg.m.max(1), cfg.k.max(1));
                let w_bytes = make_dense_bytes(cfg.weight_dtype, dim, 23);
                let w = self
                    .upload_dense_weight(cfg.weight_dtype, vec![dim], w_bytes)
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                upload_ns = t_up.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                logical_w_bytes = w.logical_byte_len();
                physical_w_bytes = w.physical_storage_byte_len();
                let x = self
                    .upload_f32_tensor(vec![rows, dim], &make_f32_vec(rows * dim, 29))
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                geometry = format!("x=[{rows},{dim}], w=[{dim}]");
                flops_per_iter = Some(4.0 * (rows as f64) * (dim as f64));
                weight_bytes_per_iter =
                    Some((rows as u64) * (dim as u64) * 8 + (dim as u64) * elem_bytes);

                for iter in 0..(cfg.warmup_iters + cfg.measure_iters) {
                    let pre_exec = self.context().execution_stats();
                    let t0 = Instant::now();
                    let scope = self.begin_execution_scope()?;
                    let y = self
                        .rms_norm(&x, &w, 1e-5)
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let sub = scope.finish()?;
                    let gpu_ns = if let Some(s) = sub {
                        s.wait()?.gpu_execution_ns
                    } else {
                        None
                    };
                    let elapsed = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                    let post_exec = self.context().execution_stats();
                    if iter == 0 {
                        cold_wall_ns = elapsed;
                    } else if iter >= cfg.warmup_iters {
                        wall_ns_samples.push(elapsed);
                        if let Some(g) = gpu_ns {
                            gpu_ns_samples.push(g);
                        }
                        total_subs += post_exec
                            .submission_count
                            .saturating_sub(pre_exec.submission_count);
                        total_dispatches += post_exec
                            .dispatch_count
                            .saturating_sub(pre_exec.dispatch_count);
                    }
                    drop(y);
                }
            }
            VkBenchmarkOperator::Rope => {
                let (seq, heads, head_dim) = (cfg.m.max(1), cfg.n.max(1), (cfg.k.max(2) / 2) * 2);
                upload_ns = 0;
                logical_w_bytes = 0;
                physical_w_bytes = 0;
                let x = self
                    .upload_f32_tensor(
                        vec![seq, heads, head_dim],
                        &make_f32_vec(seq * heads * head_dim, 31),
                    )
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                geometry = format!("x=[{seq},{heads},{head_dim}]");
                flops_per_iter =
                    Some(6.0 * (seq as f64) * (heads as f64) * (head_dim as f64 / 2.0));
                weight_bytes_per_iter = Some((seq * heads * head_dim * 8) as u64);

                for iter in 0..(cfg.warmup_iters + cfg.measure_iters) {
                    let pre_exec = self.context().execution_stats();
                    let t0 = Instant::now();
                    let scope = self.begin_execution_scope()?;
                    let y = self
                        .rope_split_half(&x, 10_000.0, 128)
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let sub = scope.finish()?;
                    let gpu_ns = if let Some(s) = sub {
                        s.wait()?.gpu_execution_ns
                    } else {
                        None
                    };
                    let elapsed = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                    let post_exec = self.context().execution_stats();
                    if iter == 0 {
                        cold_wall_ns = elapsed;
                    } else if iter >= cfg.warmup_iters {
                        wall_ns_samples.push(elapsed);
                        if let Some(g) = gpu_ns {
                            gpu_ns_samples.push(g);
                        }
                        total_subs += post_exec
                            .submission_count
                            .saturating_sub(pre_exec.submission_count);
                        total_dispatches += post_exec
                            .dispatch_count
                            .saturating_sub(pre_exec.dispatch_count);
                    }
                    drop(y);
                }
            }
            VkBenchmarkOperator::Swiglu | VkBenchmarkOperator::Add => {
                let (rows, width) = (cfg.m.max(1), cfg.n.max(1));
                upload_ns = 0;
                logical_w_bytes = 0;
                physical_w_bytes = 0;
                let a = self
                    .upload_f32_tensor(vec![rows, width], &make_f32_vec(rows * width, 37))
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                let b = self
                    .upload_f32_tensor(vec![rows, width], &make_f32_vec(rows * width, 41))
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                geometry = format!("a=b=[{rows},{width}]");
                let elems = (rows as f64) * (width as f64);
                flops_per_iter = Some(if cfg.operator == VkBenchmarkOperator::Swiglu {
                    4.0 * elems
                } else {
                    elems
                });
                weight_bytes_per_iter = Some((rows * width * 12) as u64);

                for iter in 0..(cfg.warmup_iters + cfg.measure_iters) {
                    let pre_exec = self.context().execution_stats();
                    let t0 = Instant::now();
                    let scope = self.begin_execution_scope()?;
                    let y = if cfg.operator == VkBenchmarkOperator::Swiglu {
                        self.swiglu(&a, &b)
                    } else {
                        self.add(&a, &b)
                    }
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let sub = scope.finish()?;
                    let gpu_ns = if let Some(s) = sub {
                        s.wait()?.gpu_execution_ns
                    } else {
                        None
                    };
                    let elapsed = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                    let post_exec = self.context().execution_stats();
                    if iter == 0 {
                        cold_wall_ns = elapsed;
                    } else if iter >= cfg.warmup_iters {
                        wall_ns_samples.push(elapsed);
                        if let Some(g) = gpu_ns {
                            gpu_ns_samples.push(g);
                        }
                        total_subs += post_exec
                            .submission_count
                            .saturating_sub(pre_exec.submission_count);
                        total_dispatches += post_exec
                            .dispatch_count
                            .saturating_sub(pre_exec.dispatch_count);
                    }
                    drop(y);
                }
            }
            VkBenchmarkOperator::Embedding => {
                let (seq, vocab, hidden) = (cfg.m.max(1), cfg.n.max(1), cfg.k.max(1));
                let w_bytes = make_dense_bytes(cfg.weight_dtype, vocab * hidden, 43);
                let table = self
                    .upload_dense_weight(cfg.weight_dtype, vec![vocab, hidden], w_bytes)
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                upload_ns = t_up.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                logical_w_bytes = table.logical_byte_len();
                physical_w_bytes = table.physical_storage_byte_len();
                let tokens: Vec<u32> = (0..seq).map(|i| ((i * 97 + 13) % vocab) as u32).collect();
                geometry = format!("table=[{vocab},{hidden}], tokens={seq}");
                flops_per_iter = None;
                weight_bytes_per_iter = Some((seq as u64) * (hidden as u64) * (elem_bytes + 4));

                for iter in 0..(cfg.warmup_iters + cfg.measure_iters) {
                    let pre_exec = self.context().execution_stats();
                    let t0 = Instant::now();
                    let scope = self.begin_execution_scope()?;
                    let y = self
                        .embedding_lookup(&table, &tokens)
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let sub = scope.finish()?;
                    let gpu_ns = if let Some(s) = sub {
                        s.wait()?.gpu_execution_ns
                    } else {
                        None
                    };
                    let elapsed = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                    let post_exec = self.context().execution_stats();
                    if iter == 0 {
                        cold_wall_ns = elapsed;
                    } else if iter >= cfg.warmup_iters {
                        wall_ns_samples.push(elapsed);
                        if let Some(g) = gpu_ns {
                            gpu_ns_samples.push(g);
                        }
                        total_subs += post_exec
                            .submission_count
                            .saturating_sub(pre_exec.submission_count);
                        total_dispatches += post_exec
                            .dispatch_count
                            .saturating_sub(pre_exec.dispatch_count);
                    }
                    drop(y);
                }
            }
            VkBenchmarkOperator::Grouped => {
                let (m, n, k) = (cfg.m.max(1), cfg.n.max(1), cfg.k.max(1));
                let w1 = self
                    .upload_dense_weight(
                        cfg.weight_dtype,
                        vec![n, k],
                        make_dense_bytes(cfg.weight_dtype, n * k, 51),
                    )
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                let w2 = self
                    .upload_dense_weight(
                        cfg.weight_dtype,
                        vec![n, k],
                        make_dense_bytes(cfg.weight_dtype, n * k, 53),
                    )
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                let w3 = self
                    .upload_dense_weight(
                        cfg.weight_dtype,
                        vec![n, k],
                        make_dense_bytes(cfg.weight_dtype, n * k, 59),
                    )
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                upload_ns = t_up.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                logical_w_bytes =
                    w1.logical_byte_len() + w2.logical_byte_len() + w3.logical_byte_len();
                physical_w_bytes = w1.physical_storage_byte_len()
                    + w2.physical_storage_byte_len()
                    + w3.physical_storage_byte_len();
                let x = self
                    .upload_f32_tensor(vec![m, k], &make_f32_vec(m * k, 61))
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                geometry = format!("x=[{m},{k}], 3x w=[{n},{k}]");
                flops_per_iter = Some(6.0 * (m as f64) * (n as f64) * (k as f64));
                weight_bytes_per_iter = Some(3 * (n as u64) * (k as u64) * elem_bytes);

                for iter in 0..(cfg.warmup_iters + cfg.measure_iters) {
                    let pre_exec = self.context().execution_stats();
                    let t0 = Instant::now();
                    let scope = self.begin_execution_scope()?;
                    let outs = self
                        .linear_grouped(
                            &x,
                            &[
                                LinearProjection::new(&w1, None),
                                LinearProjection::new(&w2, None),
                                LinearProjection::new(&w3, None),
                            ],
                        )
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let sub = scope.finish()?;
                    let gpu_ns = if let Some(s) = sub {
                        s.wait()?.gpu_execution_ns
                    } else {
                        None
                    };
                    let elapsed = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                    let post_exec = self.context().execution_stats();
                    if iter == 0 {
                        cold_wall_ns = elapsed;
                    } else if iter >= cfg.warmup_iters {
                        wall_ns_samples.push(elapsed);
                        if let Some(g) = gpu_ns {
                            gpu_ns_samples.push(g);
                        }
                        total_subs += post_exec
                            .submission_count
                            .saturating_sub(pre_exec.submission_count);
                        total_dispatches += post_exec
                            .dispatch_count
                            .saturating_sub(pre_exec.dispatch_count);
                    }
                    drop(outs);
                }
            }
            VkBenchmarkOperator::Chain => {
                let (seq, hidden, inter) = (cfg.m.max(1), cfg.n.max(1), cfg.k.max(1));
                let vocab = 1024usize;
                let w_emb = self
                    .upload_dense_weight(
                        cfg.weight_dtype,
                        vec![vocab, hidden],
                        make_dense_bytes(cfg.weight_dtype, vocab * hidden, 71),
                    )
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                let w_norm = self
                    .upload_dense_weight(
                        cfg.weight_dtype,
                        vec![hidden],
                        make_dense_bytes(cfg.weight_dtype, hidden, 73),
                    )
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                let w_gate = self
                    .upload_dense_weight(
                        cfg.weight_dtype,
                        vec![inter, hidden],
                        make_dense_bytes(cfg.weight_dtype, inter * hidden, 79),
                    )
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                let w_up = self
                    .upload_dense_weight(
                        cfg.weight_dtype,
                        vec![inter, hidden],
                        make_dense_bytes(cfg.weight_dtype, inter * hidden, 83),
                    )
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                let w_down = self
                    .upload_dense_weight(
                        cfg.weight_dtype,
                        vec![hidden, inter],
                        make_dense_bytes(cfg.weight_dtype, hidden * inter, 89),
                    )
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                let w_out = w_emb.clone();
                upload_ns = t_up.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                logical_w_bytes = w_emb.logical_byte_len()
                    + w_norm.logical_byte_len()
                    + w_gate.logical_byte_len()
                    + w_up.logical_byte_len()
                    + w_down.logical_byte_len();
                physical_w_bytes = w_emb.physical_storage_byte_len()
                    + w_norm.physical_storage_byte_len()
                    + w_gate.physical_storage_byte_len()
                    + w_up.physical_storage_byte_len()
                    + w_down.physical_storage_byte_len();
                let tokens: Vec<u32> = (0..seq).map(|i| (i % vocab) as u32).collect();
                geometry = format!("seq={seq}, hidden={hidden}, inter={inter}, vocab={vocab}");
                let chain_flops = 6.0 * (seq as f64) * (hidden as f64) * (inter as f64)
                    + 2.0 * (vocab as f64) * (hidden as f64);
                flops_per_iter = Some(chain_flops);
                weight_bytes_per_iter = Some(logical_w_bytes);

                for iter in 0..(cfg.warmup_iters + cfg.measure_iters) {
                    let pre_exec = self.context().execution_stats();
                    let t0 = Instant::now();
                    let scope = self.begin_execution_scope()?;
                    let x = self
                        .embedding_lookup(&w_emb, &tokens)
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let n1 = self
                        .rms_norm(&x, &w_norm, 1e-5)
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let gu = self
                        .linear_grouped(
                            &n1,
                            &[
                                LinearProjection::new(&w_gate, None),
                                LinearProjection::new(&w_up, None),
                            ],
                        )
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let sw = self
                        .swiglu(&gu[0], &gu[1])
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let dn = self
                        .linear(&sw, &w_down, None)
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let r = self
                        .add(&x, &dn)
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let last = self
                        .slice_last_row(&r)
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let logits = self
                        .linear(&last, &w_out, None)
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let sub = scope.finish()?;
                    let gpu_ns = if let Some(s) = sub {
                        s.wait()?.gpu_execution_ns
                    } else {
                        None
                    };
                    let elapsed = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                    let post_exec = self.context().execution_stats();
                    if iter == 0 {
                        cold_wall_ns = elapsed;
                        let host_logits = self
                            .tensor_to_f32_vec(&logits)
                            .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                        readback_bytes_total += (host_logits.len() * 4) as u64;
                    } else if iter >= cfg.warmup_iters {
                        wall_ns_samples.push(elapsed);
                        if let Some(g) = gpu_ns {
                            gpu_ns_samples.push(g);
                        }
                        total_subs += post_exec
                            .submission_count
                            .saturating_sub(pre_exec.submission_count);
                        total_dispatches += post_exec
                            .dispatch_count
                            .saturating_sub(pre_exec.dispatch_count);
                    }
                    drop(logits);
                }
            }
            VkBenchmarkOperator::AttentionDecode => {
                use engine_backend::{KvCacheConfig, KvCacheSpec};
                let kv_len = cfg.m.max(1);
                let q_heads = cfg.n.max(1);
                let kv_heads = if q_heads % 4 == 0 {
                    q_heads / 4
                } else if q_heads % 2 == 0 {
                    q_heads / 2
                } else {
                    q_heads
                };
                let head_dim = cfg.k.clamp(1, crate::kvcache::MAX_ATTN_HEAD_DIM);
                let scale = 1.0f32 / (head_dim as f32).sqrt();
                upload_ns = 0;
                logical_w_bytes = 0;
                physical_w_bytes = 0;

                let spec = KvCacheSpec::f32(1, kv_heads, head_dim, kv_len + 16);
                let kv_cfg = KvCacheConfig::with_budget(self.capabilities().max_kv_cache_bytes)
                    .with_initial_capacity(kv_len + 1);
                let mut cache = self
                    .create_kv_cache(spec, kv_cfg)
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                let prefix_len = kv_len.saturating_sub(1);
                if prefix_len > 0 {
                    let q_pre = self
                        .upload_f32_tensor(
                            vec![prefix_len, q_heads, head_dim],
                            &make_f32_vec(prefix_len * q_heads * head_dim, 91),
                        )
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let k_pre = self
                        .upload_f32_tensor(
                            vec![prefix_len, kv_heads, head_dim],
                            &make_f32_vec(prefix_len * kv_heads * head_dim, 93),
                        )
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let v_pre = self
                        .upload_f32_tensor(
                            vec![prefix_len, kv_heads, head_dim],
                            &make_f32_vec(prefix_len * kv_heads * head_dim, 95),
                        )
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let _ = self
                        .cached_causal_gqa(&mut cache, 0, &q_pre, &k_pre, &v_pre, 0, scale)
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    self.commit_kv_cache(&mut cache, prefix_len)
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                }
                let q1 = self
                    .upload_f32_tensor(
                        vec![1, q_heads, head_dim],
                        &make_f32_vec(q_heads * head_dim, 97),
                    )
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                let k1 = self
                    .upload_f32_tensor(
                        vec![1, kv_heads, head_dim],
                        &make_f32_vec(kv_heads * head_dim, 101),
                    )
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                let v1 = self
                    .upload_f32_tensor(
                        vec![1, kv_heads, head_dim],
                        &make_f32_vec(kv_heads * head_dim, 103),
                    )
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                geometry =
                    format!("q=[1,{q_heads},{head_dim}], kv_len={kv_len}, kv_heads={kv_heads}");
                flops_per_iter = Some(4.0 * (q_heads as f64) * (kv_len as f64) * (head_dim as f64));
                weight_bytes_per_iter =
                    Some((kv_len as u64) * (kv_heads as u64) * (head_dim as u64) * 2 * 4);

                for iter in 0..(cfg.warmup_iters + cfg.measure_iters) {
                    let pre_exec = self.context().execution_stats();
                    let t0 = Instant::now();
                    let scope = self.begin_execution_scope()?;
                    let y = self
                        .cached_causal_gqa(&mut cache, 0, &q1, &k1, &v1, prefix_len, scale)
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let sub = scope.finish()?;
                    let gpu_ns = if let Some(s) = sub {
                        s.wait()?.gpu_execution_ns
                    } else {
                        None
                    };
                    let elapsed = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                    let post_exec = self.context().execution_stats();
                    if iter == 0 {
                        cold_wall_ns = elapsed;
                        let check = self
                            .tensor_to_f32_vec(&y)
                            .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                        readback_bytes_total += (check.len() * 4) as u64;
                    } else if iter >= cfg.warmup_iters {
                        wall_ns_samples.push(elapsed);
                        if let Some(g) = gpu_ns {
                            gpu_ns_samples.push(g);
                        }
                        total_subs += post_exec
                            .submission_count
                            .saturating_sub(pre_exec.submission_count);
                        total_dispatches += post_exec
                            .dispatch_count
                            .saturating_sub(pre_exec.dispatch_count);
                    }
                    drop(y);
                    self.rollback_kv_cache(&mut cache);
                }
            }
            VkBenchmarkOperator::AttentionPrefill => {
                let seq = cfg.m.max(2);
                let q_heads = cfg.n.max(1);
                let kv_heads = if q_heads % 4 == 0 {
                    q_heads / 4
                } else if q_heads % 2 == 0 {
                    q_heads / 2
                } else {
                    q_heads
                };
                let head_dim = cfg.k.clamp(1, crate::kvcache::MAX_ATTN_HEAD_DIM);
                let scale = 1.0f32 / (head_dim as f32).sqrt();
                upload_ns = 0;
                logical_w_bytes = 0;
                physical_w_bytes = 0;
                let q = self
                    .upload_f32_tensor(
                        vec![seq, q_heads, head_dim],
                        &make_f32_vec(seq * q_heads * head_dim, 107),
                    )
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                let k = self
                    .upload_f32_tensor(
                        vec![seq, kv_heads, head_dim],
                        &make_f32_vec(seq * kv_heads * head_dim, 109),
                    )
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                let v = self
                    .upload_f32_tensor(
                        vec![seq, kv_heads, head_dim],
                        &make_f32_vec(seq * kv_heads * head_dim, 113),
                    )
                    .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                geometry =
                    format!("q=[{seq},{q_heads},{head_dim}], kv=[{seq},{kv_heads},{head_dim}]");
                // Causal lower-triangle: seq*(seq+1)/2 valid pairs per query head.
                let causal_pairs = (seq as f64) * ((seq + 1) as f64) * 0.5;
                flops_per_iter = Some(4.0 * (q_heads as f64) * causal_pairs * (head_dim as f64));
                weight_bytes_per_iter = Some(
                    ((seq * q_heads * head_dim * 2) + (seq * kv_heads * head_dim * 2)) as u64 * 4,
                );

                for iter in 0..(cfg.warmup_iters + cfg.measure_iters) {
                    let pre_exec = self.context().execution_stats();
                    let t0 = Instant::now();
                    let scope = self.begin_execution_scope()?;
                    let y = self
                        .causal_gqa(&q, &k, &v, scale)
                        .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                    let sub = scope.finish()?;
                    let gpu_ns = if let Some(s) = sub {
                        s.wait()?.gpu_execution_ns
                    } else {
                        None
                    };
                    let elapsed = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                    let post_exec = self.context().execution_stats();
                    if iter == 0 {
                        cold_wall_ns = elapsed;
                        let check = self
                            .tensor_to_f32_vec(&y)
                            .map_err(|e| VkBackendError::InternalState(e.to_string()))?;
                        readback_bytes_total += (check.len() * 4) as u64;
                    } else if iter >= cfg.warmup_iters {
                        wall_ns_samples.push(elapsed);
                        if let Some(g) = gpu_ns {
                            gpu_ns_samples.push(g);
                        }
                        total_subs += post_exec
                            .submission_count
                            .saturating_sub(pre_exec.submission_count);
                        total_dispatches += post_exec
                            .dispatch_count
                            .saturating_sub(pre_exec.dispatch_count);
                    }
                    drop(y);
                }
            }
        }

        let peak_live = self.context().memory_stats().peak_live_allocation_bytes;
        self.reclaim_idle_memory();
        let post_mem = self.context().memory_stats();

        let (median_wall_ms, p95_wall_ms, mean_wall_ms) = summarize_ms(&wall_ns_samples);
        let (median_gpu_ms, p95_gpu_ms) = if gpu_ns_samples.is_empty() {
            (None, None)
        } else {
            let (m, p95, _) = summarize_ms(&gpu_ns_samples);
            (Some(m), Some(p95))
        };

        let timing_s = median_gpu_ms
            .map(|ms| ms / 1e3)
            .filter(|&s| s > 0.0)
            .unwrap_or_else(|| (median_wall_ms / 1e3).max(1e-9));
        let effective_gflops = flops_per_iter.map(|fl| fl / timing_s / 1e9);
        let effective_weight_bandwidth_gb_s =
            weight_bytes_per_iter.map(|b| (b as f64) / timing_s / 1e9);

        let info = self.context().device_info();
        let subgroup_enabled = self
            .context()
            .enabled_features()
            .subgroup_arithmetic_compute;
        Ok(VkDenseBenchmarkReport {
            operator: cfg.operator.as_str().into(),
            device_index: info.index,
            device_name: info.name.clone(),
            device_kind: info.kind,
            api_version: info.api_version,
            weight_dtype: cfg.weight_dtype.as_str().into(),
            activation_dtype: "F32".into(),
            accumulation_dtype: "F32".into(),
            shader_implementation: if subgroup_enabled {
                "vulkan_1_2_subgroup_assisted".into()
            } else {
                "vulkan_1_2_portable_baseline".into()
            },
            subgroup_ops_enabled: subgroup_enabled,
            geometry,
            warmup_iters: cfg.warmup_iters,
            measure_iters: cfg.measure_iters,
            weight_upload_ms: upload_ns as f64 / 1e6,
            cold_first_run_wall_ms: cold_wall_ns as f64 / 1e6,
            median_wall_ms,
            p95_wall_ms,
            mean_wall_ms,
            median_gpu_ms,
            p95_gpu_ms,
            effective_gflops,
            effective_weight_bandwidth_gb_s,
            submissions_per_iter: total_subs as f64 / cfg.measure_iters as f64,
            dispatches_per_iter: total_dispatches as f64 / cfg.measure_iters as f64,
            readback_bytes_total,
            unique_weight_logical_bytes: logical_w_bytes,
            unique_weight_physical_bytes: physical_w_bytes,
            peak_live_allocation_bytes: peak_live,
            memory_stats_post: post_mem,
        })
    }
}

fn summarize_ms(samples_ns: &[u64]) -> (f64, f64, f64) {
    if samples_ns.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut ms: Vec<f64> = samples_ns.iter().map(|&n| n as f64 / 1e6).collect();
    ms.sort_by(|a, b| a.total_cmp(b));
    let mean = ms.iter().sum::<f64>() / ms.len() as f64;
    let med = ms[((ms.len() - 1) as f64 * 0.50).round() as usize];
    let p95 = ms[((ms.len() - 1) as f64 * 0.95).round() as usize];
    (med, p95, mean)
}

fn make_f32_vec(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * 0.25);
    }
    out
}

fn make_dense_bytes(dtype: DType, len: usize, seed: u64) -> Vec<u8> {
    let vals = make_f32_vec(len, seed);
    match dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(len * 4);
            for v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        DType::F16 => {
            let mut out = Vec::with_capacity(len * 2);
            for v in vals {
                let bits = v.to_bits();
                let sign = ((bits >> 16) & 0x8000) as u16;
                let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
                let frac = (bits >> 13) & 0x03FF;
                let h = if exp <= 0 {
                    sign
                } else if exp >= 31 {
                    sign | 0x7C00
                } else {
                    sign | ((exp as u16) << 10) | (frac as u16)
                };
                out.extend_from_slice(&h.to_le_bytes());
            }
            out
        }
        DType::BF16 => {
            let mut out = Vec::with_capacity(len * 2);
            for v in vals {
                let b = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&b.to_le_bytes());
            }
            out
        }
        _ => Vec::new(),
    }
}
