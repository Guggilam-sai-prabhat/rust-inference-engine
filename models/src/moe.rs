//! Reusable, hardware-neutral Mixture of Experts (MoE) routing, token-to-expert
//! grouping, diagnostic routing trace capture, and sparse execution telemetry.
//!
//! Routing semantics are owned cleanly by `engine-models` while numerical matrix
//! projections, SwiGLU, row gathers, and weighted row scatter-adds delegate to
//! the hardware-neutral `engine_backend::Backend` trait.

use crate::config::{MoeConfig, RouterScoreFunction, TopKSelectionOrder};
use crate::{ModelError, Result};
use engine_backend::BackendError;
use std::sync::Mutex;

/// One active expert's grouped token assignments within a forward pass.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertBatch {
    pub expert_id: usize,
    /// Strictly ascending, unique input token indices routed to `expert_id`.
    pub token_indices: Vec<usize>,
    /// Corresponding routing weights aligned 1-to-1 with `token_indices`.
    pub weights: Vec<f32>,
    /// Original top-k rank slot (`0..experts_per_token`) for each token assignment.
    pub slot_indices: Vec<usize>,
}

/// Deterministic token-to-expert routing plan for one MoE layer invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct RoutingPlan {
    pub num_tokens: usize,
    pub expert_count: usize,
    pub experts_per_token: usize,
    /// Per-token selected expert IDs (`[num_tokens][experts_per_token]`), ordered
    /// by descending probability with ascending `expert_id` tie-breaking.
    pub selected_experts: Vec<Vec<usize>>,
    /// Per-token final routing weights (`[num_tokens][experts_per_token]`).
    pub selected_weights: Vec<Vec<f32>>,
    /// Sum of selected routing weights per token (`[num_tokens]`).
    pub weight_sums: Vec<f32>,
    /// Number of input tokens assigned to each expert (`[expert_count]`).
    pub expert_token_counts: Vec<usize>,
    /// Grouped assignments for active experts ONLY (non-empty batches), ordered
    /// strictly in ascending `expert_id` order (`0..expert_count`) so expert output
    /// aggregation matches deterministic ascending reduction order across scalar,
    /// grouped prefill, incremental decode, and tight-budget streaming fallbacks.
    pub active_batches: Vec<ExpertBatch>,
}

impl RoutingPlan {
    /// Total number of token-to-expert assignments across all active batches.
    pub fn total_assignments(&self) -> usize {
        self.active_batches
            .iter()
            .map(|b| b.token_indices.len())
            .sum()
    }

    /// Number of unique experts receiving at least one token in this layer.
    pub fn active_expert_count(&self) -> usize {
        self.active_batches.len()
    }

    /// Number of unused experts completely skipped in this layer.
    pub fn skipped_expert_count(&self) -> usize {
        self.expert_count.saturating_sub(self.active_batches.len())
    }

    /// Estimated heap memory footprint (in bytes) of this routing plan.
    pub fn buffer_bytes(&self) -> u64 {
        let mut bytes = 0usize;
        bytes = bytes
            .saturating_add(self.selected_experts.capacity() * std::mem::size_of::<Vec<usize>>());
        for v in &self.selected_experts {
            bytes = bytes.saturating_add(v.capacity() * std::mem::size_of::<usize>());
        }
        bytes = bytes
            .saturating_add(self.selected_weights.capacity() * std::mem::size_of::<Vec<f32>>());
        for v in &self.selected_weights {
            bytes = bytes.saturating_add(v.capacity() * std::mem::size_of::<f32>());
        }
        bytes = bytes.saturating_add(self.weight_sums.capacity() * std::mem::size_of::<f32>());
        bytes = bytes
            .saturating_add(self.expert_token_counts.capacity() * std::mem::size_of::<usize>());
        bytes = bytes
            .saturating_add(self.active_batches.capacity() * std::mem::size_of::<ExpertBatch>());
        for b in &self.active_batches {
            bytes = bytes.saturating_add(b.token_indices.capacity() * std::mem::size_of::<usize>());
            bytes = bytes.saturating_add(b.weights.capacity() * std::mem::size_of::<f32>());
            bytes = bytes.saturating_add(b.slot_indices.capacity() * std::mem::size_of::<usize>());
        }
        bytes as u64
    }
}

/// Optional full diagnostic trace for one MoE layer invocation (only constructed
/// when a caller supplies an explicit routing observer).
#[derive(Debug, Clone)]
pub struct LayerRoutingTrace {
    pub layer_index: usize,
    pub num_tokens: usize,
    pub expert_count: usize,
    pub experts_per_token: usize,
    /// Flattened `[num_tokens, expert_count]` raw FP32 router logits.
    pub router_logits: Vec<f32>,
    /// Flattened `[num_tokens, expert_count]` post-softmax FP32 probabilities.
    pub routing_probs: Vec<f32>,
    /// `[num_tokens][experts_per_token]` selected expert IDs.
    pub selected_experts: Vec<Vec<usize>>,
    /// `[num_tokens][experts_per_token]` final normalized routing weights.
    pub selected_weights: Vec<Vec<f32>>,
    /// `[num_tokens]` sum of selected routing weights per token.
    pub weight_sums: Vec<f32>,
    /// `[expert_count]` token count routed to each expert.
    pub expert_token_counts: Vec<usize>,
}

/// Compute a deterministic MoE [`RoutingPlan`] (and optional full probability
/// matrix for diagnostics) from flattened `[num_tokens, expert_count]` FP32
/// router logits.
///
/// Tie-breaking policy: exact floating-point probability ties select the
/// smaller `expert_id` deterministically across all platforms and thread counts.
/// Non-finite (`NaN`/`Inf`) router logits fail explicitly.
pub fn compute_routing_plan(
    router_logits: &[f32],
    num_tokens: usize,
    moe: &MoeConfig,
    capture_probs: bool,
) -> Result<(RoutingPlan, Option<Vec<f32>>)> {
    let expert_count = moe.expert_count;
    let top_k = moe.experts_per_token;
    if num_tokens == 0 {
        return Err(ModelError::InvalidInput(
            "MoE router requires at least one token".into(),
        ));
    }
    if expert_count == 0 || top_k == 0 || top_k > expert_count {
        return Err(ModelError::InvalidModel(format!(
            "invalid MoE routing configuration: expert_count={expert_count}, experts_per_token={top_k}"
        )));
    }
    let expected_len = num_tokens
        .checked_mul(expert_count)
        .ok_or_else(|| ModelError::InvalidModel("router logits length overflow".into()))?;
    if router_logits.len() != expected_len {
        return Err(BackendError::ShapeMismatch {
            op: "moe_router",
            message: format!(
                "expected {expected_len} router logits ([{num_tokens}, {expert_count}]), got {}",
                router_logits.len()
            ),
        }
        .into());
    }

    // Validate routing mode explicitly (defense in depth).
    match (moe.routing.function, moe.routing.selection) {
        (RouterScoreFunction::Softmax, TopKSelectionOrder::AfterScoring) => {}
    }

    let mut all_probs = if capture_probs {
        Some(Vec::with_capacity(expected_len))
    } else {
        None
    };
    let mut selected_experts = Vec::with_capacity(num_tokens);
    let mut selected_weights = Vec::with_capacity(num_tokens);
    let mut weight_sums = Vec::with_capacity(num_tokens);
    let mut expert_token_counts = vec![0usize; expert_count];

    // Bounded temporary per-token workspace (reused across all tokens).
    let mut token_probs = vec![0.0f32; expert_count];
    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(expert_count);

    // Pre-allocate grouping buckets only when needed (populated in ascending token order).
    let mut group_tokens: Vec<Vec<usize>> = (0..expert_count).map(|_| Vec::new()).collect();
    let mut group_weights: Vec<Vec<f32>> = (0..expert_count).map(|_| Vec::new()).collect();
    let mut group_slots: Vec<Vec<usize>> = (0..expert_count).map(|_| Vec::new()).collect();

    for tok in 0..num_tokens {
        let row = &router_logits[tok * expert_count..(tok + 1) * expert_count];
        let mut max_val = f32::NEG_INFINITY;
        for (e, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(BackendError::Execution {
                    op: "moe_router",
                    message: format!("non-finite router logit ({v}) for token {tok}, expert {e}"),
                }
                .into());
            }
            if v > max_val {
                max_val = v;
            }
        }

        // Numerically stable FP32 softmax across all experts.
        let mut sum_exp = 0.0f32;
        for (dst, &logit) in token_probs.iter_mut().zip(row.iter()) {
            let ex = (logit - max_val).exp();
            *dst = ex;
            sum_exp += ex;
        }
        if !sum_exp.is_finite() || sum_exp <= 0.0 {
            return Err(BackendError::Execution {
                op: "moe_router",
                message: format!(
                    "router softmax denominator ({sum_exp}) is non-positive or non-finite for token {tok}"
                ),
            }
            .into());
        }
        let inv_sum = 1.0f32 / sum_exp;
        for p in &mut token_probs {
            *p *= inv_sum;
        }
        if let Some(ref mut captured) = all_probs {
            captured.extend_from_slice(&token_probs);
        }

        // Deterministic top-k selection: probability DESC, expert_id ASC tie-break.
        scored.clear();
        for (e, &p) in token_probs.iter().enumerate() {
            scored.push((e, p));
        }
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut tok_exps = Vec::with_capacity(top_k);
        let mut tok_weights = Vec::with_capacity(top_k);
        let mut raw_topk_sum = 0.0f32;
        for &(expert_id, prob) in scored.iter().take(top_k) {
            if expert_id >= expert_count {
                return Err(BackendError::Execution {
                    op: "moe_router",
                    message: format!(
                        "selected expert index {expert_id} out of range 0..{expert_count}"
                    ),
                }
                .into());
            }
            tok_exps.push(expert_id);
            tok_weights.push(prob);
            raw_topk_sum += prob;
        }

        if moe.routing.normalize_topk_weights {
            if !raw_topk_sum.is_finite() || raw_topk_sum <= 0.0 {
                return Err(BackendError::Execution {
                    op: "moe_router",
                    message: format!(
                        "selected top-k routing weight sum ({raw_topk_sum}) is non-positive or non-finite for token {tok}"
                    ),
                }
                .into());
            }
            for w in &mut tok_weights {
                *w /= raw_topk_sum;
            }
        }
        if moe.routing.scale != 1.0 {
            for w in &mut tok_weights {
                *w *= moe.routing.scale;
                if !w.is_finite() {
                    return Err(BackendError::Execution {
                        op: "moe_router",
                        message: format!("scaled routing weight overflowed for token {tok}"),
                    }
                    .into());
                }
            }
        }

        let mut final_sum = 0.0f32;
        for (slot, (&expert_id, &w)) in tok_exps.iter().zip(tok_weights.iter()).enumerate() {
            final_sum += w;
            expert_token_counts[expert_id] += 1;
            group_tokens[expert_id].push(tok);
            group_weights[expert_id].push(w);
            group_slots[expert_id].push(slot);
        }

        selected_experts.push(tok_exps);
        selected_weights.push(tok_weights);
        weight_sums.push(final_sum);
    }

    let mut active_batches = Vec::new();
    for expert_id in 0..expert_count {
        if !group_tokens[expert_id].is_empty() {
            active_batches.push(ExpertBatch {
                expert_id,
                token_indices: std::mem::take(&mut group_tokens[expert_id]),
                weights: std::mem::take(&mut group_weights[expert_id]),
                slot_indices: std::mem::take(&mut group_slots[expert_id]),
            });
        }
    }

    let plan = RoutingPlan {
        num_tokens,
        expert_count,
        experts_per_token: top_k,
        selected_experts,
        selected_weights,
        weight_sums,
        expert_token_counts,
        active_batches,
    };
    Ok((plan, all_probs))
}

/// Cumulative observable counters and timing breakdown proving sparse MoE
/// execution and bounding routing/dispatch/accumulation memory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MoeExecutionStats {
    pub layer_count: usize,
    pub expert_count: usize,
    pub experts_per_token: usize,
    pub moe_layer_invocations: u64,
    pub tokens_routed: u64,
    pub total_expert_assignments: u64,
    pub expert_ffns_executed: u64,
    pub unused_experts_skipped: u64,
    pub expert_param_bytes_processed: u64,
    pub router_projection_ns: u64,
    pub topk_selection_ns: u64,
    pub token_dispatch_ns: u64,
    pub expert_compute_ns: u64,
    pub expert_aggregation_ns: u64,
    pub peak_routing_buffer_bytes: u64,
    pub peak_gather_scatter_buffer_bytes: u64,
    pub peak_expert_accum_buffer_bytes: u64,
    /// Per-layer count of how many times each expert FFN executed (`[layer][expert]`).
    pub layer_expert_executions: Vec<Vec<u64>>,
    /// Per-layer count of how many token assignments each expert processed (`[layer][expert]`).
    pub layer_expert_tokens: Vec<Vec<u64>>,
}

impl MoeExecutionStats {
    pub fn new(layer_count: usize, expert_count: usize, experts_per_token: usize) -> Self {
        Self {
            layer_count,
            expert_count,
            experts_per_token,
            layer_expert_executions: vec![vec![0u64; expert_count]; layer_count],
            layer_expert_tokens: vec![vec![0u64; expert_count]; layer_count],
            ..Self::default()
        }
    }
}

/// Thread-safe accumulator owned by MoE `DecoderModel` instances (absent on dense models).
#[derive(Debug)]
pub(crate) struct MoeExecutionTracker {
    state: Mutex<MoeExecutionStats>,
}

impl MoeExecutionTracker {
    pub(crate) fn new(layer_count: usize, expert_count: usize, experts_per_token: usize) -> Self {
        Self {
            state: Mutex::new(MoeExecutionStats::new(
                layer_count,
                expert_count,
                experts_per_token,
            )),
        }
    }

    pub(crate) fn snapshot(&self) -> MoeExecutionStats {
        self.state.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub(crate) fn reset(&self) {
        if let Ok(mut g) = self.state.lock() {
            let (l, e, k) = (g.layer_count, g.expert_count, g.experts_per_token);
            *g = MoeExecutionStats::new(l, e, k);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_layer(
        &self,
        layer_idx: usize,
        plan: &RoutingPlan,
        expert_param_bytes: u64,
        router_projection_ns: u64,
        topk_selection_ns: u64,
        token_dispatch_ns: u64,
        expert_compute_ns: u64,
        expert_aggregation_ns: u64,
        routing_buffer_bytes: u64,
        gather_scatter_buffer_bytes: u64,
        expert_accum_buffer_bytes: u64,
    ) {
        if let Ok(mut g) = self.state.lock() {
            g.moe_layer_invocations = g.moe_layer_invocations.saturating_add(1);
            g.tokens_routed = g.tokens_routed.saturating_add(plan.num_tokens as u64);
            g.total_expert_assignments = g
                .total_expert_assignments
                .saturating_add(plan.total_assignments() as u64);
            g.expert_ffns_executed = g
                .expert_ffns_executed
                .saturating_add(plan.active_expert_count() as u64);
            g.unused_experts_skipped = g
                .unused_experts_skipped
                .saturating_add(plan.skipped_expert_count() as u64);
            g.expert_param_bytes_processed = g
                .expert_param_bytes_processed
                .saturating_add(expert_param_bytes);
            g.router_projection_ns = g.router_projection_ns.saturating_add(router_projection_ns);
            g.topk_selection_ns = g.topk_selection_ns.saturating_add(topk_selection_ns);
            g.token_dispatch_ns = g.token_dispatch_ns.saturating_add(token_dispatch_ns);
            g.expert_compute_ns = g.expert_compute_ns.saturating_add(expert_compute_ns);
            g.expert_aggregation_ns = g
                .expert_aggregation_ns
                .saturating_add(expert_aggregation_ns);
            g.peak_routing_buffer_bytes = g.peak_routing_buffer_bytes.max(routing_buffer_bytes);
            g.peak_gather_scatter_buffer_bytes = g
                .peak_gather_scatter_buffer_bytes
                .max(gather_scatter_buffer_bytes);
            g.peak_expert_accum_buffer_bytes = g
                .peak_expert_accum_buffer_bytes
                .max(expert_accum_buffer_bytes);
            let stats = &mut *g;
            if let (Some(exec_row), Some(tok_row)) = (
                stats.layer_expert_executions.get_mut(layer_idx),
                stats.layer_expert_tokens.get_mut(layer_idx),
            ) {
                for batch in &plan.active_batches {
                    if let Some(cell) = exec_row.get_mut(batch.expert_id) {
                        *cell = cell.saturating_add(1);
                    }
                    if let Some(cell) = tok_row.get_mut(batch.expert_id) {
                        *cell = cell.saturating_add(batch.token_indices.len() as u64);
                    }
                }
            }
        }
    }
}
