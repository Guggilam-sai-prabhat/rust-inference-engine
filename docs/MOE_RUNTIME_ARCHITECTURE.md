# Native Mixture of Experts (MoE) Runtime Architecture

**Status:** Implemented in Runtime Milestone 5D.3 and cross-family qualified in Runtime Milestone 5D.4 (`org.rif.dhir_moe` rev 1 and `org.rif.olmoe` rev 1)
**Scope:** `engine-format` (`runtime.rs`, `checkpoint/architecture.rs`, `checkpoint/gguf.rs`, `checkpoint/gguf/dhirmoe.rs`, `checkpoint/gguf/mapping.rs`), `engine-backend` (`zeros`, `gather_rows`, `scatter_add_weighted_rows`), `engine-backend-cpu` (row gather/scatter & pooled zeroed tensors), `engine-models` (`config.rs`, `moe.rs`, `decoder.rs`, `residency/`), and `engine-cli`.
**Invariants preserved unchanged:** RIF 1.1 binary framing (`RIF_FORMAT_SPEC_v1.1.md`), golden RIF fixtures, dense architecture profiles (`org.rif.llama` rev 1/2, `org.rif.dhir` rev 1), canonical dense & 10 packed block encodings, FP32 activations, FP32 head-major KV cache, independent scalar reference execution, zero new external dependencies, zero new `unsafe` code.

---

## 1. Dense vs Sparse Transformer Execution

Dense causal decoder models (`LlamaV1`, `LlamaV2`, `DhirV1`) evaluate a single gated SwiGLU feed-forward network (`layers.L.ffn.{gate,up,down}.weight`) on every token in every layer. Sparse Mixture of Experts (MoE) decoder models replace the monolithic FFN with a learned router (`layers.L.moe.router.weight`) and $E$ independent expert FFNs (`layers.L.moe.experts.{0..E-1}.{gate,up,down}.weight`), executing only the $k \le E$ experts selected per token while skipping the remaining $E - k$ experts completely.

To guarantee zero performance regression on existing dense models:

- `DecoderConfig::ffn` separates `FeedForwardConfig::Dense { intermediate_size }` from `FeedForwardConfig::Moe(MoeConfig)`.
- `DecoderLayerFfn` and `LayerFfnOwners` branch cleanly once per layer (`Dense` vs `Moe`), keeping the dense execution hot path untouched with no router checks, no routing-buffer allocations, and no MoE telemetry lock overhead (`DecoderModel::moe_tracker == None` on dense models).
- Attention, normalization, split-half RoPE, Q/K per-head RMSNorm, KV cache transactions, vocabulary projection, tokenizer, and sampler remain 100% shared across dense and sparse architectures.

---

## 2. Generic MoE Configuration & Architecture-Specific Routing Profiles

MoE configuration is factored cleanly into reusable model-independent semantics (`models/src/config.rs`):

```text
DecoderConfig
 ├── vocab_size, hidden_size, layer_count, max_position_embeddings
 ├── query_heads, kv_heads, head_dim, qk_norm, rope_theta, rms_norm_eps, tied_embeddings
 └── ffn: FeedForwardConfig
      ├── Dense { intermediate_size }
      └── Moe(MoeConfig)
           ├── expert_count: usize
           ├── experts_per_token: usize
           ├── expert_intermediate_size: usize
           ├── routing: RoutingConfig
           │    ├── function: RouterScoreFunction (Softmax)
           │    ├── selection: TopKSelectionOrder (AfterScoring)
           │    ├── normalize_topk_weights: bool
           │    ├── scale: f32
           │    └── bias: bool (false only until bias-bearing profile is qualified)
           ├── expert_activation: silu (gated SwiGLU, bias = false)
           └── shared_experts: None (rejected explicitly if present)
```

No hard-coded model dimensions, expert counts, top-k values, hidden sizes, layer counts, or weight encodings exist anywhere in the routing, grouping, execution, or residency code.

### Qualified MoE Profiles

#### Profile 1: `org.rif.dhir_moe` (configuration revision 1)

- **RIF architecture pair**: `("org.rif.dhir_moe", 1)` (`Profile::DhirMoeV1`), preserving RIF 1.1 container framing without introducing RIF 1.2.
- **Semantics**: Per-head `[head_dim]` Q/K RMSNorm before split-half RoPE, `normalize_topk_weights = true`, bias-free GQA and SwiGLU experts, qualified on `Dhir-5B-A1.7B` (`28` layers, `E = 12, k = 2`, `BF16`, `Q8_0`, `Q4_K_M`).

#### Profile 2: `org.rif.olmoe` (configuration revision 1, Runtime 5D.4)

- **RIF architecture pair**: `("org.rif.olmoe", 1)` (`Profile::OlmoeV1`), reusing the exact same `MoeConfig`, `RoutingConfig`, `compute_routing_plan`, expert-grouped prefill, selective residency, and expert-aware cache infrastructure.
- **Semantics**: Full-projection `[q_width]` / `[kv_width]` Q/K RMSNorm applied **before** head reshape and split-half RoPE (`QkNormKind::FullProjectionRmsBeforeRope`), softmax-then-top-k routing with unnormalized selected weights (`normalize_topk_weights = false` default, or `true` when configured), padded embedding vocabularies permitted, `clip_qkv` rejected fail-closed.
- **Real-model qualification**: Qualified on `allenai/OLMoE-1B-7B-0125-Instruct-GGUF` (`Q4_K_M`, `16` layers, `E = 64, k = 8`, `3,219` canonical RIF 1.1 tensors with `3,072` independent expert owners): `100.0%` (`112/112`) router agreement across all 16 layers in both Scalar and SIMD 4T vs independent pure-NumPy reference (`max_weight_err = 3.58e-7`, `max_abs_logit_err = 1.43e-5`).

- **Admission validation** (`DecoderConfig::from_index` and `DecoderPreflight`):
  - `expert_count >= 1`, `1 <= experts_per_token <= expert_count`, `expert_intermediate_size >= 1`.
  - Router projection shape `[expert_count, hidden_size]` (`WeightOp::LinearProjection`).
  - Expert `gate`/`up` shapes `[expert_intermediate_size, hidden_size]` and `down` shape `[hidden_size, expert_intermediate_size]` for every layer `0..layer_count` and every expert `0..expert_count`.
  - Routing mode strictly allowlisted (`layer_placement = "all_layers"`, `function = "softmax"`, `selection = "top_k_after_scoring"`, `router_bias = false`, finite `scale > 0.0`), `expert_mlp = { kind: "gated", activation: "silu", bias: false }`, and `shared_experts = null`.
  - Unknown or unsupported MoE features (shared experts, router bias, sigmoid/noisy routing, pre-softmax top-k, heterogeneous dense+MoE layer schedules, auxiliary load-balancing bias) fail closed at conversion and preflight rather than silently falling back to dense execution.

---

## 3. Canonical Expert Tensor Layout & Independent Addressability

Every MoE layer uses canonical, independently addressable RIF 1.1 tensor owners:

```text
# Shared layer weights (acquired before routing)
layers.{L}.attention_norm.weight       [hidden_size]
layers.{L}.attention.query.weight      [query_heads * head_dim, hidden_size]
layers.{L}.attention.key.weight        [kv_heads * head_dim, hidden_size]
layers.{L}.attention.value.weight      [kv_heads * head_dim, hidden_size]
layers.{L}.attention.query_norm.weight [head_dim]
layers.{L}.attention.key_norm.weight   [head_dim]
layers.{L}.attention.output.weight     [hidden_size, query_heads * head_dim]
layers.{L}.ffn_norm.weight             [hidden_size]
layers.{L}.moe.router.weight           [expert_count, hidden_size]

# Independently addressable per-expert weights (acquired ONLY when selected)
layers.{L}.moe.experts.{E}.gate.weight [expert_intermediate_size, hidden_size]
layers.{L}.moe.experts.{E}.up.weight   [expert_intermediate_size, hidden_size]
layers.{L}.moe.experts.{E}.down.weight [hidden_size, expert_intermediate_size]
```

**Design rationale:** Storing each expert matrix as its own canonical RIF 1.1 owner (rather than a rank-3 stacked tensor with ad-hoc runtime offsets):
1. Keeps RIF 1.1 container framing and alias rules completely unchanged.
2. Unifies Safetensors and GGUF checkpoints into the exact same canonical tensor inventory (e.g., `1,263` canonical tensors for a 28-layer, 12-expert model).
3. Allows `WeightResidencyManager` to acquire, cache, prefetch, and evict individual experts (`[gate, up, down]`) by canonical owner ID without reading or retaining any unselected expert in the same layer, and without duplicating a single weight byte.
4. Supports arbitrary mixed per-tensor dense (`F32`/`F16`/`BF16`) and packed block (`Q4_0`..`Q6_K`) encodings across shared layers, routers, and individual expert projections.

---

## 4. Native Checkpoint Import & Independent Verification

### 4.1 Safetensors Import (`dhir_moe`)

`engine-format/src/checkpoint/architecture.rs` admits Hugging Face `model_type = "dhir_moe"` / `architectures = ["DhirMoeForCausalLM"]` across single-file and sharded checkpoints:
- Maps `model.layers.{L}.mlp.gate.weight` → `layers.{L}.moe.router.weight` and `model.layers.{L}.mlp.experts.{E}.{gate,up,down}_proj.weight` → `layers.{L}.moe.experts.{E}.{gate,up,down}.weight`.
- Preserves original `BF16`/`F16`/`F32` payload bytes verbatim via streaming bounded-memory copy, with checked offsets, exact staged readback verification, atomic no-clobber publication, and deterministic output.
- Rejects missing experts, duplicate expert IDs, wrong shapes, unexpected inference-relevant tensors, shared experts, router bias, `decoder_sparse_step != 1`, non-empty `mlp_only_layers`, and unsupported activations or routing semantics.

### 4.2 GGUF v3 Import (`dhirmoe`) & Lossless Stacked Expert Slicing

Official `dhirmoe` GGUF checkpoints store experts as rank-3 stacked tensors `blk.{L}.ffn_{gate,up,down}_exps.weight` with GGUF dimensions `[in, out, expert_count]` (reversed canonical row-major shape `[expert_count, out, in]`, outermost physical dimension = `expert_index`):

- `engine-format/src/checkpoint/gguf/dhirmoe.rs` validates all `dhirmoe.*` metadata (`expert_count`, `expert_used_count`, `expert_feed_forward_length`, attention, RoPE, normalization, tokenizer) against a strict allowlist.
- For each stacked tensor `[E, rows, cols]`, computes checked `slice_bytes = encoding.payload_len(dtype, &[rows, cols])`, asserts `slice_bytes * E == tensor.len` (guaranteeing complete packed blocks per row and exact expert stride), and emits `E` independent RIF owners via `Transform::ExpertSlice { expert_index, expert_count, slice_bytes }` with **zero dequantization, zero requantization, and zero payload duplication**.
- **Independent verifier (`engine-format/src/checkpoint/gguf.rs`, `readback.rs`)**: Independently parses canonical expert names to re-derive `Transform::ExpertSlice` without trusting the writer's plan, verifies every byte of every slice via streaming readback, and runs `verify_stacked_coverage` to prove that all `E` slices cover 100% of every stacked source payload with zero overlap and zero omitted bytes.

---

## 5. Router Semantics, Top-k Selection & Determinism

Implemented in [`models/src/moe.rs`](../models/src/moe.rs) (`compute_routing_plan`):

1. **Router projection**: Computes `router_logits = linear(ffn_norm(x), router_weight)` (`[seq_len, expert_count]`, FP32 output, supporting dense or packed router weights).
2. **Finite score enforcement**: Any `NaN` or `±Inf` router logit fails explicitly with `BackendError::Execution`.
3. **Numerically stable softmax**: Subtracts per-token maximum `max_val` before computing `exp(logit - max_val)` and dividing by `sum_exp` in FP32 across all `expert_count` experts.
4. **Deterministic top-k selection**: Sorts `(expert_id, prob)` by `(prob DESC, expert_id ASC)` using `f32::total_cmp`. Exact floating-point probability ties deterministically choose the smaller `expert_id` across all platforms and thread counts.
5. **Selected-weight normalization & scaling**: When `normalize_topk_weights == true`, divides each selected expert weight by the sum of the selected top-k probabilities (`raw_topk_sum > 0`, finite check); applies `routing.scale` when non-unit.
6. **Bounded workspace & opt-in diagnostics**: Reuses small `O(expert_count)` scratch buffers across tokens. Full probability and logit traces (`LayerRoutingTrace`) are constructed **only** when a caller attaches an explicit routing observer.

---

## 6. Expert Grouping, Sparse Prefill, Incremental Decode & Aggregation

### 6.1 Hardware-Neutral Backend Primitives

`engine-backend` adds three minimal, model-agnostic primitives (preserving default fallbacks so existing/future backends remain clean and CPU-agnostic):

- `Backend::zeros(&self, shape: Vec<usize>) -> Result<Self::Tensor>`
- `Backend::gather_rows(&self, input: &Self::Tensor, row_indices: &[usize]) -> Result<Self::Tensor>` (zero-copy `Arc` clone fast-path on `CpuBackend` when `row_indices == [0]` and `rows == 1`!)
- `Backend::scatter_add_weighted_rows(&self, dst: &mut Self::Tensor, src: &Self::Tensor, row_indices: &[usize], weights: &[f32]) -> Result<()>` (in-place mutation via `Arc::get_mut` when uniquely owned!)

### 6.2 Expert-Grouped Prefill (`seq_len > 1`)

`compute_routing_plan` builds `active_batches: Vec<ExpertBatch>` containing **only experts with at least one assigned token**, ordered strictly in **ascending `expert_id` order** (`0..expert_count`) with each batch's `token_indices` in strictly ascending order:

```text
ffn_norm [seq_len, H]
   │
   ▼
router_logits [seq_len, E] ──▶ compute_routing_plan ──▶ active_batches (ascending expert_id)
                                                             │
      ┌──────────────────────────────────────────────────────┘
      ▼  for each active ExpertBatch (unused experts skipped completely)
gather_rows(ffn_norm, batch.token_indices)   [n_e, H]
   │
   ▼
linear_grouped([gate, up]) -> swiglu -> linear(down)   [n_e, H]
   │
   ▼
scatter_add_weighted_rows(&mut moe_accum, exp_out, batch.token_indices, batch.weights)
      │
      ▼
hidden = hidden + moe_accum
```

- Supports `0` tokens (expert skipped), `1` token, uneven batch sizes, all tokens selecting the same experts, and all `E` experts active across a prompt without dropping any tokens (no training capacity factor).
- Total routed assignments always equal `seq_len × experts_per_token`.
- Reuses the existing AVX2/NEON tiled `matmul` and grouped `Gate/Up` kernels automatically on every active expert's contiguous gathered rows.

### 6.3 Incremental Single-Token Decode (`seq_len == 1`)

- Exactly `experts_per_token` active experts execute per layer; all `expert_count - experts_per_token` unselected experts are skipped completely and never acquired from storage.
- **Resident & cached-hit decode optimization**: Because all selected experts share the identical `[1, hidden_size]` input vector, `DecoderModel` dispatches all selected experts' `Gate` and `Up` projections (`2 × k` projections) in a **single** `Backend::linear_grouped` call when all selected experts are resident (resident mode or all-hit residency cache), halving thread-pool synchronization barriers while remaining bit-exact with sequential per-expert execution.
- **Streaming / cache-miss decode**: Executes selected experts sequentially in ascending `expert_id` order while overlapping background prefetch of the next known selected expert (`batch_pos + 1`) — and prefetching the next layer's shared attention + router stage during the final active expert.

### 6.4 Deterministic Output Aggregation

Because `active_batches` are always iterated in strictly ascending `expert_id` order (matching official `modeling_dhir_moe.py`'s `torch.greater(...).nonzero()` iteration) and each `scatter_add_weighted_rows` accumulates one active expert's rows before advancing to the next expert, there are **zero concurrent racy writes** to the same token row. Accumulation order is identical across:
- `1, 2, 4, 8` worker threads (bit-exact across thread counts),
- `Resident`, `Streaming`, and `Hybrid` residency policies,
- `FullLayer` and tight-budget `OperatorGroup` streaming fallbacks,
- Per-token reference execution and expert-grouped prefill (modulo matmul vs matvec accumulation order when `n_e > 1`).

---

## 7. Selective Expert Weight Residency, Caching & Memory Budgeting

MoE integrates directly into `WeightResidencyManager<B>` (`models/src/residency/`):

1. **Stage-split layer acquisition**: For MoE layers, `LayerRoleOwners::stage_entry_owners()` contains **only** shared attention + norms + router weights (`shared_and_router_owners`), never expert weights. After computing router logits, the foreground thread **drops the shared lease before acquiring experts**, allowing tight budgets to reuse non-pinned attention capacity for selected experts.
2. **Selected-expert-only loading**: Only experts present in `RoutingPlan::active_batches` are ever passed to `acquire_owners` / `acquire_owner`. Unselected experts incur zero acquisitions and zero storage reads.
3. **Prefill & tight-budget sequential fallback**: Even when a long prompt routes tokens to all `E` experts in a layer, experts execute one batch at a time (releasing each expert's lease before acquiring the next), so peak active expert residency is bounded by a **single expert** (or a single matrix in `OperatorGroup` fallback: `[gate, up, down]` → `[gate, up]` + `down` → `gate` / `up` / `down`).
4. **Residency & cache policies**:
   - **`Resident`**: Loads all unique model weights when permitted by budget (fastest CPU path; cross-expert grouped decode).
   - **`Streaming`**: Streams shared attention+router, drops lease, streams selected experts one by one with zero retained cache.
   - **`Hybrid::StablePinned`**: Pins norms, routers, output head, shared attention stages, then leading experts in deterministic order up to budget.
   - **`Hybrid::Lru`**: Dynamic LRU cache across all released owners up to budget.
   - **`Hybrid::ExpertAware`**: Deterministically partitions the budget — pinning unconditionally reused shared weights (norms, routers, output head, and shared attention layers) while reserving dedicated headroom (at least `max(25% of budget, 2 × top-k experts)`) as a dynamic LRU cache exclusively for routed experts. Non-pinned shared attention layers release immediately instead of polluting the expert LRU cache.
   - **Empirical cache robustness across diverse workloads (Runtime 5D.4)**: A `100%` expert cache hit rate is workload-specific (observed only when the active expert working set fits inside the dynamic expert cache, such as repeated prompts on `Dhir-5B` at `2 GiB`), not a general guarantee. Across 8 diverse prompt categories (repeated, topic-shift, multilingual, source code, math, long-form, short chat) at `2 GiB`: `Dhir-5B` (`E=12, k=2`) achieves `94.08%` aggregate hit rate (`65.75%` on source-code prefill, `29.3%` fewer total storage reads than generic `LRU`), while `OLMoE-1B-7B` (`E=64, k=8`, `3.79 GiB` expert payload exceeding the `2 GiB` cache) achieves `56.78%` aggregate (`64.1%–88.5%` decode, `68.8%` fewer storage reads than streaming).
5. **Known-only prefetching**: Prefetches only known upcoming work — shared attention + router of layer `L + 1`, and known selected expert `batch_pos + 1` after layer `L`'s router has already decided. Speculative loading of unselected experts is never performed.
6. **Separated memory & sparse telemetry**:
   - `ResidencyStats` separates `shared_model_weight_bytes`, `router_weight_bytes`, `total_expert_weight_bytes`, `currently_resident_expert_bytes`, `actively_leased_expert_bytes`, `prefetched_expert_bytes`, `evictable_expert_cache_bytes`, `peak_resident_expert_bytes`, `expert_cache_hits/misses` (count and byte-weighted), `expert_evictions`, `expert_storage_bytes_read`, `expert_acquisition_ns`, and `expert_prefetch_wait_ns`.
   - `MoeExecutionStats` tracks `moe_layer_invocations`, `tokens_routed`, `total_expert_assignments`, `expert_ffns_executed`, `unused_experts_skipped`, `expert_param_bytes_processed`, per-stage timings (`router_projection`, `topk_selection`, `token_dispatch`, `expert_compute`, `expert_aggregation`), peak routing/gather-scatter/accumulation buffer bytes, and per-layer per-expert execution & token histograms.

---

## 8. KV Cache Integration & Error Handling

- Attention runs with the existing FP32 head-major KV cache and tiled online softmax before the MoE router executes.
- Any failure occurring **after** attention has appended keys/values (e.g., non-finite router logits, expert I/O error, expert budget exhaustion, allocation failure, or prefetch failure) cancels pending prefetch jobs, drops all active weight leases/reservations via RAII, and **atomically rolls back the entire active KV cache transaction** across all layers.
- Recoverable transient errors leave the KV cache cleanly reusable for retries; fatal storage integrity failures permanently invalidate the residency session.

---

## 9. Future Extension Points

### 9.1 Future MoE Architecture Profiles

Because `RoutingConfig`, `MoeConfig`, `RoutingPlan`, and `ExpertBatch` are separated from `Profile::DhirMoeV1`, future milestones can add new qualified profiles cleanly without restructuring execution:
- **Shared experts** (e.g., DeepSeek / Qwen MoE): Add an optional `SharedExpertConfig` and canonical `layers.{L}.moe.shared_expert.*` owners executed alongside `active_batches` and accounted separately from routed expert sparsity.
- **Alternative routing semantics**: Add sigmoid scoring, pre-softmax top-k, router biases, or group-limited top-k as explicit enum variants admitted only for profiles that qualify them.
- **Hybrid dense + MoE layer schedules**: Per-layer `LayerFfnOwners` and `DecoderLayerFfn` enums already support mixing `Dense` and `Moe` layers within a single model!

### 9.2 Future Vulkan GPU Backend Integration

The MoE runtime never references CPU weights, SIMD tiers, or thread pools:
- A future `VulkanBackend` implements `zeros`, `gather_rows`, `scatter_add_weighted_rows`, `linear`, `linear_grouped`, and `swiglu` over GPU buffers.
- `WeightResidencyManager<VulkanBackend>` can reuse the exact same selective per-expert owner graph and LRU expert caching policy to manage VRAM expert residency and host-to-device staging asynchronously.
