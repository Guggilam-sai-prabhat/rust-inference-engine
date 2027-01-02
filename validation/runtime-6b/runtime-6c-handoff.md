# Runtime Milestone 6C Handoff — Native Dense Vulkan Attention, GPU KV Cache & Full Dense Model Execution

**From:** Runtime Milestone 6B (Native Dense Vulkan Tensor Operators — Qualified on NVIDIA GTX 1650 Ti & Intel UHD Graphics)  
**To:** Runtime Milestone 6C (Native Dense Vulkan End-to-End Transformer Execution)

---

## 1. Ready-to-Use Dense Operators for `DecoderModel<VkBackend>`

Runtime 6B delivers **every non-attention dense operator** required by `engine_models::DecoderModel` directly behind the existing hardware-neutral `Backend` trait, with zero changes required to `DecoderModel`'s dense layer orchestration:

- `upload_dense_weight` / `upload_shared_weight` (`F32`/`F16`/`BF16`, canonical storage preserved, tied `token_embedding.weight` / `output.weight` `Arc`-shared)
- `embedding_lookup` -> `rms_norm` (1D/2D hidden, 3D per-head Dhir QK-norm, 2D full-projection OLMoE QK-norm)
- `linear_grouped` (Q/K/V with Qwen2-style optional mixed biases, Gate/Up without extra barriers)
- `reshape` (metadata-only zero-alloc) -> `rope_split_half` (portable `<= 1.34e-7` accuracy up to 131K+ context)
- `swiglu` -> `linear` / `linear_exact` -> `add` (residual) -> `slice_last_row` (zero-copy aligned view) -> `tensor_to_f32_vec` (single final logits readback)

No Vulkan foundation rewrite is needed in Runtime 6C.

---

## 2. Required Native GPU Causal GQA Implementation (`causal_gqa` & `cached_causal_gqa`)

Implement portable Vulkan 1.2 FP32 compute shaders in `backend-vk/shaders/`:
1. **Decode attention kernel (`seq_q == 1`, `kv_len >= 1`)**:
   - Parallelize over `(q_head, kv_tiles)` with online softmax (`max`, `sum_exp`, weighted `V` accumulator in FP32) — matching `CpuBackend`'s exact GQA head mapping (`kv_head = q_head / (num_q_heads / num_kv_heads)`) and `scale = 1 / sqrt(head_dim)`.
   - Must avoid materializing `[num_q_heads, kv_len]` score tensors in global VRAM so long contexts stay strictly memory-bounded.
2. **Prefill / uncached causal GQA kernel (`seq_q > 1`)**:
   - Enforce strict causal masking `k_pos <= start_pos + q_pos` (and reject `k_pos > ...` cleanly; zero NaN on `-Inf` masked lanes).
   - Use tiled online softmax (`BC` block over keys/values in shared memory within Intel's `32 KiB` limit) for bounded memory and numerical stability.
3. **Validation parity**: Reproduce all shape/head-divisibility/scale/NaN checks of `CpuReferenceBackend::{causal_gqa, cached_causal_gqa}`.

---

## 3. Required Basic GPU KV Cache Implementation (`VkKvCache`)

Replace the placeholder `VkKvCache` in `backend-vk/src/backend.rs` with device-local GPU storage private to `engine-backend-vk`:
- **Storage layout**: Head-major contiguous FP32 per layer `[layer][kv_head, capacity_tokens, head_dim]` (coalesced along `head_dim` for GPU attention reads; private behind `Backend::KvCache` so `engine-models` stays layout-agnostic).
- **Budget enforcement**: Strictly enforce `min(KvCacheConfig::max_memory_bytes, ExecutionCapabilities::max_kv_cache_bytes)` and allocate via `VkDeviceContext` (`VkBufferRole::General` or dedicated `KvCache` role) under `VkMemoryBudgetConfig::max_device_local_bytes`.
- **Bounded growth (`reserve_kv_cache`)**: Grow in `growth_chunk_tokens` chunks using device-local `vkCmdCopyBuffer` (zero CPU readback!) and retain old buffers via `VkRecordedBufferRetention` / `VkBufferRetention` until copies complete.

---

## 4. Transactional KV Cache Commit & Rollback Integration

Preserve `DecoderModel`'s atomic per-step KV transaction semantics under asynchronous GPU command batching:
- `cached_causal_gqa` appends new rotated K/V rows strictly into uncommitted tail `[committed_seq_len .. committed_seq_len + q_seq)` via GPU copy/scatter shader and advances only `layer_written_len[layer]`.
- **On `commit_kv_cache(new_seq_len)`**: Verify every layer reached `new_seq_len`, flush/commit any pending batch boundary if configured, check `core.ensure_usable()`, and advance `committed_seq_len = new_seq_len`.
- **On `rollback_kv_cache()`**:
  1. Discard any unsubmitted active command batch touching the uncommitted tail (via `VkExecutionScopeManager`) OR synchronize any in-flight batch touching the tail BEFORE future writes reuse `[committed_seq_len ..)` to eliminate WAW hazards!
  2. Reset all `layer_written_len[L] = committed_seq_len` atomically so committed prefix `[0 .. committed_seq_len)` is never corrupted.

---

## 5. Dense Model Weight Loading & Execution Scope Boundaries

- **Resident dense loading (`WeightResidencyPolicy::Resident`)**:
  - `DecoderModel::load_from_reader` already streams unique owners through `Backend::upload_dense_weight` / `upload_shared_weight` and clones tied `token_embedding.weight` -> `output.weight` (zero VRAM duplication!).
  - For models near the `3.87 GiB` GTX 1650 Ti VRAM ceiling (e.g. `SmolLM2-135M F16` = `257 MiB`, `Qwen2.5-0.5B F16` = `~954 MiB`), resident loading fits cleanly on both physical GPUs; larger models exceeding `max_device_local_bytes` must fail closed clearly until Runtime 6E GPU streaming residency.
- **Execution scope boundaries for `forward`, `prefill`, and `decode`**:
  - Notice that `VkBackend`'s existing bounded implicit command batching (`VkExecutionScopeManager`, `max_batch_dispatches = 64`) ALREADY batches operators across a transformer forward/prefill/decode step without modifying `DecoderModel`!
  - Optionally add a tiny hardware-neutral `Backend::begin_step` / `end_step` or keep automatic flush at `commit_kv_cache` + `tensor_to_f32_vec(&logits)` (the final logits readback at the end of every `prefill` and `decode_token` step naturally closes and submits the entire step's GPU command stream with **zero intermediate host readbacks**!).

---

## 6. Full-Model Capability Admission Requirements (Unlocking `DecoderPreflight`)

Only AFTER native GPU `causal_gqa`, `cached_causal_gqa`, `VkKvCache` (commit + rollback), and full-model parity pass on physical GPUs:
1. Update `VkBackend::capabilities()` to advertise:
   - `supported_dense_dtypes: &[DType::F32, DType::F16, DType::BF16]`
   - `supported_*_block_encodings: &[]` (quantized models still fail closed cleanly until Runtime 6D!)
   - Real bounded `max_context_len` (e.g. `32_768` or configured) and `max_kv_cache_bytes` derived from `VkMemoryBudgetConfig`
   - `VkImplementedCapabilities`: flip `attention_gqa`, `gpu_kv_cache`, and `full_llm_inference` (for dense models) to `true`.
2. Wire `engine generate --backend vulkan --device <SEL>` in `cli/src/main.rs` to construct `VkBackend` and execute `DecoderModel` cleanly while keeping quantized / unsupported models fail-closed with zero CPU fallback.

---

## 7. CPU-vs-GPU Logit & Generation Parity Strategy

Qualify Runtime 6C against `CpuReferenceBackend` (`ScalarReference`) and `CpuBackend` (`ExactFp32Simd`) on:
1. Synthetic dense LlamaV2, DhirV1 (per-head QK-norm), and Qwen2V1 (QKV bias) models — comparing full prefill & decode logits (`max_abs <= 1e-3`, `cos >= 0.99999`, exact greedy tokens), cached vs uncached GPU equivalence, and mid-step rollback invariance.
2. Real pinned dense RIF 1.1 checkpoints (`SmolLM2-135M-Instruct-f16.rif`, `Qwen2.5-0.5B-Instruct` dense F16/BF16 if VRAM permits) — verifying greedy token parity, zero intermediate activation readbacks per step (1 logits readback/step), Khronos Validation + Synchronization Validation (`0` errors), and cross-device qualification on both NVIDIA GTX 1650 Ti and Intel UHD Graphics.
