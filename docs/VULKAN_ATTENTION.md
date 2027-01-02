# Native Vulkan Causal Grouped-Query Attention (Runtime Milestone 6C)

**Shaders:** `backend-vk/shaders/attn_decode_gqa.comp`, `backend-vk/shaders/attn_prefill_common.glsl`, `backend-vk/shaders/attn_prefill_token_major.comp`, `backend-vk/shaders/attn_prefill_head_major.comp`  
**Target Baseline:** Portable Vulkan 1.2 / SPIR-V 1.5 (`0` subgroup or vendor extensions required)  
**Numerical Policy:** FP32 queries, keys, values, scores, online softmax rescaling, accumulation, and outputs.

---

## 1. Canonical Tensor Layouts & Grouped-Query Head Mapping

`VkBackend::causal_gqa` and `VkBackend::cached_causal_gqa` preserve the exact hardware-neutral `engine-backend` contract:

- **Query (`Q`)**: contiguous token-major FP32 `[q_seq, query_heads, head_dim]`
- **Uncached `K` / `V`** (`causal_gqa`): contiguous token-major FP32 `[k_seq, kv_heads, head_dim]` (`k_seq == q_seq`)
- **Cached `K` / `V`** (`cached_causal_gqa`): private device-local head-major FP32 `[kv_heads, capacity_tokens, head_dim]` per layer
- **Output (`O`)**: contiguous token-major FP32 `[q_seq, query_heads, head_dim]`

Grouped-query head mapping reuses the compact KV storage without duplicating KV heads:

```text
heads_per_group = query_heads / kv_heads
kv_head         = query_head / heads_per_group
```

This supports MHA (`query_heads == kv_heads`), GQA (`query_heads > kv_heads`, `query_heads % kv_heads == 0`), and MQA (`kv_heads == 1`) uniformly.

---

## 2. Shape-Aware Dispatch Policy & Geometry Limits

| Input Geometry | Selected Shader | Workgroup | Shared Memory | Global Score Scratch |
|---|---|---|---|---|
| `q_seq == 1` (uncached `seq==1` or cached decode) | `attn_decode_gqa.comp` | `64 x 1 x 1` (`1 WG / query head`) | `9,552 B` (`< 16 KiB`) | `0 B` |
| `q_seq > 1`, uncached token-major K/V | `attn_prefill_token_major.comp` (`KV_HEAD_MAJOR=0`) | `64 x 1 x 1` (`BQ=4` query rows / WG) | `12,720 B` (`< 16 KiB`) | `0 B` |
| `q_seq > 1`, cached head-major K/V | `attn_prefill_head_major.comp` (`KV_HEAD_MAJOR=1`) | `64 x 1 x 1` (`BQ=4` query rows / WG) | `12,720 B` (`< 16 KiB`) | `0 B` |
| `head_dim > 256` | Rejected fail-closed at `DecoderPreflight` and runtime | — | — | — |

- **Shared-memory safety**: Both kernels stay well under the Vulkan 1.2 mandatory minimum `maxComputeSharedMemorySize` (`16,384 B`) and Intel UHD Graphics' `32,768 B` shared local memory, and `VkPipelineRegistry::get_attention_pipeline` explicitly checks `shader.shared_memory_bytes() <= device.limits.max_compute_shared_memory_size` before creating pipelines.
- **Maximum head dimension**: `MAX_ATTN_HEAD_DIM = 256` (exposed via `ExecutionCapabilities::max_head_dim` so unsupported models fail closed at `DecoderPreflight`).
- **2D workgroup flattening**: Both dispatchers use `compute_dispatch_grid_2d` so total workgroups beyond `maxComputeWorkGroupCount[0]` (`65,535`) wrap cleanly into `(gx, gy, 1)`.

---

## 3. Bounded-Memory Online Softmax & Causal Masking

No `[query_heads, q_seq, k_seq]` score matrix is ever materialized in global GPU memory. Global attention scratch is strictly constant (`16 B` host-visible numerical status buffer) independent of sequence length `S`.

For each query row `q` at absolute position `abs_pos = start_pos + q`:
- **Causal bound**: `row_valid = min(abs_pos + 1, kv_len)`.
- **Tile skip**: For prefill tiles covering queries `[q_base, q_base + BQ)`, the tile's maximum visible key index is `max_valid_in_block = min(start_pos + q_base + BQ, kv_len)`. All key tiles with `k_tile_start >= max_valid_in_block` are skipped completely without loading future K/V elements.
- **Per-lane causal guard**: Inside partially visible boundary tiles, only lanes with `j < row_valid` compute scores, update `tile_max`, or load `V[j]`. Masked future tokens never participate in `running_max`, `running_sum`, or `running_acc`—eliminating both causal leakage and `NaN` contamination from future positions.
- **Online rescaling**:
  1. Initial state is tracked explicitly with `has_state = false`, `running_max = 0.0`, `running_sum = 0.0`, `running_acc[d] = 0.0` (avoiding `-inf - (-inf)` NaNs!).
  2. For each key tile of width `BC = 8` containing valid keys `j < row_valid`, compute `tile_max`, then:
     - `new_max = has_state ? max(running_max, tile_max) : tile_max`
     - `alpha = has_state ? exp(running_max - new_max) : 0.0`
     - Rescale `running_acc[d] *= alpha`, `running_sum *= alpha`
     - Accumulate `beta = exp(score[j] - new_max)`, `running_sum += beta`, `running_acc[d] += beta * V[j, d]`
     - Set `running_max = new_max`, `has_state = true`
  3. Final normalization: `O[d] = running_acc[d] / running_sum`.
- **Uniform barrier discipline**: All `barrier()` calls inside `attn_decode_gqa.comp` and `attn_prefill_common.glsl` execute in uniform control flow across all 64 workgroup invocations (never guarded by per-thread or out-of-range branches).

---

## 4. GPU-Side Numerical Validation (Zero Extra Activation Readback)

To preserve CPU numerical safety without reading back every intermediate attention tensor to the host:
- Each attention shader accepts a 4-byte `status_flags` SSBO (`binding = 4`).
- Threads atomically OR flags (`atomicOr`) upon observing:
  - `ATTN_STATUS_FLAG_NON_FINITE (1 << 0)`: any `NaN` or `Inf` in visible scores, weights, or output values.
  - `ATTN_STATUS_FLAG_INVALID_DENOM (1 << 1)`: non-positive or non-finite final softmax denominator `running_sum`.
  - `ATTN_STATUS_FLAG_BOUNDS (1 << 2)`: internal bounds violation.
- `VkExecutionScopeManager::register_host_status_write` inserts both intra-batch `ComputeToCompute` barriers (preventing Sync Validation WAW hazards across layers in the same command batch) and a `ComputeToHost` visibility barrier on batch flush.
- On `commit_kv_cache`, the 4-byte status word is checked at the **existing** completion boundary (zero extra fence waits, `4 B` readback reported separately from activation readbacks). Any non-zero flag rejects `commit_kv_cache` and triggers safe rollback.
