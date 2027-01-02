# Device-Resident Vulkan GPU KV Cache (Runtime Milestone 6C)

**Module:** `backend-vk/src/kvcache.rs` (`0` unsafe blocks)  
**Shader:** `backend-vk/shaders/attn_kv_append.comp` (WG `256 x 1 x 1`, `0 B` shared memory)  
**Contract:** Implements `engine_backend::KvCache` privately inside `engine-backend-vk`; `engine-models` stays completely layout-agnostic.

---

## 1. Storage Layout

`VkKvCache` stores FP32 keys and values in private device-local Vulkan buffers (`VkBufferRole::KvCache`) with one independent K buffer and one independent V buffer per transformer layer, organized head-major for coalesced per-head reads during decode and tiled prefill:

```text
K[layer]: [kv_heads, capacity_tokens, head_dim]   (FP32, contiguous head_dim)
V[layer]: [kv_heads, capacity_tokens, head_dim]   (FP32, contiguous head_dim)
```

Element index for `(kv_head, token_pos, d)`:

```text
elem_index = ((kv_head * capacity_tokens) + token_pos) * head_dim + d
byte_offset = elem_index * 4
```

Key design invariants:
- Sized strictly by `kv_heads`, **never** expanded to `query_heads`.
- Zero mandatory host mirror; zero full-cache readback during ordinary inference.
- `attn_kv_append.comp` scatters post-QK-norm, post-RoPE `[q_seq, kv_heads, head_dim]` inputs into `[committed_seq_len, pending_end_pos)` without touching `[0, committed_seq_len)`.
- Strict per-layer `VkBarrierKind::ComputeToCompute` barriers separate `attn_kv_append` writes from `cached_causal_gqa` reads on the same layer's K and V buffers.

---

## 2. Checked Memory Formula & Multi-Category Accounting

Logical FP32 payload for `tokens` across all layers:

```text
logical_bytes = layer_count * kv_heads * head_dim * tokens * 2 * 4
```

All arithmetic is checked against overflow and validated against `maxStorageBufferRange`, `KvCacheConfig::max_memory_bytes`, `VkBackendConfig::max_kv_cache_bytes`, and `VkMemoryBudgetConfig::max_device_local_bytes`.

`VkKvCache::memory_details()` and `VkMemoryStats` track separately:
1. `logical_committed_bytes` — logical FP32 payload for `committed_seq_len`.
2. `logical_capacity_bytes` — logical FP32 payload for `allocated_capacity_tokens`.
3. `actual_vulkan_buffer_bytes` — sum of created `VkBuffer` lengths across all layer K/V pairs.
4. `backing_allocation_bytes` — sum of aligned physical suballocation/slab bytes inside `VkMemoryManager`.
5. `growth_count`, `growth_migration_bytes`, `peak_growth_transient_bytes`, `growth_migration_time_ns` — exact growth overlap (`old_backing + new_backing`) and migration cost.
6. `pending_transaction_bytes` — uncommitted tail tokens in the active step transaction.
7. `deferred_release_bytes` — device memory awaiting completion reclamation.
8. `status_readback_count` / `status_readback_bytes` — 4-byte GPU attention validation checks (tracked separately from activation readbacks).

---

## 3. Bounded Device-Local Growth Migration

Growing `capacity_tokens` from `old_cap` to `new_cap` changes the inter-head stride in head-major storage (`old_cap * head_dim * 4` -> `new_cap * head_dim * 4`), so a single flat copy is invalid. `VkKvCache::reserve_device_local` executes:

1. Validate `tx_state == Ready` (no growth allowed mid-transaction) and compute `new_cap = spec.plan_growth_capacity(...)`.
2. Allocate **all** replacement `(K_new, V_new)` device-local buffers across every layer upfront through `VkMemoryManager` (counting `old + new` simultaneously against `max_device_local_bytes`). On any budget/allocation failure, drop `new_pairs` immediately; the old cache remains 100% untouched.
3. If `committed_seq_len > 0`:
   - Flush any pending work referencing the old buffers (`ComputeToReadback` barrier).
   - Record per-layer, per-KV-head `vkCmdCopyBuffer` commands copying `[0 .. committed_seq_len)` from `checked_kv_head_byte_offset(kvh, old_cap, 0, head_dim)` to `checked_kv_head_byte_offset(kvh, new_cap, 0, head_dim)` for both K and V (**zero host readback**).
   - Emit `CopyToCompute` barrier, submit, and `wait()` for verified GPU completion **before** publishing the new buffers.
4. Atomically swap `(K_new, V_new)` into all layers and release old buffers safely.

---

## 4. Sequence Identity, Reset & Qualification Inspection

- Each cache is bound to a `VkDeviceId` and a `SequenceId`; cross-device caches are rejected fail-closed (`CrossDeviceResource`).
- `KvCache::reset()` and `KvCache::reset_for_sequence(new_id)` reset `committed_seq_len = 0` and all per-layer written lengths while retaining allocated device capacity for fast reuse across requests.
- Because `attn_decode_gqa` and `attn_prefill_head_major` strictly bound reads by `kv_len = start_pos + q + 1`, stale unused tail memory from a previous sequence can never be read by a new sequence (qualified explicitly by comparing reused-cache outputs bit-for-bit against a brand-new cache).
- Qualification-only helpers (`VkBackend::read_kv_cache_layer_keys`, `read_kv_cache_layer_values`, `read_kv_cache_layer_head_raw_bytes`) are used exclusively in conformance suites and never called during inference.
