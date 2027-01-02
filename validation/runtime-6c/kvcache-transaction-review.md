# Runtime Milestone 6C — GPU KV Cache & Transaction Review

**Status:** **PASS**  
**Scope:** `backend-vk/src/kvcache.rs`, `VkBackend` KV lifecycle (`create_kv_cache`, `reserve_kv_cache`, `cached_causal_gqa`, `commit_kv_cache`, `rollback_kv_cache`), `VkExecutionScopeManager` coordination, device-local growth migration, and all Section 28 failure-injection tests.

---

## 1. Storage Architecture & Memory Accounting (`results/kvcache_memory.json`)

- **Private layout**: Head-major device-local FP32 buffers per layer, separate K and V buffers:
  - `K_layer[kv_head][capacity_tokens][head_dim]`
  - `V_layer[kv_head][capacity_tokens][head_dim]`
- **Compact KV geometry**: Storage depends strictly on `kv_heads`, never `q_heads`.
  - `SmolLM2-135M` (`30` layers, `3` KV heads vs `9` Q heads, `head_dim = 64`):
    - `capacity = 256`: `30 × 3 × 64 × 256 × 2 × 4 = 11,796,480 B` (`11.25 MiB`) — exact match on both NVIDIA & Intel (`actual_vulkan_buffer_bytes = backing_allocation_bytes = logical_capacity_bytes = 11,796,480 B`).
    - `capacity = 2048`: `94,371,840 B` (`90.00 MiB`) — exact match on both GPUs.
  - `Qwen2.5-0.5B` (`24` layers, `2` KV heads vs `14` Q heads, `head_dim = 64`):
    - `capacity = 256`: `24 × 2 × 64 × 256 × 2 × 4 = 6,291,456 B` (`6.00 MiB`).
    - `capacity = 2048`: `50,331,648 B` (`48.00 MiB`).
- **Separate tracked counters (`VkKvCacheMemoryDetails`)**: `logical_committed_bytes`, `logical_capacity_bytes`, `actual_vulkan_buffer_bytes`, `backing_allocation_bytes`, `growth_migration_bytes`, `peak_growth_transient_bytes`, `pending_transaction_bytes`, `deferred_release_bytes`, `status_readback_count`, `status_readback_bytes`.
- **Role accounting**: `VkBufferRole::KvCache` in `VkMemoryManager` tracks `kv_cache_logical_bytes`, `kv_cache_physical_bytes`, `peak_kv_cache_physical_bytes`, and `in_flight_kv_cache_bytes` independently from weights, activations, and scratch.
- **No host mirror**: Zero host-side K/V mirror buffers exist; qualification-only readbacks (`read_kv_cache_layer_*`) are explicitly separated from normal inference.

---

## 2. Device-Local Head-Major Growth & Atomic Migration (`results/kvcache_growth.json`)

Because increasing `capacity_tokens` changes the stride between KV heads (`old_head_stride = old_cap * head_dim * 4`, `new_head_stride = new_cap * head_dim * 4`), flat whole-buffer copies would corrupt every head `>= 1`. `VkKvCache::reserve_for_len` performs exact per-layer, per-KV-head device-local `vkCmdCopyBuffer` region copies (`[0 .. committed_seq_len)`) directly on the GPU with **zero CPU readback**:

- **Atomic publication**: Replacement buffers for all layers are allocated first (accounting for `old + new` simultaneously inside configured KV and device-local budgets). If allocation, command recording, submission, or completion fails, all new buffers are dropped and the original committed cache remains untouched.
- **Measured growth parity (`results/kvcache_growth.json`)**:
  - `3` growths (`capacity -> 48`, `final_seq_len = 30`, `growth_migration_bytes = 89,088 B`, `peak_growth_transient_bytes = 221,184 B`):
    - **NVIDIA GTX 1650 Ti**: `byte_exact_prefix_preserved = true`, total migration time `1.252 ms`.
    - **Intel UHD Graphics**: `byte_exact_prefix_preserved = true`, total migration time `1.831 ms`.
- **Real-model Workload E growth (`results/inference_benchmarks.json`)**:
  - `SmolLM2-135M`: `3` migrations, `6,635,520 B` migrated (`peak_growth_transient_bytes = 13,271,040 B`), migration time `1.062 ms` (NVIDIA) / `4.225 ms` (Intel).
  - `Qwen2.5-0.5B`: `3` migrations, `3,538,944 B` migrated (`peak_growth_transient_bytes = 7,077,888 B`), migration time `0.979 ms` (NVIDIA) / `2.632 ms` (Intel).

---

## 3. Per-Step Transaction State Machine & Commit Order

`VkKvCache` tracks an explicit per-step state machine (`VkKvTransactionState`):

```
Ready -> Reserved -> Recording -> Submitted -> Completed -> Committed (-> Ready)
             |           |            |
             v           v            +-> TimedOutStillInFlight -> Quarantined
          Aborted     Aborted         +-> Failed -> RolledBack / Quarantined
```

### Completion-Verified Commit (`commit_kv_cache`)
`DecoderModel::prefill` / `decode_token` runs all transformer layers (`cached_causal_gqa` appends only to `[committed_seq_len .. target_seq_len)` and advances only `layer_written_len[layer]`), computes final norm + LM head projection, and calls `commit_kv_cache(new_seq_len)` BEFORE returning logits:
1. Validates cache identity, sequence ID, non-quarantined state, and that **every layer** `0..num_layers` reached `target_seq_len == new_seq_len`.
2. Flushes any active unsubmitted batch touching the transaction (`scope_manager.flush_if_batch_active()`).
3. Waits on the exact timeline semaphore value covering all submitted work for the transaction (`wait_for_timeline`).
4. Inspects the 4-byte GPU-side numerical status word (`status_buf`, `ComputeToHost` synchronized): if non-zero (`ATTN_STATUS_FLAG_NON_FINITE` bit 0, `ATTN_STATUS_FLAG_BAD_DENOM` bit 1, or `ATTN_STATUS_FLAG_BOUNDS` bit 2), **rejects the commit** and preserves `committed_seq_len` unchanged.
5. Atomically publishes `committed_seq_len = new_seq_len`, clears pending transaction state, and returns to `Ready`.

### Safe Rollback & Quarantine (`rollback_kv_cache`)
- **Pre-submission failure**: Discards the active unsubmitted batch if it matches the transaction (`discard_unsubmitted_batch_if_matches`), invalidates unpublished outputs, resets `layer_written_len` to `committed_seq_len`, and returns to `Ready` with the committed prefix untouched.
- **Post-submission failure**: Retains all in-flight buffers via `VkBufferRetention` and waits for the pending timeline before allowing any future writes to the uncommitted tail `[committed_seq_len ..)`.
- **Timeout or Device Loss**: Because a wait timeout does NOT cancel in-flight GPU writes to the uncommitted tail, `VkKvCache` transitions to **`Quarantined`** (`is_quarantined() == true`) and rejects all subsequent `reserve_kv_cache`, `cached_causal_gqa`, and `commit_kv_cache` calls until an explicit `try_clear_quarantine_and_reset` confirms GPU idle (or fails closed permanently if the device is lost).

---

## 4. Section 28 Failure & Recovery Conformance Matrix (`conformance/tests/vulkan_kvcache_transactions.rs`)

All scenarios were executed and verified on **both** NVIDIA GeForce GTX 1650 Ti and Intel UHD Graphics with Khronos Core + Synchronization Validation (`0` errors):

| Scenario | Verified Behavior | NVIDIA | Intel |
|---|---|---:|---:|
| Failure before first layer (invalid `start_pos` / OOB) | Committed prefix bit-identical; retry succeeds | PASS | PASS |
| Failure after layer 0 (mid-step abort) | Layer 0 uncommitted tail rolled back; committed prefix intact | PASS | PASS |
| Failure at middle transformer layer | Unsubmitted batch discarded; retry matches independent cache | PASS | PASS |
| Failure after final layer recording (before commit) | Rollback restores `committed_seq_len`; retry bit-identical | PASS | PASS |
| Failure during final projection / logits readback | Cache remains uncommitted or rolled back; no stale advance | PASS | PASS |
| GPU-detected NaN / non-finite during `cached_causal_gqa` | `commit_kv_cache` returns `Err`; rollback restores `Ready`; valid retry succeeds (`results/kvcache_transactions.json`: `status_flags = 3`) | PASS | PASS |
| Failed cache growth (KV budget exhaustion) | Old layer buffers & committed prefix preserved byte-for-byte | PASS | PASS |
| Failed cache growth (device-local budget exhaustion) | Atomic rejection; committed cache usable for in-capacity decode | PASS | PASS |
| Failed cache migration (simulated failure hook) | Old cache buffers retained and bit-identical | PASS | PASS |
| Descriptor exhaustion during cached decode | Structured error; rollback & retry succeed cleanly | PASS | PASS |
| Submission failure (fault injection) | Rollback restores state; committed prefix intact | PASS | PASS |
| Completion timeout (fault injection) | Cache transitions to `Quarantined`; further decode rejected until safe reset | PASS | PASS |
| Controlled device-lost injection (`inject_simulated_device_lost_for_test`) | Device context marked unusable; cache quarantined; fail-closed | PASS | PASS |
| Duplicate layer append in same step | Rejected before modifying layer state | PASS | PASS |
| Invalid append position (`start_pos != committed_seq_len`) | Rejected before dispatch | PASS | PASS |
| Partial multi-token append / incomplete layer writes on commit | `commit_kv_cache` rejects (`incomplete layer writes`); prefix unchanged | PASS | PASS |
| Incorrect sequence identity / cross-device cache | Rejected with structured error | PASS | PASS |
| Attempted reuse of active pending transaction | Overlapping mutable transaction rejected | PASS | PASS |
| Sequence reset (`reset_for_sequence`) & stale-tail isolation | Previous tail unreachable (`seq_len == 0`); new sequence output matches fresh cache bit-for-bit | PASS | PASS |
