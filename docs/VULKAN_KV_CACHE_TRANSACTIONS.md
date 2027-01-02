# Vulkan KV Cache Transactional Commit, Rollback & Recovery (Runtime Milestone 6C)

**Modules:** `backend-vk/src/kvcache.rs`, `backend-vk/src/scope.rs`, `models/src/decoder.rs`  
**Invariant:** A Vulkan command being recorded or submitted does NOT establish completion. `committed_seq_len` is published **only** after all layers are recorded, all dependent GPU work completes cleanly, and the GPU attention numerical status word equals `0`.

---

## 1. Per-Step Transaction State Machine

```mermaid
stateDiagram-v2
    [*] --> Ready
    Ready --> Recording : layer 0 cached_causal_gqa
    Recording --> Recording : layers 1..L-1 cached_causal_gqa
    Recording --> Submitted : commit_kv_cache / auto-flush / readback
    Submitted --> Ready : GPU wait OK + status==0 -> publish committed_seq_len
    Recording --> Ready : rollback_kv_cache (discard unsubmitted batch)
    Submitted --> Ready : rollback_kv_cache (drain submitted tail writes)
    Submitted --> Invalidated : timeout still in flight or VK_ERROR_DEVICE_LOST
    Recording --> Invalidated : VK_ERROR_DEVICE_LOST
    Invalidated --> Ready : try_clear_quarantine_and_reset (only if GPU usable & idle)
```

Tracked per-step state inside `VkKvCache`:
- `committed_seq_len`: immutable during Recording/Submitted; updated atomically only at the final step of `commit_verified`.
- `tx_state`: `Ready | Recording { target_seq_len } | Submitted { target_seq_len } | Invalidated`.
- `layers[l].written_len`: updated individually per layer; duplicate writes to the same layer or mismatched `target_seq_len` fail closed.
- `pending_tx_syncs: Vec<Arc<VkTensorSyncState>>`: tracks every batch/submission that wrote to `[committed_seq_len .. target_seq_len)` across auto-flushed command batches.
- `status_buf`: 4-byte host-visible compute SSBO cleared via `vkCmdFillBuffer` on the first layer of each transaction and read after GPU completion.

---

## 2. Shared Single Completion Boundary in `DecoderModel`

In `models/src/decoder.rs` (`DecoderModel::forward_cached_step_observed`), execution order is:

1. `reserve_kv_cache(cache, new_len)` — atomic device-local growth if needed.
2. `embedding_lookup` -> all transformer layers (`cached_causal_gqa`) -> `slice_last_row` -> `output_norm` -> `linear(output_weight)`.
3. `tensor_to_f32_vec(&logits)` — flushes the final command batch and waits on the single Vulkan completion boundary for the entire forward step.
4. `commit_kv_cache(cache, new_len)` — verifies all `L` layers reached `new_len`, verifies every tracked submission in `pending_tx_syncs` reached `Completed` (already signaled by step 3 in normal inference -> **zero extra fence stall**; if called directly without step 3, flushes and waits explicitly), reads the 4-byte GPU numerical status word, and atomically publishes `committed_seq_len = new_len`.
5. On **any** error in steps 2–4 (including failed logits readback or non-zero GPU attention status), `DecoderModel` invokes `rollback_kv_cache(cache)`.

---

## 3. Rollback & Fail-Closed Quarantine Semantics

`VkKvCache::rollback_safe` handles both pre-submission and post-submission failures:

1. **Before submission (`VkTensorReadiness::Recorded`)**:
   - Calls `scope_mgr.discard_unsubmitted_batch_if_matches(batch_id)`, discarding the unsubmitted command batch and invalidating all unpublished output tensors produced by it.
2. **After submission (`VkTensorReadiness::Submitted`)**:
   - Never overwrites the uncommitted tail `[committed_seq_len ..)` while earlier submitted commands might still be writing to it!
   - Calls `sub.wait()` on every already-submitted `VkSubmission` in `pending_tx_syncs`, retaining all referenced buffers/descriptors until completion.
   - Restores `layers[l].written_len = committed_seq_len` and returns to `Ready`, preserving every committed prefix value bit-identically.
3. **Timeout & Device-Lost Quarantine**:
   - A `vkWaitForFences` timeout does **not** cancel GPU execution. If `commit_verified` or `rollback_safe` encounters a timeout (or `TimedOutStillInFlight` still not signaled), `VkKvCache` transitions permanently to `VkKvTransactionState::Invalidated` (quarantined), rejecting all subsequent `reserve_kv_cache`, `cached_causal_gqa`, and `commit_kv_cache` calls.
   - Because `Backend::rollback_kv_cache` returns `()`, quarantine ensures rollback failures are **never hidden**: the very next operation on that cache returns a clear structured `BackendError::Execution` naming the quarantine reason.
   - Actual or injected `VK_ERROR_DEVICE_LOST` flips `VkDeviceCore::device_lost` atomically and permanently invalidates both the device context and all caches on it.
   - For a non-device-lost timeout quarantine, callers may explicitly recover only after GPU execution finishes via `VkKvCache::try_clear_quarantine_and_reset()`, which blocks until all in-flight submissions complete and resets `seq_len = 0`.
