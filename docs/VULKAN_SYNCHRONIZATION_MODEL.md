# Vulkan Command Execution & Synchronization Model

**Applies to:** `backend-vk/src/command.rs`, `backend-vk/src/sync.rs`, `backend-vk/src/resource.rs`, `backend-vk/src/profiler.rs`  
**References:** Khronos Vulkan 1.2 Specification (Chapters 6 & 7: Command Buffers, Synchronization and Cache Control) · [Vulkan Synchronization Examples](https://github.com/KhronosGroup/Vulkan-Docs/wiki/Synchronization-Examples)

---

## 1. Single-Queue Portable Execution Architecture

Runtime Milestone 6A uses a single compute+transfer queue family (`select_compute_queue_family`), avoiding multi-queue ownership transfers during the foundation milestone while preferring a dedicated compute+transfer queue with GPU timestamp support when available (e.g., Queue Family 2 on NVIDIA GTX 1650 Ti; Queue Family 0 on Intel UHD Graphics).

```text
Safe Rust Command API (VkCommandBatch)
        |
        v  (validate devices, ranges, bindings, push constants, dispatch geometry)
Command Buffer Recording (vkCmdCopyBuffer / vkCmdPipelineBarrier / vkCmdDispatch)
        |
        v  (move retained buffers/pipelines/descriptors/staging into InFlightSubmission)
Synchronized Queue Submit (vkQueueSubmit + VkFence [+ optional Timeline Semaphore])
        |
        v
Asynchronous GPU Execution (VkSubmission held by caller & tracked by VkCommandExecutor)
        |
        v  (vkGetFenceStatus / vkWaitForFences with bounded timeout)
Completion Verification + GPU Timestamp Readback
        |
        v
Deferred Resource Reclamation & Slot Recycling (CommandBuffer, Fence, DescriptorSet, Staging)
```

---

## 2. Command Buffer & Submission State Machines

### Command Buffer Lifecycle (`VkCommandState`)
`Available -> Recording -> Executable -> Submitted -> Completed -> Recycled -> Available`

- Invalid transitions (such as recycling a `Submitted` command buffer before `Completed`, or submitting while `Recording`) return `VkBackendError::CommandStateViolation`.
- Abandoned or failed recordings (`VkCommandBatch::drop` when `!submitted`) reset and return their slot cleanly without leaking.

### Submission Lifecycle (`VkSubmissionState`)
`Submitted -> Completed | TimedOutStillInFlight | Failed`

- **Submission success != GPU completion**: `submit()` returns `VkSubmission` immediately after `vkQueueSubmit`.
- **Timeout safety**: If `wait_timeout(dur)` returns `VK_TIMEOUT`, state moves to `TimedOutStillInFlight` and returns `Err(VkBackendError::Timeout)`. **Zero** fences, command buffers, descriptors, staging buffers, or retained GPU buffers are freed or recycled on timeout. A subsequent `wait()` or `poll_complete()` may still observe completion safely.
- **Device lost**: If any call returns `VK_ERROR_DEVICE_LOST`, `VkDeviceCore::device_lost` flips atomically, poisoning the context so all subsequent operations fail immediately with `VkBackendError::DeviceLost` and pending operations are never marked complete.

---

## 3. Explicit Memory Dependencies & Barriers (`VkBarrierKind`)

Command recording order alone does NOT guarantee memory visibility across stages or shader invocations. Every hazard boundary uses explicit `vkCmdPipelineBarrier` dependencies (never `vkDeviceWaitIdle` between routine operations):

| Hazard Boundary | `VkBarrierKind` | Source Stage / Access | Destination Stage / Access |
|---|---|---|---|
| Host upload -> Compute shader | `UploadToCompute` | `TRANSFER` / `TRANSFER_WRITE` | `COMPUTE_SHADER` / `SHADER_READ` |
| Compute shader -> Next compute shader (RAW/WAW) | `ComputeToCompute` | `COMPUTE_SHADER` / `SHADER_WRITE` | `COMPUTE_SHADER` / `SHADER_READ \| SHADER_WRITE` |
| Compute read -> Subsequent compute write (WAR) | `ComputeReadToWrite` | `COMPUTE_SHADER` / `SHADER_READ` | `COMPUTE_SHADER` / `SHADER_WRITE` |
| Compute shader -> Readback/copy transfer | `ComputeToReadback` | `COMPUTE_SHADER` / `SHADER_WRITE` | `TRANSFER` / `TRANSFER_READ` |
| Device-to-device copy -> Compute shader | `CopyToCompute` | `TRANSFER` / `TRANSFER_WRITE` | `COMPUTE_SHADER` / `SHADER_READ` |
| Transfer -> Transfer | `TransferToTransfer` | `TRANSFER` / `TRANSFER_WRITE` | `TRANSFER` / `TRANSFER_READ \| TRANSFER_WRITE` |
| Fill/Copy -> Subsequent Compute or Transfer (batch boundary) | `FillToComputeAndTransfer` | `TRANSFER` / `TRANSFER_WRITE` | `COMPUTE_SHADER \| TRANSFER` / `SHADER_READ \| TRANSFER_READ` |
| Compute -> Subsequent Compute or Transfer (batch boundary) | `ComputeToComputeAndTransfer` | `COMPUTE_SHADER` / `SHADER_WRITE` | `COMPUTE_SHADER \| TRANSFER` / `SHADER_READ \| SHADER_WRITE \| TRANSFER_READ` |
| Readback staging transfer -> Host read | `TransferToHost` | `TRANSFER` / `TRANSFER_WRITE` | `HOST` / `HOST_READ` (+ fence wait + non-coherent invalidate) |

### Runtime 6B Execution Scope Batching & Cross-Submission Synchronization
- `VkExecutionScopeManager` (`backend-vk/src/scope.rs`) tracks per-batch `pending_writes` keyed by `VkBuffer::identity_key()`.
- Within a single command batch, a dependency barrier is emitted ONLY when an incoming operator reads a buffer currently in `pending_writes`, and the buffer is removed from `pending_writes` once made visible — so sibling projections in `linear_grouped` share a single barrier on their common input activation with zero redundant barriers between siblings.
- When an explicit scope finishes or auto-flushes at a watermark (`max_batch_dispatches`, descriptor pressure, or transient memory pressure), `flush_locked` emits `ComputeToComputeAndTransfer` / `FillToComputeAndTransfer` and chains split submissions via Vulkan 1.2 timeline semaphore waits (`VkCommandBatch::submit_with_wait`, or safe drain fallback when timeline semaphores are unavailable).
- `VkRecordedBufferRetention` retains all referenced buffers across recorded-but-unsubmitted batches and promotes atomically to `VkBufferRetention` on submission so early drops of external `VkTensor`/`VkWeight` handles cannot reclaim memory prematurely. See [Vulkan Execution Scopes](VULKAN_EXECUTION_SCOPES.md).

---

## 4. In-Flight Resource Ownership & Deferred Reclamation

```text
User drops VkBuffer / VkComputePipeline / VkSubmission
            |
            v
Is in_flight_uses > 0?
     /            \
   Yes             No
    |               |
Mark bytes in    Drop VkBufferInner
deferred_release -> destroy VkBuffer
(buffer stays    -> release VkAllocation
 alive inside
 VkCommandExecutor)
    |
    v  (fence signals in wait() / poll_complete() / reclaim_completed())
Drop RetainedResources
    |
    v
Decrement in_flight_bytes & deferred_release_bytes
Recycle CommandBuffer, Fence, DescriptorSet, StagingBuffer
Drop VkBufferInner -> destroy VkBuffer -> release VkAllocation
```

- **Bounded in-flight cap**: `VkCommandExecutor` enforces `max_in_flight_submissions` (default `8`) and `VkBudgetLedger` enforces `max_in_flight_bytes`, preventing unbounded resource buildup during rapid dispatches.
- **Controlled teardown**: `VkDeviceContext::drop` / `VkCommandExecutor::drop` waits for all active submissions before destroying command pools, fences, descriptor pools, pipelines, and memory slabs.

---

## 5. Future GPU KV Cache Transactional Contract (Runtime 6C+ Design)

`engine_kvcache::KvCache` and `Backend::{create_kv_cache, reserve_kv_cache, cached_causal_gqa, commit_kv_cache, rollback_kv_cache}` will map cleanly to a device-private `VkKvCache` in later milestones without exposing GPU layouts to `engine-models`:

- **Private GPU Layout**: `VkKvCache` may store K/V in GPU-coalesced `[layer][kv_head, capacity_tokens, head_dim]` or FlashAttention-tiled buffers inside device-local VRAM, accounted strictly against `KvCacheConfig::max_memory_bytes` and `VkMemoryBudgetConfig::max_device_local_bytes`.
- **Sequence & Layer Isolation**: Each `VkKvCache` owns independent device buffers keyed by `SequenceId` and tracks per-layer written lengths `layer_written_len[L]` alongside `committed_seq_len`.
- **Asynchronous Writes vs Rollback**:
  - `cached_causal_gqa` records GPU writes strictly into tail slots `[committed_seq_len .. committed_seq_len + q_seq)` and advances only `layer_written_len[layer]`, never mutating committed prefix `[0 .. committed_seq_len)`.
  - On `rollback_kv_cache`: any pending/in-flight command batch touching the uncommitted tail MUST be discarded (if still recording) or synchronized (via barrier/wait) before future writes reuse `[committed_seq_len ..)` to eliminate WAW hazards; all `layer_written_len[L]` reset atomically to `committed_seq_len`.
  - On `commit_kv_cache`: verifies every layer reached `new_seq_len`, checks `core.ensure_usable()`, and advances `committed_seq_len = new_seq_len`.
- **Status in Runtime 6B**: Documented contract only; GPU attention (`causal_gqa`) and GPU KV cache execution/rollback remain unimplemented and fail closed until Runtime 6C.
