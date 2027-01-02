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
| Compute shader -> Host-visible status buffer read (Runtime 6C) | `ComputeToHost` | `COMPUTE_SHADER` / `SHADER_WRITE` | `HOST` / `HOST_READ` (+ fence wait + non-coherent invalidate) |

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

## 5. Runtime 6C GPU KV Cache Transactional Synchronization (Implemented & Qualified)

`VkKvCache` (`backend-vk/src/kvcache.rs`) implements the hardware-neutral `KvCache` contract using private head-major device-local storage `[kv_heads, capacity_tokens, head_dim]` per layer:

- **Per-layer append -> attention barrier**: `cached_causal_gqa` emits explicit `VkBarrierKind::ComputeToCompute` buffer barriers on both `K[layer]` and `V[layer]` between `attn_kv_append` and `attn_decode_gqa`/`attn_prefill_head_major`.
- **Cross-layer numerical status synchronization**: `VkExecutionScopeManager::register_host_status_write` tracks the 4-byte `status_buf` in both `pending_writes` (inserting intra-batch `ComputeToCompute` barriers between layers sharing a batch to avoid SyncVal WAW hazards) and `pending_host_status_buffers` (emitting `ComputeToHost` on batch flush).
- **Completion-verified commit & safe rollback**: `commit_kv_cache` verifies all layers, ensures every submission in `pending_tx_syncs` completed (reusing the single completion boundary established by `tensor_to_f32_vec(&logits)` during normal generation), validates `status_flags == 0`, and publishes `committed_seq_len`. `rollback_kv_cache` discards unsubmitted batches, drains submitted tail writes, and quarantines (`Invalidated`) the cache if completion cannot be established safely after a timeout or device loss. See [Vulkan KV Cache Transactions](VULKAN_KV_CACHE_TRANSACTIONS.md).
