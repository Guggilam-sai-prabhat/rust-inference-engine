# Vulkan Execution Scopes & Bounded Command Batching

**Applies to:** `backend-vk/src/scope.rs`, `backend-vk/src/command.rs`, `backend-vk/src/tensor.rs`, `backend-vk/src/backend.rs`

---

## 1. Execution Scope Architecture

The hardware-neutral `engine_backend::Backend` trait exposes individual mathematical methods (`embedding_lookup`, `rms_norm`, `linear_grouped`, `swiglu`, `add`, `rope_split_half`, `slice_last_row`, `tensor_to_f32_vec`) without exposing Vulkan command buffers or synchronization primitives to model code.

Submitting and waiting on a Vulkan fence after every single operator would introduce severe host-driver and WDDM/kernel queue overhead (`~0.5–1.5 ms` per wait). Runtime 6B introduces **`VkExecutionScopeManager`** and explicit **`VkExecutionScopeGuard`** scopes private to `engine-backend-vk`:

```text
Caller opens explicit scope (VkBackend::begin_execution_scope)
   or invokes chained Backend methods (bounded implicit batching)
        |
        v
Record embedding_lookup  --> pending_writes[emb]
        |
        v
Record rms_norm(emb)     --> emit 1 ComputeToCompute barrier on emb; pending_writes[h]
        |
        v
Record linear_grouped(h, [Gate, Up])
        |   |-- Gate dispatch: emit 1 ComputeToCompute barrier on h (removes h from pending_writes)
        |   `-- Up   dispatch: 0 barriers (h already visible; redundant_barriers_avoided += 1)
        v
Record swiglu(Gate, Up)  --> emit barriers on Gate & Up; pending_writes[act]
        |
        v
Record linear(act, Down) --> barrier on act; pending_writes[down]
        |
        v
Record add(emb, down)    --> barrier on down (0 barrier on emb, already visible); pending_writes[res]
        |
        v
Record slice_last_row    --> zero-copy aligned view (0 dispatches, 0 barriers, 0 readbacks)
        |
        v
Record linear(last, Voc) --> barrier on res; pending_writes[logits]
        |
        v
scope.finish()  (or automatic flush at watermark / explicit tensor_to_f32_vec)
        |
        v
Emit 1 submission-boundary visibility barrier -> Single vkQueueSubmit (+ timeline semaphore)
        |
        v
tensor_to_f32_vec(&logits) -> wait producer submission -> bounded D2H transfer (ONLY readback)
```

---

## 2. Explicit Scope Ownership & Single-Active-Scope Rule

- **Explicit ownership**: `VkBackend::begin_execution_scope(&self) -> VkResult<VkExecutionScopeGuard>` flushes any prior implicit batch at the scope boundary and binds a unique `scope_id`.
- **Single active scope per `VkBackend` instance**: Runtime 6B admits at most ONE active explicit scope per `VkBackend` instance. Attempting to open an overlapping scope returns `Err(VkBackendError::ExecutionScopeConflict)` without disturbing the active scope.
- **Future Runtime 7 Compatibility**: Because scope state is owned per `VkBackend` / `VkExecutionScopeManager` instance (never global process static state), future multi-request isolation in Runtime 7 can cleanly partition per-request scopes or per-request queues without redesigning the tensor or shader contracts.

---

## 3. Bounded Automatic Batch Boundaries

Unbounded pending command state is explicitly prevented. Before recording each operation, `VkExecutionScopeManager::record_with_batch` enforces automatic flush watermarks:

| Watermark / Trigger | Configuration / Bound | Action Taken |
|---|---|---|
| Explicit scope completion | `scope.finish()` / `scope.finish_and_wait()` | Emits submission-boundary visibility barrier and submits batch |
| Explicit host readback | `Backend::tensor_to_f32_vec(&tensor)` | Emits `ComputeToReadback` barrier on target if recorded, submits batch, waits producer submission, performs D2H transfer |
| Dispatch count watermark | `VkBackendConfig::max_batch_dispatches` (default `128`) | Auto-flushes batch before exceeding cap (`auto_flushes_dispatch_watermark`) |
| Descriptor pressure | `descriptor_pool_sets` (default `2048`) | Auto-flushes at batch cap and proactively reclaims/drains in-flight descriptor sets before deep multi-layer models can exhaust the bounded pool (`auto_flushes_descriptor_pressure`) |
| Transient memory pressure | `max_in_flight_bytes / 2` | Auto-flushes batch to bound recorded transient activations (`auto_flushes_memory_pressure`) |
| GPU status readback & diagnostic separation (Runtime 6C) | `status_readback_{count,bytes}` vs `diagnostic_readback_{count,bytes}` | Tracks 4-byte numerical status checks and qualification-only layerwise observer readbacks separately from normal inference `host_readback_{count,bytes}` |

### Cross-Submission Dependency Chaining
When an execution scope splits across multiple submissions due to a watermark:
- Before submitting batch `N`, `flush_locked` emits `ComputeToComputeAndTransfer` (and/or `FillToComputeAndTransfer`) so all writes in batch `N` are globally visible across submission boundaries.
- Batch `N + 1` submits with `submit_with_wait(Some(prev_timeline_value))` using Vulkan 1.2 timeline semaphores (`VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT`) when timeline semaphores are enabled (both GTX 1650 Ti and Intel UHD Graphics), or drains the prior submission safely when timeline semaphores are unavailable.

---

## 4. Recorded-vs-Submitted Lifetime Guarantees

`VkBuffer` separates two independent reference counters (`VkBufferInner`):
1. `recorded_uses` (retained by `VkRecordedBufferRetention` inside unsubmitted `VkCommandBatch`) -> tracked in `VkMemoryStats::recorded_unsubmitted_bytes`.
2. `in_flight_uses` (retained by `VkBufferRetention` inside submitted `InFlightSubmission`) -> tracked in `VkMemoryStats::in_flight_bytes`, split into `in_flight_transient_bytes` and `in_flight_resident_weight_bytes`.

At `vkQueueSubmit`, `VkRecordedBufferRetention::promote_to_in_flight()` increments `in_flight_uses` **strictly before** decrementing `recorded_uses` (zero-gap atomic handoff). Consequently:
- Dropping any external `VkTensor`, `VkWeight`, or clearing `VkPipelineRegistry` immediately after recording (before `scope.finish()`) keeps all underlying `VkBuffer`, `VkAllocation`, `VkComputePipeline`, `VkDescriptorSetLease`, and `VkStagingBuffer` handles alive until either the batch is discarded safely or the submitted GPU fence signals.
- `VkActivationPool` only recycles a `VkBuffer` when `buffer.is_exclusively_idle()` (`Arc::strong_count == 1`, `recorded_uses == 0`, `in_flight_uses == 0`), guaranteeing zero aliasing with live views or pending GPU work.

---

## 5. Failure, Cancellation & Recovery Semantics

| Failure Stage | Engine Behavior |
|---|---|
| **Pre-submission error** (recording error, `scope.cancel()`, or dropping `VkExecutionScopeGuard` without calling `finish()`) | Unsubmitted `VkCommandBatch` is discarded cleanly (command buffer reset & recycled; recorded buffer retentions dropped immediately); every unpublished `VkTensor` produced by that batch transitions atomically to `VkTensorReadiness::Invalidated` (`tensors_invalidated_on_abort`). Subsequent independent scopes proceed cleanly. |
| **Post-submission wait timeout** (`wait_timeout`) | Returns `Err(VkBackendError::Timeout)`. GPU execution is NOT assumed cancelled; all retained buffers, descriptors, pipelines, and command slots remain alive until a subsequent `wait()` / `poll_complete()` observes fence completion. |
| **Device loss** (`VK_ERROR_DEVICE_LOST`) | Atomically poisons `VkDeviceCore::device_lost`, invalidates affected tensors, and rejects all subsequent operations with `VkBackendError::DeviceLost` without returning stale results or falling back to CPU. |
