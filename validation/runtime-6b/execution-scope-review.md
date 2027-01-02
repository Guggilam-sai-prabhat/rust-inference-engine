# Runtime Milestone 6B — Execution Scope & Resource Lifetime Review

**Applies to:** `backend-vk/src/scope.rs`, `backend-vk/src/command.rs`, `backend-vk/src/buffer.rs`, `backend-vk/src/memory.rs`, `backend-vk/src/tensor.rs`  
**Evidence:** [`results/execution_scope.json`](results/execution_scope.json) · [`results/memory.json`](results/memory.json) · [`results/resource_stability.json`](results/resource_stability.json)

---

## 1. Execution Scope Ownership & Concurrency Model

- **Instance-scoped, never global**: `VkExecutionScopeManager` belongs to a single `VkBackend` instance. There is zero process-global command batch state.
- **Explicit single-active-scope enforcement**: `VkBackend::begin_execution_scope()` opens a scoped `VkExecutionScopeGuard`. Attempting to open an overlapping explicit scope on the same backend fails cleanly with `VkBackendError::ExecutionScopeConflict` without disturbing the active scope (verified on both GPUs).
- **Bounded implicit batching**: Calling `Backend` operators without an explicit scope guard still records into a bounded implicit batch flushed automatically on watermarks or explicit `tensor_to_f32_vec` readback — preserving the hardware-neutral `Backend` trait signature with zero Vulkan command buffer leakage into `engine-models`.

---

## 2. Recorded vs Submitted Lifetime Guarantees

Runtime 6A retained resources after `vkQueueSubmit`. Runtime 6B extends retention across **recorded-but-unsubmitted** commands via `VkRecordedBufferRetention`:

1. Recording a command increments `VkBufferInner::recorded_uses` and accounts unique buffer bytes in `VkMemoryStats::recorded_unsubmitted_bytes`.
2. At `vkQueueSubmit`, `promote_to_in_flight()` increments `in_flight_uses` **strictly before** decrementing `recorded_uses` (zero-gap handoff).
3. Dropping external `VkTensor` handles, `VkWeight` handles, intermediate outputs, or clearing `VkPipelineRegistry` **immediately after recording (before `scope.finish()`)** or **immediately after submission (before fence completion)** is verified safe on both NVIDIA and Intel GPUs under Khronos Validation + Synchronization Validation (`vulkan_execution_scope.rs`).
4. `VkActivationPool` only recycles a `VkBuffer` on `VkTensorInner::drop` when `buffer.is_exclusively_idle()` (`Arc::strong_count == 1 && recorded_uses == 0 && in_flight_uses == 0`), guaranteeing zero aliasing with live views or pending commands.

---

## 3. Memory Budget Accounting & Oversized Weight Policy (`results/memory.json`)

| Accounting Field | What It Tracks | Deduplication & Budget Rule |
|---|---|---|
| `unique_resident_weight_{logical,physical}_bytes` | Live unique `VkWeight` allocations | Cloned `VkWeight` handles (`ptr_eq`) add `0` bytes; subject to `max_device_local_bytes`. |
| `logical_activation_bytes` / `physical_activation_allocation_bytes` | Live device-local activation tensors | Subject to `max_device_local_bytes`; idle recycled buffers bounded by `max_activation_pool_bytes` (`32 MiB`). |
| `scratch_bytes` / `peak_scratch_bytes` | Transient helper/token-ID scratch | Strictly capped by `max_scratch_bytes` (`32 MiB`); rejected before driver allocation if exceeded. |
| `recorded_unsubmitted_bytes` | Buffers retained by active unsubmitted batch | Deduplicated per `VkBuffer::identity_key()`. |
| `in_flight_transient_bytes` | Submitted staging, scratch & activation buffers | Strictly enforced `<= max_in_flight_bytes`. |
| `in_flight_resident_weight_bytes` | Submitted references to already-resident immutable weights | Deduplicated per unique `VkBuffer` across dispatches. Single weights legitimately exceeding `max_in_flight_bytes` (while `<= max_device_local_bytes`, e.g., a 445 MiB vocab head under a small transient cap) use **drain-and-isolate admission** (synchronizing prior submissions first, incrementing `isolated_oversized_weight_admissions`), never bypassing transient limits. |

### Discrete vs Integrated (UMA) Consistency
- On **NVIDIA GTX 1650 Ti** (`discrete_gpu`), device-local allocations map to Heap 0 (`3.87 GiB` VRAM) and staging maps to Heap 1 (`3.92 GiB` Host).
- On **Intel UHD Graphics** (`integrated_gpu`, UMA), both map onto shared Heap 0 (`3.92 GiB`), while `live_allocation_bytes == device_local_bytes + host_visible_bytes` holds strictly with zero double-counting.

---

## 4. Failure Recovery & Resource Stability (`results/resource_stability.json`)

- **Pre-submission cancellation (`scope.cancel()` or implicit `Drop`)**: Discards unsubmitted commands, resets command slot, decrements `recorded_unsubmitted_bytes` to `0`, and atomically marks every unpublished `VkTensor` as `VkTensorReadiness::Invalidated`. Consuming or reading back invalidated tensors fails cleanly with `InvalidTensorState`, while subsequent independent scopes succeed.
- **Repeated stability stress (`100` synthetic chains + `1,000` repeated dispatches + `100` clones/reshapes/slices/grouped ops under constrained `32 MiB` budget)**:
  - **NVIDIA GTX 1650 Ti**: `1,776` descriptor reuses / `24` allocated (`1` pool), `1,794` pipeline cache hits / `6` created, `256` command buffer reuses / `2` allocated, `842` activation pool hits, peak backing `12.0 MiB` (flat), teardown **`0` live bytes / `0` allocations / `0` backing bytes**.
  - **Intel UHD Graphics**: `1,776` descriptor reuses / `24` allocated (`1` pool), `1,794` pipeline cache hits / `6` created, `256` command buffer reuses / `2` allocated, `842` activation pool hits, peak backing `12.0 MiB` (flat), teardown **`0` live bytes / `0` allocations / `0` backing bytes**.
