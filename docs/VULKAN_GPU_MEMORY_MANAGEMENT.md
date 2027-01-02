# Vulkan GPU Memory Management & Future Residency Contract

**Applies to:** `backend-vk/src/memory.rs`, `backend-vk/src/allocator.rs`, `backend-vk/src/buffer.rs`, `backend-vk/src/staging.rs`, `backend-vk/src/transfer.rs`  
**References:** Khronos Vulkan 1.2 Specification (Chapter 11: Memory Allocation) · [Khronos Vulkan Guide — Memory Management](https://docs.vulkan.org/guide/latest/memory_allocation.html)

---

## 1. Explicit Separation of Memory Domains

```text
Host System RAM (CPU slices, WeightSource, RIF 1.1 files)
        |
        v  (bounded chunk <= staging_chunk_bytes, e.g. 4 MiB)
Host-Visible Staging Buffer (VkStagingPool, UploadStaging / ReadbackStaging)
        |
        v  (vkCmdCopyBuffer + UploadToCompute / TransferToHost barrier)
Device-Local GPU Buffer (VkBuffer / VkMemoryLocation::DeviceLocal)
        |
        v  (vkCmdDispatch compute storage buffers)
Compute Shaders (device-resident intermediates; zero unnecessary CPU readbacks)
```

### Discrete VRAM vs Unified Memory Architecture (UMA)
- **Discrete GPUs** (e.g., NVIDIA GeForce GTX 1650 Ti):
  - Heap 0 (`3.87 GiB`, `DEVICE_LOCAL`): primary compute storage (`DeviceLocal`).
  - Heap 1 (`3.92 GiB`, system host memory): `UploadStaging` (`HOST_VISIBLE | HOST_COHERENT`) and `ReadbackStaging` (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`).
  - Heap 2 (`246 MiB`, `DEVICE_LOCAL | HOST_VISIBLE` BAR aperture): optional `HostVisibleCompute`.
- **Integrated / UMA GPUs** (e.g., Intel UHD Graphics):
  - Heap 0 (`3.92 GiB`, `DEVICE_LOCAL`): shared physical memory backing both `DEVICE_LOCAL`-only and `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT [| HOST_CACHED]` memory types.
  - `VkBudgetLedger` classifies allocations by logical placement (`DeviceLocal` vs `HostVisible`/`Staging`) and tracks per-physical-heap totals without double-counting shared UMA heaps.

---

## 2. Explicit Engine Memory Budgets & Advisory Driver Telemetry

`VkMemoryBudgetConfig` enforces hard admission limits **before** `vkAllocateMemory`:
- `max_device_local_bytes` (default `2 GiB`)
- `max_host_visible_bytes` (default `512 MiB`)
- `max_staging_bytes` (default `64 MiB`, validated `<= max_host_visible_bytes`)
- `max_in_flight_bytes` (default `256 MiB`)
- `max_allocation_count` (default `1024`, clamped to `device.limits.max_memory_allocation_count`)
- `slab_size_bytes` (default `16 MiB`) & `staging_chunk_bytes` (default `4 MiB`)

### `VK_EXT_memory_budget` Handling
- When supported (both GTX 1650 Ti and Intel UHD Graphics expose `VK_EXT_memory_budget`), `VkMemoryManager::stats()` queries live per-heap `heapBudget` and `heapUsage` and reports them as **advisory driver telemetry** (`advisory_driver_budget_bytes`, `advisory_driver_usage_bytes`).
- Driver-reported budgets are advisory estimates that change dynamically with other OS workloads. They are **never** treated as exact free VRAM measurements, and a successful preflight never assumes `vkAllocateMemory` cannot fail — driver failures roll back engine budget reservations atomically.

---

## 3. Bounded Suballocating Slab Allocator & Non-Coherent Memory

- **Why bounded slabs + dedicated fallback?** Vulkan limits `maxMemoryAllocationCount` (e.g., `4,096` on GTX 1650 Ti). Creating an unbounded dedicated `VkDeviceMemory` per tensor exhausts driver allocation limits.
- **Policy**:
  - Allocations `<= slab_size_bytes / 2` (unless `VkMemoryDedicatedRequirements::requires_dedicated_allocation == true`) suballocate from a matching `(memory_type_index, location)` slab with coalescing free spans and checked alignment (`align_up`).
  - Large buffers (`> slab_size_bytes / 2`) or buffers requiring dedicated memory receive controlled dedicated blocks freed immediately back to the driver upon drop.
  - Reusable free slab capacity is explicitly separated in `VkMemoryStats` (`reusable_pool_bytes`) from live logical allocations (`live_allocation_bytes`), and all slabs are freed on `VkDeviceContext::drop` or `reclaim_idle_memory()`.
- **Non-Coherent `HOST_VISIBLE` Correctness**:
  - For `!HOST_COHERENT` memory types, suballocation alignment and size round up to `lcm(mem_reqs.alignment, nonCoherentAtomSize)` so no two live allocations share an atom granule (preventing host/device cache-line data races).
  - `align_non_coherent_range` aligns `[offset, offset + size)` outward to `nonCoherentAtomSize` while clamping `end` to `allocation_size` (satisfying `VUID-VkMappedMemoryRange-size-01390`), handling zero-length no-ops and checked overflow.
  - Writes flush via `vkFlushMappedMemoryRanges` before GPU consumption; reads invalidate via `vkInvalidateMappedMemoryRanges` only after fence completion.
  - **Honest Hardware Coverage Note**: Neither physical GPU on the qualification host (GTX 1650 Ti, Intel UHD Graphics) exposes a non-coherent `HOST_VISIBLE` memory type; therefore the range-alignment and flush/invalidate logic is verified via pure unit tests, while physical non-coherent execution is explicitly marked `UNSUPPORTED` / unavailable on the host GPUs.

---

## 4. Runtime 6B & 6C Tensor, Weight, KV Cache, Scratch & In-Flight Memory Accounting

Runtime Milestones 6B and 6C extend `VkBudgetLedger` and `VkMemoryStats` with fine-grained role separation (`VkBufferRole::{General, ResidentWeight, KvCache, Activation, Scratch, Staging}`):

- **Unique Resident Weights**: `unique_resident_weight_logical_bytes` (canonical RIF payload bytes) and `unique_resident_weight_physical_bytes` (including 4-byte tail padding for odd 16-bit counts). Cloning a `VkWeight` increments `Arc` only and NEVER inflates weight bytes.
- **Device-Local FP32 KV Cache (`VkBufferRole::KvCache`)**: `kv_cache_logical_bytes`, `kv_cache_physical_bytes`, `peak_kv_cache_physical_bytes`, and `in_flight_kv_cache_bytes`. Sized strictly by `kv_heads`, budgeted against `max_kv_cache_bytes` and `max_device_local_bytes`, and accounting for temporary `old + new` allocation overlap during atomic device-local growth migration (`VkKvCache::memory_details`).
- **Activations & Recycling**: `logical_activation_bytes`, `physical_activation_allocation_bytes`, and `peak_activation_allocation_bytes`, plus bounded post-completion recycling via `VkActivationPool` (`max_activation_pool_bytes`, default `32 MiB`) which only recycles buffers proven exclusively idle (`!is_recorded() && !is_in_flight() && Arc::strong_count == 1`).
- **Conservative Model Memory Preflight**: `VkBackend::estimate_dense_model_memory` estimates unique weights + padding + allocator slab overhead + KV cache + peak concurrent activations + attention scratch (+ shared host staging on UMA devices) before uploading weights.
- **Scratch Budget**: `scratch_bytes`, `peak_scratch_bytes`, and `budget_scratch_bytes` (`VkBackendConfig::max_scratch_bytes`, default `32 MiB`), enforced strictly before allocating transient token ID, RoPE `inv_freq`, or 4-byte numerical status buffers. Online softmax uses `0 B` global attention score scratch.
- **Recorded vs Submitted In-Flight Accounting & Deduplication**:
  - `recorded_unsubmitted_bytes`: buffers retained by recorded-but-unsubmitted `VkCommandBatch` commands (`VkRecordedBufferRetention`), deduplicated per unique `VkBuffer` identity so referencing the same immutable `VkWeight` across 10 dispatches counts it at most once.
  - `in_flight_transient_bytes`, `in_flight_resident_weight_bytes`, and `in_flight_kv_cache_bytes`: strictly separates transient staging/activation/scratch buffers from already-resident immutable weight and persistent KV cache allocations.
  - **Multi-layer pipelining & oversized resident weights**: `max_in_flight_bytes` strictly bounds all transient in-flight memory (`in_flight_transient_bytes + incoming_transient <= max_in_flight_bytes`), while allowing resident weights and persistent KV cache buffers (already admitted under `max_device_local_bytes`) to pipeline cleanly across multi-layer command batches; any single resident weight larger than `max_in_flight_bytes` (e.g., a 272 MiB vocabulary table) drains prior submissions and executes in isolation (`isolated_oversized_weight_admissions`).

---

## 5. Future GPU Weight Residency Contract (Runtime 6C/6D Design)

Future integration of `engine_models::WeightResidencyManager` with `backend-vk` preserves RIF 1.1 unchanged:

```text
RIF 1.1 Canonical Owner (WeightSource)
        |
        v  (bounded chunk via VkTransferEngine::upload_from_reader; zero full-model host copy!)
Bounded Host Staging Buffer (VkStagingPool)
        |
        v  (vkCmdCopyBuffer + UploadToCompute barrier)
Device-Local VkWeight (Arc<VkBufferInner>, canonical dense or packed block bytes verbatim)
        |
        v  (Clone shares VRAM handle for tied token_embedding.weight / output.weight)
Compute Shaders (selective active MoE experts, dense layers, streaming/hybrid eviction)
```

### Critical Distinction: Logical Eviction vs Physical VRAM Reclamation
1. On CPU, dropping an evicted `CpuWeight` releases host memory synchronously.
2. On Vulkan, evicting a `VkWeight` from the LRU cache while an asynchronous command batch still references it performs **logical eviction** immediately, while physical VRAM remains accounted under `deferred_release_bytes` until GPU completion!
3. Future GPU residency admission MUST count `live_allocation_bytes + deferred_release_bytes` against the VRAM budget and invoke a backend synchronization/reclamation hook before retrying budget-constrained uploads.
4. No full weight residency manager changes are implemented in Runtime 6B; dense resident weight upload (`VkBackend::upload_dense_weight` / `upload_shared_weight`) uses bounded chunked staging transfers and establishes the verified upload foundation for Runtime 6C/6D.
