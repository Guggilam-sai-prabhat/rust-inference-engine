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

## 4. Future GPU Weight Residency Contract (Runtime 6C/6D Design)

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
4. No full weight residency manager changes are implemented in Runtime 6A; `VkTransferEngine::upload_from_reader` demonstrates the bounded chunk upload boundary over synthetic validated payloads.
