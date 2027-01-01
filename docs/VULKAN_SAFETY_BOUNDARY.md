# Vulkan Safety Boundary Architecture (`engine-backend-vk`)

**Milestone:** Runtime Milestone 6A — Native Vulkan Backend Foundation  
**Crate Scope:** `backend-vk/` (`engine-backend-vk`)  
**Workspace Policy:** All 13 existing `#![forbid(unsafe_code)]` crates remain `#![forbid(unsafe_code)]`. `engine-cpu-kernels` and `engine-weights` (including the unapproved experimental mapped-storage gate) remain completely untouched.

---

## 1. Crate-Level Lint & Isolation Policy

| Crate | Unsafe Policy | Role in Runtime 6A |
|---|---|---|
| `engine-tensor`, `engine-format`, `engine-backend`, `engine-backend-cpu`, `engine-models`, `engine-kvcache`, `engine-tokenizer`, `engine-sampler`, `engine-cli`, `engine-conformance`, `engine-scheduler`, `engine-server` | `#![forbid(unsafe_code)]` | 100% safe Rust; zero raw Vulkan handles or FFI. |
| `engine-weights` | `#![deny(unsafe_code)]` (unchanged) | Unchanged; experimental `--allow-experimental-mapped` remains pending separate maintainer sign-off. |
| `engine-cpu-kernels` | `#![deny(unsafe_code)]` (unchanged) | Unchanged CPU SIMD intrinsic leaf crate. |
| `engine-backend-vk` | `#![deny(unsafe_code)]` + `unsafe_op_in_unsafe_fn = "deny"` + `clippy::undocumented_unsafe_blocks = "deny"` | Narrow, audited FFI boundary isolating all Vulkan driver calls behind safe RAII wrappers. |

---

## 2. Pure-Safe vs Audited FFI Modules inside `engine-backend-vk`

### Zero-`unsafe` Modules (Pure Safe Rust)
- `config.rs` — configuration, device selectors, budget validation
- `error.rs` — structured `VkBackendError` & hardware-neutral mapping
- `capabilities.rs` — device selection, queue selection, feature admission, UMA/non-coherent detection
- `memory.rs` — checked alignment, `align_non_coherent_range`, memory type selection, `VkBudgetLedger`
- `resource.rs` — `DeferredReleaseQueue`
- `staging.rs` — bounded reusable `VkStagingPool` & `VkStagingBuffer`
- `transfer.rs` — `VkTransferEngine` chunked upload/download/copy orchestration
- `diagnostics.rs` — `VkDeviceContext` facade, inspection reports, end-to-end GPU self-test
- `backend.rs` — fail-closed `engine_backend::Backend` adapter (`VkBackend`)

### Audited FFI Modules (Targeted `#[allow(unsafe_code)]` with `// SAFETY:` Proof Blocks)
1. **`instance.rs`**: Dynamic loader (`ash::Entry::load`), headless `vkCreateInstance`, physical device queries, optional `VK_EXT_debug_utils` messenger + `catch_unwind` callback, ordered `Drop` (messenger destroyed & `Arc::from_raw` reclaimed strictly before `vkDestroyInstance`).
2. **`device.rs`**: `vkCreateDevice`, `vkGetDeviceQueue`, `vkGetPhysicalDeviceMemoryProperties2`, ordered `Drop` (`vkDeviceWaitIdle` if not lost, then `vkDestroyDevice` only after all child `Arc<VkDeviceCore>` holders drop).
3. **`allocator.rs`**: `vkGetBufferMemoryRequirements2`, `vkAllocateMemory`, `vkMapMemory`, `vkBindBufferMemory`, `vkFlushMappedMemoryRanges`, `vkInvalidateMappedMemoryRanges`, bounded `ptr::copy_nonoverlapping`, `vkUnmapMemory`, `vkFreeMemory`.
4. **`buffer.rs`**: `vkCreateBuffer` (never called for 0-byte buffers), `vkDestroyBuffer` strictly prior to dropping backing `VkAllocation`.
5. **`shader.rs`**: `vkCreateShaderModule` (only after `validate_spirv_bytes` framing/alignment/version validation), `vkDestroyShaderModule`.
6. **`descriptor.rs`**: `vkCreateDescriptorPool`, `vkAllocateDescriptorSets`, `vkUpdateDescriptorSets` (only on freshly allocated or post-completion recycled sets), `vkDestroyDescriptorPool`.
7. **`pipeline.rs`**: `vkCreateDescriptorSetLayout`, `vkCreatePipelineLayout`, `vkCreateComputePipelines`, ordered `Drop` (`pipeline` -> `pipeline_layout` -> `descriptor_set_layout`).
8. **`sync.rs`**: `vkCreateSemaphore` (optional Vulkan 1.2 timeline semaphore), `vkGetSemaphoreCounterValue`, `vkDestroySemaphore`.
9. **`profiler.rs`**: `vkCreateQueryPool` (`TIMESTAMP`), `vkGetQueryPoolResults` (only after fence completion), `vkDestroyQueryPool`.
10. **`command.rs`**: `vkCreateCommandPool`, `vkAllocateCommandBuffers`, `vkBeginCommandBuffer`, `vkCmdCopyBuffer`, `vkCmdPipelineBarrier`, `vkCmdBindPipeline`, `vkCmdBindDescriptorSets`, `vkCmdPushConstants`, `vkCmdDispatch`, `vkCmdResetQueryPool`, `vkCmdWriteTimestamp`, `vkEndCommandBuffer`, `vkQueueSubmit`, `vkWaitForFences`, `vkGetFenceStatus`, `vkResetCommandBuffer`, `vkResetFences`, ordered `Drop`.

---

## 3. Mandatory Safety Invariants Enforced at the Boundary

1. **Acyclic RAII Destruction Hierarchy**:
   ```text
   VkBuffer / VkAllocation / VkComputePipeline / VkDescriptorSetLease / VkSubmission
        |
        v (Arc)
   VkDeviceCore (logical VkDevice)
        |
        v (Arc)
   VkInstanceInner (VkInstance + DebugUtilsMessenger + ash::Entry)
   ```
   Every child handle holds an `Arc<VkDeviceCore>`, and `VkDeviceCore` holds `Arc<VkInstanceInner>`. Rust's `Drop` order guarantees parent handles always outlive all children, with zero `Arc` reference cycles.
2. **In-Flight Resource Lifetime**:
   - `VkCommandBatch` attaches `VkBufferRetention`, `VkComputePipeline`, `VkDescriptorSetLease`, and `VkStagingBuffer` into `InFlightSubmission`, stored inside `VkCommandExecutor::active_submissions`.
   - Dropping user `VkBuffer`, `VkComputePipeline`, or `VkSubmission` handles early NEVER frees GPU resources before fence completion.
   - A `vkWaitForFences` timeout returns `Err(VkBackendError::Timeout)` WITHOUT recycling fences, command buffers, descriptors, staging buffers, or retained allocations.
3. **No Unrestricted Host/GPU Memory Aliasing**:
   - `VkBuffer` NEVER returns a raw `&mut [u8]` slice into persistently mapped `HOST_VISIBLE` memory.
   - Host reads and writes go exclusively through validated `write_host_bytes` / `read_host_bytes`, which reject buffers currently flagged `is_in_flight()` and enforce bounds + non-coherent `nonCoherentAtomSize` flush/invalidate rules.
   - Non-coherent suballocations align offsets and sizes to `lcm(mem_reqs.alignment, nonCoherentAtomSize)`, preventing two live buffers from sharing a flush/invalidate atom granule.
4. **Cross-Device Isolation**:
   - Every created logical device receives a unique `VkDeviceId`. All buffer copy, barrier, descriptor binding, and dispatch operations reject handles belonging to another logical device (`VkBackendError::CrossDeviceResource`).
5. **External Synchronization & Partial-Construction Cleanup**:
   - `VkQueue`, `VkCommandPool`, `VkDescriptorPool`, and `AllocatorInner` are guarded by `Mutex`.
   - Every multi-step constructor (`instance`, `allocator`, `buffer`, `pipeline`, `command`) explicitly destroys intermediate handles and rolls back budget reservations on error.
6. **Device-Lost Containment**:
   - Any `VK_ERROR_DEVICE_LOST` flips `VkDeviceCore::device_lost` atomically (`Ordering::Release`), immediately rejecting subsequent submissions (`VkBackendError::DeviceLost`) without falsely marking pending work complete or falling back to CPU.
