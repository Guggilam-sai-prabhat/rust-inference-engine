# Runtime Milestone 6A — Native Vulkan Unsafe Safety Review

**Target Crate:** `backend-vk/` (`engine-backend-vk`)  
**Workspace Safety Policy Preserved:** All 13 existing `#![forbid(unsafe_code)]` crates remain `#![forbid(unsafe_code)]`. `engine-cpu-kernels` and `engine-weights` (including experimental `--allow-experimental-mapped`) are completely unchanged and separate from this review.  
**Audit Date:** 2026-12-31  

---

## 1. Crate & Module Inventory of `unsafe` Code

`backend-vk/src/lib.rs` enforces `#![deny(unsafe_code)]`, plus workspace lints `unsafe_op_in_unsafe_fn = "deny"` and `clippy::undocumented_unsafe_blocks = "deny"`.

- **Zero-`unsafe` modules inside `backend-vk` (9 modules):**
  `config.rs`, `error.rs`, `capabilities.rs`, `memory.rs`, `resource.rs`, `staging.rs`, `transfer.rs`, `diagnostics.rs`, `backend.rs`.
- **Audited private FFI boundary modules inside `backend-vk` (10 modules):**
  `instance.rs`, `device.rs`, `allocator.rs`, `buffer.rs`, `shader.rs`, `descriptor.rs`, `pipeline.rs`, `sync.rs`, `profiler.rs`, `command.rs`.

No public API of `engine-backend-vk` exposes raw `ash::vk::*` handles, raw pointers, or unchecked `&mut [u8]` slices into mapped GPU memory.

---

## 2. Verification of Required Invariants

| Safety Invariant | Mechanism Enforced | Verification Evidence |
|---|---|---|
| **Handle validity & parent lifetime** | Acyclic `Arc` hierarchy: every child resource holds `Arc<VkDeviceCore>`, and `VkDeviceCore` holds `Arc<VkInstanceInner>`. Child `Drop` always precedes `vkDestroyDevice` and `vkDestroyInstance`. | Code audit + Khronos Validation Layer (`0` leak/lifetime errors across repeated create/destroy cycles). |
| **Partial-construction cleanup** | Multi-step constructors (`instance`, `allocator`, `buffer`, `pipeline`, `command`) explicitly destroy intermediate handles and roll back budget reservations on any error before returning `Err`. | Unit & failure-injection tests (`vulkan_memory.rs`, `vulkan_resource_lifetime.rs`). |
| **Pointer validity, bounds & alignment** | Mapped host memory is accessed exclusively through `VkAllocation::write_host_bytes` / `read_host_bytes` after `checked_add` bounds checks against `logical_size <= backing_block_size`; non-coherent memory aligns suballocations to `lcm(req.alignment, nonCoherentAtomSize)` and flushes/invalidates via `align_non_coherent_range`. | Unit tests in `memory.rs`, `allocator.rs`, `buffer.rs`; byte-for-byte H2D/D2H conformance tests. |
| **No uncontrolled host/GPU aliasing** | `VkBuffer` never hands out safe `&mut [u8]` into mapped memory; `write_host_bytes`/`read_host_bytes` reject any buffer with `is_in_flight() == true`; readbacks wait for fence completion prior to copying out. | `buffer.rs` enforcement + Khronos Synchronization Validation (`0` errors). |
| **External synchronization** | `VkQueue`, `VkCommandPool`, `VkDescriptorPool`, and `AllocatorInner` are strictly wrapped in `Mutex`; callbacks in `instance.rs` wrap FFI body in `catch_unwind` and reclaim `Arc::from_raw` strictly AFTER `vkDestroyDebugUtilsMessengerEXT`. | Code audit + validation layer execution. |
| **In-flight resource lifetime & deferred release** | `VkCommandBatch` attaches `VkBufferRetention`, `VkComputePipeline`, `VkDescriptorSetLease`, and `VkStagingBuffer` into `InFlightSubmission` tracked by `VkCommandExecutor`. Dropping external `VkBuffer`, `VkComputePipeline`, or `VkSubmission` handles early defers destruction until fence signals. | `vulkan_resource_lifetime.rs` tests + Khronos Validation Layer (`0` errors). |
| **Timeout safety** | `vkWaitForFences` returning `VK_TIMEOUT` marks submission `TimedOutStillInFlight` and returns `Err(VkBackendError::Timeout)` WITHOUT releasing, resetting, or recycling any fence, command buffer, descriptor set, staging buffer, or retained allocation. | `sync.rs` unit tests + `vulkan_synchronization.rs`. |
| **Device-lost containment** | Any `VK_ERROR_DEVICE_LOST` flips `VkDeviceCore::device_lost` atomically (`Ordering::Release`), immediately rejecting subsequent submissions without falsely claiming completion or falling back to CPU. | Controlled simulated device-lost test (`vulkan_synchronization.rs`). |
| **SPIR-V validation before driver call** | Embedded shaders are offline-validated with `spirv-val --target-env vulkan1.2`; `validate_spirv_bytes` checks alignment, magic, version compatibility, ID bound, and instruction stream framing before `vkCreateShaderModule`. | `shader.rs` unit tests + `backend-vk/shaders/manifest.json`. |
| **Zero-length buffer safety** | `VkBuffer` of size `0` holds `raw_buffer = None` and never invokes `vkCreateBuffer(size=0)`, `vkCmdCopyBuffer(size=0)`, or zero-range descriptor bindings. | `vulkan_memory.rs` + `vulkan_transfer.rs`. |

---

## 3. Explicit Scope Boundaries & Unapproved Separate Items

- **Experimental mapped weight storage (`weights/src/snapshot.rs`):** Untouched by Runtime 6A and remains **`PENDING MAINTAINER APPROVAL`** behind `--allow-experimental-mapped` (see `validation/runtime-5d4/mapped-storage-safety-review.md`).
- **Physical non-coherent memory:** Neither development GPU exposes a non-coherent `HOST_VISIBLE` memory type; pure range-alignment and atom-isolation logic is verified via unit tests, while physical non-coherent driver execution remains `UNSUPPORTED` on the current test host.
- **Physical `VK_ERROR_DEVICE_LOST`:** We intentionally do not crash the physical Windows WDDM GPU driver; device-lost state propagation is qualified via controlled state injection (`inject_simulated_device_lost_for_test`) and explicitly distinguished from physical hardware reset recovery.
