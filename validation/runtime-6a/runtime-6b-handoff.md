# Runtime Milestone 6B Handoff — Native Dense Vulkan Tensor Operators

**From:** Runtime Milestone 6A — Native Vulkan Backend Foundation  
**To:** Runtime Milestone 6B — Native Dense Vulkan Tensor Operators (`F32` / `F16` / `BF16` linear, `rms_norm`, `rope_split_half`, `swiglu`, `add`, `embedding_lookup`, `slice_last_row`)  
**Status:** Foundation infrastructure qualified on physical hardware; LLM inference operators intentionally left unimplemented (`VkBackend::capabilities()` advertises empty slices `&[]`).

---

## 1. Available Vulkan Foundation Infrastructure APIs (`engine-backend-vk`)

Runtime 6B builds directly on top of the safe, RAII-owned foundation already verified under Khronos Validation + Synchronization Validation:

| Subsystem | Ready-to-Use Public / Crate APIs | Notes for Runtime 6B |
|---|---|---|
| **Instance & Device** | `VkInstanceContext`, `VkDeviceContext`, `VkBackendConfig`, `VkDeviceSelector` | Headless Vulkan 1.2 initialization, deterministic GPU selection (`Auto`, `Index`, `Uuid`), software opt-in gate, `VkDeviceId` cross-device enforcement, `VK_ERROR_DEVICE_LOST` containment. |
| **Capability Negotiation** | `VkDeviceCapabilities`, `VkOptionalHardwareFeatures`, `VkEnabledRuntimeFeatures`, `VkImplementedCapabilities` | Hardware-supported optional features (`storage_buffer_16bit_access`, `shader_float16`, `subgroup_size = 32`, `subgroup_arithmetic`, `storage_buffer_8bit_access`, `shader_int8`) are already probed cleanly. Runtime 6B can selectively enable `storage_buffer_16bit_access` / `shader_float16` ONLY on devices that report hardware support, falling back cleanly to portable Vulkan 1.2 FP32 storage/unpack shaders otherwise! |
| **GPU Memory & Buffers** | `VkMemoryManager`, `VkMemoryBudgetConfig`, `VkBuffer`, `VkBufferUsage`, `VkMemoryLocation`, `VkMemoryStats` | Bounded 16 MiB coalescing slab suballocator + dedicated fallback for large weight tensors, strict pre-allocation budget admission & rollback, zero-length buffer sentinels, `Arc`-shared `Clone` handles (matches tied `token_embedding.weight` / `output.weight` zero-duplication!), non-coherent range helpers, advisory `VK_EXT_memory_budget` queries. |
| **Staging & Transfers** | `VkStagingPool`, `VkTransferEngine` (`upload_bytes`, `upload_from_reader`, `download_bytes`, `copy_buffer`) | Bounded chunked H2D/D2H/D2D transfers; `upload_from_reader` provides the exact streaming boundary for future `WeightSource` -> bounded staging -> device-local VRAM weight upload without full-model host duplication. |
| **Shaders & Pipelines** | `validate_spirv_bytes`, `VkShaderModule`, `VkComputePipeline`, `VkComputePipelineDesc`, `VkPipelineRegistry`, `VkPushConstants`, `compute_dispatch_groups_1d`, `validate_dispatch_groups` | Offline `glslc` + `spirv-val --target-env vulkan1.2` pipeline (`backend-vk/shaders/build_shaders.ps1`), checked-in SPIR-V manifest with SHA-256 digests, bounded in-memory pipeline cache with hit tracking. |
| **Descriptors** | `VkDescriptorManager`, `VkStorageBinding`, `VkDescriptorSetLease` | Immutable-per-submission descriptor sets validated against device ID, `STORAGE` usage, `minStorageBufferOffsetAlignment`, and `maxStorageBufferRange`, recycled strictly post-fence-completion. |
| **Command Batching & Sync** | `VkCommandExecutor`, `VkCommandBatch`, `VkSubmission`, `VkBarrierKind` | Single-queue compute+transfer command recording, explicit memory/buffer barriers (`UploadToCompute`, `ComputeToCompute`, `ComputeReadToWrite`, `ComputeToReadback`, `TransferToHost`), fence + optional timeline semaphore tracking, `max_in_flight_submissions` throttling, in-flight retention, deferred release accounting. |
| **Profiling** | `VkProfiler`, `VkExecutionStats`, `VkSubmissionTiming` | Separates measured GPU execution time (via 64-bit / 36-bit wrap-safe timestamp queries), CPU recording time, CPU submission time, CPU wait time, and wall time. |

---

## 2. Recommended Runtime 6B Integration Pattern

1. **Device-Resident `VkTensor` & `VkWeight`**:
   - Replace placeholder `VkWeight` and `VkTensor` inside `backend-vk/src/backend.rs` with wrappers around `VkBuffer` (`VkMemoryLocation::DeviceLocal`) + shape/dtype/encoding metadata.
   - `Backend::reshape` and `Backend::Weight::clone` become `O(1)` `Arc` handle clones (zero VRAM copy, zero GPU dispatch!).
   - Keep intermediate layer activations strictly in device-local VRAM; perform host readback ONLY inside `Backend::tensor_to_f32_vec` (called by `DecoderModel` solely for MoE routers and final next-token logits).
2. **Command Batching Strategy for Transformer Forward Passes**:
   - Do **not** submit and `vkWaitForFences` after every individual operator (`rms_norm`, `linear`, `rope`, `swiglu`, `add`) — per-op synchronous submission costs `~50–150 µs` per dispatch on Windows WDDM!
   - Instead, maintain an active `Mutex<Option<VkCommandBatch>>` inside `VkBackend` (or a per-forward batch accumulator) that records dependent dispatches + `ComputeToCompute` barriers into ONE command buffer and flushes/submits automatically on `tensor_to_f32_vec`, `commit_kv_cache`, or when batch dispatch count / in-flight memory reaches a configurable watermark!
   - `Backend::linear_grouped` (`Q/K/V` and `Gate/Up`) records all sibling projections against the shared input buffer before inserting a single `ComputeToCompute` barrier.
3. **Numerical & Qualification Discipline for Runtime 6B**:
   - Keep `CpuReferenceBackend` (`ScalarReference`) and `ExactFp32Simd` as permanent golden numerical oracles (Comparison A: `VkBackend` vs `CpuReferenceBackend` per operator and per layer).
   - Start with portable Vulkan 1.2 dense FP32 compute shaders (`F32`, software-unpacked `F16`/`BF16` from `uint` storage buffers so zero optional extensions are mandatory), then add optional `VK_KHR_16bit_storage` / `shaderFloat16` and subgroup-accelerated matvec/matmul paths gated strictly by `VkEnabledRuntimeFeatures`!
   - Update `VkBackend::capabilities()` and `VkImplementedCapabilities` **only** for dtypes and operators that have passed differential conformance and Khronos Synchronization Validation.
4. **Memory Accounting & Future Residency (6C/6D)**:
   - Keep `live_allocation_bytes`, `in_flight_bytes`, and `deferred_release_bytes` strictly accounted against `VkMemoryBudgetConfig`.
   - Before implementing GPU weight eviction/streaming (Runtime 6C/6D), review the minimal `Backend` synchronization/reclamation extension identified in [backend-contract-audit.md](backend-contract-audit.md).
