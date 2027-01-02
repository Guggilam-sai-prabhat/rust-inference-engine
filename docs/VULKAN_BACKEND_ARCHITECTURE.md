# Native Vulkan Backend Architecture (Runtime Milestones 6A & 6B)

**Crate:** `backend-vk/` (`engine-backend-vk`)  
**Dependency Footprint:** `ash 0.38.0+1.3.281` (`MIT OR Apache-2.0`, dynamic loader feature `loaded` + `debug`) and `libloading 0.8.9` (`ISC`). Zero external inference runtime dependencies; zero runtime shader compiler dependencies; zero Vulkan SDK requirement for CPU-only builds or CPU inference.

---

## 1. Architectural Scope & Hardware-Neutral Boundary

Runtime Milestones 6A and 6B build the vendor-neutral Vulkan 1.2 headless compute foundation and native dense tensor operators (`F32`/`F16`/`BF16` weights, `FP32` activations and accumulation) beneath the existing hardware-neutral `engine-backend` contract:

```mermaid
flowchart TB
    CLI["engine-cli (#![forbid(unsafe_code)])<br/>devices | gpu inspect | gpu self-test | gpu benchmark | generate"]
    MOD["engine-models (#![forbid(unsafe_code)])<br/>DecoderModel, DecoderPreflight, WeightResidencyManager"]
    BE["engine-backend (#![forbid(unsafe_code)])<br/>Backend trait, ExecutionCapabilities, BackendError"]
    CPU["engine-backend-cpu + engine-cpu-kernels<br/>Existing Qualified CPU Default (Unchanged)"]

    subgraph VK["engine-backend-vk (#![deny(unsafe_code)], audited private FFI)"]
        VKB["VkBackend (Runtime 6B Dense Operators + Fail-Closed Model Gate)"]
        TEN["VkTensor (FP32 Device Activations) + VkWeight (F32/F16/BF16) + VkActivationPool"]
        SCP["VkExecutionScopeManager + VkExecutionScopeGuard (Bounded Command Batching)"]
        CTX["VkDeviceContext (Safe RAII Facade)"]
        INST["VkInstanceContext + ValidationLog"]
        DEV["VkDeviceCore (Vulkan 1.2 Logical Device + Single Compute Queue)"]
        MEM["VkMemoryManager + VkBudgetLedger + Slab Suballocator"]
        BUF["VkBuffer (RAII, Arc-shared, Recorded & In-Flight Retention)"]
        STG["VkStagingPool + VkTransferEngine (Chunked H2D / D2H / D2D)"]
        SHD["VkShaderModule (25 Validated Embedded SPIR-V 1.5 Shaders)"]
        PIP["VkPipelineRegistry + VkDescriptorManager (Canonical Set Layouts)"]
        CMD["VkCommandExecutor + VkCommandBatch + VkSubmission + Barriers"]
        PRF["VkProfiler + GPU Timestamp Query Pools"]
    end

    CLI --> MOD
    CLI -. optional vulkan feature .-> VKB
    CLI -. fail-closed --backend vulkan .-> VKB
    MOD --> BE
    BE --> CPU
    BE --> VKB
    VKB --> TEN
    VKB --> SCP
    VKB --> CTX
    SCP --> CMD
    TEN --> BUF
    CTX --> DEV
    DEV --> INST
    CTX --> MEM
    CTX --> STG
    CTX --> PIP
    CTX --> CMD
    CTX --> PRF
    MEM --> BUF
    PIP --> SHD
    CMD --> BUF
    CMD --> PIP
    STG --> CMD
```

### Preserved Invariants
- **RIF 1.1 unchanged**: No GPU-specific container format or persistent weight repacking; F16 and BF16 weights stay stored in their original 2-byte dense format (with bounded 0- or 2-byte physical tail padding for 32-bit storage words).
- **CPU independence**: `engine-cli` supports `--no-default-features` (removing `engine-backend-vk` and `ash` entirely), and default CPU commands (`engine generate --model ...`) never load `vulkan-1.dll` / `libvulkan.so.1`.
- **Device-resident intermediates & explicit readback**: Chained dense GPU tensor operations execute entirely in device-local VRAM inside bounded command batches without intermediate host readbacks; `Backend::tensor_to_f32_vec` is the explicit synchronization and D2H readback boundary.
- **Fail-closed GPU full-model execution**: `VkBackend::capabilities()` continues to advertise empty supported full-model dtype slices (`&[]`) and `max_context_len = 0` (`supports_full_model_execution() == false`) so `DecoderPreflight` rejects premature full LLM GPU inference until Runtime 6C implements GPU `causal_gqa` and GPU `KvCache`.
- **Out of scope in 6B**: GPU attention, GPU KV cache, full end-to-end GPU text generation (Runtime 6C); quantized block shaders (`Q4_0`..`Q6_K`, Runtime 6D+); GPU MoE routing/experts and streaming GPU weight residency (Runtime 6E+).

---

## 2. Subsystem Ownership & Lifetimes

```mermaid
flowchart LR
    B["VkBuffer (external handle)"] --> BI["Arc&lt;VkBufferInner&gt;"]
    S["VkSubmission (caller handle)"] --> IFS["InFlightSubmission<br/>(also tracked by VkCommandExecutor)"]
    IFS --> RET["RetainedResources:<br/>VkBufferRetention, VkComputePipeline,<br/>VkDescriptorSetLease, VkStagingBuffer"]
    RET --> BI
    BI --> ALLOC["VkAllocation"]
    ALLOC --> MM["Arc&lt;VkMemoryManager&gt;"]
    MM --> DC["Arc&lt;VkDeviceCore&gt;"]
    BI --> DC
    DC --> IC["Arc&lt;VkInstanceInner&gt;"]
```

Because every child resource points strictly downward to `Arc<VkDeviceCore> -> Arc<VkInstanceInner>`, there are zero `Arc` reference cycles and Rust's `Drop` order enforces Vulkan's parent-outlives-child destruction invariant automatically.

---

## 3. Technical Decisions & Alternatives Considered

| Decision | Chosen Approach (Runtime 6A) | Alternative Considered | Rationale |
|---|---|---|---|
| **Vulkan Binding** | `ash 0.38` (`loaded` feature) | `vulkano`, `wgpu`, raw hand-written FFI | `ash` is a thin 1:1 Khronos Vulkan API binding without hidden opinionated runtime layers (`vulkano`/`wgpu`) and avoids maintaining tens of thousands of lines of brittle hand-written FFI. |
| **Vulkan Loader** | Dynamic `ash::Entry::load()` (`libloading`) | Static/import linking against `vulkan-1.lib` | Dynamic loading preserves zero Vulkan SDK / loader requirement for CPU-only builds and CPU CLI commands, returning structured `LoaderUnavailable` when absent. |
| **Vulkan Baseline** | Vulkan 1.2 (`API_VERSION_1_2`) | Vulkan 1.3+ | Empirical host hardware (`GeForce GTX 1650 Ti` driver `451.67`) exposes Vulkan `1.2.133`, not `1.3`. Vulkan 1.2 is portable across both 1.2 and 1.3/1.4 GPUs. |
| **Shader Strategy** | Offline GLSL -> SPIR-V (`glslc` + `spirv-val`) embedded via `include_bytes!` | Runtime `shaderc` / `naga` compilation | Eliminates heavy C++/runtime compiler dependencies, guarantees reproducible binary digests, and validates SPIR-V offline before check-in. |
| **Allocator** | Bounded 16 MiB coalescing slab suballocator + dedicated fallback | Unbounded per-buffer `vkAllocateMemory` or external `gpu-allocator` crate | Prevents exhausting `maxMemoryAllocationCount` (`4,096`), enforces explicit engine budgets and non-coherent atom isolation, and adds zero extra dependencies. |
| **Synchronization** | Baseline `VkFence` + optional Vulkan 1.2 timeline semaphore + explicit `vkCmdPipelineBarrier` | `vkDeviceWaitIdle` or mandatory `Synchronization2` | Avoids stalling the whole device, works natively on Vulkan 1.2 drivers without `VK_KHR_synchronization2`, and passes Khronos Synchronization Validation cleanly. |

---

## 4. Companion Documentation

- [Vulkan Dense Tensor Operators](VULKAN_DENSE_OPERATORS.md)
- [Vulkan Tensor Layout & Device-Resident Views](VULKAN_TENSOR_LAYOUT.md)
- [Vulkan Dense Weight Storage & Packed 16-Bit Decoding](VULKAN_DENSE_STORAGE.md)
- [Vulkan Execution Scopes & Bounded Command Batching](VULKAN_EXECUTION_SCOPES.md)
- [Vulkan Kernel Compatibility & Feature Gating](VULKAN_KERNEL_COMPATIBILITY.md)
- [Vulkan Device Capabilities & Selection Policy](VULKAN_DEVICE_CAPABILITIES.md)
- [Vulkan GPU Memory Management & Future Residency Contract](VULKAN_GPU_MEMORY_MANAGEMENT.md)
- [Vulkan Command Execution & Synchronization Model](VULKAN_SYNCHRONIZATION_MODEL.md)
- [Native Vulkan Shader Build & Validation Policy](VULKAN_SHADER_BUILD.md)
- [Vulkan Safety Boundary Architecture](VULKAN_SAFETY_BOUNDARY.md)
- [RIF Runtime Integration Contract](RIF_RUNTIME_INTEGRATION.md)
