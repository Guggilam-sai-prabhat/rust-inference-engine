# Runtime Milestone 6A — Native Vulkan Backend Foundation Report

**Milestone:** Runtime Milestone 6A — Native Vulkan Backend Foundation  
**Status:** **QUALIFIED** on Windows x64 MSVC physical GPUs (NVIDIA GeForce GTX 1650 Ti discrete + Intel UHD Graphics integrated UMA), with Khronos Validation + Synchronization Validation (`0` errors, `0` warnings). Physical GPU execution on Debian WSL1 is explicitly **`BLOCKED`** (no `/dev/dri` hardware passthrough; software `llvmpipe` API `1.0.2` correctly rejected fail-closed). Physical non-coherent `HOST_VISIBLE` memory execution is **`UNSUPPORTED`** by both host GPUs (coherent-only host memory exposed; pure non-coherent range logic unit-tested).  
**Companion Artifacts:** [reproduce.md](reproduce.md) · [qualification-matrix.md](qualification-matrix.md) · [backend-contract-audit.md](backend-contract-audit.md) · [vulkan-safety-review.md](vulkan-safety-review.md) · [performance-report.md](performance-report.md) · [runtime-6b-handoff.md](runtime-6b-handoff.md) · `results/*.json`.

---

## A. Executive Summary

Runtime Milestone 6A establishes the native, vendor-neutral Vulkan 1.2 headless compute execution foundation (`engine-backend-vk`) beneath the existing hardware-neutral `engine-backend` contract without introducing any external inference runtime, modifying RIF 1.1, or regressing CPU execution:

- **Implemented:**
  - Dynamic Vulkan loader initialization (`ash 0.38.0+1.3.281` + `libloading 0.8.9`, zero compile-time Vulkan SDK or link-time Vulkan requirement; CPU-only `engine-cli --no-default-features` builds with zero Vulkan dependencies).
  - Headless Vulkan 1.2 instance creation, optional `VK_LAYER_KHRONOS_validation` + `VK_EXT_debug_utils` + Synchronization Validation messenger, physical device enumeration, deterministic device selection (`Auto`, `Index`, `Uuid`, fail-closed software opt-in `--allow-software-vulkan`), and hardware/runtime/implemented/qualified capability separation.
  - Bounded GPU memory management (`VkMemoryManager`, `VkBudgetLedger`, coalescing 16 MiB slab suballocator + dedicated fallback, pre-allocation reservation & atomic rollback, advisory `VK_EXT_memory_budget`, non-coherent `nonCoherentAtomSize` isolation & range helpers, RAII `Arc`-shared `VkBuffer` with explicit zero-length sentinel semantics).
  - Bounded reusable host-visible staging (`VkStagingPool`) and explicit H2D, D2H, D2D, chunked, and streaming `upload_from_reader` (`VkTransferEngine`) preserving canonical RIF 1.1 bytes verbatim.
  - Single-queue command execution (`VkCommandExecutor`, `VkCommandBatch`, `VkSubmission`), strict command/submission state machines, fence + optional Vulkan 1.2 timeline semaphore synchronization, explicit `vkCmdPipelineBarrier` dependencies, in-flight resource retention, deferred-release accounting, timeout retention, and controlled `VK_ERROR_DEVICE_LOST` containment.
  - Offline-compiled (`glslc` shaderc v2026.4) and semantically validated (`spirv-val --target-env vulkan1.2`) embedded SPIR-V 1.5 compute shaders (`vector_add`, `vector_scale`, `copy_bytes`), runtime SPIR-V framing validator, bounded in-memory pipeline registry, post-completion recycled descriptor sets, and GPU timestamp profiling.
  - CLI subcommands (`engine devices`, `engine gpu inspect`, `engine gpu self-test`) and fail-closed `VkBackend` adapter (`engine generate --backend vulkan` rejects premature GPU LLM execution with a clear diagnostic and zero silent CPU fallback).
- **Physical Devices Qualified (Windows x64 MSVC):**
  - **Primary Discrete GPU (`[0]`):** NVIDIA GeForce GTX 1650 Ti (`0x10de:0x1f95`, Vulkan `1.2.133`, Driver `451.67`, 3.87 GiB GDDR6 VRAM, 64-bit timestamps).
  - **Secondary Integrated GPU (`[1]`):** Intel(R) UHD Graphics (`0x8086:0x9bc4`, Vulkan `1.3.215`, Driver `101.2145`, 3.92 GiB shared UMA heap, 36-bit timestamps).
- **Passed Capabilities:** Loader discovery, device enumeration, explicit selection, capability negotiation, headless logical device creation, compute queue execution, discrete & UMA allocation, budget enforcement & rollback, byte-exact H2D/D2H/D2D/chunked/streaming transfers, SPIR-V shader & pipeline creation, 100% bit-exact `vector_add`, `vector_scale`, `copy_bytes`, chained compute with proven zero intermediate host readback, synchronization & barriers, in-flight retention, deferred reclamation, 100-cycle / 1,000-dispatch stability (`0 B` leaked), Khronos Validation + Synchronization Validation (`0` errors, `0` warnings on both GPUs), and full CPU regression coverage.
- **Explicitly Blocked / Unsupported / Out of Scope:**
  - Debian WSL1 physical GPU execution: **BLOCKED** (no `/dev/dri`; only `llvmpipe` API `1.0.2`).
  - Physical non-coherent `HOST_VISIBLE` memory execution: **UNSUPPORTED** by both host GPUs (pure range logic unit-tested).
  - Full LLM GPU inference operators (`dense/quantized linear`, `rms_norm`, `rope`, `swiglu`, `attention`, `KV cache`, `MoE`): **OUT OF SCOPE / UNSUPPORTED** (Runtime 6B+).

---

## B. Architectural Changes

- **Zero breaking changes** to `engine-backend`, `engine-format`, `engine-kvcache`, `engine-models`, `engine-tokenizer`, `engine-sampler`, `engine-tensor`, `engine-backend-cpu`, `engine-cpu-kernels`, or `engine-weights`.
- Full architectural diagrams (Vulkan subsystem architecture, GPU memory ownership, transfer flow, command submission lifecycle, in-flight retention & deferred release, and pipeline creation) are published in:
  - [`docs/VULKAN_BACKEND_ARCHITECTURE.md`](../../docs/VULKAN_BACKEND_ARCHITECTURE.md)
  - [`docs/VULKAN_GPU_MEMORY_MANAGEMENT.md`](../../docs/VULKAN_GPU_MEMORY_MANAGEMENT.md)
  - [`docs/VULKAN_SYNCHRONIZATION_MODEL.md`](../../docs/VULKAN_SYNCHRONIZATION_MODEL.md)
  - [`docs/VULKAN_SAFETY_BOUNDARY.md`](../../docs/VULKAN_SAFETY_BOUNDARY.md)

---

## C. Hardware Capability Matrix (`results/hardware.json`, `results/device_capabilities.json`)

| Property | GPU0: NVIDIA GeForce GTX 1650 Ti | GPU1: Intel(R) UHD Graphics | WSL: `llvmpipe` (Rejected) |
|---|---|---|---|
| **Device Type** | `discrete_gpu` | `integrated_gpu` (UMA) | `software_cpu` |
| **Vendor / Device ID** | `0x10de` / `0x1f95` (PCI `0000:01:00.0`) | `0x8086` / `0x9bc4` | `0x10005` / `0x0000` |
| **Driver** | NVIDIA `451.67` | Intel Corporation `101.2145` | Mesa Lavapipe (WSL1) |
| **Device Vulkan API** | `1.2.133` | `1.3.215` | `1.0.2` (`< 1.2.0` rejected) |
| **Selected Compute Queue** | Family `2` (8 queues, `COMPUTE\|TRANSFER`, 64-bit TS @ `1.0 ns`) | Family `0` (1 queue, `GRAPHICS\|COMPUTE\|TRANSFER`, 36-bit TS @ `83.333 ns`) | N/A (rejected) |
| **Memory Heaps** | Heap 0: `3.87 GiB` VRAM; Heap 1: `3.92 GiB` Host; Heap 2: `246 MiB` BAR | Heap 0: `3.92 GiB` UMA (`DEVICE_LOCAL` shared DDR4) | `2.0 GiB` Host |
| **Non-Coherent Host-Visible** | `false` | `false` | N/A |
| **Compute Limits** | SSBO `4 GiB`, PC `256 B`, Shared `48 KiB`, WG `[1024,1024,64]` (`1024`), Dispatch `[2^31-1,65535,65535]`, Align `16 B`, MaxAllocs `4096` | SSBO `1 GiB`, PC `256 B`, Shared `32 KiB`, WG `[1024,1024,64]` (`1024`), Dispatch `[65536,65536,65536]`, Align `64 B`, MaxAllocs `1059718` | N/A |
| **Hardware Supported (Optional)** | `FP16`, `Int8`, `Int16`, `16-bit/8-bit storage`, `subgroup=32`, `timeline`, `VK_EXT_memory_budget` (`sync2=false`, `int_dot=false`, `bf16=false`, `coop_matrix=false`) | `FP16`, `Int8`, `Int16`, `16-bit/8-bit storage`, `subgroup=32`, `timeline`, `sync2`, `int_dot` (unaccelerated), `VK_EXT_memory_budget` (`bf16=false`, `coop_matrix=false`) | N/A |
| **Runtime Enabled (6A)** | `baseline_vk12`, `timeline`, `timestamps`, `memory_budget_query` (`fp16=false`, `int8=false`, `sync2=false`, `int_dot=false`) | `baseline_vk12`, `timeline`, `timestamps`, `memory_budget_query` (`fp16=false`, `int8=false`, `sync2=false`, `int_dot=false`) | None (fail-closed) |
| **Engine Implemented (6A)** | `vector_add`, `vector_scale`, `copy_bytes`; **`full_llm_inference = false`** | `vector_add`, `vector_scale`, `copy_bytes`; **`full_llm_inference = false`** | N/A |

---

## D. Memory Management (`results/memory.json`, `results/resource_stability.json`)

- **Default Budgets (`VkMemoryBudgetConfig`):** `device_local = 2 GiB`, `host_visible = 512 MiB`, `staging = 64 MiB`, `in_flight = 256 MiB`, `max_allocations = 1024`, `slab = 16 MiB`, `staging_chunk = 4 MiB`.
- **Slab Suballocation Proof (`memory.json`):** `16 × 64 KiB` (`1,048,576 B`) device-local buffers packed into **`1` single `4 MiB` backing `VkDeviceMemory`** (`reusable_pool_bytes = 3 MiB`). Exceeding the tight `8 MiB` test budget failed closed (`BudgetExceeded`) with exact rollback (`allocation_count == 16` unchanged); post-reclaim: `0 B` live, `0 B` backing, `0` `VkDeviceMemory` objects.
- **Stability Stress (`resource_stability.json`):**
  - 100 alloc/upload/compute/readback/release cycles: `post_device_local_bytes = 0 B`, `post_reusable_staging_bytes = 8 MiB`, `post_in_flight_bytes = 0 B`, `post_deferred_release_bytes = 0 B`, `peak_live_allocation_bytes = 8.05 MiB`.
  - 1,000 reusable compute dispatches + reclaim: `live_allocation_bytes = 0 B`, `backing_allocation_bytes = 0 B`, `backing_vk_allocation_count = 0`, `active_in_flight_submissions = 0`.
  - 5 sequential independent context create/self-test/teardown cycles: **`5 / 5 PASS`**.

---

## E. Compute Correctness (`results/compute_parity.json`)

- **Executed Shaders (Offline `glslc` + `spirv-val --target-env vulkan1.2`, SPIR-V 1.5):**
  - `vector_add` (`1,360 B`, SHA-256 `c933f211fa3a93d6fc4fd977bb6a93ffac1d1715f62f9a80499c03c64f4f0342`)
  - `vector_scale` (`1,244 B`, SHA-256 `10cdb5fddf693aa5d07228b828730fad8ed07d049fe7352b34ded02790ee656c`)
  - `copy_bytes` (`1,204 B`, SHA-256 `ec32fcdf55b157dd8d3e5d9ad46068c345644e7c52637893367f7a26779a20f0`)
- **Differential Parity vs Independent CPU Reference (`(a[i] + b[i]) * 1.5`):**
  - Tested sizes on GTX 1650 Ti: `1`, `7`, `255`, `256`, `257`, `1,025`, `65,536`, `1,048,576` elements (plus `511`, `65,537`, `262,144` in `vulkan_compute.rs` and `65,536` on Intel UHD Graphics).
  - **Result:** **100% exact bit-identical matches** (`1,048,576 / 1,048,576` at 1M elements; `max_abs_error = 0.0`, `max_rel_error = 0.0`, `non_finite_count = 0`) across every tested size.
  - **Zero Intermediate Host Readback Proven:** At `1,048,576` elements, `uploaded_bytes = 8,388,608 B` (`2 × 4 MiB`), `downloaded_bytes = 4,194,304 B` (`1 × 4 MiB`), `dispatches_executed = 2`, `barriers_executed = 2`, `no_intermediate_readback_proven = true`.

---

## F. Synchronization & Safety (`results/synchronization.json`, `results/resource_lifetime.json`, `results/validation_messages.json`)

- **Command & Submission Lifecycle:** Strict state machines (`Available -> Recording -> Executable -> Submitted -> Completed -> Recycled`), baseline `VkFence` + enabled Vulkan 1.2 timeline semaphore (`last_completed_timeline_value = 35` after 35 submissions; `1,400` after 1,400 stress submissions), explicit `vkCmdPipelineBarrier` dependencies (`UploadToCompute`, `ComputeToCompute`, `ComputeToReadback`, `CopyToCompute`, `TransferToHost`).
- **In-Flight Resource Retention:** Dropping input buffers, output buffer, pipeline, AND `VkSubmission` immediately after submit retained `early_drop_deferred_peak_bytes = 786,432 B` (`early_drop_in_flight_peak_bytes = 4,456,448 B`) until completion, reclaiming to `0 B` post-wait with `0` validation errors.
- **Validation Layer Qualification:** Ran `VK_LAYER_KHRONOS_validation` (`1.4.363`) with **`VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT`** on BOTH GeForce GTX 1650 Ti (`nvoglv64.dll`) and Intel UHD Graphics (`igvk64.dll`): **`0` errors, `0` warnings** across self-test, transfers, compute barriers, early resource drops, and teardown.
- **Unsafe Boundary:** Isolated strictly to private FFI wrappers in `engine-backend-vk` (`#![deny(unsafe_code)]`, `unsafe_op_in_unsafe_fn = "deny"`, `clippy::undocumented_unsafe_blocks = "deny"`). All 13 existing `#![forbid(unsafe_code)]` crates remain `#![forbid(unsafe_code)]`.

---

## G. Performance Highlights (`performance-report.md`, `results/transfers.json`, `results/compute_parity.json`)

- **Init / Pipeline / Submit (GTX 1650 Ti):** Instance init `13.8–14.0 ms`, device selection `0.8–1.0 ms`, logical device `25.8–36.0 ms`, uncached pipeline creation **`0.043 ms` median**, steady-state recording `5.6–24.5 µs`, submission `14.2–55.8 µs`, 1,000 synchronous reusable dispatches **`68.7 µs/dispatch`**.
- **Transfers (GTX 1650 Ti):** Peak reused H2D **`3.73 GB/s`** wall (`10.28 GB/s` GPU DMA @ 16 MiB), reused D2H **`3.64 GB/s`** wall (`9.53 GB/s` GPU DMA @ 16 MiB), chunked 64 MiB over 4 MiB bounded staging **`2.93 GB/s`** H2D (`30` staging reuses), D2D copy **`29.71 GB/s` payload (`59.43 GB/s` R+W @ 64 MiB)**.
- **Transfers (Intel UHD UMA):** Peak reused H2D `2.07 GB/s`, D2H `2.01 GB/s`, D2D `3.57 GB/s` payload (`7.14 GB/s` R+W on shared single-channel DDR4-2933).
- **Chained Compute (GTX 1650 Ti, `4,194,304` elements):** Device-resident GPU execution **`0.497 ms`** (**`168.92 GB/s`** effective GDDR6 buffer bandwidth, `16.89 GFLOP/s`), **14×–15× faster** than host round-trips; single-batch upload+compute+readback cuts latency up to **`2.86×`** vs separate submissions.

---

## H. Cross-Platform Verification (`results/platform_summary.json`, `results/cpu_regressions.json`)

| Platform | Toolchain | `fmt` | `clippy -D warnings` | CPU-Only (`--no-default-features`) | Workspace Tests | Physical GPU Conformance | Release Build |
|---|---|---|---|---|---|---|---|
| **Windows 10 x64 MSVC** | `rustc 1.100.1` | **PASS** | **PASS (0 warnings)** | **PASS** | **PASS (`246 passed, 0 failed, 11 ignored` across 69 suites)** | **PASS (`11 passed, 0 failed` across 6 suites)** | **PASS** |
| **Debian 11 x64 WSL1** | `rustc 1.100.1` | **PASS** | **PASS (0 warnings)** | **PASS** | **PASS (`247 passed, 0 failed, 11 ignored` across 69 suites)** | **BLOCKED** (no `/dev/dri`; `llvmpipe` API `1.0.2` rejected fail-closed) | **PASS** |
| **Native Linux / AMD / Apple** | N/A | N/A | N/A | N/A | NOT TESTED | NOT TESTED | N/A |

- **New Pinned Dependencies:** `ash 0.38.0+1.3.281` (`MIT OR Apache-2.0`), `libloading 0.8.9` (`ISC`).
- **RIF Golden Fixtures & Existing Converted Models:** Untouched (`conformance/fixtures/` clean).

---

## I. Remaining Limitations

1. **WSL1 Physical GPU Unavailable:** WSL1 provides no `/dev/dri` passthrough; only software `llvmpipe` (`1.0.2`) enumerates and is properly rejected. Native Linux and AMD/Apple Vulkan hardware remain `NOT TESTED`.
2. **Physical Non-Coherent Host Memory Untested on Hardware:** Neither host GPU exposes a non-coherent `HOST_VISIBLE` memory type; pure range logic and atom-isolation alignment are unit-tested, while physical non-coherent driver flush/invalidate coverage awaits non-coherent hardware.
3. **Controlled Simulated Device-Lost Only:** Physical GPU driver crashes were not induced; `VK_ERROR_DEVICE_LOST` containment was verified via controlled host-side state injection.
4. **Full LLM GPU Execution Unimplemented (By Design):** `VkBackend` fails closed for all transformer operators until Runtime 6B+.
5. **Experimental Mapped Residency Separate:** `--weight-residency mapped` remains isolated behind `--allow-experimental-mapped` pending separate maintainer sign-off.

---

## J. Runtime 6B Handoff

Full Runtime 6B integration guidance covering buffer abstractions, shader/pipeline caching, command batching, memory accounting, and dense operator qualification against `CpuReferenceBackend` is published in [`runtime-6b-handoff.md`](runtime-6b-handoff.md).
