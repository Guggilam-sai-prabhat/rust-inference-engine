# Runtime Milestone 6A — Qualification Matrix

**Status Legend:** `PASS` | `FAIL` | `BLOCKED` | `UNSUPPORTED` | `NOT TESTED` | `COMPILE ONLY` | `EXPERIMENTAL`

**Physical GPUs Tested (Windows x64 MSVC):**
- **GPU0 (Primary Discrete):** NVIDIA GeForce GTX 1650 Ti (`0x10de:0x1f95`, Vulkan `1.2.133`, Driver `451.67`, 3.87 GiB VRAM, `VK_EXT_memory_budget`, 64-bit timestamps)
- **GPU1 (Secondary Integrated UMA):** Intel(R) UHD Graphics (`0x8086:0x9bc4`, Vulkan `1.3.215`, Driver `101.2145`, 3.92 GiB shared UMA heap, `VK_EXT_memory_budget`, 36-bit timestamps)

**WSL Environment (Debian 11 x64 on WSL1):** `libvulkan.so.1.2.162`, no `/dev/dri` GPU passthrough; exposes only `llvmpipe (LLVM 11.0.1, 256 bits)` (`software_cpu`, Vulkan `1.0.2`). Software devices are NOT substituted for hardware qualification.

| Capability | Windows GPU (GTX 1650 Ti + Intel UHD) | Debian WSL (WSL1, no `/dev/dri`) | Other Platforms (Native Linux / AMD / Apple) |
|---|---|---|---|
| Vulkan loader discovery | **PASS** (`1.4.363`) | **PASS** (`1.2.162`) | NOT TESTED |
| Physical device enumeration | **PASS** (GPU0 discrete + GPU1 integrated) | **PASS** (`llvmpipe` classified `software_cpu`, API `1.0.2`) | NOT TESTED |
| Explicit device selection | **PASS** (`Auto`, `Index(0)`, `Index(1)`, `Uuid`, invalid index rejected) | **PASS** (fail-closed rejection of software & API `< 1.2`) | NOT TESTED |
| Capability negotiation | **PASS** (hardware supported vs enabled vs implemented strictly separated) | **PASS** (unit tests + API `< 1.2` rejection) | NOT TESTED |
| Logical device creation | **PASS** (headless Vulkan 1.2 on GPU0 & GPU1) | **BLOCKED** (no Vulkan 1.2+ hardware GPU on WSL1) | NOT TESTED |
| Compute queue availability | **PASS** (GPU0 Queue 2 dedicated compute; GPU1 Queue 0) | **BLOCKED** (no Vulkan 1.2+ hardware GPU on WSL1) | NOT TESTED |
| Device-local allocation | **PASS** (slab suballoc + dedicated fallback; discrete & UMA) | **BLOCKED** (no Vulkan 1.2+ hardware GPU on WSL1) | NOT TESTED |
| Host-visible allocation | **PASS** (upload staging, cached readback staging, host-visible compute) | **BLOCKED** (no Vulkan 1.2+ hardware GPU on WSL1) | NOT TESTED |
| Memory budget enforcement | **PASS** (hard admission + rollback + `VK_EXT_memory_budget` advisory) | **PASS** (pure ledger unit tests; HW **BLOCKED**) | NOT TESTED |
| Non-coherent memory handling | **UNSUPPORTED** on host GPUs (both GPUs expose coherent-only host-visible types; pure `align_non_coherent_range` & atom-isolation logic **PASS** in unit tests) | **PASS** (pure range unit tests; HW **BLOCKED**) | NOT TESTED |
| Host-to-device transfer | **PASS** (byte-exact full, partial, chunked 4 KiB..256 MiB, streaming `upload_from_reader`) | **BLOCKED** (no Vulkan 1.2+ hardware GPU on WSL1) | NOT TESTED |
| Device-to-host transfer | **PASS** (byte-exact full, partial, chunked 4 KiB..256 MiB) | **BLOCKED** (no Vulkan 1.2+ hardware GPU on WSL1) | NOT TESTED |
| Device-to-device transfer | **PASS** (full & partial offset `vkCmdCopyBuffer`, GPU0 & GPU1) | **BLOCKED** (no Vulkan 1.2+ hardware GPU on WSL1) | NOT TESTED |
| Shader creation | **PASS** (offline `glslc` + `spirv-val`, runtime framing validation) | **PASS** (SPIR-V framing unit tests; driver creation **BLOCKED**) | NOT TESTED |
| Compute pipeline creation | **PASS** (`vector_add`, `vector_scale`, `copy_bytes`, cached reuse) | **BLOCKED** (no Vulkan 1.2+ hardware GPU on WSL1) | NOT TESTED |
| Vector addition | **PASS** (100% bit-exact across `1..1,048,576` incl. odd dims) | **BLOCKED** | NOT TESTED |
| Vector scaling | **PASS** (100% bit-exact push-constant scaling across `1..1,048,576`) | **BLOCKED** | NOT TESTED |
| Chained compute | **PASS** (`add -> barrier -> scale`, `no_intermediate_readback_proven = true`, GPU0 & GPU1) | **BLOCKED** | NOT TESTED |
| Synchronization correctness | **PASS** (fences + Vulkan 1.2 timeline semaphores + barriers, 0 sync-val errors) | **PASS** (state machine unit tests; HW **BLOCKED**) | NOT TESTED |
| In-flight resource retention | **PASS** (early drop of inputs, output, pipeline, submission; 0 val errors) | **PASS** (queue unit tests; HW **BLOCKED**) | NOT TESTED |
| Deferred resource reclamation | **PASS** (`deferred_release_bytes` tracked accurately -> `0` post-wait) | **PASS** (queue unit tests; HW **BLOCKED**) | NOT TESTED |
| Failure recovery | **PASS** (invalid index/range/SPIR-V/cross-device/budget/timeout/simulated device-lost; real driver crash intentionally NOT induced) | **PASS** (unit tests + fail-closed software/version checks) | NOT TESTED |
| Resource stability | **PASS** (100 alloc/compute cycles + 1,000 reusable dispatches + 5 context teardowns -> `0 B` leaked) | **BLOCKED** | NOT TESTED |
| Validation-layer execution | **PASS** (`VK_LAYER_KHRONOS_validation` + Synchronization Validation: `0` errors, `0` warnings on GPU0 & GPU1) | **BLOCKED** (Khronos validation layer not installed in WSL) | NOT TESTED |
| CPU regression coverage | **PASS** (246 workspace tests + CPU-only `--no-default-features` build + pinned real models + fail-closed `--backend vulkan`) | **PASS** (247 workspace tests + CPU-only `--no-default-features` build + release build) | NOT TESTED |

### Explicitly Out-of-Scope / Unimplemented Capabilities (Fail-Closed in Runtime 6A)
- Full LLM GPU inference (`dense linear`, `quantized linear`, `rms_norm`, `rope`, `swiglu`, `attention`, `GPU KV cache`, `MoE`): **UNSUPPORTED** (advertised as empty `&[]` in `VkBackend::capabilities()`; `engine generate --backend vulkan` fails closed cleanly with zero silent CPU fallback).
- Experimental `--weight-residency mapped` (`weights/src/snapshot.rs`): **EXPERIMENTAL / BLOCKED** (unchanged from Runtime 5D.4/5E; pending separate maintainer safety review).
