# Vulkan Device Capabilities & Selection Policy

**Applies to:** `backend-vk/src/capabilities.rs`, `backend-vk/src/instance.rs`, `backend-vk/src/device.rs`, `cli/src/main.rs`  
**References:** Khronos Vulkan 1.2 Specification (Chapters 4, 5, 11, 35, 38) · [Khronos Vulkan Guide](https://docs.vulkan.org/guide/latest/index.html)

---

## 1. Portable Baseline vs Optional Capabilities

Runtime Milestone 6A establishes **Vulkan 1.2** (`VK_API_VERSION_1_2`) as the portable compute baseline.

- **Headless-only initialization**: No windowing system, surface (`VK_KHR_surface`), swapchain (`VK_KHR_swapchain`), or graphics pipeline extensions are requested.
- **Zero mandatory advanced features**: The portable compute baseline does NOT require FP16 arithmetic, BF16 arithmetic, 8-bit integer arithmetic, integer dot products (`VK_KHR_shader_integer_dot_product`), cooperative matrices, advanced subgroup reductions, Synchronization2, or dedicated transfer queues.
- **No name-based inference**: Capabilities are queried strictly via `vkGetPhysicalDeviceProperties2`, `vkGetPhysicalDeviceFeatures2`, `vkGetPhysicalDeviceQueueFamilyProperties`, `vkGetPhysicalDeviceMemoryProperties2`, and `vkEnumerateDeviceExtensionProperties` — never guessed from vendor or GPU marketing names.
- **Promotion-safe feature chains**:
  - For Vulkan `1.2.x` devices (e.g., NVIDIA GeForce GTX 1650 Ti on driver 451.67, `1.2.133`), `VkPhysicalDeviceVulkan11Features` and `VkPhysicalDeviceVulkan12Features` are chained alongside individual KHR extension structs (`VK_KHR_synchronization2`, `VK_KHR_shader_integer_dot_product`) ONLY when advertised in the device's extension list.
  - For Vulkan `1.3+` devices (e.g., Intel UHD Graphics `1.3.215`), `VkPhysicalDeviceVulkan13Features` is chained instead of the promoted KHR structs, preventing invalid duplicate-structure `pNext` chains (`VUID-VkDeviceCreateInfo-pNext-*`).

---

## 2. Four Distinct Capability Statuses

The capability registry and `engine gpu inspect` explicitly keep four distinct concepts separated:

| Concept | Rust Type / Field | Meaning |
|---|---|---|
| **1. Hardware Supported** | `VkOptionalHardwareFeatures` (`hardware_supported`) | Exposed by the physical GPU and driver. Does **not** imply the engine enabled or implemented it. |
| **2. Runtime Enabled** | `VkEnabledRuntimeFeatures` (`runtime_enabled`) | Actually requested and activated in `vkCreateDevice` / `vkCreateInstance` (for Runtime 6A: Vulkan 1.2 compute baseline, optional timeline semaphores, timestamp queries, memory budget queries, optional validation layers). |
| **3. Engine Implemented** | `VkImplementedCapabilities` (`engine_implemented`) | Shaders/operators actually implemented in this codebase (Runtime 6A: `vector_add`, `vector_scale`, `copy_bytes` ONLY; `full_llm_inference = false`). |
| **4. Hardware Qualified** | Qualification matrix (`PASS`/`FAIL`/`BLOCKED`/`UNSUPPORTED`/`NOT TESTED`) | Empirically verified on actual hardware — never assumed from mock tests or another GPU vendor. |

### Hardware-Neutral `ExecutionCapabilities` Mapping
`VkBackend::capabilities()` maps ONLY genuinely implemented LLM operators into `engine_backend::ExecutionCapabilities`. In Runtime 6A, `supported_dense_dtypes` and all `supported_*_block_encodings` slices are empty (`&[]`), ensuring `DecoderPreflight` fails closed cleanly if `engine generate --backend vulkan` is invoked before Runtime 6B+ operators exist.

---

## 3. Deterministic Device Selection & Fail-Closed Rules

| Selector | Behavior |
|---|---|
| `VkDeviceSelector::Auto` | Filters to devices passing Vulkan 1.2 compute baseline (and rejecting `SoftwareCpu` unless `allow_software_device == true`), then sorts deterministically by: `(1) device kind (DiscreteGpu < IntegratedGpu < VirtualGpu < Other < SoftwareCpu)`, `(2) largest total device-local heap bytes`, `(3) lowest enumerated physical device index`. |
| `VkDeviceSelector::Index(i)` | Selects enumerated physical device `#i` strictly. Fails closed if out of bounds, API `< 1.2`, lacks compute queue, or is software without opt-in. Never silently falls back to another GPU or CPU. |
| `VkDeviceSelector::Uuid(u)` | Matches stable 16-byte `deviceUUID` from `VkPhysicalDeviceVulkan11Properties`. Fails closed on mismatch. |
| `--allow-software-vulkan` | Explicit opt-in required to initialize `PHYSICAL_DEVICE_TYPE_CPU` ICDs (e.g., Mesa Lavapipe on WSL/headless CI). Software execution is never reported as physical GPU qualification. |
