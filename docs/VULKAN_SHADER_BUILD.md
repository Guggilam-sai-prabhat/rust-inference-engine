# Native Vulkan Shader Build & Validation Policy

**Applies to:** `backend-vk/shaders/` and `backend-vk/src/shader.rs`  
**Baseline Target:** Vulkan 1.2 (`--target-env=vulkan1.2`) / SPIR-V 1.5 (`--target-spv=spv1.5`)

---

## 1. Design Principles

1. **Zero Runtime Shader Compiler Dependency**: Ordinary `cargo build` / `cargo test` and end-user CLI execution NEVER require the Vulkan SDK, `glslc`, `shaderc`, or `naga`. Validated SPIR-V binaries are embedded at compile time via `include_bytes!` inside `backend-vk/src/shader.rs`.
2. **100% Native Shaders**: Every shader is authored cleanly in GLSL 4.50 for this repository; no third-party inference runtime shaders are copied or vendored.
3. **Offline Semantic Validation + Runtime Framing Validation**:
   - Offline: Every compiled `.spv` MUST pass `spirv-val --target-env vulkan1.2` before check-in.
   - Runtime: `validate_spirv_bytes` verifies non-empty 4-byte word alignment, SPIR-V magic `0x07230203`, reserved version/schema words, SPIR-V version compatibility against the target device's Vulkan API version, positive ID bound, and complete instruction stream framing prior to `vkCreateShaderModule`.
   - The normal inference CLI does NOT accept arbitrary unvalidated user shader binaries.

---

## 2. Reproducible Compilation Tooling & Flags

Compilation is driven by [`backend-vk/shaders/build_shaders.ps1`](../backend-vk/shaders/build_shaders.ps1), producing [`backend-vk/shaders/manifest.json`](../backend-vk/shaders/manifest.json):

- **Compiler:** `glslc.exe` from Khronos Vulkan SDK `1.4.363.0` (`shaderc v2026.4`, `spirv-tools v2026.4`, `glslang 11.1.0-1566-ge1b562a8`)
- **Validator:** `spirv-val.exe` (`SPIRV-Tools v2026.4 v2026.4.rc2-0-gef96ed76`)
- **Exact Flags:** `--target-env=vulkan1.2 --target-spv=spv1.5 -O -fentry-point=main`
- **Floating-Point Numerical Contract:**
  - `vector_add.comp` (`a[i] + b[i]`) and `vector_scale.comp` (`src[i] * scale`) annotate the result with GLSL `precise` (emitting SPIR-V `NoContraction`), forbidding fused contraction transformations.
  - Both shaders perform single IEEE-754 binary32 operations (`+` or `*`) with explicit `if (idx >= pc.element_count) return;` bounds guards so non-multiple-of-256 input sizes never touch out-of-bounds memory.
  - Devices may still differ in subnormal (denormal) flush-to-zero or NaN payload rules (`VkPhysicalDeviceVulkan12Properties::shaderDenormPreserveFloat32` is `false` on GTX 1650 Ti 451.67 and `true` on Intel UHD Graphics 101.2145); finite normal inputs match bit-identically or within documented FP32 tolerance, and special values are tested separately in capability-aware tests.

---

## 3. Checked-In Runtime 6A Foundation Shaders & Digests

| Shader | Purpose | Workgroup | Source File & SHA-256 | SPIR-V Artifact, Size & SHA-256 | Validation |
|---|---|---|---:|---|---|
| **`vector_add`** | `out[i] = a[i] + b[i]` (`f32`) | `256×1×1` | `backend-vk/shaders/vector_add.comp`<br>`edf1205ee506b2aff628abf036bcdc79e0538ccf1369da2e7afd048a5aca6632` | `backend-vk/shaders/spv/vector_add.comp.spv` (`1,360 B`)<br>`c933f211fa3a93d6fc4fd977bb6a93ffac1d1715f62f9a80499c03c64f4f0342` | `spirv-val --target-env vulkan1.2` PASS |
| **`vector_scale`** | `dst[i] = src[i] * scale` (`f32`, push const) | `256×1×1` | `backend-vk/shaders/vector_scale.comp`<br>`6aca753d540e21d70da44736dcb3ce29ee9e4d0dd8e838e02909e5b4df4f8396` | `backend-vk/shaders/spv/vector_scale.comp.spv` (`1,244 B`)<br>`10cdb5fddf693aa5d07228b828730fad8ed07d049fe7352b34ded02790ee656c` | `spirv-val --target-env vulkan1.2` PASS |
| **`copy_bytes`** | `dst[i] = src[i] ^ xor_mask` (`u32`, push const) | `256×1×1` | `backend-vk/shaders/copy_bytes.comp`<br>`20c73c413909e1223ea3972c11c262576e5e2496d152badf59c4c961bcbf37d6` | `backend-vk/shaders/spv/copy_bytes.comp.spv` (`1,204 B`)<br>`ec32fcdf55b157dd8d3e5d9ad46068c345644e7c52637893367f7a26779a20f0` | `spirv-val --target-env vulkan1.2` PASS |

### Regenerating Shaders

```powershell
powershell -ExecutionPolicy Bypass -File backend-vk\shaders\build_shaders.ps1
```
