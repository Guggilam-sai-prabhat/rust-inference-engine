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

## 3. Checked-In Shaders & SHA-256 Digests (`manifest.json` Schema v2)

All 25 embedded SPIR-V 1.5 modules (3 Runtime 6A foundation shaders + 19 Runtime 6B portable dense baseline shaders + 3 Runtime 6B optional subgroup-assisted matvec shaders) pass `spirv-val --target-env vulkan1.2`.

### Shared GLSL Includes
- `backend-vk/shaders/dense_decode.glsl` (`sha256=aeb735d46d1a093d037c2107abb5e832e125f7b7376e519c3cc24e7d1660f622`)
- `backend-vk/shaders/dense_matvec_common.glsl` (`sha256=c425117e4276ea188a127c43735f44f8a72e6491f56211f0abe39b639676c2fb`)
- `backend-vk/shaders/dense_matmul_common.glsl` (`sha256=b2d9cdd128e20a0532b6930a34f2ea517ff455bd97fc63ae9506ab7b0c91b5af`)
- `backend-vk/shaders/dense_rmsnorm_common.glsl` (`sha256=4dfe35eb0dc88f3e2911bf0ac4cc81e2f8508db75c5d036fb94806382a790e28`)
- `backend-vk/shaders/opt_matvec_subgroup_common.glsl` (`sha256=28e3147198e9429c329b6bdc2cdbfd33308acae14fe32924ba5ec3da63bb5daf`)

### Compiled & Validated SPIR-V Modules

| Shader | Category / Capability | Workgroup | SPV Size | SPV SHA-256 |
|---|---|---|---:|---|
| `vector_add` | foundation / `vulkan_1_2_baseline` | `256x1x1` | `1,360 B` | `c933f211fa3a93d6fc4fd977bb6a93ffac1d1715f62f9a80499c03c64f4f0342` |
| `vector_scale` | foundation / `vulkan_1_2_baseline` | `256x1x1` | `1,244 B` | `10cdb5fddf693aa5d07228b828730fad8ed07d049fe7352b34ded02790ee656c` |
| `copy_bytes` | foundation / `vulkan_1_2_baseline` | `256x1x1` | `1,204 B` | `ec32fcdf55b157dd8d3e5d9ad46068c345644e7c52637893367f7a26779a20f0` |
| `dense_decode_verify` | dense_baseline / `vulkan_1_2_baseline` | `256x1x1` | `2,528 B` | `326b78b160af1e683f8ca2543b7755484440d7ac0f29972ce9d15a10aad47426` |
| `dense_embedding_f32` | dense_baseline / `vulkan_1_2_baseline` | `256x1x1` | `2,004 B` | `bec57a503991c34969f05b5867d831c387cd3b97022d5b301283eab18797bc3b` |
| `dense_embedding_f16` | dense_baseline / `vulkan_1_2_baseline` | `256x1x1` | `2,240 B` | `d4edcfdb5705e852671caa3510e85e94590c60c7736c524be66e05888f0803b3` |
| `dense_embedding_bf16` | dense_baseline / `vulkan_1_2_baseline` | `256x1x1` | `2,248 B` | `642ceac7cbac4f61d8199782c4d11906c1e771fd81f05bed641ffa04dfdf4b76` |
| `dense_matvec_f32` | dense_baseline / `vulkan_1_2_baseline` | `64x4x1` | `4,244 B` | `ee9935c9c8168816b5b2bf405e52dd35dd94b4697af0d0bf3c4391a43ebdda93` |
| `dense_matvec_f16` | dense_baseline / `vulkan_1_2_baseline` | `64x4x1` | `5,800 B` | `6e3f93483a35ec1088c828f0e3b6885346c2c46e197693f74571a390c842e3bb` |
| `dense_matvec_bf16` | dense_baseline / `vulkan_1_2_baseline` | `64x4x1` | `5,792 B` | `ca677d50eef23474725783dfe2333ae3d25d98f4934aec5d40e09f46a805639d` |
| `dense_matmul_16x64_f32` | dense_baseline / `vulkan_1_2_baseline` | `16x16x1` | `6,656 B` | `4a420841620b15e260fdb2834fc132c4e62a6759a2f911c2edb6bf834f5915bf` |
| `dense_matmul_16x64_f16` | dense_baseline / `vulkan_1_2_baseline` | `16x16x1` | `6,876 B` | `b0caffb481aaef5a81be819a94d4a7fee842c1a3df87fff821767b39347714cd` |
| `dense_matmul_16x64_bf16` | dense_baseline / `vulkan_1_2_baseline` | `16x16x1` | `6,868 B` | `f1848b58f04f6d3680087ef653281d50313dceb897e0f96bc288a7d94c9f738f` |
| `dense_matmul_64x64_f32` | dense_baseline / `vulkan_1_2_baseline` | `16x16x1` | `6,624 B` | `8fcfefa1840818838c08a785a75669177f71c7cff358922ab6d044276c14ebbb` |
| `dense_matmul_64x64_f16` | dense_baseline / `vulkan_1_2_baseline` | `16x16x1` | `6,844 B` | `4074517eee1380cb4fbc68f251c6418d3bbd1d56c19d9cc1f90ac28a2ac05365` |
| `dense_matmul_64x64_bf16` | dense_baseline / `vulkan_1_2_baseline` | `16x16x1` | `6,836 B` | `9693d3167e3e1b9d99a69d4a73099664fe004dc5c3877c7f9d634c58095be204` |
| `dense_rmsnorm_f32` | dense_baseline / `vulkan_1_2_baseline` | `256x1x1` | `3,196 B` | `5ed71924f6ab1b680f95f75323442ece1055e21e2a895e144d62ea69a8150e64` |
| `dense_rmsnorm_f16` | dense_baseline / `vulkan_1_2_baseline` | `256x1x1` | `3,464 B` | `7588a4127ee2b52e868cb125ad5a351801e924601606d7c2270dcc4267690870` |
| `dense_rmsnorm_bf16` | dense_baseline / `vulkan_1_2_baseline` | `256x1x1` | `3,472 B` | `4d4df5add5ea1572ba339ef7283599c35061d9e5c122d86b10218476e07e02f1` |
| `dense_rope_split_half` | dense_baseline / `vulkan_1_2_baseline` | `256x1x1` | `4,212 B` | `ef673b6860770060695bc3426acb3334d0819d6622a26d839008485311d56dec` |
| `dense_swiglu` | dense_baseline / `vulkan_1_2_baseline` | `256x1x1` | `2,484 B` | `3f23000ec3a471ba881f96db5ee54d941eeb2640b5dd9ae389c53cdd385e23dd` |
| `dense_add` | dense_baseline / `vulkan_1_2_baseline` | `256x1x1` | `1,816 B` | `2125ad27338d257abfd6d3af2f0e3b113271f205f177ee38fc905d262f3a122e` |
| `opt_matvec_subgroup_f32` | optional_subgroup / `subgroup_arithmetic_compute` | `64x4x1` | `4,396 B` | `048045b374c99a08b7dc5f8912b4391f234221774005798568975089cd3aed8e` |
| `opt_matvec_subgroup_f16` | optional_subgroup / `subgroup_arithmetic_compute` | `64x4x1` | `5,952 B` | `95555d34cc327f0cb0f16c74a10dbc44b4bf831a05e8e6a144d60cfc6c9a0d23` |
| `opt_matvec_subgroup_bf16` | optional_subgroup / `subgroup_arithmetic_compute` | `64x4x1` | `5,944 B` | `228fe0b230263eaaa2bf27dff15216b7c924d8ddecc21fb5cccdb42d4f80fc28` |

### Regenerating Shaders

```powershell
powershell -ExecutionPolicy Bypass -File backend-vk\shaders\build_shaders.ps1
```
