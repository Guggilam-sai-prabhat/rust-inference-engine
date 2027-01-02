# Vulkan Kernel Compatibility & Feature Gating (Runtime Milestones 6B & 6C)

**Applies to:** `backend-vk/src/capabilities.rs`, `backend-vk/src/shader.rs`, `backend-vk/src/pipeline.rs`, `models/src/preflight.rs`

---

## 1. Four-Layer Capability Separation

The Vulkan backend strictly separates four distinct layers of capability so hardware feature availability is NEVER conflated with implemented inference readiness:

| Layer | Type / Location | Meaning |
|---|---|---|
| **1. Hardware-Supported** | `VkOptionalHardwareFeatures` | Raw physical device capabilities queried from the Vulkan driver (`VK_KHR_16bit_storage`, `shaderFloat16`, `subgroupArithmetic`, `cooperativeMatrix`, etc.). |
| **2. Runtime-Enabled** | `VkEnabledRuntimeFeatures` | Features actually requested and enabled on the active `VkDevice` (`baseline_vulkan_1_2_compute`, `timeline_semaphore`, `timestamp_queries`, `validation_layers`, opt-in `subgroup_arithmetic_compute`). |
| **3. Engine-Implemented** | `VkImplementedCapabilities` | Operators and shaders genuinely compiled, embedded, and wired in this engine milestone (`VkImplementedCapabilities::runtime_6c()`). |
| **4. Full-Model Admission Gate** | `ExecutionCapabilities` (`engine-backend`) | Hardware-neutral contract consumed by `DecoderPreflight::check_model` & `check_tensor`. |

---

## 2. Portable Baseline vs Optional Hardware-Specific Shaders

### Portable Baseline (Default on All Vulkan 1.2+ GPUs)
- **Target**: Vulkan 1.2 / SPIR-V 1.5 (`--target-env=vulkan1.2 --target-spv=spv1.5`).
- **Required optional features**: **NONE**. Does NOT require `storageBuffer16BitAccess`, `shaderFloat16`, `shaderInt8`, `shaderBfloat16`, subgroup arithmetic, or cooperative matrices.
- **Shaders (`26` portable + `3` optional = `29` validated embedded SPIR-V 1.5 modules)**:
  - **Foundation (`3`)**: `vector_add`, `vector_scale`, `copy_bytes`
  - **Dense Operators (`19`)**: `dense_decode_verify`, `dense_embedding_{f32,f16,bf16}`, `dense_matvec_{f32,f16,bf16}`, `dense_matmul_16x64_{f32,f16,bf16}`, `dense_matmul_64x64_{f32,f16,bf16}`, `dense_rmsnorm_{f32,f16,bf16}`, `dense_rope_split_half`, `dense_swiglu`, `dense_add`
  - **Attention & KV Cache (`4`, Runtime 6C)**: `attn_kv_append`, `attn_decode_gqa` (`9,552 B` shared mem), `attn_prefill_token_major` (`12,720 B` shared mem), `attn_prefill_head_major` (`12,720 B` shared mem) — all strictly `< 16,384 B` Vulkan 1.2 minimum shared memory and verified against `device.limits.max_compute_shared_memory_size`.

### Optional Hardware-Specific Acceleration (Explicit Opt-In)
- **Shaders (`3` optional subgroup matvec)**: `opt_matvec_subgroup_{f32,f16,bf16}`.
- **Required hardware capabilities**: `subgroup_compute_supported && subgroup_arithmetic && subgroup_size == 32`.
- **Activation**: Disabled by default (`VkBackendConfig::enable_subgroup_ops_if_supported = false`); opted in via `.with_subgroup_ops(true)` or CLI `--vulkan-subgroup` / `--subgroup`.
- **Enforcement**: `VkPipelineRegistry::get_dense_pipeline` explicitly rejects any `DenseShader::requires_subgroup_arithmetic()` request with `VkBackendError::UnsupportedFeature` if `enabled_features.subgroup_arithmetic_compute == false`.
- **Numerical Policy**: Preserves identical FP32 activations, FP32 arithmetic, and FP32 accumulation.

---

## 3. Runtime 6C Scoped Dense Model Admission

`VkBackend::capabilities()` enables full-model admission strictly for qualified dense resident models while keeping unsupported features fail-closed:
1. `supported_dense_dtypes = &[F32, F16, BF16]` (`max_head_dim = 256`, `max_context_len = 32_768`, `max_kv_cache_bytes = 512 MiB` default, clamped to device-local budget with conservative headroom).
2. `supported_*_block_encodings = &[]` -> all 10 packed block encodings (`Q4_0`..`Q6_K`) fail closed until Runtime 6D.
3. `supports_moe = false` -> sparse MoE profiles (`DhirMoeV1`, `OlmoeV1`) fail closed until Runtime 6G.
4. `supports_streaming_residency = false` -> `Streaming`/`Hybrid`/`Mapped` policies fail closed until Runtime 6F.
5. `engine generate --backend vulkan` never silently falls back to CPU.

---

## 4. Device Qualification Summary

| Device | Driver / API | Portable Dense + Attention + KV Cache (F32/F16/BF16) | Optional Subgroup Matvec | Quantized / MoE / Streaming |
|---|---|---|---|---|
| **NVIDIA GeForce GTX 1650 Ti** (`discrete_gpu`, 3.87 GiB) | Driver `451.67` · Vulkan `1.2.133` | **PASS** (`SmolLM2-135M`, `Qwen2.5-0.5B`, synthetic `DhirV1`; Val + SyncVal + GPU-AV: 0 errors) | **PASS** (0 errors) | **UNSUPPORTED** (fail-closed; 6D/6F/6G) |
| **Intel(R) UHD Graphics** (`integrated_gpu`, 3.92 GiB UMA) | Vulkan `1.3.215` | **PASS** (`SmolLM2-135M`, `Qwen2.5-0.5B`, synthetic `DhirV1`; Val + SyncVal + GPU-AV: 0 errors) | **PASS** (0 errors) | **UNSUPPORTED** (fail-closed; 6D/6F/6G) |
| **Debian WSL (`llvmpipe 1.0.2`)** | Mesa LLVMpipe (software) | **BLOCKED** (software Vulkan 1.0.2 rejected fail-closed; CPU workspace tests PASS) | **BLOCKED** | **BLOCKED** |
| **Native Linux / AMD / Apple MoltenVK** | N/A | **NOT TESTED** | **NOT TESTED** | **NOT TESTED** |
