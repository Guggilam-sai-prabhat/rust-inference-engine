# Vulkan Kernel Compatibility & Feature Gating (Runtime Milestone 6B)

**Applies to:** `backend-vk/src/capabilities.rs`, `backend-vk/src/shader.rs`, `backend-vk/src/pipeline.rs`, `models/src/preflight.rs`

---

## 1. Four-Layer Capability Separation

The Vulkan backend strictly separates four distinct layers of capability so hardware feature availability is NEVER conflated with implemented inference readiness:

| Layer | Type / Location | Meaning |
|---|---|---|
| **1. Hardware-Supported** | `VkOptionalHardwareFeatures` | Raw physical device capabilities queried from the Vulkan driver (`VK_KHR_16bit_storage`, `shaderFloat16`, `subgroupArithmetic`, `cooperativeMatrix`, etc.). |
| **2. Runtime-Enabled** | `VkEnabledRuntimeFeatures` | Features actually requested and enabled on the active `VkDevice` (`baseline_vulkan_1_2_compute`, `timeline_semaphore`, `timestamp_queries`, `validation_layers`, opt-in `subgroup_arithmetic_compute`). |
| **3. Engine-Implemented** | `VkImplementedCapabilities` | Operators and shaders genuinely compiled, embedded, and wired in this engine milestone (`VkImplementedCapabilities::runtime_6b()`). |
| **4. Full-Model Admission Gate** | `ExecutionCapabilities` (`engine-backend`) | Hardware-neutral contract consumed by `DecoderPreflight::check_model` & `check_tensor`. |

---

## 2. Portable Baseline vs Optional Hardware-Specific Shaders

### Portable Baseline (Default on All Vulkan 1.2+ GPUs)
- **Target**: Vulkan 1.2 / SPIR-V 1.5 (`--target-env=vulkan1.2 --target-spv=spv1.5`).
- **Required optional features**: **NONE**. Does NOT require `storageBuffer16BitAccess`, `shaderFloat16`, `shaderInt8`, `shaderBfloat16`, subgroup arithmetic, or cooperative matrices.
- **Shaders (`19` portable dense + `3` foundation)**:
  - `dense_decode_verify`
  - `dense_embedding_{f32,f16,bf16}`
  - `dense_matvec_{f32,f16,bf16}`
  - `dense_matmul_16x64_{f32,f16,bf16}`, `dense_matmul_64x64_{f32,f16,bf16}`
  - `dense_rmsnorm_{f32,f16,bf16}`
  - `dense_rope_split_half`, `dense_swiglu`, `dense_add`

### Optional Hardware-Specific Acceleration (Explicit Opt-In)
- **Shaders (`3` optional subgroup matvec)**: `opt_matvec_subgroup_{f32,f16,bf16}`.
- **Required hardware capabilities**: `subgroup_compute_supported && subgroup_arithmetic && subgroup_size == 32`.
- **Activation**: Disabled by default (`VkBackendConfig::enable_subgroup_ops_if_supported = false`); opted in via `.with_subgroup_ops(true)` or CLI `--subgroup`.
- **Enforcement**: `VkPipelineRegistry::get_dense_pipeline` explicitly rejects any `DenseShader::requires_subgroup_arithmetic()` request with `VkBackendError::UnsupportedFeature` if `enabled_features.subgroup_arithmetic_compute == false`.
- **Numerical Policy**: Preserves identical FP32 activations, FP32 arithmetic, and FP32 accumulation (only replaces the workgroup shared-memory reduction tree with `subgroupAdd` + 1 barrier over `shared float s_partial[4][8]`, safe across SIMD8/16/32 dynamic compilation).

---

## 3. Fail-Closed Full-Model Admission Until Runtime 6C

Although Runtime 6B implements and qualifies all dense non-attention tensor operators (`VkImplementedCapabilities::runtime_6b()`), full transformer inference still requires native GPU `causal_gqa` and GPU `KvCache` (Runtime Milestone 6C).

To guarantee that `DecoderPreflight` cannot accidentally admit a full model prematurely:
1. `ExecutionCapabilities::supports_full_model_execution(&self) -> bool` requires `self.max_context_len > 0` (`backend/src/lib.rs`), checked at the entry of `DecoderPreflight::check_model` (`models/src/preflight.rs`).
2. `VkBackend::capabilities()` continues to advertise `supported_dense_dtypes: &[]`, `supported_*_block_encodings: &[]`, `max_context_len: 0`, and `max_kv_cache_bytes: 0`.
3. `engine generate --model <model.rif> --backend vulkan` fails closed with an explicit diagnostic and NEVER silently falls back to CPU.

---

## 4. Device Qualification Summary

| Device | Driver / API | Portable Dense Baseline (F32/F16/BF16) | Optional Subgroup Matvec | Full LLM Inference |
|---|---|---|---|---|
| **NVIDIA GeForce GTX 1650 Ti** (`discrete_gpu`) | Driver `451.67` · Vulkan `1.2.133` | **PASS** (Khronos Val + Sync Val + GPU-AV: 0 errors) | **PASS** (0 errors) | **UNSUPPORTED** (Runtime 6C) |
| **Intel(R) UHD Graphics** (`integrated_gpu`, UMA) | Driver `101.2145` · Vulkan `1.3.215` | **PASS** (Khronos Val + Sync Val + GPU-AV: 0 errors) | **PASS** (0 errors) | **UNSUPPORTED** (Runtime 6C) |
| **Debian WSL1 (`llvmpipe 1.0.2`)** | Mesa LLVMpipe (software) | **BLOCKED** (software Vulkan 1.0.2 rejected fail-closed) | **BLOCKED** | **BLOCKED** |
| **Native Linux / AMD / Apple MoltenVK** | N/A | **NOT TESTED** | **NOT TESTED** | **NOT TESTED** |
