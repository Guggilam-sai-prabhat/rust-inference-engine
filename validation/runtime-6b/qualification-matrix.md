# Runtime Milestone 6B — Dense Vulkan Operator Qualification Matrix

**Status Vocabulary:** `PASS` · `FAIL` · `BLOCKED` · `UNSUPPORTED` · `NOT TESTED` · `NOT APPLICABLE` · `EXPERIMENTAL`  
**Qualified Hardware:**
- **NVIDIA**: GeForce GTX 1650 Ti (`discrete_gpu`, Vulkan `1.2.133`, Driver `451.67`, `3.87 GiB` VRAM)
- **Intel**: Intel(R) UHD Graphics (`integrated_gpu` UMA, Vulkan `1.3.215`, Driver `101.2145`, `3.92 GiB` shared heap)

---

## 1. Portable Vulkan 1.2 Baseline Operator Matrix

| Operator | F32 | F16 storage | BF16 storage | NVIDIA | Intel |
|---|---|---|---|---|---|
| **Weight upload** (`upload_dense_weight` / `upload_shared_weight`) | PASS | PASS | PASS | PASS | PASS |
| **Embedding lookup** (`embedding_lookup`) | PASS | PASS | PASS | PASS | PASS |
| **Matvec** (`matvec`, portable `64x4`) | PASS | PASS | PASS | PASS | PASS |
| **Matmul** (`matmul`, portable `16x64` / `64x64`) | PASS | PASS | PASS | PASS | PASS |
| **Linear** (`linear`, None/F32/F16/BF16 bias) | PASS | PASS | PASS | PASS | PASS |
| **Linear exact** (`linear_exact`, FP32 baseline) | PASS | PASS | PASS | PASS | PASS |
| **Grouped linear** (`linear_grouped`) | PASS | PASS | PASS | PASS | PASS |
| **Batched linear** (`linear_batch`) | PASS | PASS | PASS | PASS | PASS |
| **RMSNorm** (`rms_norm`, 1D/2D/3D per-head & full-proj) | PASS | PASS | PASS | PASS | PASS |
| **Split-half RoPE** (`rope_split_half`, FP32 activations) | PASS | NOT APPLICABLE | NOT APPLICABLE | PASS | PASS |
| **SwiGLU** (`swiglu`, FP32 activations) | PASS | NOT APPLICABLE | NOT APPLICABLE | PASS | PASS |
| **Residual addition** (`add`, FP32 activations) | PASS | NOT APPLICABLE | NOT APPLICABLE | PASS | PASS |
| **Reshape** (`reshape`, metadata-only FP32 view) | PASS | NOT APPLICABLE | NOT APPLICABLE | PASS | PASS |
| **Last-row slicing** (`slice_last_row`, aligned FP32 view) | PASS | NOT APPLICABLE | NOT APPLICABLE | PASS | PASS |
| **Zero initialization** (`zeros`, FP32 `vkCmdFillBuffer`) | PASS | NOT APPLICABLE | NOT APPLICABLE | PASS | PASS |
| **Explicit host readback** (`tensor_to_f32_vec`, FP32) | PASS | NOT APPLICABLE | NOT APPLICABLE | PASS | PASS |
| **Chained device execution** (MLP+vocab & QKV+RoPE) | PASS | PASS | PASS | PASS | PASS |

---

## 2. Optional Hardware-Specific Kernel Matrix

| Optional Kernel | Required Capability | F32 | F16 storage | BF16 storage | NVIDIA | Intel |
|---|---|---|---|---|---|---|
| **Subgroup Matvec** (`opt_matvec_subgroup_*`, opt-in `--subgroup`) | `subgroup_compute && subgroup_arithmetic && subgroup_size == 32` | PASS | PASS | PASS | PASS | PASS |

---

## 3. Explicitly Out-of-Scope / Unimplemented / Blocked Matrix

| Capability / Platform | Status | Notes |
|---|---|---|
| **GPU Attention (`causal_gqa` / `cached_causal_gqa`)** | UNSUPPORTED | Scheduled for Runtime Milestone 6C; fails closed. |
| **GPU KV Cache (`create_kv_cache`, `commit`, `rollback`)** | UNSUPPORTED | Scheduled for Runtime Milestone 6C; fails closed. |
| **Full LLM GPU Generation (`engine generate --backend vulkan`)** | UNSUPPORTED | Rejected fail-closed by `DecoderPreflight` (`max_context_len == 0`); never falls back to CPU. |
| **Quantized Block Weight Shaders (`Q4_0`..`Q6_K`)** | UNSUPPORTED | Scheduled for Runtime 6D+; `upload_quantized_weight` fails closed. |
| **GPU MoE Routing / Expert Execution** | UNSUPPORTED | Scheduled for Runtime 6E+. |
| **Physical Non-Coherent `HOST_VISIBLE` Memory Execution** | UNSUPPORTED | Neither host physical GPU exposes non-coherent host-visible memory; pure range alignment logic is unit-tested. |
| **Debian x64 WSL Physical GPU Execution** | BLOCKED | Exposes only Mesa `llvmpipe` (`software_cpu`, Vulkan `1.0.2`), rejected fail-closed (`exit 1`). |
| **Native Linux / AMD / Apple MoltenVK Physical GPUs** | NOT TESTED | No host hardware present in this qualification environment. |
