# Runtime Milestone 6B — Native Dense Vulkan Tensor Operators Qualification Report

**Milestone Status:** **QUALIFIED (PASS)** on both physical host GPUs (**NVIDIA GeForce GTX 1650 Ti** & **Intel(R) UHD Graphics**); Debian WSL physical GPU remains **BLOCKED** (software `llvmpipe 1.0.2` rejected fail-closed as required); Native Linux / AMD / Apple MoltenVK remain **NOT TESTED**; full GPU LLM model inference remains **UNSUPPORTED** (fail-closed until Runtime 6C).

---

## 1. Executive Summary

Runtime Milestone 6B delivers the complete native dense Vulkan 1.2 tensor operator layer inside `engine-backend-vk` directly behind the existing hardware-neutral `engine_backend::Backend` contract, with zero modifications to RIF 1.1, zero external inference runtime dependencies, and zero regression to CPU execution or CPU-only builds (`--no-default-features`).

Key outcomes:
- Real device-resident **`VkTensor`** (FP32 activations, zero mandatory host mirror, metadata-only `reshape`, aligned zero-copy `slice_last_row`, `vkCmdFillBuffer` `zeros`) and **`VkWeight`** (original dense `F32`/`F16`/`BF16` byte preservation, bounded 0- or 2-byte physical padding, zero persistent FP32 expansion, `Arc`-shared cloning for tied weights).
- **22 new offline-compiled, `spirv-val`-verified SPIR-V 1.5 compute shaders** (`19` portable Vulkan 1.2 baseline + `3` opt-in capability-gated subgroup-assisted `matvec` shaders), bringing the verified embedded shader suite to `25` modules.
- **Explicit execution scopes (`VkExecutionScopeGuard`) & bounded automatic command batching (`VkExecutionScopeManager`)** with recorded-vs-submitted resource retention, minimal dependency barriers (sharing a single barrier across grouped sibling projections), timeline-semaphore cross-submission chaining, bounded post-completion `VkActivationPool` recycling, and atomic tensor invalidation on aborted scopes.
- **Exhaustive numerical parity** against independent `CpuReferenceBackend` (`ScalarReference`) and `ExactFp32Simd` across both physical GPUs, including **65,536/65,536** F16 and BF16 bit-pattern decode verification, **`<= 1.34e-7`** portable polynomial RoPE parity up to `pos = 131,072`, large vocabulary heads up to **`151,936 × 1,536` (`445.1 MiB` F16)**, and full synthetic transformer chains with **zero intermediate host readbacks**.
- **Zero Khronos Validation, Synchronization Validation, and GPU-Assisted Validation (GPU-AV) errors** on both NVIDIA GeForce GTX 1650 Ti and Intel UHD Graphics.

---

## 2. Qualification Evidence Index

| Deliverable | File |
|---|---|
| Operator Compatibility Matrix | [`qualification-matrix.md`](qualification-matrix.md) |
| Numerical Accuracy & RoPE Analysis | [`numerical-accuracy.md`](numerical-accuracy.md) |
| Dense Operator, Matvec, Matmul & Batching Performance | [`performance-report.md`](performance-report.md) |
| Dense Shader & Vulkan FFI Safety Review | [`dense-shader-safety-review.md`](dense-shader-safety-review.md) |
| Execution Scope, Lifetime & Memory Accounting Review | [`execution-scope-review.md`](execution-scope-review.md) |
| Reproduction Guide | [`reproduce.md`](reproduce.md) |
| Runtime 6C Handoff (Attention, GPU KV Cache & Full Model) | [`runtime-6c-handoff.md`](runtime-6c-handoff.md) |
| Raw Machine-Readable Evidence (`20` JSON files) | [`results/`](results/) (`hardware.json`, `foundation_regressions.json`, `tensor_ownership.json`, `dense_storage.json`, `embedding_parity.json`, `matvec_parity.json`, `matmul_parity.json`, `linear_parity.json`, `rmsnorm_parity.json`, `rope_parity.json`, `elementwise_parity.json`, `grouped_projection_parity.json`, `chained_execution.json`, `execution_scope.json`, `memory.json`, `resource_stability.json`, `device_benchmarks.json`, `validation_messages.json`, `cpu_regressions.json`, `platform_summary.json`) |

---

## 3. Cross-Platform Verification Summary (`results/platform_summary.json`)

| Environment | `fmt` | `clippy -D warnings` | CPU-Only (`--no-default-features`) | Ordinary Tests | Physical GPU Tests | Release Build | Status |
|---|---|---|---|---:|---:|---|---|
| **Windows x86_64 MSVC** | PASS | PASS | PASS | **252 passed, 0 failed** (`26` hw ignored) | **26 passed, 0 failed** (NVIDIA + Intel) | PASS | **PASS** |
| **Debian x86_64 WSL1** | PASS | PASS | PASS | **253 passed, 0 failed** (`26` hw ignored) | **BLOCKED** (`llvmpipe 1.0.2` rejected fail-closed) | PASS | **PASS (CPU/Build); GPU BLOCKED** |
| **Native Linux / AMD / Apple** | — | — | — | — | — | — | **NOT TESTED** |

### Real Pinned RIF 1.1 CPU Regression Checks (`results/cpu_regressions.json`)
- `SmolLM2-135M-Instruct-f16.rif` (`LlamaV2`, `273` tensors, `270.9 MB`): `validate` PASS; `--cpu-mode scalar --threads 1` (`5.17 tok/s`) and `--cpu-mode simd --threads 4` (`50.14 tok/s`) produced identical greedy tokens (`" Paris. Paris is the largest city in"`); `--backend vulkan` failed closed (`exit 1`) with zero silent CPU fallback.
- `SmolLM2-135M-Instruct-Q4_K_M.rif` (`LlamaV2`, `105.5 MB`, `Q4_K`/`Q5_0`/`Q6_K`/`Q8_0`): `validate` PASS; `--cpu-mode simd --threads 4` (`99.70 tok/s`) and `--cpu-mode int-dot --threads 4` (`137.20 tok/s`, `act_pack_calls=968`, `peak_temp_act_quant_bytes=8760 B`) executed cleanly.

---

## 4. Notable Engineering Findings Resolved During Qualification

1. **Canonical `VkDescriptorSetLayout` Lifetime (`VUID-VkWriteDescriptorSet-dstSet-00320`)**: Early pipeline-eviction testing (`pipeline_registry().clear_cache()`) caught that recycling a `VkDescriptorSet` whose original `VkDescriptorSetLayout` had been destroyed with a dropped `VkComputePipeline` violated the Vulkan specification. Moving canonical per-`storage_buffer_count` `VkDescriptorSetLayout` ownership into `VkDescriptorManager` (destroyed strictly after descriptor pools) eliminated the violation permanently across all 26 physical GPU tests.
2. **Vendor SFU Trigonometric Divergence in RoPE**: Initial qualification revealed Intel UHD Gen9.5 hardware `MATH.SIN`/`MATH.COS` drifted `2.09e-5` even at `pos = 0` and NVIDIA drifted `1.39e-4` at `pos = 1,024`. Implementing portable exact 5-bit Cody-Waite quadrant reduction + degree-9/10 FP32 minimax polynomials in `dense_rope_split_half.comp` achieved **`0.000e0` at `pos = 0`** and **`<= 1.341e-7` up to `pos = 131,072`** on both GPUs.
3. **Hard-Bounded Descriptor Set Pool Cap**: Enforced bounded total descriptor allocation (`sets_allocated < sets_per_pool`) in `VkDescriptorManager`, verified via descriptor-exhaustion failure testing without unbounded pool growth.

---

## 5. Remaining Limitations & Out-of-Scope Boundaries

- **Full GPU LLM inference (`causal_gqa`, GPU `KvCache`, `engine generate --backend vulkan`)**: Intentionally unimplemented and fail-closed until Runtime Milestone 6C.
- **Quantized block weight shaders (`Q4_0`..`Q6_K`), GPU MoE routing/experts, streaming GPU residency, multi-GPU, cooperative matrices, and advanced GEMM tuning**: Out of scope for Runtime 6B (scheduled for Runtime 6D–6H).
- **Physical non-coherent `HOST_VISIBLE` memory**: Neither host physical GPU exposes a non-coherent host-visible memory type; range-alignment logic is unit-tested only.
- **Mobile GPU dynamic P-state variance**: Brief isolated `matvec` dispatches on laptop GTX 1650 Ti execute at low power-management clocks (`~24 GB/s`), whereas sustained CLI benchmark runs boost to `151.18 GB/s` (`0.055 ms` on `2048×2048 F16`).
