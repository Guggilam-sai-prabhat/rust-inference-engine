# Runtime Milestone 6C — Qualification Matrix

**Status Vocabulary:** `PASS` · `FAIL` · `BLOCKED` · `UNSUPPORTED` · `NOT TESTED` · `NOT APPLICABLE` · `EXPERIMENTAL`

**Qualified Physical GPUs (`results/hardware.json`):**
- **Device 0 (NVIDIA)**: GeForce GTX 1650 Ti (`discrete_gpu`, Vulkan `1.2.133`, Driver `451.67`, `3.87 GiB` VRAM + `246 MiB` BAR, `uma = false`)
- **Device 1 (Intel)**: Intel(R) UHD Graphics (`integrated_gpu`, Vulkan `1.3.215`, Driver `"Intel driver"`, `3.92 GiB` shared heap, `uma = true`)

> **Qualification Scope Notice:** Qualification statuses below apply strictly to the tested architecture profiles, configuration revisions, dense weight dtypes, and bounded geometries (`head_dim <= 256`, `Resident` residency, FP32 activations & KV cache). Passing one model or geometry does not constitute universal qualification of an entire model family or arbitrary untested sequence lengths.

---

## 1. End-to-End Dense Model Qualification Matrix (NVIDIA GTX 1650 Ti & Intel UHD Graphics)

Every `PASS` entry below was verified independently on **both** Device 0 (NVIDIA GTX 1650 Ti) and Device 1 (Intel UHD Graphics).

| Dimension | `SmolLM2-135M-Instruct-f16.rif` (Real) | `Qwen2.5-0.5B-Instruct-BF16.rif` (Real) | Synthetic `DhirV1` QK-Norm (Synthetic) | Synthetic `LlamaV2` (F32 Tied & F16+F32 Untied) | Synthetic `Qwen2V1` QKV-Bias (BF16 Tied) | Oversized ~1.8B Dense (`3.5 GiB` Preflight) |
|---|---|---|---|---|---|---|
| **Architecture Profile** | `org.rif.llama` (`LlamaV2`) | `org.rif.qwen2` (`Qwen2V1`) | `org.rif.dhir` (`DhirV1`) | `org.rif.llama` (`LlamaV2`) | `org.rif.qwen2` (`Qwen2V1`) | `org.rif.llama` (`LlamaV2`) |
| **Config Revision** | `v2` | `v1` | `v1` | `v2` | `v1` | `v2` |
| **Weight Dtype** | `F16` (`211`) + `F32` (`61`) | `BF16` (`290`) | `BF16` | `F32` / `F16+F32` | `BF16` | `BF16` (`3.5 GiB`) |
| **Resident Loading** | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | BLOCKED (budget exceeded) |
| **Uncached Attention (`causal_gqa`)** | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | NOT APPLICABLE |
| **Cached Attention (`cached_causal_gqa`)** | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | NOT APPLICABLE |
| **GPU KV Cache Creation** | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | NOT APPLICABLE |
| **Cache Growth & Migration** | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | NOT APPLICABLE |
| **KV Cache Commit** | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | NOT APPLICABLE |
| **KV Cache Rollback** | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | NOT APPLICABLE |
| **Uncached Forward** | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | BLOCKED |
| **Cached Prefill** | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | BLOCKED |
| **Incremental Decode** | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | BLOCKED |
| **Greedy Generation** | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | BLOCKED |
| **Seeded Stochastic Generation** | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | BLOCKED |
| **Streaming Generation** | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | BLOCKED |
| **Raw Prompt** | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | BLOCKED |
| **Chat Template** | PASS (NV / Intel) | PASS (NV / Intel) | NOT APPLICABLE | NOT APPLICABLE | NOT APPLICABLE | BLOCKED |
| **CPU vs GPU Logits** | PASS (`<= 6.06e-5`) | PASS (`<= 9.30e-5`) | PASS (`<= 3.93e-6`) | PASS (`<= 4.41e-6`) | PASS (`<= 4.89e-6`) | NOT APPLICABLE |
| **Cached vs Uncached Parity** | PASS (`0.0` prefill / `<= 4.01e-5` dec) | PASS (`0.0` prefill / `<= 3.77e-5` dec) | PASS | PASS | PASS | NOT APPLICABLE |
| **Memory Budget Compliance** | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | PASS (NV / Intel) | BLOCKED (fail-closed) |
| **Validation Status (Core+Sync & GPU-AV)** | PASS (`0` errors, NV / Intel) | PASS (`0` errors, NV / Intel) | PASS (`0` errors, NV / Intel) | PASS (`0` errors, NV / Intel) | PASS (`0` errors, NV / Intel) | NOT APPLICABLE |
| **Performance Status** | PASS (`1,412` / `188.8` NV; `93.6` / `27.9` Intel) | PASS (`572` / `103.3` NV; `28.1` / `8.7` Intel) | NOT APPLICABLE (synthetic) | NOT APPLICABLE (synthetic) | NOT APPLICABLE (synthetic) | BLOCKED |

---

## 2. Attention Operator & KV Cache Subsystem Matrix

| Feature / Geometry | NVIDIA GTX 1650 Ti | Intel UHD Graphics | Notes |
|---|---|---|---|
| **MHA (`4Q/4KV`), GQA (`9Q/3KV`, `12Q/2KV`, `14Q/2KV`, `16Q/8KV`, `32Q/4KV`), MQA (`1Q/1KV`, `4Q/1KV`)** | PASS | PASS | `max_abs <= 1.79e-7` vs 3 independent references |
| **Head Dimensions `1..=256` (incl. `16`, `64`, `80`, `256`)** | PASS | PASS | `head_dim > 256` rejected fail-closed at preflight |
| **Bounded-Memory Online Softmax (`seq = 1..=2048`)** | PASS | PASS | `0 B` global score matrix (`<= 8,960 B` status/scratch peak) |
| **Causal Masking & Future-NaN Immunity** | PASS | PASS | Future `NaN` / `1e20` causes `0.0` change in earlier tokens |
| **GPU-Side Numerical Error Status (`NaN` / bad denom)** | PASS | PASS | Blocks `commit_kv_cache` with `4 B` status word, `0` extra activation readbacks |
| **Head-Major Device-Local KV Growth (`vkCmdCopyBuffer`)** | PASS | PASS | Byte-exact committed prefix across multi-step growth |
| **Transactional Commit, Rollback & Timeout/Device-Lost Quarantine** | PASS | PASS | All Section 28 fault scenarios verified |
| **Optional Subgroup Matvec (`--vulkan-subgroup`)** | EXPERIMENTAL (PASS) | EXPERIMENTAL (PASS) | Capability-gated opt-in (`110.0 tok/s` Qwen2.5 decode on NVIDIA) |

---

## 3. Unsupported, Blocked & Untested Scope Matrix

| Category / Artifact / Platform | Status | Exact Reason / Milestone Target |
|---|---|---|
| **Packed Quantized Models (`Q4_0`..`Q6_K`) on Vulkan** (`SmolLM2-135M-Q4_K_M`, `SmolLM2-135M-Q8_0`, `SmolLM2-1.7B-Q4_K_M`, `Qwen2.5-0.5B-Q4_K_M`, `Dhir-2B-Q8_0`) | **UNSUPPORTED** | Fail-closed at preflight (`packed block encoding ... is not supported`); CPU backend retains full 10-encoding support. Scheduled for **Runtime 6D**. |
| **Sparse MoE Profiles (`DhirMoeV1`, `OlmoeV1`) on Vulkan** (`Dhir-5B-A1.7B-BF16.rif`, `OLMoE-1B-7B-0125-Instruct-Q4_K_M.rif`) | **UNSUPPORTED** | Fail-closed at preflight (`supports_moe = false`); CPU backend retains full MoE support. Scheduled for **Runtime 6G**. |
| **Real Trained Dense `DhirV1` Checkpoint** (e.g., dense `Dhir-2B` F16/BF16 ~`4 GiB`) | **NOT TESTED / BLOCKED** | No dense `DhirV1` real weights on disk (only `Dhir-2B-Q8_0.rif` quantized, which is `UNSUPPORTED` in 6C) and `~4 GiB` dense weights exceed `3.87 GiB` GTX 1650 Ti / `3.92 GiB` Intel budgets; synthetic `DhirV1` QK-norm is **PASS**. |
| **GPU Weight Streaming / Hybrid Residency / Layer Offloading** | **UNSUPPORTED** | Fail-closed (`supports_streaming_residency = false`). Scheduled for **Runtime 6F**. |
| **Advanced Split-KV Decode & FlashAttention Optimization** | **UNSUPPORTED** | Portable bounded-memory baseline only in 6C. Scheduled for **Runtime 6E**. |
| **Physical Non-Coherent `HOST_VISIBLE` Memory Execution** | **UNSUPPORTED** | Neither host GPU exposes non-coherent host-visible memory; range-alignment logic is unit-tested only. |
| **Actual Hardware `VK_ERROR_DEVICE_LOST` Recovery** | **NOT TESTED** | Not safely inducible without crashing host drivers; simulated device-lost fault injection is **PASS**. |
| **External Reference Engine (`llama.cpp` Vulkan)** | **NOT TESTED** | No `llama-cli` / `llama-bench` binary installed on host. |
| **Debian x86_64 WSL Physical GPU Execution** | **BLOCKED** | WSL exposes only Mesa `llvmpipe` (`software_cpu`, Vulkan `1.0.2`), rejected fail-closed. CPU build & tests are **PASS**. |
| **Native Linux / AMD RDNA / Apple MoltenVK Physical GPUs** | **NOT TESTED** | Hardware not present in this qualification environment. |
