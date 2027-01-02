# Runtime Milestone 6C — Dense Model Admission & Memory Preflight Review

**Status:** **PASS**  
**Scope:** `ExecutionCapabilities` (`backend/src/lib.rs`), `DecoderPreflight` (`models/src/preflight.rs`), `VkBackend::{capabilities, execution_capabilities, estimate_dense_model_memory}` (`backend-vk/src/backend.rs`), and CLI admission/cleanup (`cli/src/gpu.rs`).

---

## 1. Fail-Closed Capability Admission Policy (`results/model_admission.json`)

Runtime Milestone 6C unlocks full-model admission on `VkBackend` **exclusively** for qualified dense decoder configurations while keeping all unimplemented formats, sparse profiles, residency modes, and oversized geometries strictly fail-closed:

| Dimension | Runtime 6C `VkBackend` Admission | Fail-Closed Rejections |
|---|---|---|
| **Architecture Profiles** | `LlamaV1`, `LlamaV2`, `DhirV1` (per-head Q/K RMSNorm), `Qwen2V1` (Q/K/V biases) | `DhirMoeV1`, `OlmoeV1` (`supports_moe = false`) |
| **Weight Encodings** | Dense `F32`, `F16`, `BF16` (and mixed dense combinations) | All 10 packed RIF block encodings: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` |
| **Attention Geometry** | MHA, GQA, MQA with `head_dim in 1..=256`, `q_heads % kv_heads == 0` | `head_dim > 256` (`max_head_dim = Some(256)`), non-divisible heads |
| **Weight Residency** | `WeightResidencyPolicy::Resident` only | `Streaming`, `Hybrid`, `Mapped` (`supports_streaming_residency = false`) |
| **KV Cache Dtype & Context** | FP32 KV cache, `max_context_len <= 32,768`, bounded by `max_kv_cache_bytes` & `max_storage_buffer_bytes` | Non-FP32 KV cache, context exceeding device/configured limits |
| **Fallback Behavior** | Explicit Vulkan execution only | **Zero silent CPU fallback** on any rejected model or device |

---

## 2. Real Pinned RIF 1.1 Artifact Admission Verification (`results/model_admission.json`)

Every real model artifact on disk was evaluated directly through `DecoderPreflight::new(vk.execution_capabilities())`:

| Artifact | Profile | Weight Encodings | Expected | Actual | Exact Diagnostic |
|---|---|---|---:|---:|---|
| `SmolLM2-135M-Instruct-f16.rif` | `LlamaV2` | `F16` + `F32` | ADMIT | **ADMIT** | — |
| `Qwen2.5-0.5B-Instruct-BF16.rif` | `Qwen2V1` | `BF16` | ADMIT | **ADMIT** | — |
| `SmolLM2-135M-Instruct-Q4_K_M.rif` | `LlamaV2` | `Q4_K`/`Q5_0`/`Q6_K`/`Q8_0` | REJECT | **REJECT** | `packed block encoding Q5_0 is not supported for linear_projection by this backend` |
| `SmolLM2-135M-Instruct-Q8_0.rif` | `LlamaV2` | `Q8_0` | REJECT | **REJECT** | `packed block encoding Q8_0 is not supported for linear_projection by this backend` |
| `SmolLM2-1.7B-Instruct-Q4_K_M.rif` | `LlamaV2` | `Q4_K`/`Q6_K` | REJECT | **REJECT** | `packed block encoding Q4_K is not supported for linear_projection by this backend` |
| `Dhir-2B-Q8_0.rif` | `DhirV1` | `Q8_0` (`2.16 GB`) | REJECT | **REJECT** | `unique model weight payload (2157416448 bytes) exceeds backend budget (1879048192 bytes)` (and packed `Q8_0` unsupported) |
| `Qwen2.5-0.5B-Instruct-Q4_K_M.rif` | `Qwen2V1` | `Q4_K`/`Q5_0`/`Q6_K` | REJECT | **REJECT** | `packed block encoding Q5_0 is not supported for linear_projection by this backend` |
| `Dhir-5B-A1.7B-BF16.rif` | `DhirMoeV1` | `BF16` (MoE) | REJECT | **REJECT** | `sparse Mixture-of-Experts profile DhirMoeV1 is not supported by this backend` |
| `OLMoE-1B-7B-0125-Instruct-Q4_K_M.rif` | `OlmoeV1` | `Q4_K` (MoE) | REJECT | **REJECT** | `sparse Mixture-of-Experts profile OlmoeV1 is not supported by this backend` |

All 10 packed block encodings (`Q4_0`..`Q6_K`) were additionally tested individually via synthetic RIF artifacts in `conformance/tests/vulkan_model_admission.rs` (`10/10` rejected fail-closed), alongside `head_dim = 320` (`REJECT`), `DhirMoeV1` (`REJECT`), and `OlmoeV1` (`REJECT`).

---

## 3. GPU Memory Preflight & Discrete vs UMA Accounting (`results/gpu_memory.json`)

`VkBackend::estimate_dense_model_memory` explicitly separates:
- Unique resident weight logical bytes (preserving tied `token_embedding.weight` / `output.weight` owner deduplication via `Arc<VkWeight>`)
- 4-byte physical weight padding (`0` or `2` bytes per odd-element F16/BF16 tensor)
- Allocator slab/backing overhead
- Initial FP32 KV cache allocation
- Peak activation working set & in-flight retention
- Attention scratch (`status_buf` alignment-bounded)
- Host staging (`4 MiB` chunked transfer window, **added into shared device peak on UMA devices** such as Intel UHD Graphics, kept separate on discrete GPUs such as NVIDIA GTX 1650 Ti)

| Case | GPU | UMA | Unique Weights | Preflight Est. Peak (cap=256) | Configured Device Budget | Advisory Driver Budget | Fits? | Actual Peak Live (up to 2048 ctx) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **SmolLM2-135M (F16+F32)** | NVIDIA GTX 1650 Ti | No | `269.1 MB` | `310.3 MB` | `2,147.5 MB` | `3,531.3 MB` | **YES** | `744.4 MB` (`2048` ctx) |
| **SmolLM2-135M (F16+F32)** | Intel UHD Graphics | Yes | `269.1 MB` | `314.5 MB` (`+4.2 MB` staging) | `2,147.5 MB` | `3,785.8 MB` | **YES** | `744.4 MB` (`2048` ctx) |
| **Qwen2.5-0.5B (BF16)** | NVIDIA GTX 1650 Ti | No | `988.1 MB` | `1,050.1 MB` | `2,147.5 MB` | `3,531.3 MB` | **YES** | `1,388.1 MB` (`1024` ctx) |
| **Qwen2.5-0.5B (BF16)** | Intel UHD Graphics | Yes | `988.1 MB` | `1,054.3 MB` (`+4.2 MB` staging) | `2,147.5 MB` | `3,785.8 MB` | **YES** | `1,381.6 MB` (`1024` ctx) |
| **Oversized ~1.8B Dense (3.5 GiB)** | NVIDIA GTX 1650 Ti | No | `3,758.1 MB` | `3,926.1 MB` | `2,147.5 MB` | `3,531.3 MB` | **BLOCKED** | Not allocated (fail-closed) |

### Oversized Model & Mid-Load Failure Cleanup (`conformance/tests/vulkan_model_memory.rs`)
1. **Preflight rejection**: Attempting a ~1.8B dense model (`3.5 GiB` weights -> `3.93 GiB` peak estimate) is rejected cleanly as **BLOCKED** before allocating VRAM (both against the configured `2 GiB` default budget and against the `3.37 GiB` driver advisory budget on the `3.87 GiB` GTX 1650 Ti).
2. **Mid-load budget failure recovery**: Loading a model against an intentionally tight `VkMemoryBudgetConfig::max_device_local_bytes` fails mid-upload after several weight owners have already transferred, automatically releasing all newly allocated `VkWeight` buffers and staging reservations, preserving independent pre-existing GPU buffers, and allowing a subsequent smaller valid model load on the **same** `VkBackend` without device recreation (`0 B` leaked on teardown).
3. **Tied-weight deduplication**: Verified on tied `LlamaV2`, `DhirV1`, `Qwen2V1`, `SmolLM2-135M`, and `Qwen2.5-0.5B` that `unique_resident_weight_logical_bytes` equals the exact sum of unique RIF weight owners with zero duplication of tied `token_embedding.weight` / `output.weight`.
