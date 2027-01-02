# Runtime Milestone 6C — Native Vulkan Attention, GPU KV Cache & End-to-End Dense LLM Inference Qualification Report

**Milestone Status:** **QUALIFIED (PASS)** on both physical host GPUs (**NVIDIA GeForce GTX 1650 Ti** & **Intel(R) UHD Graphics**); Debian x86_64 WSL CPU & build checks **PASS** with physical GPU **BLOCKED** (`llvmpipe 1.0.2` rejected fail-closed); Native Linux / AMD / Apple MoltenVK **NOT TESTED**; packed quantized (`Q4_0`..`Q6_K`), sparse MoE (`DhirMoeV1`, `OlmoeV1`), and streaming GPU residency remain **UNSUPPORTED** (fail-closed, scheduled for Runtime 6D/6F/6G).

---

## 1. Executive Summary

Runtime Milestone 6C achieves the engine's **first complete native GPU dense transformer inference and text generation capability** written natively in Rust and portable Vulkan 1.2 compute shaders—without wrapping any external inference runtime, without modifying RIF 1.1, without duplicating `DecoderModel`, and with **zero (`0`) new `unsafe` code**.

Key verified outcomes:
- **Portable Vulkan 1.2 Causal GQA & Bounded-Memory Online Softmax**: 4 new offline-compiled, `spirv-val`-verified SPIR-V 1.5 compute shaders (`attn_kv_append`, `attn_decode_gqa`, `attn_prefill_token_major`, `attn_prefill_head_major`, bringing the embedded shader suite to **29 modules**). Zero global score-matrix allocation (`<= 8,960 B` peak attention scratch at `2,048`-token context vs `64 MiB+` naive score matrix), `< 12.5 KiB` workgroup shared memory, strict causal future-NaN immunity, MHA/GQA/MQA without KV duplication, and 4-byte GPU-side numerical status validation.
- **Device-Resident FP32 GPU KV Cache & Transactional Commit/Rollback**: Private head-major `VkKvCache` (`[kv_heads, capacity_tokens, head_dim]` per layer) with checked compact KV accounting, device-local `vkCmdCopyBuffer` head-major growth migration (zero CPU readback, byte-exact committed prefix), completion-verified `commit_kv_cache` (checking all layers, GPU timeline completion, and GPU status word), safe pre/post-submission rollback, and fail-closed timeout/device-lost quarantine.
- **Scoped Dense Model Admission & Resident Loading**: Admits qualified dense `LlamaV1`/`LlamaV2`/`DhirV1`/`Qwen2V1` models with `F32`/`F16`/`BF16` weights (`head_dim <= 256`, `Resident` only) directly through shared hardware-neutral `DecoderModel<VkBackend>`, preserving tied-weight `Arc<VkWeight>` deduplication and discrete vs UMA memory preflight (`VkModelMemoryEstimate`). Rejects all 10 packed block encodings (`Q4_0`..`Q6_K`), MoE profiles, and oversized models fail-closed with zero silent CPU fallback.
- **End-to-End Real-Model Parity & Performance**:
  - Real `SmolLM2-135M-Instruct-f16.rif` (`LlamaV2`, `F16+F32`) and `Qwen2.5-0.5B-Instruct-BF16.rif` (`Qwen2V1`, `BF16`, QKV bias) execute uncached forward, cached prompt prefill, incremental decode, greedy & seeded stochastic CPU sampling, raw prompts, Jinja chat templates, early EOS, and UTF-8 streaming natively on both physical GPUs with **zero intermediate activation readbacks** (exact `1` logits transfer/step).
  - Full-model logit parity vs independent `CpuBackend` (`ExactFp32Simd`) and `CpuReferenceBackend` (`ScalarReference`): **`max_abs <= 9.30e-5`** (`10×–30×` tighter than the `1e-3` gate), `cosine >= 0.999999999987`, **5/5 ordered Top-5**, **`0.0` bit-identical GPU cached vs uncached prefill**, and **28/28 (100%) exact greedy text matches** across 7 prompt categories on both GPUs.
  - Controlled NVIDIA GTX 1650 Ti portable speedups vs 4-thread AVX2+FMA+F16C CPU (`Workload A 32/32` & `Workload B 128/64`): **`3.94×–6.93×`** prefill (`1,412–2,992 tok/s`) and **`2.96×–3.80×`** decode (`145–189 tok/s`) on `SmolLM2-135M`; **`4.26×–5.69×`** prefill (`572–744 tok/s`) and **`6.68×–7.65×`** decode (`91–103 tok/s`; **`110.0 tok/s = 8.14×`** opt-in subgroup) on `Qwen2.5-0.5B`.
- **Validation & Stability**: **0** Khronos Core & Synchronization Validation errors or warnings, **0** GPU-Assisted Validation (GPU-AV) errors, **39/39** physical GPU conformance tests passed, and **byte-for-byte flat memory** across 250 sustained requests (`100` SmolLM2 + `25` Qwen2.5 per GPU) with `0 B` leaked on teardown.

---

## 2. Qualification Evidence Index

| Deliverable | File |
|---|---|
| Model, Operator & Platform Qualification Matrix | [`qualification-matrix.md`](qualification-matrix.md) |
| Numerical Accuracy, Attention, Layerwise & Real-Model Parity | [`numerical-accuracy.md`](numerical-accuracy.md) |
| Performance Characterization, Context Scaling & Bottlenecks | [`performance-report.md`](performance-report.md) |
| Attention Shader & Vulkan Safety Review | [`attention-safety-review.md`](attention-safety-review.md) |
| GPU KV Cache & Transaction Correctness Review | [`kvcache-transaction-review.md`](kvcache-transaction-review.md) |
| Model Admission & GPU Memory Preflight Review | [`model-admission-review.md`](model-admission-review.md) |
| Reproduction Guide | [`reproduce.md`](reproduce.md) |
| Runtime 6D Handoff (Native Packed Quantized GPU Execution) | [`runtime-6d-handoff.md`](runtime-6d-handoff.md) |
| Raw Machine-Readable Evidence (`24` JSON files) | [`results/`](results/) (`hardware.json`, `baseline.json`, `foundation_regressions.json`, `attention_parity.json`, `online_softmax_parity.json`, `kvcache_memory.json`, `kvcache_growth.json`, `kvcache_transactions.json`, `synthetic_model_parity.json`, `layerwise_parity.json`, `real_model_logits.json`, `real_model_generation.json`, `cached_uncached_parity.json`, `model_admission.json`, `context_scaling.json`, `gpu_memory.json`, `transfer_accounting.json`, `inference_benchmarks.json`, `cpu_gpu_comparison.json`, `external_reference.json`, `resource_stability.json`, `validation_messages.json`, `cpu_regressions.json`, `platform_summary.json`) |

---

## 3. Cross-Platform Verification Summary (`results/platform_summary.json`, `results/cpu_regressions.json`)

| Environment | `fmt` | `clippy -D warnings` | CPU-Only (`--no-default-features`) | Ordinary Tests | Physical GPU Tests | Release Build | Status |
|---|---|---|---|---:|---:|---|---|
| **Windows x86_64 MSVC** (`rustc 1.100.1`) | PASS | PASS | PASS | **257 passed, 0 failed** (`39` hw ignored) | **39 passed, 0 failed** (NVIDIA + Intel) | PASS | **PASS** |
| **Debian x86_64 WSL** (`rustc 1.100.1`) | PASS | PASS | PASS | **258 passed, 0 failed** (`39` hw ignored) | **BLOCKED** (`llvmpipe 1.0.2` rejected fail-closed) | PASS | **PASS (CPU/Build); GPU BLOCKED** |
| **Native Linux / AMD / Apple** | — | — | — | — | — | — | **NOT TESTED** |

### Real Pinned CPU & Vulkan CLI Regression Checks (`results/cpu_regressions.json`)
- `SmolLM2-135M-Instruct-f16.rif`: CPU `--cpu-mode scalar --threads 1` (`4.80` decode tok/s), CPU `--cpu-mode simd --threads 4` (`48.80` decode tok/s), Vulkan `--backend vulkan --device 0 --vulkan-validation` (`0` val errors/warnings), and Vulkan `--backend vulkan --device 1 --vulkan-validation` (`0` val errors/warnings) all emitted identical output: `" Paris. Paris is the largest city in"`.
- `SmolLM2-135M-Instruct-Q4_K_M.rif`: CPU `--cpu-mode simd --threads 4` (`74.96` decode tok/s) and `--cpu-mode int-dot --threads 4` (`117.78` decode tok/s, `act_pack_calls=968`, `peak_temp_act_quant_bytes=8760 B`) passed cleanly; Vulkan `--backend vulkan --device 0` failed closed (`exit 1`) with zero silent CPU fallback.
- Invariants verified: RIF 1.1 golden fixtures (`conformance/fixtures/`) untouched, zero model weights committed, zero new external inference dependencies, `13` crates retain `#![forbid(unsafe_code)]`, `0` new `unsafe` items in `backend-vk`.

---

## 4. Notable Engineering Issues Caught & Resolved During Qualification

1. **Intra-Batch Status-Buffer SyncVal Hazard**: Multiple attention layers writing the same 4-byte `status_buf` via `atomicOr` within one command batch required tracking `status_buf` in both `pending_writes` and `read_buffers` (`ComputeToCompute` barrier between attention dispatches, `ComputeToHost` on batch flush), eliminating every Synchronization Validation hazard cleanly (`0` errors, `0` warnings).
2. **Multi-Layer Descriptor Pool Sizing & Proactive Reclamation**: Deep 30-layer models (`~483` dispatches/step) exceeded Runtime 6B's `256`-set pool. Raising `DEFAULT_DESCRIPTOR_POOL_SETS` to `2,048` and `DEFAULT_MAX_BATCH_DISPATCHES` to `128`, plus guarded reclamation/drain only when approaching `max_sets`, prevented pool exhaustion while preserving cross-submission timeline chaining on dispatch watermarks (`vulkan_execution_scope` PASS).
3. **Long-Context (`2,048`-Token) Transient In-Flight Backpressure**: Large prompt prefills created transient activation bursts that could exceed `max_in_flight_bytes` across pipelined batches. Tracking transient input buffers in `VkExecutionScopeManager` (`max_batch_transient_bytes = max_in_flight_bytes / 2`), tracking `new_kv_bytes` in `VkCommandBatch::submit_with_wait`, and draining prior submissions cleanly on transient backpressure enabled `2,048`-token context scaling on both NVIDIA and Intel GPUs with `<= 8,960 B` attention scratch.

---

## 5. Remaining Limitations & Roadmap

- **Packed Quantized GPU Execution (`Q4_0`..`Q6_K`)**: Fail-closed in Runtime 6C; next milestone (**Runtime 6D**, see [`runtime-6d-handoff.md`](runtime-6d-handoff.md)).
- **Long-Context Decode Attention Throughput**: Baseline `attn_decode_gqa` runs 1 workgroup per query head (`~10 GB/s` KV bandwidth on GTX 1650 Ti); split-KV decode and larger tiled prefill optimization belong to **Runtime 6E**.
- **GPU Weight Streaming / Hybrid Residency (6F) & Sparse MoE Execution (6G)**: Fail-closed in Runtime 6C; models exceeding device memory budget (e.g., dense `~1.8B+` on `4 GiB` GPUs) are honestly reported `BLOCKED`.
- **Untested / Hardware-Limited Items**: Physical non-coherent `HOST_VISIBLE` memory (`UNSUPPORTED` on host GPUs), actual hardware `VK_ERROR_DEVICE_LOST` (`NOT TESTED`; simulated injection `PASS`), external `llama.cpp` Vulkan reference (`NOT TESTED`), and native Linux / AMD / Apple MoltenVK hardware (`NOT TESTED`).
