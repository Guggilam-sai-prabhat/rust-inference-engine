# Runtime Milestone 6C — Numerical Accuracy & Parity Report

**Status:** **PASS** across all operator, online-softmax, synthetic-model, layerwise, real-model logit, cached-vs-uncached, and multi-category text generation gates on **both** physical GPUs (**NVIDIA GeForce GTX 1650 Ti** & **Intel(R) UHD Graphics**).

---

## 1. Numerical Policy & Acceptance Contract

Baseline Vulkan Runtime 6C numerical policy (preserved strictly with zero hidden CPU fallback and zero FP16 accumulation):
- **Weight storage**: Canonical RIF `F32` / `F16` / `BF16` bytes (zero whole-model FP32 expansion)
- **Activations, attention scores, online softmax, PV accumulation, KV cache, outputs**: Strict FP32
- **Sampling**: Existing CPU sampler over transferred final logits

Pre-defined full-model qualification gate (Section 45, never relaxed):
- `max_abs <= 1e-3`
- `cosine_similarity >= 0.99999`
- `non_finite_count == 0`
- Exact Top-1 agreement on all fixed qualification prompts
- Strong Top-5 agreement (`5/5` set overlap and ordered agreement verified below)
- Matching greedy generated token sequences on pinned deterministic prompts

---

## 2. Attention Operator Parity (`results/attention_parity.json`)

Every geometry was compared simultaneously against **three independent references**:
1. `CpuReferenceBackend` (`ScalarReference`)
2. `CpuBackend` (`ExactFp32Simd`)
3. Independent materialized-score FP64 attention reference (ordinary `Q·K^T` -> stable softmax -> `P·V`, not online softmax)

All 8 required head geometries (`1Q/1KV`, `4Q/4KV`, `4Q/1KV`, `9Q/3KV`, `12Q/2KV`, `14Q/2KV`, `16Q/8KV`, `32Q/4KV`) plus boundary `head_dim = 256` and non-divisible `head_dim = 80, seq = 33` were verified on both GPUs (`status_flags = 0`, `non_finite_count = 0` everywhere; scratch = `256 B` NVIDIA / `64 B` Intel):

| Geometry (`seq`, `q_heads`/`kv_heads`, `head_dim`) | NVIDIA Max Abs vs CPU Ref | NVIDIA Max Abs vs FP64 Ref | Intel Max Abs vs CPU Ref | Intel Max Abs vs FP64 Ref | Min Cosine |
|---|---:|---:|---:|---:|---:|
| `(1, 1Q/1KV, 64)` | `0.00e0` | `0.00e0` | `0.00e0` | `0.00e0` | `1.000000000000` |
| `(9, 4Q/4KV, 64)` (MHA) | `1.19e-7` | `5.96e-8` | `1.19e-7` | `8.94e-8` | `0.999999999999993` |
| `(15, 4Q/1KV, 64)` (MQA) | `1.49e-7` | `8.94e-8` | `1.49e-7` | `5.96e-8` | `0.999999999999991` |
| `(11, 9Q/3KV, 64)` (GQA 3×) | `1.19e-7` | `1.19e-7` | `1.19e-7` | `1.19e-7` | `0.999999999999987` |
| `(17, 12Q/2KV, 64)` (GQA 6×) | `1.19e-7` | `1.19e-7` | `1.19e-7` | `1.19e-7` | `0.999999999999982` |
| `(13, 14Q/2KV, 64)` (GQA 7×) | `1.19e-7` | `8.94e-8` | `1.19e-7` | `1.19e-7` | `0.999999999999975` |
| `(19, 16Q/8KV, 64)` (GQA 2×) | `1.79e-7` | `1.19e-7` | `1.79e-7` | `1.19e-7` | `0.999999999999967` |
| `(11, 32Q/4KV, 64)` (GQA 8×) | `1.79e-7` | `1.79e-7` | `1.19e-7` | `1.19e-7` | `0.999999999999966` |
| `(7, 4Q/2KV, 256)` (Max head dim) | `1.79e-7` | `1.19e-7` | `1.19e-7` | `1.19e-7` | `0.999999999999990` |
| `(33, 4Q/2KV, 80)` (Non-div tile) | `1.19e-7` | `8.94e-8` | `1.19e-7` | `1.19e-7` | `0.999999999999976` |

**Causal leakage immunity (`causal_leakage_tested = true`)**: Injecting `f32::NAN` and `1e20` into future token K/V positions leaves all earlier query outputs bit-identical (`0.0` diff, `0` NaN) on both GPUs (`conformance/tests/vulkan_attention.rs`).

---

## 3. Bounded-Memory Online Softmax Stress Parity (`results/online_softmax_parity.json`)

| Case | Geometry | Naive Score Matrix | Actual GPU Scratch (NV / Intel) | NVIDIA Max Abs vs CPU Ref | Intel Max Abs vs CPU Ref | Non-Finite |
|---|---|---:|---:|---:|---:|---:|
| `large_positive_500` | `(17, 4Q/2KV, 16)` | `4,624 B` | `256 B` / `64 B` | `1.79e-7` | `1.79e-7` | `0` |
| `large_negative_500` | `(17, 4Q/2KV, 16)` | `4,624 B` | `256 B` / `64 B` | `1.79e-7` | `1.79e-7` | `0` |
| `zero_query` | `(17, 4Q/2KV, 16)` | `4,624 B` | `256 B` / `64 B` | `1.79e-7` | `1.79e-7` | `0` |
| `long_seq_1024` | `(1024, 16Q/4KV, 64)` | **`67,108,864 B` (`64 MiB`)** | **`256 B` / `64 B`** | **`8.94e-8`** (`cos=0.99999999999989`) | **`8.94e-8`** (`cos=0.99999999999971`) | `0` |

GPU-side numerical error status detection (`conformance/tests/vulkan_attention_online_softmax.rs`): Injecting `NaN` into `Q` sets `ATTN_STATUS_FLAG_NON_FINITE` on both uncached and cached paths, and blocks `commit_kv_cache` cleanly with zero extra activation readbacks.

---

## 4. Synthetic Dense Model & Layerwise Parity (`results/synthetic_model_parity.json`, `results/layerwise_parity.json`)

Four independently generated synthetic RIF 1.1 dense models covering all qualified architecture semantics (`LlamaV2` F32 tied, `LlamaV2` F16+F32 untied, `DhirV1` per-head Q/K RMSNorm BF16 tied, `Qwen2V1` QKV bias BF16 tied):

| Synthetic Model | Arch / Rev | Weight Dtype | GPU | Max Abs | RMSE | Cosine | Top-1 (Ref/Act) | Top-1/Top-2 Margin | Top-5 Ordered |
|---|---|---|---|---:|---:|---:|---|---:|---:|
| `LlamaV2_F32_tied` | `org.rif.llama` v2 | `F32` (tied) | NVIDIA | `4.41e-6` | `1.61e-6` | `0.99999999999935` | `139 / 139` | `0.61985` | **5/5** |
| `LlamaV2_F32_tied` | `org.rif.llama` v2 | `F32` (tied) | Intel | `4.05e-6` | `1.40e-6` | `0.99999999999951` | `139 / 139` | `0.61985` | **5/5** |
| `LlamaV2_F16_F32_untied` | `org.rif.llama` v2 | `F16+F32` (untied) | NVIDIA | `4.03e-6` | `1.31e-6` | `0.99999999999954` | `241 / 241` | `0.27744` | **5/5** |
| `LlamaV2_F16_F32_untied` | `org.rif.llama` v2 | `F16+F32` (untied) | Intel | `4.29e-6` | `1.22e-6` | `0.99999999999960` | `241 / 241` | `0.27744` | **5/5** |
| `DhirV1_QkNorm_BF16_tied` | `org.rif.dhir` v1 | `BF16` (tied, QK-norm) | NVIDIA | `2.86e-6` | `1.14e-6` | `0.99999999999967` | `165 / 165` | `0.35508` | **5/5** |
| `DhirV1_QkNorm_BF16_tied` | `org.rif.dhir` v1 | `BF16` (tied, QK-norm) | Intel | `3.93e-6` | `1.29e-6` | `0.99999999999957` | `165 / 165` | `0.35509` | **5/5** |
| `Qwen2V1_QkvBias_BF16_tied` | `org.rif.qwen2` v1 | `BF16` (tied, QKV bias) | NVIDIA | `4.89e-6` | `1.53e-6` | `0.99999999999942` | `11 / 11` | `0.05978` | **5/5** |
| `Qwen2V1_QkvBias_BF16_tied` | `org.rif.qwen2` v1 | `BF16` (tied, QKV bias) | Intel | `2.56e-6` | `9.85e-7` | `0.99999999999976` | `11 / 11` | `0.05978` | **5/5** |

**Layerwise parity (`results/layerwise_parity.json`)**: Inspected `32` intermediate checkpoints per 2-layer model (`36` for `DhirV1` including `query_norm` and `key_norm`): `embedding` (`max_abs = 0.0`), `input_norm`, `query/key/value_projection`, `query/key_norm`, `query/key_rope`, `attention`, `attention_projection`, `attention_residual`, `ffn_norm`, `gate`, `up`, `swiglu`, `down`, `output`, and `final_norm`. Across all `264` observed GPU checkpoints on NVIDIA and Intel:
- Maximum error observed at any checkpoint: `1.04e-5` (`layer_1.swiglu`, NVIDIA `LlamaV2_F32_tied`), two orders of magnitude tighter than `1e-3`.
- Diagnostic readbacks were tracked strictly under `diagnostic_readbacks_during_observed` (`32`/`36`), while `inference_readbacks_during_observed == 0` across every single run.

---

## 5. Real Pinned Dense Model Logit Parity (`results/real_model_logits.json`)

| Model | GPU | Comparison | Max Abs | Mean Abs | RMSE | Cosine | Top-1 (Ref/Act) | Margin (Ref / Act) | Top-5 Ordered |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| **SmolLM2-135M-Instruct-f16** (`30` layers, `49,152` vocab) | NVIDIA | Prefill vs CPU SIMD | **`4.01e-5`** | `8.49e-6` | `1.02e-5` | `0.9999999999971` | `198 / 198` | `1.42041 / 1.42039` | **5/5** |
| **SmolLM2-135M-Instruct-f16** | NVIDIA | Prefill vs ScalarRef | **`6.06e-5`** | `1.92e-5` | `2.09e-5` | `0.9999999999871` | `198 / 198` | `1.42040 / 1.42039` | **5/5** |
| **SmolLM2-135M-Instruct-f16** | NVIDIA | Decode step 1 vs SIMD | **`3.05e-5`** | `6.01e-6` | `7.43e-6` | `0.9999999999999` | `198 / 198` | `4.43298 / 4.43298` | **5/5** |
| **SmolLM2-135M-Instruct-f16** | Intel | Prefill vs CPU SIMD | **`3.72e-5`** | `5.87e-6` | `7.35e-6` | `0.9999999999979` | `198 / 198` | `1.42041 / 1.42039` | **5/5** |
| **SmolLM2-135M-Instruct-f16** | Intel | Prefill vs ScalarRef | **`4.29e-5`** | `9.14e-6` | `1.11e-5` | `0.9999999999958` | `198 / 198` | `1.42040 / 1.42039` | **5/5** |
| **SmolLM2-135M-Instruct-f16** | Intel | Decode step 1 vs SIMD | **`3.62e-5`** | `9.56e-6` | `1.11e-5` | `0.9999999999999` | `198 / 198` | `4.43298 / 4.43298` | **5/5** |
| **Qwen2.5-0.5B-Instruct-BF16** (`24` layers, `151,936` vocab) | NVIDIA | Prefill vs CPU SIMD | **`9.30e-5`** | `1.08e-5` | `1.36e-5` | `0.9999999999950` | `60477 / 60477` | `2.69649 / 2.69647` | **5/5** |
| **Qwen2.5-0.5B-Instruct-BF16** | NVIDIA | Decode step 1 vs SIMD | **`4.63e-5`** | `6.57e-6` | `8.30e-6` | `0.9999999999979` | `14155 / 14155` | `6.44279 / 6.44278` | **5/5** |
| **Qwen2.5-0.5B-Instruct-BF16** | Intel | Prefill vs CPU SIMD | **`8.37e-5`** | `1.24e-5` | `1.54e-5` | `0.9999999999945` | `60477 / 60477` | `2.69649 / 2.69647` | **5/5** |
| **Qwen2.5-0.5B-Instruct-BF16** | Intel | Decode step 1 vs SIMD | **`4.24e-5`** | `5.65e-6` | `7.25e-6` | `0.9999999999982` | `14155 / 14155` | `6.44279 / 6.44278` | **5/5** |

Every real-model logit comparison is **10× to 30× tighter** than the `1e-3` gate with `0` non-finite elements and `5/5` ordered Top-5 parity.

---

## 6. Cached vs Uncached Generation Parity (`results/cached_uncached_parity.json`)

| Model | GPU | Prefill GPU Cached vs Uncached | Decode Step 1 GPU Cached vs Uncached (after KV growth) | Prefill GPU Uncached vs CPU Uncached |
|---|---|---:|---:|---:|
| **SmolLM2-135M-Instruct-f16** | NVIDIA | **`0.00e0` (bit-identical!)** | `4.01e-5` (`5/5` Top-5) | `4.01e-5` (`5/5` Top-5) |
| **SmolLM2-135M-Instruct-f16** | Intel | **`0.00e0` (bit-identical!)** | `4.01e-5` (`5/5` Top-5) | `3.72e-5` (`5/5` Top-5) |
| **Qwen2.5-0.5B-Instruct-BF16** | NVIDIA | **`0.00e0` (bit-identical!)** | `3.77e-5` (`5/5` Top-5) | `9.30e-5` (`5/5` Top-5) |
| **Qwen2.5-0.5B-Instruct-BF16** | Intel | **`0.00e0` (bit-identical!)** | `3.22e-5` (`5/5` Top-5) | `8.37e-5` (`5/5` Top-5) |

---

## 7. Multi-Category Real-Model Generation & Streaming Parity (`results/real_model_generation.json`)

Tested 7 prompt categories (`general_explanation`, `instruction_following`, `chat_conversation` using Jinja chat templates, `creative_writing`, `math_explanation`, `code_oriented`, `multilingual`) across both `SmolLM2-135M-Instruct-f16.rif` and `Qwen2.5-0.5B-Instruct-BF16.rif` on both NVIDIA and Intel GPUs (`28` total greedy runs):

- **Exact greedy token match vs CPU SIMD**: **28 / 28 (100%)**, `first_divergence_pos = null` on all 28 runs.
- **Streaming UTF-8 text parity**: **28 / 28 (100%)** identical to batch-decoded output.
- **Early EOS termination**: Verified identically on `Qwen2.5-0.5B` chat prompt (`"2 + 2 equals 4."`, `StopReason::EosToken(151645)` at 8 generated tokens on CPU, NVIDIA, and Intel).
- **Seeded stochastic determinism**: Repeated `temperature = 0.8, top_k = 40, top_p = 0.9, seed = 1337` runs on the same GPU & configuration produced bit-identical token trajectories on both models and both GPUs (`4 / 4`).
- **Intermediate readback discipline**: `1.0` logits readback per generated step on all `MaxNewTokens` runs (`1.125 = 9/8` on the 8-token early-EOS run because the 9th evaluation generates the stopping EOS token before exiting).
