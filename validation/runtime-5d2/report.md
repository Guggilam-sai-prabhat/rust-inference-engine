# Runtime Milestone 5D.2 — Native Dense Dhir GGUF Conversion and Quantized Inference Qualification

## 1. Executive Summary

Runtime Milestone 5D.2 adds native GGUF v3 import support for the dense Dhir architecture (`general.architecture = "dhir"`) targeting the existing native RIF 1.1 `org.rif.dhir` revision 1 profile, and completes full end-to-end real-model runtime qualification of both official pinned quantized `Dhir-2B` checkpoints (`Q4_K_M` and `Q8_0`) on native Rust CPU execution.

- **Implementation scope completed**: Native dense `dhir` GGUF adapter (`engine-format`), shared packed geometry / bounded-memory snapshot / exact staged readback / atomic no-clobber publication infrastructure, explicit unsupported-architecture rejection for `dhirmoe` (Dhir-5B MoE), native GGTK `tokenizer.ggml.pre = "dhir"` support (`engine-tokenizer`), and dedicated conformance suites (`conformance/tests/dhir_gguf_conversion.rs` and `conformance/tests/runtime_dhir_quantized.rs`).
- **Real-model qualification completed for both `Dhir-2B Q4_K_M` and `Dhir-2B Q8_0`**: Both official checkpoints from `zenteiq-ai/Dhir-2B-GGUF@66f5eeb5544cc4b08ade319b3b0f0878e1d88f00` converted deterministically to RIF 1.1, passed independent tensor and decoded-value verification, achieved **0 tokenizer/chat mismatches** across 1,130 prompts + 131,077 decode sequences + 10 chat cases, matched an independent source-weight FP32 reference across all 59 observed layer boundaries and 32-position logits (`max_abs <= 1.58e-4`, `32/32` top-1 & top-5, `cosine >= 0.999999999999`), proved bit-exact `1T/2T/4T/8T/split` and grouped-projection invariance, verified real-model KV invariants and `128`-token attention parity, executed native CLI greedy/stochastic/streaming/multilingual/long-context generation (including exact independent FP32 greedy parity), passed performance and context-scaling sweeps (`ctx = 32..4,096` on `Q4_K_M`, `ctx = 32..2,048` on `Q8_0`), and passed multi-request memory stability and all regressions (5-model SmolLM2 cohort, Llama GGUF conversion hash, BF16 Dhir-2B RIF revalidation).
- **Explicit remaining boundaries**: Original dense BF16 `Dhir-2B` native runtime execution remains **`BLOCKED: insufficient memory`** (`3.78 GiB` resident weights on a `7.84 GiB` host with `1.04–3.64 GiB` available physical RAM). Sparse MoE `dhirmoe` (`Dhir-5B-A1.7B`) remains explicitly rejected pending Runtime 5D.3. Runtime 5E readiness (`FastIntDotSimd`, remaining six SIMD matvec encodings, broad grouped-projection scheduler redesign) remains separate and open.

See [qualification-matrix.md](qualification-matrix.md), [gguf-architecture-audit.md](gguf-architecture-audit.md), [tensor-mapping.md](tensor-mapping.md), [model-manifest.json](model-manifest.json), and [reproduce.md](reproduce.md).

---

## 2. Host Hardware and Feasibility

Measured host configuration ([hardware.json](results/hardware.json)):

- **OS**: Windows 10 x64 (`10.0.19045-SP0`), plus Debian WSL x64 GNU for cross-platform workspace validation.
- **CPU**: Intel Core i5-10300H (`Family 6 Model 165 Stepping 2`), 4 physical cores / 8 logical threads, AVX2 + FMA + F16C + BMI1/2.
- **Physical RAM**: `8,412,778,496 B` (`7.84 GiB`) installed usable; observed available physical RAM prior to real-model workloads ranged from `2.07 GiB` to `3.64 GiB` (after Windows reclaimed standby memory between isolated single-model processes).
- **Dhir-2B logical FP32 KV cache**: `28 layers × 2 × 8 KV heads × 128 head_dim × 4 B = 229,376 B/token` (`224 KiB/token`).

| Variant | Unique resident weights | KV @ 512 tok | KV @ 2,048 tok | KV @ 4,096 tok | Observed Peak RSS (Workload A) | Qualification feasibility |
|---|---:|---:|---:|---:|---:|---|
| `Dhir-2B BF16` | `3.78 GiB` (`4,060,334,080 B`) | `112.0 MiB` | `448.0 MiB` | `896.0 MiB` | N/A | **BLOCKED: insufficient memory** |
| `Dhir-2B Q8_0` | `2.01 GiB` (`2,157,416,448 B`) | `112.0 MiB` | `448.0 MiB` | `896.0 MiB` | `2,109.1 MiB` | **Qualified through `ctx = 2,048`** (`2,871.0 MiB` Peak RSS) |
| `Dhir-2B Q4_K_M` | `1.19 GiB` (`1,279,725,568 B`) | `112.0 MiB` | `448.0 MiB` | `896.0 MiB` | `1,270.8 MiB` | **Qualified through `ctx = 4,096`** (`2,466.2 MiB` Peak RSS) |

---

## 3. GGUF Architecture Audit, Canonical Mapping, and Q/K Layout Verification

The pinned publisher artifacts (`zenteiq-ai/Dhir-2B-GGUF@66f5eeb5544cc4b08ade319b3b0f0878e1d88f00`) declare GGUF v3 with `general.architecture = "dhir"`, `general.quantization_version = 2`, 32-byte alignment, and 310 unique tensors (`2,030,167,040` parameters). Both omit `output.weight` and rely on tied token embeddings; the native converter emits 311 logical RIF tensors where `output.weight` aliases `token_embedding.weight`, sharing a single runtime weight handle (`shared_output_handle = true`).

Review of the publisher's reference exporter (`zenteiq-research/llama.cpp@4e70a3aa6f6f3511aff4985b4e45c1f88929651c`) and direct weight comparison against the pinned BF16 Safetensors checkpoint (`zenteiq-ai/Dhir-2B@7cbe444cd1e45e25197cfa0f683b2cb575858169`) proved that Dhir stores `blk.N.attn_q.weight`, `blk.N.attn_k.weight`, `blk.N.attn_q_norm.weight`, and `blk.N.attn_k_norm.weight` natively in **canonical split-half RoPE order** (`LLAMA_ROPE_TYPE_NEOX`) with **zero row permutation** ([gguf-architecture-audit.md](gguf-architecture-audit.md), [tensor_verification.json](results/tensor_verification.json)):

- **Q/K projection rows** (sampled across layers 0, 14, 27; heads 0, mid, last; channels 1, 3, 63, 67, 126):
  - `Q4_K_M` identity copy vs BF16: `RMSE = 0.00166–0.00279` vs wrong Llama interleaved reorder `RMSE = 0.03298–0.04734` (`17×–20×` worse).
  - `Q8_0` identity copy vs BF16: `RMSE = 0.000125–0.000205` vs wrong Llama interleaved reorder `RMSE = 0.03298–0.04737` (`230×–265×` worse).
- **Q/K per-head RMSNorm tensors**: All `56/56` (`28 × {attn_q_norm, attn_k_norm}`) F32 norm tensors in both `Q4_K_M` and `Q8_0` matched the pinned BF16 Safetensors tensors identically without channel permutation.
- **Independent block-decoder sampling**: `151,296` decoded binary32 values (`129,024` Q4_K + `22,272` Q6_K) on `Q4_K_M` and `18,912` Q8_0 decoded values on `Q8_0` matched the pinned independent `ggml-org/llama.cpp@e75ee11024befa163cbc0398f9e697e4b32c5f2c` reference decoder bit-for-bit, alongside 100% exact payload verification of all 310 stored tensors.
- **`dhirmoe` exclusion**: `general.architecture = "dhirmoe"` is explicitly rejected with an unsupported MoE architecture diagnostic ([admission.json](results/admission.json), `conformance/tests/dhir_gguf_conversion.rs`).

---

## 4. Real Official Model Conversion and Admission

All conversion, inspection, `validate`, `validate --against`, no-clobber, 1-byte weight-budget rejection, and deterministic repeat SHA-256 checks passed for both official checkpoints ([conversion.json](results/conversion.json), [admission.json](results/admission.json), [tensor_verification.json](results/tensor_verification.json)).

| Metric | `Dhir-2B Q8_0` | `Dhir-2B Q4_K_M` |
|---|---|---|
| Source repository & revision | `zenteiq-ai/Dhir-2B-GGUF@66f5eeb5544cc4b08ade319b3b0f0878e1d88f00` | `zenteiq-ai/Dhir-2B-GGUF@66f5eeb5544cc4b08ade319b3b0f0878e1d88f00` |
| Source SHA-256 | `1576cf1d75a34af6c84349dd3fdbd9db1b7af313a19f323ab380b4233725c949` | `c3c36fe99e06fc768eac5a441359785188d6be621f5beb7b5b12a0b55a57dfeb` |
| Source bytes | `2,163,767,872 B` (`2.02 GiB`) | `1,286,077,216 B` (`1.20 GiB`) |
| Published RIF 1.1 bytes | `2,163,798,085 B` (`2.02 GiB`) | `1,286,107,589 B` (`1.20 GiB`) |
| Source / Logical RIF / Unique tensors | `310` / `311` / `310` (`1` output alias) | `310` / `311` / `310` (`1` output alias) |
| Unique weight payload bytes | `2,157,416,448 B` (`2.01 GiB`) | `1,279,725,568 B` (`1.19 GiB`) |
| Bytes saved via tied alias | `285,212,672 B` (`272.0 MiB`) | `220,200,960 B` (`210.0 MiB`) |
| Tensor encodings (unique owners) | `197` Q8_0, `113` F32 | `168` Q4_K, `29` Q6_K, `113` F32 |
| Transformed tensors / rows | `0` / `0` (verified split-half identity) | `0` / `0` (verified split-half identity) |
| Exact staged & `--against` verification | **PASS** | **PASS** |
| Conversion duration (loaded HDD->SSD) | `241.627 s` (`8.95 MB/s`) | `158.944 s` (`8.09 MB/s`) |
| Conversion duration (idle SSD repeat) | `38.090 s` (`56.81 MB/s`) | `24.492 s` (`52.51 MB/s`) |
| Peak working set (bounded-memory) | `12,943,360 B` (`12.34 MiB`) | `12,427,264 B` (`11.85 MiB`) |
| Peak temporary storage (snapshot + stage) | `4,327,565,957 B` (`4.03 GiB`) | `2,572,184,805 B` (`2.40 GiB`) |
| Logical I/O amplification | `5.997×` | `5.995×` |
| Deterministic RIF 1.1 SHA-256 | `1850e92cec90c11dd5194c2bbc5c843abf1f22d4ac2727245f6953e83e9469be` (`match=true`) | `7d1d0ca75b05f456a1d2b647fefcb37125e2d1dec5b3245948176c4f515e491d` (`match=true`) |

- **Native admission checks**: Both artifacts inspected as `DhirV1` (`org.rif.dhir` rev 1, 28L / 2048H / 8192I / 16Q / 8KV / 128D / 131072V / 16384 ctx / `qk_norm = per_head_rms_before_rope` / `rope = split_half, theta = 1e6` / `tied_embeddings = true`), rejected overwrite when destination existed (`exit_code = 1`), and enforced 1-byte backend memory budget (`unique model weight payload (...) exceeds backend budget (1 bytes)`).

---

## 5. Tokenizer and Chat Template Qualification

Both converted RIF artifacts carry the 15-entry typed GGTK v1 tokenizer section (`tokenizer.ggml.model = "gpt2"`, `tokenizer.ggml.pre = "dhir"`, `131,072` vocab tokens, `129,608` BPE merges, `1,394` added tokens including `90` whole-word tokens, `BOS = 2`, `EOS = [12, 13, 1]`, `PAD = 0`, embedded Jinja chat template).

The native `GgtkGpt2Bpe` `"dhir"` loader implements unsplit ByteLevel BPE, whole-word (`single_word`) added-token boundary matching, and the reviewed producer's skip-initial-missing-symbol-before-merge convention (preserving the `\r\n` added token while skipping lone `\r`). Both artifacts passed the full Runtime 5D.1 corpus against **both** the GGUF semantic reference and the pinned original HF tokenizer ([tokenizer.json](results/tokenizer.json)):

| Variant | Reference Oracle | Encoding prompts (`1,130`) | Decode sequences (`131,077`, all `131,072` vocab IDs + 5) | Streaming (`1,130` + `131,077`) | Chat template (`10` cases) | Total mismatches |
|---|---|---:|---:|---:|---:|---:|
| `Dhir-2B Q4_K_M` | GGUF semantic reference | `1,130/1,130` | `131,077/131,077` | `132,207/132,207` | `10/10` | **0** |
| `Dhir-2B Q4_K_M` | Pinned HF `Dhir-2B` tokenizer | `1,130/1,130` | `131,077/131,077` | `132,207/132,207` | `10/10` | **0** |
| `Dhir-2B Q8_0` | GGUF semantic reference | `1,130/1,130` | `131,077/131,077` | `132,207/132,207` | `10/10` | **0** |
| `Dhir-2B Q8_0` | Pinned HF `Dhir-2B` tokenizer | `1,130/1,130` | `131,077/131,077` | `132,207/132,207` | `10/10` | **0** |

Edge cases verified with zero discrepancies include lone `\r`, `A\rB`, `\r\n`, Unicode combining characters, Devanagari/Tamil/Bengali Indic scripts, emoji, special-token-like literals, repeated whitespace/newlines, and split-byte streaming UTF-8 fragments.

---

## 6. Runtime Numerical Correctness vs. Source Quantization Quality

### 6.1 Implementation Correctness (Native Quantized vs. Independent Source-Weight FP32 Reference)

An independent streaming NumPy FP32 reference (`validation/runtime-5d2/compare_dhir_gguf.py`) decodes each quantized GGUF tensor independently one tensor at a time (avoiding whole-model FP32 expansion) and executes Dhir's exact sequence: embedding lookup -> pre-sublayer RMSNorm -> Q/K/V -> per-head Q/K RMSNorm -> split-half RoPE -> causal GQA -> output projection -> residual -> FFN RMSNorm -> SwiGLU -> residual -> final RMSNorm -> tied output logits. Fixed 32-token diagnostic IDs (evaluating prefixes `1, 4, 16, 32`) were compared against both native `ScalarReference` and `ExactFp32Simd` (`x86_64-avx2-fma-f16c`, 4 threads) ([scalar_correctness.json](results/scalar_correctness.json), [simd_correctness.json](results/simd_correctness.json)):

| Model | Comparison (`32` positions × `131,072` logits) | Max abs error | Mean abs error | RMSE | Cosine similarity | Top-1 | Top-5 | NaN / Inf | Cached vs. Uncached max abs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q4_K_M` | `ScalarReference` vs. Indep. FP32 Ref | `1.335e-4` | `1.49e-5` | `1.88e-5` | `0.99999999999915` | `32/32` | `32/32` | `0 / 0` | `0.0` (bit-exact) |
| `Q4_K_M` | `ExactFp32Simd (4T)` vs. Indep. FP32 Ref | `5.722e-5` | `3.74e-6` | `5.03e-6` | `0.99999999999990` | `32/32` | `32/32` | `0 / 0` | `2.861e-5` |
| `Q4_K_M` | `ExactFp32Simd (4T)` vs. `ScalarReference` | `1.278e-4` | `1.50e-5` | `1.90e-5` | `0.99999999999913` | `32/32` | `32/32` | `0 / 0` | `16/16` greedy match |
| `Q8_0` | `ScalarReference` vs. Indep. FP32 Ref | `1.583e-4` | `1.58e-5` | `2.08e-5` | `0.99999999999903` | `32/32` | `32/32` | `0 / 0` | `0.0` (bit-exact) |
| `Q8_0` | `ExactFp32Simd (4T)` vs. Indep. FP32 Ref | `3.052e-5` | `3.38e-6` | `4.35e-6` | `0.99999999999992` | `32/32` | `32/32` | `0 / 0` | `7.820e-5` |
| `Q8_0` | `ExactFp32Simd (4T)` vs. `ScalarReference` | `1.602e-4` | `1.52e-5` | `1.98e-5` | `0.99999999999911` | `32/32` | `32/32` | `0 / 0` | `16/16` greedy match |

**Thread and grouped-projection invariance**: On both `Q4_K_M` and `Q8_0`, `1T`, `2T`, `4T`, `8T`, `split P4/D2`, and `4T grouped=off` produced **`0.0` max absolute diff (bit-exact, 0 ULPs)** on 32-token prefill logits and `16/16` identical greedy tokens.

### 6.2 Layerwise Parity Across First, Middle, and Final Layers

All 59 observed activation boundaries across `embedding`, `layer_0`, `layer_14`, `layer_27`, and `final_norm` were verified with zero NaNs/Infs ([layerwise_parity.json](results/layerwise_parity.json)). Selected boundaries (`ExactFp32Simd 4T` vs. independent FP32 reference; `ScalarReference` follows the same trajectory with `cos >= 0.999999999977`):

| Observed boundary | `Q4_K_M` SIMD vs. Ref (`max_abs` / `RMSE` / `cos`) | `Q8_0` SIMD vs. Ref (`max_abs` / `RMSE` / `cos`) |
|---|---|---|
| `embedding` | `0.000e+0` / `0.000e+0` / `1.000000000000` | `0.000e+0` / `0.000e+0` / `1.000000000000` |
| `layer_0.query_norm` | `5.722e-6` / `4.011e-7` / `1.000000000000` | `4.768e-6` / `3.975e-7` / `1.000000000000` |
| `layer_0.key_norm` | `4.768e-6` / `3.951e-7` / `1.000000000000` | `4.768e-6` / `4.001e-7` / `1.000000000000` |
| `layer_0.query_rope` | `5.722e-6` / `4.083e-7` / `1.000000000000` | `4.768e-6` / `4.036e-7` / `1.000000000000` |
| `layer_0.key_rope` | `4.768e-6` / `4.025e-7` / `1.000000000000` | `4.768e-6` / `4.055e-7` / `1.000000000000` |
| `layer_0.attention` | `5.126e-6` / `1.523e-7` / `1.000000000000` | `5.901e-6` / `1.766e-7` / `1.000000000000` |
| `layer_14.query_norm` | `1.383e-5` / `1.271e-6` / `1.000000000000` | `1.335e-5` / `1.190e-6` / `1.000000000000` |
| `layer_14.key_norm` | `1.597e-5` / `1.503e-6` / `1.000000000000` | `1.681e-5` / `1.460e-6` / `1.000000000000` |
| `layer_14.attention` | `1.931e-5` / `1.032e-6` / `0.999999999997` | `1.240e-5` / `9.700e-7` / `0.999999999998` |
| `layer_27.query_norm` | `1.860e-5` / `1.559e-6` / `1.000000000000` | `1.431e-5` / `1.350e-6` / `1.000000000000` |
| `layer_27.key_norm` | `1.431e-5` / `1.340e-6` / `1.000000000000` | `1.049e-5` / `1.160e-6` / `1.000000000000` |
| `layer_27.attention` | `1.836e-5` / `1.608e-6` / `0.999999999999` | `1.168e-5` / `1.460e-6` / `0.999999999999` |
| `final_norm` | `4.221e-6` / `1.034e-7` / `0.999999999998` | `1.401e-6` / `6.620e-8` / `0.999999999999` |

*(Note: Mid/late unnormalized residual outputs `layer_14.output` and `layer_27.output` contain large Dhir activation outlier channels exceeding `1,000+` magnitude where 1 FP32 ULP is `~1e-4`, giving `max_abs = 1.0e-3–2.9e-2` for SIMD vs. Ref while maintaining `cos = 1.000000000000`; `final_norm` immediately rescales to `max_abs <= 4.2e-6`.)*

### 6.3 Source Quantization Quality vs. Original BF16 Reference (Separate Objective)

Comparing the independently evaluated quantized source weights against the pinned Runtime 5D.1 BF16 forward reference on the exact matching 32-token prefix (`quality-Q4_K_M.json`, `quality-Q8_0.json`):

| Quantized Checkpoint vs. BF16 (`32` matching positions) | Max abs logit delta | Mean abs | RMSE | Cosine | Top-1 agreement | Top-5 set agreement | Mean NLL (BF16: `15.323`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Dhir-2B Q8_0` vs. `Dhir-2B BF16` | `0.5464` | `0.0500` | `0.0676` | `0.9999901` | `32/32` | `23/32` | `15.343` |
| `Dhir-2B Q4_K_M` vs. `Dhir-2B BF16` | `5.1091` | `0.2965` | `0.4278` | `0.9995788` | `25/32` | `12/32` | `15.303` |

Source quantization error (`RMSE = 0.068` for `Q8_0`, `0.428` for `Q4_K_M`) is **3–4 orders of magnitude larger** than native engine numerical error (`RMSE <= 2.1e-5`), cleanly isolating quantization drift from runtime correctness.

---

## 7. KV Cache Invariants and Attention Parity (`ctx = 128`)

Real-model KV cache invariants and 128-token attention-algorithm parity passed on both `Q4_K_M` and `Q8_0` ([kvcache.json](results/kvcache.json)):

- **KV invariants (both `Q4_K_M` and `Q8_0`)**: `logical_bytes_per_token = 229,376 B`, `reset_reuse_bit_exact = true`, `sequence_isolation_bit_exact = true`, `context_limit_rejected_and_clean = true`, `memory_budget_rejected_and_clean = true`, `rollback_bit_exact = true` (invalid out-of-bounds token `132071` rolled back atomically leaving cache length and subsequent outputs bit-exact).
- **`ctx = 128` attention parity vs. `token_major_scalar`**:
  - `Q4_K_M`: `token_major_simd` (`9.54e-6`), `head_major_simd` (`7.63e-6`), `head_major_tiled_32` (`9.54e-6`, **`0 B` dynamic attention scratch**), `head_major_tiled_64` (`9.54e-6`, **`0 B` scratch**), `head_major_auto` (`9.54e-6`); all `cos >= 0.999999999999994`, all `16/16` greedy match.
  - `Q8_0`: `head_major_simd` (`1.43e-5`), `head_major_tiled_32` (`9.54e-6`, **`0 B` scratch**), `head_major_auto` (`9.54e-6`); all `cos >= 0.999999999999991`, all `16/16` greedy match.

---

## 8. Native End-to-End Text Generation and Greedy Parity

End-to-end native `engine generate` qualification passed across all tested modes ([generation.json](results/generation.json)):

- **Independent FP32 greedy parity** (fixed prompt `"Gravity is a fundamental force that"`, IDs `[2, 25410, 15737, 89827, 10248, 6090, 1771]`):
  - `Dhir-2B Q8_0`: **16/16 exact token-ID match** across Independent NumPy FP32 reference, native `ScalarReference`, and native `ExactFp32Simd 4T` (`" attracts all objects with mass towards each other. It is what keeps us on the ground and causes objects to"`).
  - `Dhir-2B Q4_K_M`: **16/16 exact match** between native `ScalarReference` and `ExactFp32Simd 4T`, and **8/8 exact match** against the independent NumPy FP32 reference rollout (`" attracts all objects with mass towards each other. The strength of"`).
- **Greedy lengths**: `Q4_K_M` passed `16, 32, 64, 128` tokens (`128`-token run stopped cleanly at EOS at 78 generated tokens); `Q8_0` passed `16, 32, 64` tokens.
- **Seeded stochastic determinism & streaming**: Repeated `--temperature 0.7 --top-k 40 --top-p 0.9 --repeat-penalty 1.1 --seed 42` produced identical token streams on both variants; token-by-token streaming stdout matched `--no-stream` byte-for-byte on both variants.
- **Stopping controls**: Natural `stop=EosToken(12)` and `--max-context 16` (`stop=ContextLengthLimit`) both verified cleanly on `Q4_K_M` and `Q8_0`.
- **Prompt categories**: `Q4_K_M` passed `11/11` non-tool 5D.1 prompt categories (English conversation, Hindi, Tamil, Bengali, science, math/reasoning, Rust code, exact JSON `{"city":"Pune","state":"Maharashtra"}`, instruction following, multi-turn `ZX-108`, summarization) plus **3/3 exact long-context needle retrieval** (`G7B-21N` at `116`, `466`, and `941` prompt tokens); `Q8_0` passed `7/7` selected non-tool categories. Structured tool declarations/calls are explicitly recorded as `OUT_OF_SCOPE` for the existing role/content CLI API.

---

## 9. Native CPU Performance Qualification

All benchmarks used portable release binaries (`target/rif-msvc/release/examples/bench_cpu_profile.exe`) with runtime CPU feature dispatch (`x86_64-avx2-fma-f16c`, fused `Q4_K`/`Q6_K`/`Q8_0` AVX2+FMA `nr4` matvec and `mr6nr2` A-packed matmul, AVX2 RMSNorm/SwiGLU/RoPE, head-major KV cache, auto tiled attention `BC = 32`, `transformed_weight_bytes = 0 B`). Timing definitions follow Runtime 5D (`load_s`: RIF open + integrity verification; `prepare_s`: weight residency + tokenizer load; `ttft_ms`: prefill wall time to first logits; `decode_tok/s`: steady-state incremental decode over `gen - 1` steps; `effective_weight_gb/s`: `unique_weight_bytes / decode_s_per_tok` in decimal GB/s).

### 9.1 Workloads A, B, C, E, and G (Execution Modes)

Measured from [performance.json](results/performance.json):

| Model | Workload (prompt -> gen, reps, mode) | Load / Prep (s) | Prefill tok/s (median [min–max]) | Decode tok/s (median [min–max]) | TTFT (ms) | ITL (ms) | Eff. BW (GB/s) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Q4_K_M` | **A** (`34->16`, 5 reps, `4T` SIMD, `prof=off`) | `15.09 / 2.40` | `23.81` [`21.74–24.51`] | `4.53` [`4.41–4.60`] | `1,428.5` | `220.6` | `5.80` | `1,270.8` |
| `Q4_K_M` | **A** (`34->16`, 3 reps, `4T` SIMD, `prof=op`) | `13.95 / 1.72` | `24.03` [`23.88–24.50`] | `4.62` [`4.59–4.78`] | `1,416.9` | `216.6` | `5.91` | `1,271.8` |
| `Q4_K_M` | **B** (`128->64`, 3 reps, `4T` SIMD) | `13.51 / 1.67` | `25.12` [`25.06–25.28`] | `4.79` [`4.79–4.82`] | `5,094.9` | `208.6` | `6.14` | `1,320.9` |
| `Q4_K_M` | **C** (`512->128`, 3 reps, `4T` SIMD) | `17.51 / 2.70` | `23.38` [`22.86–23.39`] | `4.59` [`4.59–4.67`] | `21,926.6` | `217.7` | `5.88` | `1,491.6` |
| `Q4_K_M` | **E** (`34->256` sustained, 1 rep, `4T` SIMD) | `13.81 / 1.42` | `20.02` | `4.80` | `1,719.2` | `208.4` | `6.14` | `1,324.3` |
| `Q4_K_M` | **G** (`34->16`, 1 rep, `1T` `ScalarReference`) | `13.97 / 1.49` | `0.41` | `0.24` | `83,869.5` | `4,159.9` | `0.31` | `1,268.5` |
| `Q4_K_M` | **G** (`34->16`, 1 rep, `4T` SIMD **uncached**) | `12.18 / 1.04` | `21.33` | `0.55` | `1,595.2` | `1,807.5` | `0.71` | `1,279.4` |
| `Q8_0` | **A** (`34->16`, 5 reps, `4T` SIMD, `prof=off`) | `22.23 / 7.51` | `22.47` [`19.33–24.32`] | `4.51` [`4.09–5.07`] | `1,513.8` | `221.6` | `9.73` | `2,109.1` |
| `Q8_0` | **A** (`34->16`, 3 reps, `4T` SIMD, `prof=op`) | `63.77 / 5.98` | `22.84` [`21.87–24.46`] | `5.38` [`5.13–5.38`] | `1,488.8` | `185.9` | `11.61` | `2,108.8` |
| `Q8_0` | **B** (`128->64`, 3 reps, `4T` SIMD) | `32.08 / 6.64` | `25.54` [`25.21–25.54`] | `5.30` [`5.26–5.36`] | `5,012.5` | `188.8` | `11.42` | `2,157.9` |
| `Q8_0` | **C** (`512->128`, 2 reps, `4T` SIMD) | `24.90 / 5.49` | `23.02` [`22.77–23.28`] | `5.17` [`5.13–5.22`] | `22,239.9` | `193.4` | `11.16` | `2,328.7` |
| `Q8_0` | **E** (`34->256` sustained, 1 rep, `4T` SIMD) | `24.97 / 3.46` | `22.37` | `5.34` | `1,520.6` | `187.2` | `11.52` | `2,161.1` |
| `Q8_0` | **G** (`34->16`, 1 rep, `1T` `ScalarReference`) | `20.20 / 4.06` | `0.92` | `0.38` | `37,078.8` | `2,601.9` | `0.83` | `2,105.5` |

- **Speedups**: `4T ExactFp32Simd` delivers **58× prefill / 19× decode** speedup over `ScalarReference` on `Q4_K_M` (`8.2×` decode speedup over uncached `4T`), and **24× prefill / 12–14× decode** speedup on `Q8_0`.
- **Steady-state decode allocations**: Operator profiles confirm **0 heap allocations across all 28 transformer layers** during decode (`embedding_lookup`, `quantized_matvec`, `grouped_linear_projection`, `rms_norm`, `rope_split_half`, `cached_causal_gqa`, `swiglu`, `residual_add`, `vocab_output_projection`, `kv_cache_*` all show `alloc_count = 0`). The only per-step allocation is the single `512 KiB` (`131,072 × 4 B`) final logits `Vec<f32>` returned across the typed `Backend` API boundary.

### 9.2 Workload F — Thread Scaling (`34 -> 16`, 3 reps)

Measured from [thread_scaling.json](results/thread_scaling.json):

| Config (`prefill, decode`) | `Q4_K_M` Prefill (tok/s) | `Q4_K_M` Decode (tok/s) | `Q4_K_M` BW (GB/s) | `Q8_0` Prefill (tok/s) | `Q8_0` Decode (tok/s) | `Q8_0` BW (GB/s) |
|---|---:|---:|---:|---:|---:|---:|
| `1T` (`1, 1`) | `9.48` | `1.72` | `2.20` | `9.35` | `3.18` | `6.86` |
| `2T` (`2, 2`) | `15.88` | `3.80` | `4.86` | `15.83` | `4.76` | `10.26` |
| `4T` (`4, 4`) | `23.17` | `5.17` | `6.61` | `23.15` | **`5.47`** | **`11.80`** |
| `8T` (`8, 8`) | **`26.26`** | `5.47` | `7.01` | `25.76` | `4.70` | `10.14` |
| `auto` (`4, 4`) | `23.11` | `5.18` | `6.62` | `20.48` | `5.25` | `11.33` |
| `split P4/D8` (`4, 8`) | `22.66` | **`5.56`** | **`7.11`** | `21.11` | `4.69` | `10.11` |
| `split P8/D4` (`8, 4`) | `26.25` | `5.13` | `6.57` | **`26.59`** | `5.41` | `11.66` |

- **Compute-bound vs. bandwidth-bound behavior**: `Q4_K_M` in-register FP32 nibble unpack is compute-bound during decode and keeps scaling to 8 logical threads (`5.56 tok/s`, `7.11 GB/s`), whereas `Q8_0` saturates DRAM bandwidth at 4 physical cores (`5.47 tok/s`, `11.80 GB/s`, ~85% of host DRAM peak) and regresses `-14.1%` at `8T` due to SMT cache/synchronization contention (`split P8/D4` achieves the best combined `Q8_0` throughput).

### 9.3 Grouped Projections A/B and Runtime 5D Regression Verification

Measured from [grouped_projections.json](results/grouped_projections.json) (`34 -> 16`, plus `128 -> 16` on `Q4_K_M`):

| Model & Setting | Prefill tok/s (`off -> on`) | Decode tok/s (`off -> on`) | Prefill dispatches (`off -> on`) | Decode dispatches (`off -> on`) | Prefill sync ms (`off -> on`) | Decode sync ms (`off -> on`) |
|---|---:|---:|---:|---:|---:|---:|
| `Q4_K_M 4T` (`34->16`) | `22.09 -> 22.43` (`+1.5%`) | `5.28 -> 5.10` (`-3.4%`) | `253 -> 169` (`-33.2%`) | `3,375 -> 2,115` (`-37.3%`) | `145.7 -> 116.8` (`-19.8%`) | `243.0 -> 246.3` (`+1.4%`) |
| `Q4_K_M 8T` (`34->16`) | `25.53 -> 26.15` (`+2.4%`) | `6.01 -> 5.40` (`-10.1%`) | `253 -> 169` (`-33.2%`) | `3,375 -> 2,115` (`-37.3%`) | `159.2 -> 91.8` (`-42.3%`) | `402.1 -> 581.6` (`+44.6%`) |
| `Q4_K_M 4T` (`128->16`) | `23.11 -> 23.40` (`+1.3%`) | `5.32 -> 5.04` (`-5.3%`) | `533 -> 477` (`-10.5%`) | `3,375 -> 2,115` (`-37.3%`) | `629.5 -> 416.6` (`-33.8%`) | `246.5 -> 231.2` (`-6.2%`) |
| `Q8_0 4T` (`34->16`) | `22.61 -> 22.53` (`-0.4%`) | `5.48 -> 5.45` (`-0.5%`) | `253 -> 169` (`-33.2%`) | `3,375 -> 2,115` (`-37.3%`) | `158.1 -> 96.1` (`-39.2%`) | `151.3 -> 135.5` (`-10.4%`) |
| `Q8_0 8T` (`34->16`) | `25.58 -> 25.81` (`+0.9%`) | `4.85 -> 4.70` (`-3.1%`) | `253 -> 169` (`-33.2%`) | `3,375 -> 2,115` (`-37.3%`) | `164.7 -> 93.2` (`-43.4%`) | `461.2 -> 491.6` (`+6.6%`) |

**Finding**: The Runtime 5D wide-layer grouped `matvec` decode regression is **confirmed on `Dhir-2B`**. Grouping cuts thread-pool dispatches by `33.2%` (prefill) and `37.3%` (decode) and improves prefill by `+1.3%` to `+2.4%` (`-20%` to `-43%` prefill sync), but static partitioning across combined `16,384`-row `Gate+Up` decode slices amplifies tail straggling on Windows SMT threads (`-3.4%` at `4T`, `-10.1%` at `8T` on `Q4_K_M`, with decode sync rising `402.1 -> 581.6 ms`). Per Section 20, this is documented in `docs/CPU_OPTIMIZATION_ARCHITECTURE.md` and deferred to the Runtime 5E dispatcher redesign.

### 9.4 Real-Model Attention A/B (`Dhir-2B Q4_K_M`, `ctx = 512`, `4T`)

Measured from [attention.json](results/attention.json):

| Layout & Attention Algorithm | Prefill `cached_causal_gqa` (ms) | Decode `cached_causal_gqa` (ms) | E2E Prefill (tok/s) | E2E Decode (tok/s) | Peak Attn Scratch (B) |
|---|---:|---:|---:|---:|---:|
| `token_major + scalar` | `3,978.9` (`1.00×`) | `452.4` (`1.00×`) | `18.94` | `4.46` | `16,384 B` |
| `token_major + simd` | `1,606.1` (`2.48×`) | `323.7` (`1.40×`) | `20.50` | `4.58` | `16,384 B` |
| `head_major + simd` | `936.5` (`4.25×`) | `178.3` (`2.54×`) | `21.86` | `4.79` | `16,384 B` |
| `head_major + tiled (BC=32)` | `850.8` (`4.68×`) | **`130.2` (`3.47×`)** | **`22.81`** | **`4.94`** | **`0 B`** |
| `head_major + tiled (BC=64)` | **`763.7` (`5.21×`)** | `135.7` (`3.33×`) | `22.03` | `4.91` | **`0 B`** |
| `head_major + auto (BC=32)` | `818.5` (`4.86×`) | `131.1` (`3.45×`) | `22.11` | `4.87` | **`0 B`** |

### 9.5 Context Scaling (`32..4,096`, `4T` SIMD, `16` generated tokens)

Measured from [context_scaling.json](results/context_scaling.json):

| Model | Context (`prompt`) | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) | ITL (ms) | Logical KV (B) | Allocated KV (B) | Attn Scratch (B) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q4_K_M` | `32` | `21.82` | `4.97` | `1,475.7` | `201.1` | `10,780,672` | `11,010,048` | `1,024` | `1,269.9` |
| `Q4_K_M` | `128` | `23.57` | `5.03` | `5,430.8` | `198.9` | `32,800,768` | `33,030,144` | `4,128` | `1,309.3` |
| `Q4_K_M` | `256` | `21.80` | `4.98` | `11,741.7` | `200.6` | `62,160,896` | `62,390,272` | `8,224` | `1,360.8` |
| `Q4_K_M` | `512` | `22.05` | `4.82` | `23,216.4` | `207.3` | `120,881,152` | `121,110,528` | `0` | `1,467.9` |
| `Q4_K_M` | `1,024` | `21.16` | `4.73` | `48,425.2` | `211.2` | `238,321,664` | `238,551,040` | `0` | `1,667.6` |
| `Q4_K_M` | `2,048` | `20.52` | `4.33` | `99,868.1` | `231.1` | `473,202,688` | `473,432,064` | `0` | `2,066.0` |
| `Q4_K_M` | `4,096` | `17.43` | `3.50` | `235,064.0` | `285.5` | `942,964,736` | `943,194,112` | `0` | `2,466.2` |
| `Q8_0` | `32` | `22.73` | `5.46` | `1,408.1` | `183.1` | `10,780,672` | `11,010,048` | `1,024` | `2,107.0` |
| `Q8_0` | `128` | `22.89` | `5.09` | `5,591.6` | `196.6` | `32,800,768` | `33,030,144` | `4,128` | `2,147.5` |
| `Q8_0` | `256` | `22.51` | `5.14` | `11,371.3` | `194.6` | `62,160,896` | `62,390,272` | `8,224` | `2,197.7` |
| `Q8_0` | `512` | `21.39` | `5.21` | `23,939.0` | `192.0` | `120,881,152` | `121,110,528` | `0` | `2,303.9` |
| `Q8_0` | `1,024` | `20.62` | `4.91` | `49,661.4` | `203.7` | `238,321,664` | `238,551,040` | `0` | `2,504.6` |
| `Q8_0` | `2,048` | `19.60` | `4.58` | `104,514.1` | `218.3` | `473,202,688` | `473,432,064` | `0` | `2,871.0` |

Auto attention automatically transitions to tiled online softmax (`0 B` dynamic score scratch) at `ctx >= 512`, keeping KV cache growth strictly linear at `224 KiB/token` with zero dynamic score-buffer blowup through `4,096` tokens.

---

## 10. Memory Stability and Repeated Sequential Inference

Six sequential independent generation requests (`8, 16, 32, 16, 32, 8` prompt tokens, `16` generated tokens each, resetting the KV cache between requests) were executed on a single loaded model instance for both `Q4_K_M` and `Q8_0` ([memory_stability.json](results/memory_stability.json)):

- **Shared immutable ownership**: `shared_output_handle = true`, `transformed_weight_bytes = 0 B` throughout.
- **Determinism & zero leakage**: `repeat_prompt_bit_exact = true` (request 0 and request 5 identical bit-for-bit) and `sequence_isolation_exact = true` on both variants.
- **Flat steady-state memory**: KV allocation remained flat at `15,138,816 B` (`14.44 MiB`), RoPE table flat at `33,024 B`, activation buffer pool stabilized at `2,719,744 B` retained / `3,031,040 B` peak (`45,937` reuse hits vs. `53` cold misses = `99.88%` reuse), peak worker scratch bounded at `1.14 MiB`, peak attention scratch `512 B`, Peak RSS `1,274.3 MiB` (`Q4_K_M`) and `2,111.1 MiB` (`Q8_0`).
- **Graceful budget enforcement**: `tight_kv_budget_rejected_cleanly = true` on both variants without OOM or host exhaustion.

---

## 11. Regression Qualification

All required regression checks passed with zero discrepancies ([regressions.json](results/regressions.json)):

- **Five-model SmolLM2 cohort** (`SmolLM2-135M F16`, `Q8_0`, `Q4_K_M`, `Q6_K`, `SmolLM2-1.7B Q4_K_M`): **5/5** exact prompt-token and generated-token parity against Runtime 5D/5D.1.
- **Existing Llama GGUF conversion** (`SmolLM2-135M-Instruct-Q4_K_M.gguf`): **PASS**, `105,481,234 B`, RIF SHA-256 `ad2a28c472cb34b20f3f9b22c0ec93edd4ce58d318ad19cad26fdf79b7aab9dc` byte-identical to Milestone 2C.3, `validate --against` exact pass.
- **Original dense BF16 `Dhir-2B` RIF artifact** (`target/rif-2c6/dhir.rif`): **PASS**, `4,067,196,523 B`, SHA-256 `0feb5af5be8796d6e89999afacbc14d687e1ddb07985f5f4fc76e422d5a497e5` unchanged, `Valid RIF 1.1, 311 tensors`.

---

## 12. Cross-Platform Workspace Validation

Both Windows x64 MSVC and Debian WSL Linux x64 GNU passed all four quality gates ([workspace.json](results/workspace.json)):

| Target Platform | `rustc` | `cargo fmt --check` | `cargo clippy -D warnings` | `cargo test --offline --locked --workspace --all-targets` | `git diff --check` |
|---|---|---|---|---|---|
| Windows x64 MSVC | `1.100.1 (20ddd0171 2026-11-25)` | **PASS** | **PASS** | **162 passed, 0 failed, 0 ignored** (44 suites) | **PASS** |
| Debian WSL x64 GNU | `1.100.1 (20ddd0171 2026-11-25)` | **PASS** | **PASS** | **163 passed, 0 failed, 0 ignored** (44 suites; +1 Unix symlink test) | N/A (git checked on Windows) |

- **Hygiene invariants verified**: Zero changes to RIF 1.1 golden fixtures (`conformance/fixtures`), zero changes to `Cargo.lock` (no external dependencies added), zero new `unsafe` code outside `cpu-kernels/`, no model binaries or credentials tracked or committed.

---

## 13. Runtime 5D.3 Preparation Notes (`Dhir-5B-A1.7B` / `dhirmoe`)

The dense `dhir` GGUF architecture separation leaves a clean extension boundary for Runtime 5D.3 without reworking existing dense or Llama paths:

- **Directly reusable**: GGUF v3 binary parser (`engine-format/src/checkpoint/gguf/parse.rs`), shared tensor planning / geometry validation / streaming private snapshots / staged exact readback / atomic publication (`mapping.rs`, `gguf.rs`), GGTK `"dhir"` tokenizer (`tokenizer/src/ggtk.rs`), split-half Q/K RMSNorm + RoPE + head-major KV cache + tiled GQA attention + typed `Backend` primitives.
- **Required new work in 5D.3**: New RIF architecture profile for sparse MoE (expert count, active top-k, shared-expert flags, router normalization), `dhirmoe` GGUF metadata & stacked/per-expert tensor mapping, MoE router + top-k gating + sparse expert dispatch operator(s) through the `Backend` trait (both scalar reference and optimized CPU kernels), and real-model qualification of `Dhir-5B-A1.7B`.
