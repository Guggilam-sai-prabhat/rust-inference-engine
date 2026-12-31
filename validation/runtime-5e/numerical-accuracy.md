# Runtime Milestone 5E — Three-Way Numerical Accuracy & Qualification Report

**Raw evidence:** `results/operator_parity.json`, `results/activation_quantization.json`, `results/integer_dot_parity.json`, `results/dense_models.json`, `results/moe_models.json`, `results/olmoe_multistep_ref.json`.

---

## 1. Pre-Defined Acceptance Gates & Three-Way Comparison Structure

Runtime 5E strictly separates **implementation correctness** from **activation-quantization approximation impact**:

1. **Comparison A (`ScalarReference` vs `ExactFp32Simd`) — Implementation Parity:**
   - Operator gate: `max_abs <= 1e-4` OR `rel_l2 <= 1e-5` (prevents false failures on large-magnitude `~20,000` K-quant outputs where `~2.9e-3` is `~1.4e-7` relative = `1 ULP`).
   - Real-model gate: preserve Runtime 5D.4 exact contracts without relaxation (`max_abs <= 5e-4`, `mean_cosine >= 0.99999`, `100%` top-1 agreement).
2. **Comparison B (Independent Pure-Safe `i64` Scalar Int-Dot Ref vs `FastIntDotSimd`) — Integer Arithmetic Parity:**
   - Raw block integer accumulator error (before FP32 scaling): **strictly `0`** on all 10 encodings including adversarial `-128` / saturation / overflow boundary vectors.
   - FP32 rescaling parity (`matvec_int_ref` vs `FastIntDotSimd`): `max_abs < 1e-3` (`< 1e-4` in unit tests).
3. **Comparison C (`ExactFp32Simd` vs `FastIntDotSimd`) — Approximation Quality Gate:**
   - Conservative initial engineering gate: **relative perplexity degradation `<= +2.0%`** compared with the exact same RIF 1.1 model artifact running `ExactFp32Simd` on the fixed evaluation corpus.
   - Top-1 agreement, top-5 overlap, cosine similarity, greedy generation divergence, and MoE routing agreement + boundary margins are reported independently.
   - Models failing the `<= +2.0%` gate are investigated and kept explicitly **`EXPERIMENTAL`** — the gate is **never** lowered.

---

## 2. Comparison A: `ScalarReference` vs `ExactFp32Simd` (All 10 Encodings)

- **Operator suite (`results/operator_parity.json`):** **60 / 60 PASS** across all 10 RIF 1.1 block encodings (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) × 6 representative shapes (`small_matvec`, `attn_decode`, `ffn_decode`, `vocab_decode`, `attn_prefill_m32`, `ffn_prefill_m32`).
- **Golden block vectors, extreme finite/subnormal scales, misaligned buffers, & embedding lookup (`conformance/tests/runtime_simd_encodings.rs`):** **6 / 6 PASS**.
- **Real-model end-to-end exact parity (`results/dense_models.json`):**

| Model Artifact | Eval Positions | Max Abs Err | Mean Abs Err | RMSE | Rel L2 Err | Mean Cosine | Top-1 Agreement | Top-5 Exact Order |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SmolLM2-135M F16` | 63 | `1.36e-4` | `1.52e-5` | `2.06e-5` | `2.65e-6` | `0.999999999997` | `100.0%` (63/63) | `63/63` |
| `SmolLM2-135M Q8_0` | 63 | `1.07e-4` | `1.47e-5` | `1.94e-5` | `2.46e-6` | `0.999999999997` | `100.0%` (63/63) | `63/63` |
| `SmolLM2-135M Q6_K` | 63 | `9.06e-5` | `1.38e-5` | `1.83e-5` | `2.34e-6` | `0.999999999997` | `100.0%` (63/63) | `63/63` |
| `SmolLM2-135M Q5_K_M` | 63 | `7.67e-5` | `1.18e-5` | `1.55e-5` | `1.99e-6` | `0.999999999998` | `100.0%` (63/63) | `63/63` |
| `SmolLM2-135M Q4_K_M` | 63 | `1.13e-4` | `1.37e-5` | `1.84e-5` | `2.36e-6` | `0.999999999997` | `100.0%` (63/63) | `63/63` |
| `Qwen2.5-0.5B Q8_0` | 63 | `2.19e-4` | `1.46e-5` | `2.05e-5` | `1.99e-6` | `0.999999999998` | `100.0%` (63/63) | `63/63` |
| `Qwen2.5-0.5B Q4_K_M` | 63 | `4.91e-4` | `1.91e-5` | `2.65e-5` | `2.60e-6` | `0.999999999997` | `100.0%` (63/63) | `63/63` |
| `SmolLM2-1.7B Q4_K_M` (8-tok audit) | 7 | `3.60e-4` | `2.05e-5` | `2.99e-5` | `6.87e-6` | `0.999999999970` | `100.0%` (7/7) | `7/7` |

---

## 3. Comparison B: Pure-Safe `i64` Integer Reference vs `FastIntDotSimd`

| Validation Axis | Scope | Result |
|---|---|---|
| **Temporary activation packing (`Q8_0` & `Q8_K`)** | Scalar vs AVX2 across zeros, subnormals, `[-127,+127]` clamp, `round_ties_even` ties, non-finite rejection, `Q8_0` `sum_x` overflow | **Bit-exact** (`runtime_activation_quantization.rs`: 3/3 PASS) |
| **Raw integer accumulator error (before FP32 scaling)** | All 10 RIF 1.1 encodings on adversarial `0x80` (`-128`), `0x7F`, `0xFF`, `0x00`, alternating `±127` | **Strictly `0` integer error** on all 10 encodings (`runtime_integer_dot.rs`: 2/2 PASS) |
| **FP32 rescaling parity (`matvec` & `matmul` `m=5,13,37`)** | All 10 encodings, non-divisible `n=19`, full `MC=32` chunk + tail | **`< 1e-4` max abs** in conformance; **60 / 60 PASS** in `results/integer_dot_parity.json` |
| **Multi-thread determinism (`1T == 2T == 4T == 8T`)** | All 10 encodings, dense & MoE models | **Bit-exact (`0.0` diff)** across all thread counts |

---

## 4. Comparison C: `ExactFp32Simd` vs `FastIntDotSimd` Approximation Quality

### 4.1 Dense Models (64-Token Fixed Corpus = 63 Positions, 16 Greedy Decode Steps)

| Model Artifact | Max Abs Logit Err | RMSE | Mean Cosine | Top-1 Agreement | Top-5 Overlap | Exact PPL | IntDot PPL | Rel PPL Delta | `<= 2%` Gate | Greedy Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `SmolLM2-135M F16` (dense) | `0.0000` | `0.0000` | `1.000000` | `100.0%` | `100.0%` | `169.041` | `169.041` | `+0.000%` | **PASS** | `16/16` |
| `SmolLM2-135M Q8_0` | `1.2060` | `0.2099` | `0.999454` | `93.7%` | `97.8%` | `172.898` | `173.380` | `+0.279%` | **PASS** | `16/16` |
| `SmolLM2-135M Q6_K` | `2.2413` | `0.2822` | `0.999181` | `96.8%` | `95.6%` | `171.937` | `170.553` | `-0.805%` | **PASS** | `16/16` |
| `SmolLM2-135M Q5_K_M` | `2.1753` | `0.3794` | `0.998576` | `93.7%` | `94.3%` | `164.478` | `163.779` | `-0.425%` | **PASS** | `0/16` (step 0 near-tie) |
| `SmolLM2-135M Q4_K_M` | `1.7879` | `0.2437` | `0.999398` | `95.2%` | `94.9%` | `162.168` | `162.042` | `-0.078%` | **PASS** | `3/16` |
| `Qwen2.5-0.5B BF16` (dense) | `0.0000` | `0.0000` | `1.000000` | `100.0%` | `100.0%` | `94.366` | `94.366` | `+0.000%` | **PASS** | `16/16` |
| `Qwen2.5-0.5B Q8_0` | `1.0112` | `0.0875` | `0.999630` | `98.4%` | `97.8%` | `97.610` | `96.488` | `-1.150%` | **PASS** | `16/16` |
| `Qwen2.5-0.5B Q4_K_M` | `1.8392` | `0.1096` | `0.999438` | `98.4%` | `95.6%` | `105.477` | `105.604` | `+0.121%` | **PASS** | `12/16` |
| `SmolLM2-1.7B Q4_K_M` (all 63 pos)* | `28.9282`* | `0.7027`* | `0.979479`* | `87.3%` | `90.5%` | `80.182`* | `62.996`* | `-21.434%`* | **PASS** (*see note) | `12/16` |
| `SmolLM2-1.7B Q4_K_M` (pos `1..62` isolated)* | — | — | **`0.998075`** | — | — | `59.183` | `60.036` | **`+1.440%`** | **PASS** | `6/6` post-prefix |
| `Dhir-2B Q4_K_M` | `3.2772` | `0.2503` | `0.999968` | `92.1%` | `97.1%` | `66.596` | `66.485` | `-0.166%` | **PASS** | `16/16` |

> **\*`SmolLM2-1.7B Q4_K_M` Position-0 Massive-Activation Investigation:**  
> `SmolLM2-1.7B` uses the exact same `Q4_K`/`Q6_K` encodings and `2048`/`8192` layer dimensions as `Dhir-2B Q4_K_M` (`0.999968` cosine, `16/16` greedy match), and `ScalarReference` vs `ExactFp32Simd` on `SmolLM2-1.7B` agrees to `max_abs = 3.60e-4` (`cos = 0.99999999997`). Isolating position 0 (`[9042, 867]`) proved that **100% of the large deviation** (`max_abs = 28.93`, `cos = -0.1735`, `-16.08` nats) occurs **exclusively at position 0** (`Exact` pos-0 NLL = `23.21` / PPL = `1.20×10^10` vs `IntDot` pos-0 NLL = `7.13` / PPL = `1,248`) because `SmolLM2-1.7B` exhibits a well-known position-0 massive attention-sink activation spike in FFN `down_proj`, which dominates the shared 256-element `Q8_K` block scale `d = amax / 127`. Across all remaining 62 positions (`1..62`), `Exact` PPL is `59.183` vs `IntDot` PPL `60.036` (**`+1.44%`**, inside the `<= 2.0%` gate) with `mean_cosine = 0.9981`, and post-prefix greedy generation matches `6/6` tokens (`[5115, 359, 253, 1502, 282, 3746]` -> `" are a type of machine"`, matching `llama.cpp`). This real-world sensitivity to 256-element activation outliers is a key reason `ExactFp32Simd` remains the default mode and `FastIntDotSimd` remains opt-in.

### 4.2 Sparse MoE Models & Routing Stability (`results/moe_models.json`)

MoE router projections ALWAYS stay on `ExactFp32Simd` via `Backend::linear_exact`. Routing divergences below arise strictly from upstream hidden-state perturbations introduced by quantized expert/attention projections:

| Model Artifact (Profile) | Eval Pos | Exact PPL | IntDot PPL | Rel PPL Delta | `<= 2%` Gate | Mean Cosine | Greedy Match | Route Exact Set | Slot Overlap | Mean Weight Diff | Mismatches w/ Margin `< 0.05` | Max Mismatch Margin | Status |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---|---:|---|
| `Dhir-5B-A1.7B Q4_K_M` (`DhirMoeV1`, 12E top-2 norm) | 47 | `79.110` | `78.348` | **`-0.963%`** | **PASS** | `0.999491` | `12/12` | `99.16%` (1305/1316) | `99.58%` | `0.00172` | `11 / 11` (100%) | `0.0475` | **PASS** |
| `OLMoE-1B-7B Q4_K_M` (`OlmoeV1`, 64E top-8 unnorm, eval=32) | 31 | `103.370` | `107.307` | **`+3.809%`** | **FAIL** | `0.998859` | `8/8` | `86.69%` (430/496) | `98.31%` | `0.00071` | `61 / 66` (92.4%) | `0.0971` | **EXPERIMENTAL** |
| `OLMoE-1B-7B Q4_K_M` (`OlmoeV1`, 64E top-8 unnorm, eval=64) | 63 | `57.953` | `61.085` | **`+5.405%`** | **FAIL** | `0.998756` | `8/8` | `88.49%` (892/1008) | `98.55%` | `0.00075` | `109 / 116` (94.0%) | `0.0971` | **EXPERIMENTAL** |

**Root-cause diagnosis for `OLMoE-1B-7B`:**
- Zero kernel defect: `OLMoE-1B-7B-0125-Instruct-Q4_K_M` contains strictly `Q4_K` (97), `Q6_K` (17), and `F32` (81) tensors (identical kernels to `Dhir-2B` and `Dhir-5B MoE`).
- All 116 route mismatches across 1,008 decisions occurred at dense 64-expert boundary margins `< 0.0971` (median margin `0.0103`, `94.0%` `< 0.05`). Because `OlmoeV1` activates 8 small `k = 1024` unnormalized experts per layer (only 4 `Q8_K` blocks per expert), minor `1.45%` slot swaps accumulate into `+3.81%..+5.41%` perplexity shift even though greedy output (`8/8`) and cosine (`0.9988`) remain high.
- Per Section 30, the `<= 2.0%` gate is **not lowered**: `FastIntDotSimd` on `OlmoeV1` is explicitly marked **`EXPERIMENTAL` (`FAIL` on PPL gate)**, and users of 64-expert unnormalized MoE models should use default `ExactFp32Simd` (`PASS`).

---

## 5. Reconciliation of Outstanding Runtime 5D.4 Issues (Phase 5E.0)

1. **Recently admitted dense tolerances (`Qwen2.5-0.5B BF16`):** Confirmed FMA contraction contract preserved without widening tolerances (`Qwen2.5-0.5B Q8_0` `max_abs = 2.19e-4`, `Q4_K_M` `4.91e-4`, `100%` top-1 agreement vs scalar).
2. **Independent multi-step `OLMoE` qualification (`results/olmoe_multistep_ref.json`):** `validation/runtime-5e/reference/olmoe_multistep_ref.py` verified independent pure-NumPy 4-step greedy generation (`[187, 187, 48062, 414]`) matching native Rust **`4 / 4` exact**.
3. **Unicode NFC multi-codepoint conformance (`tokenizer/src/nfc.rs`):** Added 47 tricky multi-codepoint Unicode 15.0 NFC vectors (canonical combining class reordering, blocked compositions, exclusion characters, starter-combining chains, Hangul Jamo composition/LV+T sequences, idempotence) plus exhaustive verification of all `11,172` Hangul syllables (`engine-tokenizer`: 6/6 PASS).
4. **Grouped decode regression (`Dhir-2B` / `Qwen2.5`):** Eliminated via cost-weighted dynamic tile work-stealing in Phase 5E.1 (see `performance-comparison.md`).
5. **Experimental mapped storage safety review:** Remains explicitly opt-in (`--allow-experimental-mapped`) and **`PENDING MAINTAINER APPROVAL`** (not approved on behalf of the maintainer; unused by any 5E correctness or performance claim).
