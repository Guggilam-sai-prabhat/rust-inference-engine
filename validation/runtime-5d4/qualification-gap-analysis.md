# Runtime Milestone 5D.4 — Qualification Gap Analysis (Phase 5D.4.0)

**Date:** 2026-12-29  
**Baseline Repository State:** Post-Runtime 5D.3 (RIF 1.1 only; `org.rif.llama` rev 1/2, `org.rif.dhir` rev 1, `org.rif.dhir_moe` rev 1; 177 Windows MSVC / 178 Linux WSL passing tests)  
**Qualification Host:** Intel Core i5-10300H (4 physical cores / 8 logical threads, AVX2 + FMA + F16C, 7.84 GiB usable RAM, `C:` NVMe SSD ~6.6 GiB free, `D:` 7200 RPM SATA HDD ~639 GiB free, Windows 10 x64 MSVC + Debian WSL1 Linux x64 GNU)

---

## 1. Repository & Documentation Discrepancy Audit

Before modifying any code, all required specifications, architecture documents, qualification reports, and crates were inspected. The following discrepancies between repository documentation and the actual codebase were identified and will be reconciled during Runtime 5D.4:

| Item | Document / Reference | Actual Repository State | Disposition |
|---|---|---|---|
| `AGENTS.md` | Listed in Section 3 required reading | File does not exist at repository root | Documented here; no hidden instructions omitted |
| Crate paths vs package names | Prompt refers to `engine-weights`, `engine-models`, etc. | Workspace directories are `weights/`, `tensor/`, `backend/`, `cpu-kernels/`, `backend-cpu/`, `models/`, `tokenizer/`, `sampler/`, `kvcache/`, `cli/`, `conformance/`, `engine-format/` (with Cargo package names `engine-*`) | Use actual workspace directory and package names throughout |
| `README.md` | Describes engine as "dense scalar CPU backend; KV caching, quantized/SIMD/Vulkan kernels... belong to later milestones" | Engine implements KV cache, all 10 packed encodings, AVX2/NEON SIMD, persistent thread pool, head-major tiled attention, weight residency streaming/hybrid, and sparse MoE | Reconcile docs in Phase 5D.4 documentation pass |
| `docs/HF_RIF_IMPORT_v1.md` | Documents `org.rif.llama` rev 1 and `org.rif.dhir` rev 1 only | `engine-format/src/checkpoint/architecture.rs` also implements `org.rif.dhir_moe` rev 1 | Update with all admitted HF Safetensors profiles |
| `backend-cpu/src/lib.rs` doc comment | Line 77 comments `attention_tile_size` default as `64` | `DEFAULT_ATTENTION_TILE_SIZE = 32` in `backend-cpu/src/kvcache.rs` | Fix stale comment |
| `tokenizer/src/ggtk.rs` & `kvcache/src/lib.rs` diagnostics | Diagnostics still mention `"Runtime 2"` / `"Runtime Milestone 3"` | Engine is past Runtime 5D.3 | Clean up stale milestone phrasing in error messages |
| `docs/WEIGHT_RESIDENCY_ARCHITECTURE.md` §4.2 | Describes `PrivateSnapshot::into_readonly_map` as "genuinely safe file-backed mapping" | `validation/runtime-5d3/report.md` and `qualification-matrix.md` explicitly mark `Mapped` mode as pending separate safety review and approval | Complete formal safety review in Phase 5D.4.13 (`mapped-storage-safety-review.md`) and isolate/gate `Mapped` mode appropriately if approval remains pending |
| `engine-format/src/checkpoint/gguf/mapping.rs` doc comment | States "shared by both dense GGUF adapters" | Shared across dense (`llama`, `dhir`) and sparse (`dhirmoe`) GGUF adapters | Update doc comment during Phase 5D.4.2–5D.4.7 hardening |

---

## 2. Comprehensive Compatibility & Qualification Inventory (Pre-5D.4 Baseline)

Status legend:
- **PASS**: Qualified with pinned real trained model(s) and reproducible evidence artifacts.
- **PARTIAL**: Verified on a subset of encodings/budgets/contexts or only on synthetic fixtures; specific real-model gaps remain.
- **FAIL**: Tested and failing.
- **BLOCKED**: Cannot complete due to explicit hardware constraint (e.g., 7.84 GiB host RAM or NVMe free space) or pending formal safety sign-off.
- **NOT APPLICABLE**: Feature does not apply to the profile.
- **NOT TESTED**: Not yet evaluated on real trained checkpoints.

### 2.1 Dense Profiles: `org.rif.llama` rev 1 (HF Safetensors) & rev 2 (GGUF)

Qualified baseline checkpoints: `SmolLM2-135M` BF16 (HF), `SmolLM2-135M-Instruct` F16 / Q8_0 / Q4_K_M / Q6_K / Q5_K_M (GGUF), `SmolLM2-1.7B-Instruct` Q4_K_M (GGUF).

| Qualification Dimension | `org.rif.llama` rev 1 (HF) | `org.rif.llama` rev 2 (GGUF) | Evidence & Gap Classification |
|---|---|---|---|
| Source format compatibility | **PASS** | **PASS** | Single/sharded Safetensors (`validation/rif-conversion/report.md`), canonical LE GGUF v3 (`validation/gguf-conversion/qualification.md`). |
| Exact payload verification | **PASS** | **PASS** | Staged 1-pass readback + independent Python verifiers (`compare_dense.py`, `compare.py`); 838,656 Q/K rows + 722,112 decoded values matched. |
| Tokenizer compatibility | **PASS** | **PASS** | `HFAS` v1 & `GGTK` v1 (`smollm`, `gpt2`, `llama3`); 0 mismatches on 16 prompts + 3 ChatML cases (`runtime-2/report.md`). Gap: not yet tested on full 1,130-prompt multilingual corpus or NFC normalizer. |
| Architecture admission | **PASS** | **PASS** | Validated in `runtime.rs`, `preflight.rs`, `architecture.rs`, `gguf/llama.rs`. Gap: no unified capability matrix API; projection biases admitted by HF converter (`llama` rev 1) but rejected unconditionally at runtime (`config.rs`). |
| Numerical reference coverage | **PASS** | **PASS** | Independent NumPy FP32 (`runtime-1/report.md`, `runtime-4/report.md`: `max_abs <= 2.84e-4`, 100% top-1/top-5). Gap: no multi-category corpus perplexity/NLL evaluation. |
| Scalar execution | **PASS** | **PASS** | `CpuReferenceBackend` verified across BF16, F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M (`runtime-1`, `runtime-4`). |
| SIMD execution | **PASS** | **PASS** | `ExactFp32Simd` (`AVX2+FMA+F16C`) `max_abs <= 9.54e-5`, `16/16` greedy match (`runtime-5b`, `runtime-5d`). |
| Thread determinism | **PASS** | **PASS** | Bit-exact (`0.0`, 0 ULP) `1T/2T/4T/8T` on all 5 real SmolLM2 variants (`runtime-5c`, `runtime-5d`). |
| Cached and uncached execution | **PASS** | **PASS** | Bit-exact (`0.0`) scalar cached vs uncached (`runtime-3`, `runtime-4`); `<= 6.58e-5` SIMD tiled (`runtime-5d`). Gap: chunked prefill parity only tested on synthetic fixtures. |
| Long-context execution | **NOT TESTED** | **PARTIAL** | `SmolLM2-135M Q4_K_M` qualified `32..4,096` tok; `1.7B` `32..512` tok (`runtime-5d`). Gap: `8,192` tok untested (`SmolLM2-135M` supports `8,192` context, `360 MiB` KV!). |
| Resident execution | **PASS** | **PASS** | All 5 real SmolLM2 models qualified resident (`runtime-5d`, `runtime-5d2-1`, `runtime-5d3`). |
| Streaming execution | **PARTIAL** | **PASS** | Real `SmolLM2-135M` F16/Q8_0/Q4_K_M/Q6_K & `1.7B` Q4_K_M bit-exact (`0.0`) vs resident (`runtime-5d2-1`). HF BF16 covered via synthetic + `Dhir-2B`. |
| Hybrid execution | **PARTIAL** | **PASS** | `StablePinned` & `Lru` bit-exact (`0.0`) on 5 real SmolLM2 GGUF variants (`runtime-5d2-1`). |
| Mapped execution | **BLOCKED** | **BLOCKED** | Functional in 5D.2.1 (`0.0` diff), but **BLOCKED pending formal safety review & maintainer approval** of `weights/src/snapshot.rs` (Phase 5D.4.13). |
| Quantized execution | **NOT APPLICABLE** | **PASS** | All 10 encodings covered synthetically; real checkpoints cover `Q4_K`, `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, `Q8_0`. |
| Memory stability | **NOT TESTED** | **PARTIAL** | Repeated-request stability only run for 6 requests on Dhir-2B (`runtime-5d2`), not yet 100+ repeated requests on lightweight SmolLM2. |
| Fault recovery | **PARTIAL** | **PARTIAL** | Covered by unit/conformance tests (`runtime_kvcache.rs`, `runtime_streaming_inference.rs`); needs broader cross-boundary fault injection (all stages + parser robustness). |

### 2.2 Dense Profile: `org.rif.dhir` rev 1 (HF Safetensors & GGUF)

Qualified baseline checkpoints: `Dhir-2B` BF16 (HF, 3.78 GiB), `Dhir-2B` Q8_0 (GGUF, 2.01 GiB), `Dhir-2B` Q4_K_M (GGUF, 1.19 GiB).

| Qualification Dimension | `Dhir-2B` BF16 (HF) | `Dhir-2B` Q8_0 / Q4_K_M (GGUF) | Evidence & Gap Classification |
|---|---|---|---|
| Source format compatibility | **PASS** | **PASS** | 2-shard Safetensors (`runtime-5d1`) & GGUF v3 `dhir` (`runtime-5d2`). |
| Exact payload verification | **PASS** | **PASS** | 310/310 tensors + tied alias exact match; 56/56 Q/K norms + split-half identity proved (`runtime-5d1`, `runtime-5d2`). |
| Tokenizer compatibility | **PASS** | **PASS** | 0 mismatches across 1,130 prompts, 131,077 decodes, 10 chat cases on Windows & WSL (`runtime-5d1`, `runtime-5d2`). |
| Architecture admission | **PASS** | **PASS** | `org.rif.dhir` rev 1, per-head Q/K RMSNorm before split-half RoPE. |
| Numerical reference coverage | **PASS** | **PASS** | Independent NumPy FP32 across 53–59 layer boundaries (`BF16`: 128/128 top-1, `6.20e-5`; `Q8_0`/`Q4_K_M`: 32/32 top-1, `<= 5.72e-5`). Gap: broader quality/perplexity corpus not yet run. |
| Scalar execution | **PASS** | **PASS** | BF16 via 1 GiB streaming (`32/32` top-1, `1.75e-4`); Q8_0/Q4_K_M resident (`runtime-5d2`, `runtime-5d2-1`). |
| SIMD execution | **PASS** | **PASS** | `ExactFp32Simd` 4T verified across all 3 variants (`runtime-5d2`, `runtime-5d2-1`). |
| Thread determinism | **PARTIAL** | **PASS** | `Q4_K_M` & `Q8_0` verified `1T/2T/4T/8T/split` bit-exact (`0.0`); `BF16` verified at 4T & 1T scalar (1T vs 4T SIMD streaming check to add). |
| Cached and uncached execution | **PASS** | **PASS** | Pos-32 cached vs uncached exact (`0.0` scalar, `2.86e-6` SIMD on BF16; `runtime-5d2`, `runtime-5d2-1`). |
| Long-context execution | **PARTIAL** | **PARTIAL** | `Q4_K_M` qualified `32..4,096` tok; `Q8_0` `32..2,048` tok; `BF16` `32..1,024` tok (`runtime-5d2`, `runtime-5d2-1`). Higher contexts (8,192 / 16,384) require 1.75–3.50 GiB KV alone (feasible on `Q4_K_M` 512 MiB streaming at 8,192 if RAM permits, or hardware-limited on 7.84 GiB host). |
| Resident execution | **BLOCKED** | **PASS** | `Q4_K_M` & `Q8_0` PASS resident; **`BF16` (3.78 GiB weights) BLOCKED by 7.84 GiB host RAM** (requires >= 16 GiB RAM host). |
| Streaming execution | **PASS** | **PASS** | Qualified `256 MiB..2 GiB` (`runtime-5d2-1`). |
| Hybrid execution | **PASS** | **PASS** | `StablePinned` & `Lru` qualified (`runtime-5d2-1`). |
| Mapped execution | **BLOCKED** | **BLOCKED** | Functional in 5D.2.1 (`70.3 MiB` commit on BF16), **BLOCKED pending Phase 5D.4.13 safety approval**. |
| Quantized execution | **NOT APPLICABLE** | **PASS** | `Q4_K`, `Q6_K`, `Q8_0` verified on real checkpoints. |
| Memory stability | **PARTIAL** | **PASS** | 6 sequential requests passed on `Q4_K_M`/`Q8_0` (`runtime-5d2`); expand to 10–25 requests in 5D.4. |
| Fault recovery | **PARTIAL** | **PARTIAL** | KV rollback & budget rejection verified (`runtime-5d2`, `runtime-5d2-1`); expand stage-by-stage fault injection in 5D.4. |

### 2.3 Sparse MoE Profile: `org.rif.dhir_moe` rev 1 (HF Safetensors & GGUF)

Qualified baseline checkpoints: `Dhir-5B-A1.7B` BF16 (HF, 9.49 GiB), Q8_0 (GGUF, 5.04 GiB), Q4_K_M (GGUF, 3.12 GiB).

| Qualification Dimension | `Dhir-5B` BF16 (HF) | `Dhir-5B` Q8_0 (GGUF) | `Dhir-5B` Q4_K_M (GGUF) | Evidence & Gap Classification |
|---|---|---|---|---|
| Source format compatibility | **PASS** | **PASS** | **PASS** | 4-shard Safetensors + GGUF v3 `dhirmoe` with rank-3 stacked expert slicing (`runtime-5d3`). |
| Exact payload verification | **PASS** | **PASS** | **PASS** | 1,263/1,263 tensors exact byte identity; 84 stacked -> 1,008 slices disjoint & complete; 168,384 blocks decoded `0.0` (`runtime-5d3`). |
| Tokenizer compatibility | **PASS** | **PASS** | **PASS** | 0 mismatches across 1,130 prompts, 131,077 decodes, 10 chat cases (`runtime-5d3`). |
| Architecture admission | **PASS** | **PASS** | **PASS** | `org.rif.dhir_moe` rev 1 (`12` experts, `top-2`, `norm_topk_prob=true`). Gap: only 1 MoE family qualified so far! |
| Numerical reference coverage | **PASS** | **PASS** | **PASS** | 100.0% router agreement (`448/448`, `448/448`, `896/896`), `max_abs <= 4.15e-5` SIMD, 47 layer + 88–100 expert captures (`runtime-5d3`). Gap: corpus-wide routing/NLL quality evaluation needed. |
| Scalar execution | **PASS** | **PASS** | **PASS** | All 3 variants passed (`max_abs <= 1.02e-4`, 4/4 greedy). |
| SIMD execution | **PASS** | **PASS** | **PASS** | `ExactFp32Simd` 4T passed across all 3 variants (`max_abs <= 4.15e-5`). |
| Thread determinism | **PARTIAL** | **PARTIAL** | **PASS** | `Q4_K_M` verified `1T/2T/4T/8T` bit-exact (`0.0`); `Q8_0`/`BF16` verified at 4T vs scalar. |
| Cached and uncached execution | **PASS** | **PASS** | **PASS** | All 3 variants verified (`max_abs <= 2.1e-5`, 100% top-1). |
| Long-context execution | **BLOCKED/NOT TESTED** | **BLOCKED/NOT TESTED** | **PARTIAL** | `Q4_K_M` qualified `32..2,048` tok (`runtime-5d3`); `4,096` tok feasible on `Q4_K_M` (`560 MiB` KV); `Q8_0`/`BF16` long context limited by HDD snapshot speed (`C:` NVMe only ~6.6 GiB free). |
| Resident execution | **BLOCKED** | **BLOCKED** | **BLOCKED** | All 3 exceed available physical RAM on 7.84 GiB host (`3.88 / 5.04 / 9.49 GiB` > `~3.1 GiB` free). Requires >= 16 GiB RAM host. |
| Streaming execution | **PASS** | **PASS** | **PASS** | Exact `1/6` (`16.67%`) expert bytes read verified on all 3 variants (`runtime-5d3`). |
| Hybrid execution | **PASS** | **PASS** | **PASS** | `ExpertAware` qualified `256 MiB..2 GiB` on `Q4_K_M`, `1.5 GiB` on `Q8_0`/`BF16`. Gap: expert-cache hit rate (100% in 1 workload at 2 GiB) not yet stress-tested across diverse prompts/routing distributions! |
| Mapped execution | **BLOCKED** | **BLOCKED** | **BLOCKED** | Excluded pending Phase 5D.4.13 safety approval of `weights/src/snapshot.rs`. |
| Quantized execution | **NOT APPLICABLE** | **PASS** | **PASS** | `Q8_0`, `Q4_K`, `Q6_K` verified. |
| Memory stability | **PARTIAL** | **PARTIAL** | **PARTIAL** | Single-run accounting verified; sustained repeated-request stability (10–25 sequential requests) not yet executed on MoE. |
| Fault recovery | **PARTIAL** | **PARTIAL** | **PASS** | Synthetic mid-MoE fault rollback + real `Q4_K_M` rollback/budget rejection verified; expand stage-by-stage injection in 5D.4. |

---

## 3. Classification of Gaps: Code Changes vs. Qualification vs. Hardware

### A. Gaps Requiring Code Changes in Runtime 5D.4
1. **Generic architecture profile hardening (Phase 5D.4.2)**: Factor reusable capability descriptors (attention bias mode, Q/K norm mode, routing mode, MoE topology) into an explicit capability matrix in `engine-models` / `engine-format`, with clean fail-closed admission errors and zero silent Llama fallback.
2. **Additional dense architecture profile (`org.rif.qwen2` rev 1, Phase 5D.4.3 & 5D.4.7)**: Add Q/K/V projection biases (`AttentionBiasMode::QkvOnly`) through existing `Backend::linear` / `linear_grouped` + `ExecutionPlan` + `DecoderModel`, preserving bias-free execution untouched; add Safetensors (`qwen2`) and GGUF (`qwen2`, split-half NEOX RoPE, F32 Q/K/V biases) adapters.
3. **Additional sparse MoE architecture profile (`org.rif.olmoe` rev 1, Phase 5D.4.4 & 5D.4.7)**: Add full-projection Q/K RMSNorm before head reshape (`QkNormKind::FullProjectionRmsBeforeRope`, shapes `[q_width]` / `[kv_width]`), qualify `normalize_topk_weights = false` and `64` experts / `top-8` routing; add Safetensors (`olmoe`) and GGUF (`olmoe`, split-half NEOX RoPE, lossless rank-3 stacked expert slicing) adapters.
4. **Cross-architecture native tokenizer extensions (Phase 5D.4.8)**:
   - Implement pure-Rust (`#![forbid(unsafe_code)]`, zero external deps) Unicode **NFC** normalization for HF `normalizer: {"type": "NFC"}` (required by both `Qwen2.5` and `OLMoE`).
   - Support padded model embedding vocabularies (`tokenizer_vocab_size <= model_vocab_size`, contiguous `0..tokenizer_vocab_size` without holes, trailing unused slots bounded cleanly) required by both `Qwen2.5` (`151,665 <= 151,936`) and `OLMoE` (`50,281 <= 50,304`).
   - Handle `generation_config.json` superset `eos_token_id` lists (e.g., `Qwen2.5`: `config` `151645` ⊂ `generation_config` `[151645, 151643]`) and `OLMoE` SFT `pad_token` override (`<pad>` ID `50280` vs base config `pad_token_id = 1`) without relaxing genuine special-token conflict checks.
   - Add GGUF `tokenizer.ggml.pre` profiles `"qwen2"` and `"olmo"` in `tokenizer/src/ggtk.rs`.
5. **Memory-mapping safety review & explicit isolation (Phase 5D.4.13)**: Audit `weights/src/snapshot.rs` thoroughly on Windows and Linux. Because maintainer approval of the unsafe boundary cannot be self-granted automatically, document the complete safety invariant and residual OS/media-failure risks in `mapped-storage-safety-review.md` and gate/isolate `Mapped` mode cleanly as experimental / unapproved pending explicit maintainer sign-off (while keeping `Resident`, `Streaming`, and `Hybrid` 100% functional).
6. **Hardening & conformance suites (Phases 5D.4.20–5D.4.21 & Sec 37)**: Add all six conformance suites (`architecture_compatibility.rs`, `runtime_cross_architecture.rs`, `runtime_moe_profiles.rs`, `runtime_residency_stress.rs`, `runtime_long_context.rs`, `runtime_failure_recovery.rs`) plus malformed parser/source fuzz-style tests and deterministic fault injection across every execution stage.

### B. Gaps Requiring Additional Qualification Runs on Current Hardware (Feasible Now!)
1. **End-to-end real-model qualification of `Qwen2.5-0.5B-Instruct`** (BF16 Safetensors 988 MB, Q8_0 GGUF 676 MB, Q4_K_M GGUF 491 MB) — **100% resident feasible on this host**, including **long-context scaling up to 8,192 and 16,384 tokens** (`24 KiB/tok` KV = `192–384 MiB`), independent NumPy FP32 reference parity, tokenizer parity, and 100-request sustained stability!
2. **End-to-end real-model qualification of `OLMoE-1B-7B-0125-Instruct`** (official Q4_K_M GGUF 4.21 GB; plus Safetensors / Q8_0 if storage/time permits) — validates **64 experts / top-8 routing**, `norm_topk_prob = false`, full-projection Q/K RMSNorm, independent NumPy FP32 reference & 16-layer router parity, selective `8/64 = 12.5%` sparse streaming, and expert-aware caching!
3. **Expert-cache diversity stress qualification (Phase 5D.4.12)** across diverse prompts (English, Indic/multilingual, code, math, repeated, changing, imbalanced, all-experts-active) on BOTH `Dhir-5B-A1.7B` (12E/top-2) and `OLMoE-1B-7B` (64E/top-8), comparing all 5 residency/cache policies with reconcilable hit-rate & byte-read accounting.
4. **Long-context expansion (Phase 5D.4.15)**: `SmolLM2-135M Q4_K_M` through `8,192` tok, `Qwen2.5-0.5B` BF16 & Q4_K_M through `8,192`–`16,384` tok, `Dhir-5B Q4_K_M` through `4,096` tok.
5. **Sustained repeated-request stability (Phase 5D.4.17)**: `100` sequential requests on `SmolLM2-135M` / `Qwen2.5-0.5B`, `25` on `Dhir-2B Q4_K_M`, `10` on `Dhir-5B Q4_K_M` / `OLMoE Q4_K_M` / `Dhir-2B BF16`.
6. **Expanded corpus model-quality evaluation (Phase 5D.4.19)**: Multi-category fixed corpus (prose, instructions, multilingual, math, science, code, JSON, long-context retrieval) measuring teacher-forced next-token agreement, NLL, perplexity, top-k agreement, greedy consistency, and MoE routing agreement.
7. **Reproducible Runtime 5E CPU bottleneck baseline (Phases 5D.4.24–5D.4.25)**: Detailed profiling of static grouped-projection decode imbalance, per-encoding quantized kernel shares (`Q4_K`, `Q5_0`, `Q6_K`, `Q8_0`, remaining 6 encodings), and MoE compute-vs-storage sub-stage breakdown across all 5 architectures (dense + sparse) + full regression verification of all 11 prior qualified checkpoints.

### C. Gaps Blocked Strictly by Host Hardware / External Environment (Documented Transparently)
1. **Resident execution of `Dhir-2B BF16` (3.78 GiB), `Dhir-5B` Q4_K_M / Q8_0 / BF16 (3.12 / 5.04 / 9.49 GiB), and `OLMoE-1B-7B` Q4_K_M / Q8_0 / BF16 (3.92 / 6.85 / 12.89 GiB)**: Exceed available physical RAM on the 7.84 GiB host; qualified via bounded streaming & hybrid residency instead. Requires a 16–32 GiB RAM host for resident qualification.
2. **NVMe-backed streaming benchmarks for >4.5 GiB snapshots (`Dhir-5B Q8_0`/`BF16`, `OLMoE Q8_0`/`BF16`)**: `C:` NVMe has only ~6.6 GiB free; >4.5 GiB snapshots must reside on `D:` SATA HDD (`~71 MB/s` seq read), separating storage-bound throughput from compute throughput.
3. **Native bare-metal Linux x64 performance & physical ARM64/NEON execution**: Only Windows x64 MSVC (native) and Debian WSL1 (build/clippy/test verification) are present on this host; native Linux perf and ARM64 hardware execution remain explicitly `BLOCKED: hardware unavailable`.
4. **Mapped residency qualification (Phase 5D.4.14)**: Remains `BLOCKED: pending maintainer safety approval` unless explicitly approved after review of `mapped-storage-safety-review.md`.
