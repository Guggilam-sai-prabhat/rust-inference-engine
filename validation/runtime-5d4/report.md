# Runtime Milestone 5D.4 Qualification Report — Cross-Architecture Qualification and CPU Runtime Hardening

## 1. Executive Summary

Runtime Milestone 5D.4 broadens the native Rust LLM inference engine's verified architecture coverage from three families (`Llama`, `Dhir`, `DhirMoE`) to **five independent open-weight model families** by admitting, implementing, and independently qualifying **`org.rif.qwen2` rev 1** (dense with Q/K/V biases, Unicode NFC ByteLevel BPE, padded vocabulary) and **`org.rif.olmoe` rev 1** (sparse 64-expert top-8 MoE with full-projection Q/K RMSNorm and unnormalized top-k routing) inside the unchanged **RIF 1.1** container format — with zero external runtime dependencies, zero new `unsafe` code, and zero changes to golden fixtures or `Cargo.lock`.

In parallel, Runtime 5D.4 hardens the CPU runtime across deterministic fault injection, untrusted parser fuzzing, long-context scaling (up to **16,384** populated tokens), repeated-request memory stability (up to **100** sequential requests), diverse expert-cache stress testing, mandatory Linux + Windows memory-mapping safety auditing, and comprehensive pre-Runtime 5E bottleneck profiling. Qualification caught and fixed **two subtle runtime hardening defects**:
1. **`models/src/residency/manager.rs`**: `cancel_pending_prefetch()` could return before active background prefetch workers dropped `InFlightReservation`, transiently leaving `in_flight_reserved_bytes > 0` right after an injected error. Fixed by dropping `InFlightReservation` before `PrefetchWaiter::complete()` and draining active waiters synchronously inside `cancel_pending_prefetch()`.
2. **`backend-cpu/src/dispatch.rs`**: `quant_matmul_prepacked` diverted `ms == 1` remainder strips of multi-token wide-vocabulary `matmul` (`V = 151,936`, `m = 7`, `m_strip = 3` → strips `3, 3, 1`) onto `quant_matvec`, creating a `5.2e-6` (`1–2` ULP) 1T-vs-4T mismatch on token row `6`. Removing that inner shortcut (while keeping true `m == 1` decode on `matvec_parallel`) restored `100%` (`0.0` diff) bit-exact `1T`/`2T`/`4T`/`8T` determinism across all dense and packed encodings.

**Runtime 5E Readiness Verdict:** **READY TO BEGIN RUNTIME 5E** (14 of 15 readiness gates `PASS`, Gate 12 `Mapped` safety review completed & explicitly recorded as `PENDING MAINTAINER APPROVAL` with default CLI execution isolated behind `--allow-experimental-mapped` per Gate 13).

---

## 2. Qualification Host & Pinned Artifacts

- **Host (`results/hardware.json`)**: `Intel Core i5-10300H` (x86-64, 4 physical cores / 8 logical threads, runtime-detected `AVX2 + FMA + F16C`, `7.84 GiB` usable RAM), `D:` 7200 RPM SATA HDD (used for multi-GB models & `--snapshot-dir` since `C:` NVMe had only `~6.6 GiB` free), Windows x64 MSVC `rustc 1.100.1` + Debian WSL x64 GNU workspace test verification (no native Linux performance claimed from WSL; no ARM runtime qualification claimed from compilation).
- **Newly qualified checkpoints (`model-manifest.json`, `architecture-selection.md`)**:
  - `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae557604adf67be50417f59c2c2f167def9a775` (`BF16` Safetensors, `999.6 MB`, Apache-2.0)
  - `Qwen/Qwen2.5-0.5B-Instruct-GGUF` @ `9217f5db79a29953eb74d5343926648285ec7e67` (`Q8_0` `675.7 MB`, `Q4_K_M` `491.4 MB` exercising `Q5_0`/`Q6_K`/`Q8_0`/`Q4_K`, Apache-2.0)
  - `allenai/OLMoE-1B-7B-0125-Instruct-GGUF` @ `2ac1d27317927518c9ef7bd99f91f3f1e4ee288d` (`Q4_K_M` `4,213.5 MB`, `16` layers × `64` experts × `top-8`, unnormalized top-k, full-projection Q/K RMSNorm, Apache-2.0) + official HF metadata @ `b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e`

---

## 3. Conversion, Exact Payload Verification & Native Tokenizer Parity

### 3.1 Conversion & Verification (`results/conversion.json`, `results/tensor_verification.json`)

| Architecture | Encoding | Source Format | Source Bytes | RIF 1.1 Bytes | RIF SHA-256 (prefix) | Conv Time | Exact Verification |
|---|---|---|---:|---:|---|---:|---|
| `org.rif.qwen2` rev 1 | `BF16` | Safetensors | `999,605,187` | `999,600,886` | `f6369e18968d3dea` | `158.6 s` | **PASS** (`290→291` tensors, tied `output.weight` alias) |
| `org.rif.qwen2` rev 1 | `Q8_0` | GGUF v3 | `675,710,816` | `675,738,638` | `1ae894786017ac2b` | `170.5 s` | **PASS** (`291→291` tensors, untied, split-half identity) |
| `org.rif.qwen2` rev 1 | `Q4_K_M` | GGUF v3 | `491,400,032` | `491,427,854` | `085baca8318084bb` | `16.8 s` | **PASS** (`291→291` tensors, `Q5_0`/`Q6_K`/`Q8_0`/`Q4_K`) |
| `org.rif.olmoe` rev 1 | `Q4_K_M` | GGUF v3 | `4,213,512,192` | `4,214,075,947` | `d170cb6e00f8ffbd` | `378.3 s` | **PASS** (`195→3,219` tensors; `48` stacked → `3,072` slices) |

**Qwen2.5 GGUF vs Safetensors Q/K Layout Audit**: Official `Qwen2.5-0.5B-Instruct-GGUF` applies SmoothQuant/AWQ channel rescaling to `input_layernorm` and Q/K/V weights (`q_proj.bias` and `k_proj.bias` remain bit-identical `mae = 0.0, cos = 1.000000`). Undoing the smoothing factor `s = ln_gg / ln_st` confirms identity (split-half) row order with **`q_proj cos = 0.999906`** and **`k_proj cos = 0.999945`** (vs `-0.0368` / `+0.0467` under Llama interleaved permutation).

### 3.2 Native Tokenizer Qualification (`results/tokenizer.json`)

Implemented a zero-dependency `#![forbid(unsafe_code)]` Unicode 15.0 NFC normalizer (`tokenizer/src/nfc.rs`, verified `0` mismatches across all `1,112,064` Unicode scalars against `tokenizers==0.21.4`), Qwen2 regex pre-tokenizer, profile-gated padded vocabularies (`Qwen2V1`: `151,936`, `OlmoeV1`: `50,304`), and GGTK `pre = "qwen2"` / `"olmo"` profiles. Across 29 multilingual/NFC/Indic/CJK/emoji/code/JSON/CRLF/special-token prompts and 3 multi-turn chat templates against `tokenizers==0.21.4` and `jinja2==3.1.4`:

| Artifact | Profile | Encode Parity | Decode Parity | UTF-8 Stream Parity | Chat Render & IDs |
|---|---|---:|---:|---:|---:|
| `Qwen2.5-0.5B BF16` | `HFAS` (`HuggingFaceBpe`) | **29/29 (100%)** | **29/29 (100%)** | **29/29 (100%)** | **3/3 (100%)** |
| `Qwen2.5-0.5B Q8_0` | `GGTK` (`pre="qwen2"`) | **29/29 (100%)** | **29/29 (100%)** | **29/29 (100%)** | **3/3 (100%)** |
| `Qwen2.5-0.5B Q4_K_M` | `GGTK` (`pre="qwen2"`) | **29/29 (100%)** | **29/29 (100%)** | **29/29 (100%)** | **3/3 (100%)** |
| `OLMoE-1B-7B Q4_K_M` | `GGTK` (`pre="olmo"`) | **29/29 (100%)** | **29/29 (100%)** | **29/29 (100%)** | **3/3 (100%)** |

---

## 4. Independent Numerical Correctness & MoE Routing Parity

All comparisons below are computed against independent pure-NumPy FP32 references (`reference/qwen2_numpy_ref.py`, `reference/olmoe_numpy_ref.py`) reading the original source weights directly without reusing any Rust engine code. Original dense-weight runtime correctness, packed-weight runtime correctness, and quantization quality are kept strictly separate.

### 4.1 Full-Vocabulary Runtime Correctness (`results/dense_correctness.json`, `results/moe_correctness.json`, `results/layerwise_parity.json`)

| Model | Comparison Kind | Mode | Max Logit Abs Error | MAE | Cosine Sim | Top-1 / Top-5 Order | 4-Step Greedy Parity | 1T vs 4T Bit-Exact | Cached vs Uncached |
|---|---|---|---:|---:|---:|---|---|---|---|
| `Qwen2.5-0.5B BF16` | Original dense runtime | Scalar | `8.53e-4` | `3.20e-5` | `0.99999999988` | **EXACT** (`5/5`) | **EXACT** `[47490,374,279,5344]` | — | — |
| `Qwen2.5-0.5B BF16` | Original dense runtime | SIMD 4T | `1.34e-4` | `8.04e-6` | `0.999999999995` | **EXACT** (`5/5`) | **EXACT** `[47490,374,279,5344]` | **TRUE (`0.0`)** | `5.77e-5` |
| `Qwen2.5-0.5B Q8_0` | Packed-weight runtime | Scalar | `2.60e-4` | `1.49e-5` | `0.99999999998` | **EXACT** (`5/5`) | — | — | — |
| `Qwen2.5-0.5B Q8_0` | Packed-weight runtime | SIMD 4T | `1.10e-4` | `6.67e-6` | `0.999999999996` | **EXACT** (`5/5`) | — | **TRUE (`0.0`)** | `6.29e-5` |
| `Qwen2.5-0.5B Q4_K_M` | Packed-weight runtime | Scalar | `4.97e-4` | `2.37e-5` | `0.99999999994` | **EXACT** (`5/5`) | **EXACT** `[47490,374,279,5344]` | — | — |
| `Qwen2.5-0.5B Q4_K_M` | Packed-weight runtime | SIMD 4T | `1.56e-4` | `8.44e-6` | `0.999999999994` | **EXACT** (`5/5`) | **EXACT** `[47490,374,279,5344]` | **TRUE (`0.0`)** | `9.25e-5` |
| `OLMoE-1B-7B Q4_K_M` | Packed-weight runtime | Scalar | `3.91e-5` | `4.34e-6` | `0.9999999999990` | **EXACT** (`5/5`) | — | — | — |
| `OLMoE-1B-7B Q4_K_M` | Packed-weight runtime | SIMD 4T | `1.43e-5` | `1.41e-6` | `0.9999999999999` | **EXACT** (`5/5`) | Native `[187,187,48062,414]` | **TRUE (`0.0`)** | `9.06e-6` |

- **OLMoE grouped prefill vs per-token reference**: `max_abs = 7.99e-6`, `cos = 0.99999999999994`, exact top-5 order.
- **Layerwise parity (`results/layerwise_parity.json`)**: Verified across embedding, layers `0` / middle / final, and `final_norm` for `Qwen2.5 BF16`, `Qwen2.5 Q4_K_M`, and `OLMoE Q4_K_M` (including `query_norm`, `key_norm`, `router_logits`, and `moe_output`: all `cos >= 0.99999999999`).
- **Quantization quality (separate from runtime correctness)**: On the prompt logits, `Qwen2.5 Q8_0 vs BF16` has `cos = 0.9950`, top-1 exact, `4/5` top-5 overlap; `Q4_K_M vs BF16` has `cos = 0.9853`, top-1 exact, `4/5` top-5 overlap.

### 4.2 MoE Routing Correctness (`results/routing_correctness.json`)

| Model | Router Configuration | Decisions | Ordered & Set Agreement | Max Routing Weight Error | Min Top-k Margin |
|---|---|---:|---:|---:|---:|
| `OLMoE-1B-7B Q4_K_M` (Scalar vs NumPy Ref) | Softmax→Top-8 of 64, unnormalized | `112` (`7×16`) | **100.0% (`112/112`)** | `2.92e-6` | `4.81e-6` |
| `OLMoE-1B-7B Q4_K_M` (SIMD 4T vs NumPy Ref) | Softmax→Top-8 of 64, unnormalized | `112` (`7×16`) | **100.0% (`112/112`)** | `3.58e-7` | `4.81e-6` |
| `Dhir-5B-A1.7B Q4_K_M` (Scalar vs SIMD 4T) | Softmax→Top-2 of 12, normalized | `224` (`8×28`) | **100.0% (`224/224`)** | `1.94e-6` | — |

---

## 5. Residency Budgets, Expert Cache Robustness & Memory-Mapping Safety

### 5.1 Residency Budget Scaling (`results/residency_correctness.json`)

All 17 residency runs (`128 MiB`–`2 GiB`) across `Qwen2.5 Q4_K_M`, `Qwen2.5 BF16`, `OLMoE-1B-7B Q4_K_M`, and `Dhir-5B MoE Q4_K_M` produced **100% identical generated tokens** across policies, respected every configured budget (`peak_explicitly_resident_bytes <= configured_budget_bytes`), and released all leases/reservations cleanly (`active_leased_bytes == 0`, `in_flight_reserved_bytes == 0`):
- `Qwen2.5-0.5B Q4_K_M`: `resident` (`485.5 MB` / `500.5 MiB` RSS, `23.88 tok/s`) down to `streaming 128 MiB` (`44.4 MB` managed / `90.2 MiB` RSS, `3.30 tok/s`).
- `Qwen2.5-0.5B BF16`: `resident` (`988.1 MB` / `980.7 MiB` RSS, `13.11 tok/s`) down to `streaming 256 MiB` (`268.4 MB` managed / `294.5 MiB` RSS, `1.28 tok/s`).
- `OLMoE-1B-7B Q4_K_M` (`4.21 GB`): `streaming 256 MiB` (`84.5 MB` managed / `114.9 MiB` RSS) up to `hybrid 2 GiB expert-aware` (`2,147.4 MB` managed / `2,085.8 MiB` RSS, `57.8%` expert hit rate, `124.5 MiB/tok` expert reads vs `487.6 MiB/tok` streaming).
- `Dhir-5B MoE Q4_K_M` (`3.36 GB`): `streaming 256 MiB` (`51.0 MB` managed / `91.6 MiB` RSS) up to `hybrid 2 GiB expert-aware` (`2,075.3 MiB` RSS, `8.55 tok/s`).

### 5.2 Expert Cache Diversity (`results/expert_cache_diversity.json`)

Tested 5 policies (`streaming_sync`, `streaming_prefetch`, `hybrid_pinned`, `hybrid_lru`, `hybrid_expert_aware`) across 8 diverse prompt categories (repeated, unrelated topic shift, multilingual, source code, math, long-form, short chat) with 100% mathematically reconciled hit/miss/acquisition counts:

| Model (`2 GiB` hybrid vs `512 MiB` stream) | Policy | Expert Hit Rate | Byte Hit Rate | Expert Evictions | Total User-Space Reads | Expert Reads/Dec Tok | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| `Dhir-5B MoE Q4_K_M` (`E=12, k=2`) | `streaming_sync` | `0.0%` | `0.0%` | `17,805` | `112.93 GB` | `381.4 MiB` | `324.6 MiB` |
| `Dhir-5B MoE Q4_K_M` | `hybrid_pinned` | `48.51%` | `48.17%` | `9,168` | `21.98 GB` | `202.9 MiB` | `2,066.0 MiB` |
| `Dhir-5B MoE Q4_K_M` | `hybrid_lru` | `94.08%` | `94.08%` | `476` | `3.55 GB` | `3.46 MiB` | `2,112.0 MiB` |
| `Dhir-5B MoE Q4_K_M` | `hybrid_expert_aware` | **`94.08%`** (`65.8%` code prefill; `100%` repeat) | **`94.08%`** | `476` | **`2.51 GB`** (`-29.3%` vs LRU) | **`3.46 MiB`** | `2,111.8 MiB` |
| `OLMoE-1B-7B Q4_K_M` (`E=64, k=8`, `3.79 GiB` exp) | `streaming_sync` | `0.0%` | `0.0%` | `47,691` | `83.88 GB` | `465.0 MiB` | `231.9 MiB` |
| `OLMoE-1B-7B Q4_K_M` | `hybrid_pinned` | `47.30%` | `47.11%` | `25,131` | `32.03 GB` | `248.1 MiB` | `2,080.0 MiB` |
| `OLMoE-1B-7B Q4_K_M` | `hybrid_lru` | `56.78%` | `56.78%` | `19,197` | `27.79 GB` | `120.0 MiB` | `2,109.3 MiB` |
| `OLMoE-1B-7B Q4_K_M` | `hybrid_expert_aware` | **`56.78%`** (`64.1%–88.5%` dec) | **`56.78%`** | `19,135` | **`26.19 GB`** (`-68.8%` vs stream) | **`120.0 MiB`** | `2,107.0 MiB` |

This confirms empirically why the single-workload `100%` hit rate from 5D.3 is **not** a general guarantee: under topic shifts (`source_code` prefill) or wide expert pools (`OLMoE` `64E/top-8`, `40.6–54.3` active experts/layer), hit rates naturally reflect the ratio of cache headroom to active expert working set.

### 5.3 Memory-Mapping Safety Review (`mapped-storage-safety-review.md`, `results/mapped_qualification.json`)

Completed a mandatory Linux + Windows audit of `weights/src/snapshot.rs` and the actual vendored `tempfile-3.27.0` and `memmap2-0.9.12` crate sources:
- Documented a critical Windows implementation detail: `memmap2-0.9.12/src/windows.rs:195-210` calls `DuplicateHandle(DUPLICATE_SAME_ACCESS)` and retains an unexposed duplicated handle inside `MmapInner` until `Drop`, keeping `FILE_FLAG_DELETE_ON_CLOSE` armed while `.no_probe_handle()` enforces `PAGE_READONLY`/`FILE_MAP_READ` (inaccurate doc comment in `weights/src/snapshot.rs` corrected).
- **Approval status**: **`PENDING MAINTAINER APPROVAL`** (not self-approved).
- **CLI isolation**: `engine generate --weight-residency mapped` fails closed unless `--allow-experimental-mapped` is explicitly passed (`mapped_cli_experimental_gate_enforced = true`), and Phase 5D.4.14 mapped qualification is explicitly marked **`BLOCKED`**.

---

## 6. Long-Context Scaling, CLI Generation, Quality & Sustained Stability

### 6.1 Long-Context Scaling (`results/context_scaling.json`)

| Model | Residency | Max Qualified Context | Logical KV Formula | Allocated KV | Prefill tok/s | Decode tok/s | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-0.5B Q4_K_M` | `resident` | **`16,384`** (`kv_seq=16,383`) | `384.0 MiB` | `384.0 MiB` | `39.94` | `4.25` | `2,023.0 MiB` |
| `Qwen2.5-0.5B BF16` | `hybrid 768 MiB` | **`8,192`** (`kv_seq=8,195`) | `192.1 MiB` | `192.1 MiB` | `70.15` | `3.56` | `1,690.4 MiB` |
| `SmolLM2-135M Q4_K_M` | `resident` | **`8,192`** (`kv_seq=8,191`, model limit) | `360.0 MiB` | `360.0 MiB` | `109.55` | `26.63` | `801.3 MiB` |
| `Dhir-5B MoE Q4_K_M` | `hybrid 1.5 GiB` | **`4,096`** (`kv_seq=4,099`) | `560.4 MiB` | `560.5 MiB` | `26.43` | `0.54` | `2,148.3 MiB` |
| `OLMoE-1B-7B Q4_K_M` | `hybrid 1.5 GiB` | **`2,048`** (`kv_seq=2,055`) | `513.8 MiB` | `514.0 MiB` | `28.84` | `0.29` | `2,230.0 MiB` |

Activation `CpuBufferPool` remained strictly bounded (`<= 16 MiB`) across every context length up to `16,384` tokens.

### 6.2 End-to-End CLI Generation & 8-Category Quality Corpus (`results/generation.json`, `results/model_quality.json`)

- **CLI generation**: All 11 raw/chat/system/greedy/seeded-stochastic/streaming/`--no-stream`/EOS/`--max-context` cases produced coherent, deterministic outputs on Qwen2.5 (`BF16`/`Q8_0`/`Q4_K_M`) and OLMoE (`Q4_K_M`) with `stream_vs_nostream_exact = true` and `repeat_deterministic = true`.
- **8-category quality corpus** (general text, instruction, multilingual, math, science, source code, JSON, long-context retrieval):
  - `Qwen2.5-0.5B`: `BF16` PPL `5.961` (`top1 = 67.4%`, `top5 = 81.8%`) vs `Q8_0` PPL `5.939` (`92.6%` teacher top-1 agreement) vs `Q4_K_M` PPL `6.080` (`ΔPPL = +0.119`, `89.2%` teacher top-1 agreement).
  - `OLMoE-1B-7B Q4_K_M`: PPL `5.999` (`top1 = 67.1%`, `top5 = 83.1%`).
  - `Dhir-5B MoE`: `Q8_0` PPL `12.597` vs `Q4_K_M` PPL `12.966` (`ΔPPL = +0.369`, `92.6%` teacher top-1 agreement, **`94.31%`** corpus-wide MoE routing agreement).
  - `SmolLM2-135M`: `F16` PPL `7.941` vs `Q4_K_M` PPL `8.037` (`ΔPPL = +0.096`, `90.2%` teacher top-1 agreement).

### 6.3 Sustained Stability & Fault Recovery (`results/memory_stability.json`, `results/failure_injection.json`, `results/parser_robustness.json`)

- **Sustained sequential requests**: `100` reqs (`SmolLM2-135M Q4_K_M`, `Qwen2.5-0.5B Q4_K_M`), `25` reqs (`Qwen2.5-0.5B BF16`, `Dhir-2B Q4_K_M`), and `10` reqs (`Dhir-5B MoE Q4_K_M`, `OLMoE-1B-7B Q4_K_M`) all verified `repeat_prompt_bit_exact = true`, `sequence_isolation_exact = true`, `tight_kv_budget_rejected_cleanly = true`, `max_active_leased_after_req = 0`, `max_in_flight_after_req = 0`, constant `kv_allocated_bytes`, constant `rope_table_bytes`, and bounded `buffer_pool_peak_bytes <= 5.26 MiB`.
- **Fault injection & parser robustness**: All 16 new conformance tests across 6 suites (`architecture_compatibility`, `runtime_cross_architecture`, `runtime_moe_profiles`, `runtime_residency_stress`, `runtime_long_context`, `runtime_failure_recovery`) pass, covering 14 deterministic stage-failure injection boundaries, fatal corruption invalidation, and 128 bounded parser-fuzz mutations.

---

## 7. Final Pre-5E CPU Performance Baselines, Regressions & Bottleneck Analysis

### 7.1 Final CPU Performance Baseline (`results/performance.json`, 4T SIMD unless noted)

| Model | Workload | Policy | Prefill tok/s | Decode tok/s | Warm TTFT | ITL | Peak RSS |
|---|---|---|---:|---:|---:|---:|---:|
| `SmolLM2-135M F16` | A (`34p+16g`) | `resident` | `480.43` | `47.35` | `74.2 ms` | `21.12 ms` | `274.1 MiB` |
| `SmolLM2-135M Q8_0` | A (`34p+16g`) | `resident` | `541.67` | `92.64` | `62.9 ms` | `10.79 ms` | `153.7 MiB` |
| `SmolLM2-135M Q4_K_M` | A (`34p+16g`) | `resident` | `498.61` | `88.04` | `68.3 ms` | `11.36 ms` | `116.0 MiB` |
| `SmolLM2-135M Q6_K` | A (`34p+16g`) | `resident` | `524.70`* | `86.82`* | `80.5 ms` | `11.52 ms`* | `147.4 MiB` |
| `SmolLM2-1.7B Q4_K_M` | A (`34p+16g`) | `resident` | `37.89` | `7.99` | `898.8 ms` | `125.14 ms` | `1,048.0 MiB` |
| `Dhir-2B Q4_K_M` | A (`34p+16g`) | `resident` | `34.94` | `6.99` | `974.2 ms` | `142.98 ms` | `1,271.9 MiB` |
| `Dhir-2B Q8_0` | A (`34p+16g`) | `resident` | `34.83` | `5.58` | `987.0 ms` | `179.12 ms` | `2,108.2 MiB` |
| `Dhir-2B BF16` | A (`34p+8g`) | `hybrid 1 GiB` (HDD) | `1.23` | `0.03` | `27,727 ms` | `29,808 ms` | `1,042.1 MiB` |
| `Qwen2.5-0.5B BF16` (Scalar 1T) | A (`34p+16g`) | `resident` | `2.83` | `2.07` | `12,101 ms` | `483.22 ms` | `977.4 MiB` |
| `Qwen2.5-0.5B BF16` (SIMD 4T) | A (`34p+16g`) | `resident` | `178.74` | `13.41` | `190.5 ms` | `74.55 ms` | `980.9 MiB` |
| `Qwen2.5-0.5B Q8_0` | A (`34p+16g`) | `resident` | `158.05` | `24.09` | `215.4 ms` | `41.52 ms` | `676.1 MiB` |
| `Qwen2.5-0.5B Q4_K_M` | A (`34p+16g`) | `resident` | `167.75` | `25.00` | `203.0 ms` | `40.00 ms` | `499.9 MiB` |
| `Qwen2.5-0.5B Q4_K_M` | B (`128p+64g`) | `resident` | `171.22` | `24.09` | `747.9 ms` | `41.51 ms` | `513.6 MiB` |
| `Dhir-5B MoE Q4_K_M` | A (`34p+16g`) | `hybrid 2 GiB` (`100%` hit) | `46.85` | `8.45` | `726.1 ms` | `118.31 ms` | `2,072.4 MiB` |
| `Dhir-5B MoE Q4_K_M` | B (`128p+64g`) | `hybrid 2 GiB` (`97%` hit) | `19.13` | `3.71` | `6,710 ms` | `269.87 ms` | `2,126.0 MiB` |
| `Dhir-5B MoE Q8_0` | A (`34p+16g`) | `hybrid 2 GiB` (`70.7%` hit, HDD) | `1.74` | `0.60` | `19,561 ms` | `1,655 ms` | `2,091.9 MiB` |
| `Dhir-5B MoE BF16` | A (`34p+16g`) | `streaming 1.5 GiB` (HDD) | `0.73` | `0.04` | `46,977 ms` | `24,079 ms` | `1,342.7 MiB` |
| `OLMoE-1B-7B Q4_K_M` | A (`34p+16g`) | `hybrid 2 GiB` (`57.8%` hit, HDD) | `1.13` | `0.53` | `30,183 ms` | `1,886 ms` | `2,087.8 MiB` |
| `OLMoE-1B-7B Q4_K_M` | B (`128p+64g`) | `hybrid 2 GiB` (`70.0%` hit, HDD) | `4.16` | `0.55` | `30,772 ms` | `1,824 ms` | `2,125.4 MiB` |
| `OLMoE-1B-7B Q4_K_M` (Scalar 1T) | A (`34p+8g`) | `hybrid 2 GiB` (`46.9%` hit, HDD) | `0.44` | `0.22` | `77,428 ms` | `4,567 ms` | `2,084.4 MiB` |

*\*`SmolLM2-135M Q6_K`: fresh uncontended 5-rep diagnostic recheck (`[89.0, 86.4, 86.8, 79.2, 87.4]`, median `86.82 tok/s` vs `86.10` 5D.2.1 baseline and `90.31` 5D.3 single-session; prefill `524.70 tok/s`, `+29.3%`), confirming the `74.00 tok/s` in-batch sample was transient laptop thermal variance.*

### 7.2 Prior-Checkpoint Regression Audit (`results/dense_regressions.json`, `results/moe_regressions.json`)

- **11/11 prior checkpoints**: `rif_sha256` matches 5D.3 verbatim, `engine validate` passes, and `100%` of greedy generated token sequences are bit-identical.
- **Resident performance deltas vs 5D.3**: `SmolLM2-135M F16` `+2.45%` dec / `+15.45%` pre; `Q8_0` `+17.96%` / `+24.18%`; `Q4_K_M` `+19.98%` / `+18.03%`; `SmolLM2-1.7B Q4_K_M` `+20.65%` / `+8.86%`; `Dhir-2B Q4_K_M` `+20.61%` / `+6.21%`; `Dhir-2B Q8_0` `+0.85%` / `+3.97%`; `Dhir-5B MoE Q4_K_M` (`2 GiB` hybrid) `+13.1%` dec (`8.45 vs 7.47`) / `+18.9%` pre (`46.85 vs 39.40`). Zero repeatable regressions beyond the 3% threshold.

### 7.3 Runtime 5E Bottleneck Evidence (`results/runtime_5e_baseline.json`)

1. **Packed `ExactFp32Simd` `matvec` compute bottleneck**: `1x1536 * 1536x1536` 4T `matvec` reaches `33.63 GB/s` (`BF16`) and `12.77 GB/s` (`Q8_0`), but only **`3.26 GB/s` (`Q4_K`)**, **`3.61 GB/s` (`Q5_0`)**, and **`5.57 GB/s` (`Q6_K`)** — `2.5×–4.3×` below the `13.9 GB/s` DDR4 roof. `Q5_0` alone is `63.4%` of `Qwen2.5-0.5B Q4_K_M` decode; `Q4_K` + `Q6_K` + `Q8_0` are `99.8%` of `Dhir-5B MoE Q4_K_M` decode.
2. **Grouped-projection static partitioning decode regression**: `--grouped-proj on` vs `off` regresses decode `-5.56%` (4T) / `-14.83%` (8T) on `Qwen2.5 Q4_K_M`, `-10.66%` (4T, `213.8 vs 117.6 ms` sync) on `Dhir-2B Q4_K_M`, and `-1.77%` (4T) on `Dhir-5B MoE` due to static virtual-row partitioning in `matvec_grouped_parallel`.
3. **MoE compute vs storage separation**: In cache-resident `Dhir-5B MoE`, routing + top-k + dispatch + aggregation is `< 0.1%` of decode (`8.83 ms` vs `21.37 s` scalar-profiled compute). In HDD-streamed `OLMoE-1B-7B` (`57.8%` hit rate), `expert_acquisition` (`126.95 s`) completely dominates compute (`23.20 s` scalar / `~1.9 s` SIMD).
4. **Remaining scalar `matvec` encodings**: `Q4_0`, `Q4_1`, `Q5_1`, `Q5_K`, `Q2_K`, `Q3_K` (`343–1,359 Melem/s` block decode).

---

## 8. Runtime 5E Readiness Assessment (Section 44 — 15 Gates)

| # | Gate | Status | Evidence |
|---:|---|---|---|
| 1 | Existing dense numerical correctness preserved | **PASS** | `results/dense_regressions.json`, `conformance/tests/` |
| 2 | Existing sparse numerical correctness preserved | **PASS** | `results/moe_regressions.json`, `results/routing_correctness.json` |
| 3 | Existing original BF16 execution qualified | **PASS** | `Qwen2.5 BF16` resident/hybrid/streaming; `Dhir-2B/5B BF16` bounded residency |
| 4 | Additional dense architecture qualification completed | **PASS** | `org.rif.qwen2` rev 1 (`Qwen2.5-0.5B` `BF16`, `Q8_0`, `Q4_K_M`) |
| 5 | Additional trained MoE architecture qualification completed | **PASS** | `org.rif.olmoe` rev 1 (`OLMoE-1B-7B` `Q4_K_M`, `64E/top-8`, `112/112` routing exact) |
| 6 | Generic routing abstractions validated across supported profiles | **PASS** | Normalized (`DhirMoeV1`) & unnormalized (`OlmoeV1`) top-k on shared `compute_routing_plan` |
| 7 | Residency budgets verified | **PASS** | `results/residency_correctness.json` (`128 MiB`–`2 GiB`, 17/17 budget-exact) |
| 8 | Long-context correctness verified for representative workloads | **PASS** | `results/context_scaling.json` (`32..16,384` tokens), `runtime_long_context.rs` |
| 9 | Sustained inference stability verified | **PASS** | `results/memory_stability.json` (`10..100` reqs, 0 leaks, bit-exact repeat) |
| 10 | Failure rollback verified | **PASS** | `results/failure_injection.json`, `runtime_failure_recovery.rs` + `cancel_pending_prefetch` fix |
| 11 | Resident performance regressions within 3% threshold | **PASS** | `results/dense_regressions.json` & `moe_regressions.json` (zero repeatable regressions) |
| 12 | Memory-mapping review completed and approval status recorded | **PASS (Review Complete; Approval Pending)** | `mapped-storage-safety-review.md` (`PENDING MAINTAINER APPROVAL`) |
| 13 | Unsupported mapped execution isolated from default execution | **PASS** | `cli/src/main.rs` (`--allow-experimental-mapped` gate verified in `mapped_qualification.json`) |
| 14 | Final CPU performance baseline established | **PASS** | `results/performance.json` (20 workloads across 5 families) |
| 15 | Remaining quantized-kernel and scheduler bottlenecks documented | **PASS** | `results/runtime_5e_baseline.json`, `docs/CPU_OPTIMIZATION_ARCHITECTURE.md` |

**Recommendation**: **Proceed to Runtime 5E** targeting (1) opt-in `FastIntDotSimd` (`Q4_K`, `Q5_0`, `Q6_K`, `Q8_0` via `VPMADDUBSW`/`VPMADDWD`), (2) dynamic tile work-stealing for wide `matvec_grouped_parallel`, and (3) SIMD `matvec` coverage for the remaining six encodings (`Q5_K`, `Q4_0`, `Q4_1`, `Q5_1`, `Q3_K`, `Q2_K`). Keep `Mapped` residency isolated pending maintainer sign-off, and defer shared experts / mixed dense+MoE layer schedules / active sliding-window attention / SentencePiece to dedicated follow-up milestones.

---

## 9. Cross-Platform Workspace Verification (`results/workspace.json`)

| Platform | Toolchain | `cargo fmt --check` | `cargo clippy -- -D warnings` | `cargo test --workspace --all-targets` | `git diff --check` |
|---|---|---:|---:|---:|---:|
| Windows x64 MSVC | `rustc 1.100.1` (`x86_64-pc-windows-msvc`) | **PASS** | **PASS** (0 warnings) | **195 passed; 0 failed; 0 ignored** (`+18` vs 5D.3) | **PASS** |
| Debian WSL Linux x64 GNU | `rustc 1.100.1` (`x86_64-unknown-linux-gnu`) | **PASS** | **PASS** (0 warnings) | **196 passed; 0 failed; 0 ignored** (`+18` vs 5D.3; `+1` `#[cfg(unix)]` symlink test) | N/A (host git) |
| Native Linux x64 | — | — | — | **NOT AVAILABLE ON HOST** (no native Linux performance claimed from WSL) | — |
| ARM64 / NEON | — | — | — | **NOT AVAILABLE ON HOST** (no ARM execution qualification claimed) | — |

- **Repository & safety invariants verified**: `Cargo.lock` unchanged (`--offline --locked`), `conformance/fixtures/` golden RIF 1.1 fixtures unchanged, `cpu-kernels/` unchanged, **zero new `unsafe` code** (10 of 12 crates `#![forbid(unsafe_code)]`; only pre-existing SIMD intrinsics in `cpu-kernels/` and the single audited `weights/src/snapshot.rs:168` `MmapOptions::map_raw_read_only` boundary which remains `PENDING MAINTAINER APPROVAL` and CLI-isolated behind `--allow-experimental-mapped`), zero external inference dependencies, and zero model/RIF artifacts tracked in git.
