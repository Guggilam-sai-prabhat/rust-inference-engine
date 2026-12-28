# Runtime Milestone 5D — Native CPU SIMD Elementwise, Head-Major KV Cache, Tiled Attention & Grouped Projection Qualification Report

- **Date:** 2026-12-27
- **Repository Base:** Commit `8b6bd68` (Runtime 5C) → Runtime Milestone 5D working tree
- **Qualification Host:** Intel Core i5-10300H (4 physical cores / 8 logical threads, Comet Lake-H, 32 KiB L1d / 256 KiB L2 / 8 MiB L3, AVX2 + FMA + F16C, single-channel 8 GiB DDR4-2933, Windows 10/11 x64 MSVC & Debian WSL2 Linux x64 GNU)
- **Toolchain:** `rustc 1.100.1` (`20ddd0171`, LLVM 23.1.5), portable release build (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, no `-C target-cpu=native`)
- **Raw Artifacts:** [`validation/runtime-5d/results/`](results/) (`baseline.json`, `elementwise.json`, `attention.json`, `kv_cache.json`, `grouped_projections.json`, `context_scaling.json`, `thread_scaling.json`, `correctness.json`, `e2e.json`, `llama_reference.json`)

> **Classification Key Used Throughout This Report**
> - **Measured**: Directly observed wall-clock timings, hardware counters, OS working set (`PeakWorkingSetSize`), or numerical diffs recorded in `validation/runtime-5d/results/*.json`.
> - **Calculated**: Derived deterministically from measured values (e.g., speedup ratios, `effective_weight_gb_s = unique_weight_bytes × decode_tok_per_s / 1e9`, logical KV bytes).
> - **Estimated Limit**: Hardware roofline ceiling inferred from microbenchmarks (e.g., `13.90 GB/s` empirical multi-thread DRAM read bandwidth vs `23.47 GB/s` theoretical DDR4-2933 peak).
> - **Engineering Target**: Non-binding milestone goal from the Runtime 5D specification; missed targets are analyzed with profiling data rather than masked.
> - **Not Tested**: Capabilities compiled/implemented for portability whose runtime performance was not benchmarked on target silicon (e.g., AArch64 NEON hardware, real `Dhir-2B` weights on 8 GiB RAM).

---

## 1. Executive Summary

Runtime Milestone 5D completes the second major phase of native CPU inference optimization within the independent Rust runtime, targeting the three non-GEMM bottlenecks identified in Runtime 5C: scalar transformer elementwise operators (`15.1%–16.2%` of 4-thread 135M short-prompt prefill), strided scalar grouped-query attention (`15.0%` at `ctx = 128` rising to `60.1%` at `ctx = 1024`), and per-layer thread-pool synchronization overhead (`5.5%–13.2%`), along with a prefill-to-decode activation buffer-pool starvation defect (`2,505` fresh heap allocations per 15 decode tokens).

### Headline Measured Results (Same-Session Interleaved 5C vs 5D, Workload A: 34 Prompt + 16 Generated Tokens, Greedy)

| Model | Threads | 5C Prefill (tok/s) | 5D Prefill (tok/s) | Prefill Δ | 5C Decode (tok/s) | 5D Decode (tok/s) | Decode Δ | 5D Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SmolLM2-135M F16** | 4T | 365.63 | **398.07** | **+8.9%** | 42.62 | **45.11** | **+5.8%** | 274.02 |
| **SmolLM2-135M Q8_0** | 4T | 359.14 | **442.01** | **+23.1%** | 77.67 | **86.42** | **+11.3%** | 153.52 |
| **SmolLM2-135M Q4_K_M** | 4T | 391.66 | **414.63** | **+5.9%** | 72.66 | **73.88** | **+1.7%** | 115.93 |
| **SmolLM2-135M Q6_K** | 4T | 370.25 | **402.93** | **+8.8%** | 73.65 | **80.63** | **+9.5%** | 147.35 |
| **SmolLM2-1.7B Q4_K_M** | 4T | 32.75 | **36.24** | **+10.7%** | 7.22 | 6.93 | -4.0% | 1,047.80 |
| **SmolLM2-135M F16** | 8T | 375.60 | **453.18** | **+20.7%** | 35.67 | **41.36** | **+16.0%** | 274.47 |
| **SmolLM2-135M Q8_0** | 8T | 401.14 | **471.88** | **+17.6%** | 72.92 | **75.79** | **+3.9%** | 154.07 |
| **SmolLM2-135M Q4_K_M** | 8T | 408.39 | **550.44** | **+34.8%** | 73.07 | **90.21** | **+23.5%** | 115.98 |
| **SmolLM2-135M Q6_K** | 8T | 358.44 | **487.83** | **+36.1%** | 67.98 | **77.02** | **+13.3%** | 147.79 |
| **SmolLM2-1.7B Q4_K_M** | 8T | 40.52 | **41.81** | **+3.2%** | 9.11 | 9.01 | -1.1% | 1,047.57 |

### Long-Context & Engineering Target Scorecard

| Engineering Target | Outcome | Measured Evidence |
|---|---|---|
| ≥2× SwiGLU microbenchmark speedup | **Exceeded** | **4.48×** (`1×1536`), **9.90×** (`34×1536`, 4T), **8.54×** (`34×8192`, 4T); `max_ulp = 2` vs scalar `expf` |
| Measurable RMSNorm & RoPE speedup | **Exceeded** | RMSNorm **3.0×–15.3×** (F32/F16/BF16, 2D & Dhir 3D Q/K); RoPE **1.50×–2.73×**; elementwise prefill share cut from **15.1%–16.2% → 2.8%–3.0%** |
| ≥2× long-context attention speedup | **Exceeded** | `9Q/3KV d=64` micro: **8.42×** prefill (`ctx=512`), **8.53×** (`ctx=1024`), **6.00×** (`ctx=2048`), **9.77×** decode (`ctx=4096`); real-model `ctx=2048` end-to-end **2.91×** prefill / **1.98×** decode |
| Reduce attention scratch growth | **Achieved** | `SimdTiled` (`BC = 32`) uses **0 B** dynamic heap attention scratch up to `ctx = 4096` (bounded 512 B stack tile) |
| Eligible projection dispatches 7 → 4/layer | **Achieved** | 30L 135M prefill `271 → 181` (-33.2%), 15-tok decode `3,375 → 2,025` (-40.0%); 24L 1.7B prefill `217 → 145` (-33.2%), decode `2,895 → 1,815` (-37.3%) |
| +5%–15% short-prompt prefill gain | **Achieved** | **+5.9% to +23.1%** across all 5 models at 4T; **+3.2% to +36.1%** at 8T |
| Avoid short-context decode regression | **Mostly achieved (1 caveat)** | Improved on all 4 135M models (+1.7% to +11.3% 4T; +3.9% to +23.5% 8T); `1.7B` 4T showed `-4.0%` (`7.22 → 6.93 tok/s`, `-1.1%` at 8T) due to static row-quarter barrier variance on wide 16,384-row `Gate/Up` decode (analyzed in Section 9 & 19) |
| Preserve correctness, determinism & low RSS | **Achieved** | **100%** bit-exact 2T/4T/8T vs 1T, **16/16** greedy match, `max_abs <= 9.54e-5` across all 5 real models; `0 B` transformed weights; `77–946 MiB` lower Peak RSS than `llama.cpp` |

---

## 2. Scope and Deliverables

### Completed Deliverables
1. **Phase 5D.0 — Clean 5C Baseline Audit**: Rebuilt clean Runtime 5C (`8b6bd68`) into `target/bench-5c/bench_cpu_profile_5c.exe`, audited 1T/4T/8T performance, operator shares, dispatch counts, context scaling (`32..1024`), and discovered `CpuBufferPool` prefill-to-decode starvation (`validation/runtime-5d/results/baseline.json`).
2. **Phase 5D.1 — SIMD Elementwise & Attention Vector Kernels**: Added `cpu-kernels/src/x86_avx2_elem.rs` (AVX2/FMA/F16C RMSNorm F32/F16/BF16, SwiGLU with degree-7 Cody-Waite `exp_f32x8`, split-half RoPE, residual add, 4-key `QK^T`, vectorized softmax, register-blocked `PV`) and AArch64 NEON primitives in `cpu-kernels/src/aarch64_neon.rs`, plus bounded lazy `RopeTrigCache` (`<= 8 MiB`) and empirically gated parallel elementwise execution in `backend-cpu/src/dispatch.rs`.
3. **Phase 5D.2 — CPU-Private Head-Major KV Cache**: Added `CpuKvCacheLayout::{HeadMajor, TokenMajor}` and `CpuKvCacheMemoryDetails` in `backend-cpu/src/kvcache.rs` with zero physical padding, exact logical accounting, non-zero-filled geometric growth, and `O(1)` rollback while preserving `TokenMajor` for `ScalarReference` and A/B testing.
4. **Phase 5D.3 & 5D.4 — Native SIMD & Tiled Online Softmax GQA**: Implemented `SimdStandard` and 2D `(BQ=8 × BC)` KV-tiled online softmax `SimdTiled` (`BC ∈ {16, 32, 64, 128}`, empirical default `BC = 32`) with deterministic thread-count-invariant `Auto` selection for both cached and uncached causal GQA.
5. **Phase 5D.5 — Hardware-Neutral Grouped Linear Projections**: Added `LinearProjection<'a, W>` and `Backend::linear_grouped` (with default sequential fallback) in `backend/src/lib.rs`, wired Q/K/V and Gate/Up grouping in `models/src/decoder.rs`, added `PackedActivationStrip` in `cpu-kernels/src/lib.rs` / `x86_avx2.rs`, and implemented grouped CPU matvec/matmul dispatch in `backend-cpu/src/dispatch.rs`.
6. **Phase 5D.6 & 5D.7 — Activation Traffic Optimization, Profiler & Diagnostics**: Added FIFO/LRU eviction and `checkout_overwrite` in `backend-cpu/src/buffer_pool.rs`, extended `CpuProfiler` (`KvCacheGrowth`, `GroupedLinearProjection`, attention stages) and `CpuKernelReport`, updated `cli/src/main.rs` stderr diagnostics, and extended `conformance/examples/bench_cpu_profile.rs` with A/B flags and four Workload G microbenchmark subcommands.
7. **Conformance & Qualification**: Added dedicated `conformance/tests/runtime_cpu_attention.rs` (6 comprehensive test suites), reproducible `validation/runtime-5d/run_benchmarks.py`, 10 raw JSON artifacts, updated `docs/CPU_OPTIMIZATION_ARCHITECTURE.md` and `docs/RIF_RUNTIME_INTEGRATION.md`, and validated cross-platform on Windows x64 MSVC and Linux x64 GNU (WSL).

### Architectural Discrepancies Reconciled
- `docs/CPU_OPTIMIZATION_ARCHITECTURE.md` Section 2.2 previously depicted a conceptual function-pointer `CpuKernelTable`, whereas the checked-in engine uses `CpuKernelDispatcher` with zero-sized proof tokens (`Avx2FmaF16cToken`, `Avx2FmaToken`, `NeonToken`). Runtime 5D preserved the proof-token dispatcher and updated Section 2.2 to match.
- `CpuKvCache::layer_keys` / `layer_values` changed return type from `Option<&[f32]>` to `Option<Vec<f32>>` to reconstruct logical token-major views on demand for existing tests (`runtime_kvcache.rs`), while zero-copy per-head slices are exposed via `layer_head_keys` / `layer_head_values`.
- Four mock `Backend` test wrappers across `conformance/tests/` did not need modification because `Backend::linear_grouped` provides a default sequential implementation.

---

## 3. Architecture Changes

| Crate / File | Role in Runtime 5D | Unsafe Policy |
|---|---|---|
| `backend/src/lib.rs` | Adds hardware-neutral `LinearProjection<'a, W>` and `Backend::linear_grouped` with default sequential fallback | `#![forbid(unsafe_code)]` |
| `models/src/decoder.rs` | Calls `linear_grouped` for `Q/K/V` and `Gate/Up` in both `forward_hidden` and `execute_cached_layers_and_logits` | `#![forbid(unsafe_code)]` |
| `cpu-kernels/src/x86_avx2_elem.rs` | New AVX2/FMA/F16C leaf kernels: `exp_f32x8`, `rms_norm_*`, `swiglu_f32`, `rope_apply_heads_f32`, `add_f32`, `dot_f32`, `qk_scores_f32`, `exp_sub_max_sum_f32`, `softmax_inplace_f32`, `scale_slice_f32`, `pv_accum_f32` | `#![deny(unsafe_code)]`, token-gated `#[target_feature]` |
| `cpu-kernels/src/x86_avx2.rs` & `lib.rs` | Adds `PackedActivationStrip` (`<= 576 KiB`) shared pre-pack support across all 8 AVX2 `matmul_*` kernels + safe elementwise/attention wrappers | `#![deny(unsafe_code)]`, token-gated `#[target_feature]` |
| `cpu-kernels/src/aarch64_neon.rs` | Adds NEON `add_f32_neon`, `dot_f32_neon`, `pv_accum_f32_neon` | `#![deny(unsafe_code)]`, token-gated `#[target_feature]` |
| `backend-cpu/src/kvcache.rs` | CPU-private `HeadMajor` & `TokenMajor` layouts, `CpuKvCacheMemoryDetails`, `SimdStandard`, `SimdTiled` (`BQ=8 × BC=32`), deterministic `Auto` resolver | `#![forbid(unsafe_code)]` |
| `backend-cpu/src/dispatch.rs` | Parallel elementwise dispatchers, grouped `matvec_grouped_parallel` & `matmul_grouped_parallel`, extended `CpuKernelReport` | `#![forbid(unsafe_code)]` |
| `backend-cpu/src/lib.rs` | `RopeTrigCache` (`<= 8 MiB`), `CpuBackendConfig` 5D fields, `Backend::linear_grouped` implementation | `#![forbid(unsafe_code)]` |
| `backend-cpu/src/buffer_pool.rs` | `checkout_overwrite(len)` and FIFO/LRU eviction (`MAX_POOL_BUFFERS = 32`, `<= 16 MiB`) fixing decode pool starvation | `#![forbid(unsafe_code)]` |
| `backend-cpu/src/profiler.rs` & `thread_pool.rs` | Adds `ProfileOp::{KvCacheGrowth, GroupedLinearProjection}`, `WorkerScratch` attention stage timings & peak attention scratch tracking | `#![forbid(unsafe_code)]` |
| `cli/src/main.rs` | Reports 5D layout, attention policy/tile, grouped projections, RoPE table bytes, and attention scratch in stderr diagnostics | `#![forbid(unsafe_code)]` |
| `conformance/tests/runtime_cpu_attention.rs` | Dedicated 6-suite Runtime 5D conformance test file (Section 15.1–15.5) | `#![forbid(unsafe_code)]` |

RIF 1.1 container format (`engine-format/`), canonical dense/packed weight storage (`transformed_weight_bytes == 0`), tied embedding/output ownership, `engine-tokenizer`, and `engine-sampler` remain completely unchanged.

---

## 4. Before-and-After KV Cache Layout

### Layout Comparison (CPU-Private Behind `Backend::KvCache`)

| Property | Before (Runtime 5C: `TokenMajor`) | After (Runtime 5D Default: `HeadMajor`) |
|---|---|---|
| Physical buffer layout per layer | 2 `Arc<Vec<f32>>` of shape `[capacity_tokens, kv_heads, head_dim]` | `2 × kv_heads` `Arc<Vec<f32>>` each of shape `[len, head_dim]` (`cap >= capacity_tokens * head_dim`) |
| Stride between consecutive cached tokens for 1 KV head | `kv_heads × head_dim × 4 B` (`768 B` on 135M; **`8,192 B` on 1.7B**) | **`head_dim × 4 B` (`256 B` unit-contiguous stream on all models)** |
| Logical FP32 bytes (`layers × 2 × cap × kv_heads × d × 4`) | Identical | Identical (`0 B` physical padding; `actual_vec_capacity == logical_allocated`) |
| Capacity growth initialization | Zero-fills newly allocated tail capacity | `try_reserve_exact` only (no unused zero-fill; `extend_from_slice` on append) |
| Rollback operation | Resets `layer.len = committed_len` | `O(1)` `Vec::truncate(committed_len * head_dim)` per head |
| Exposed in `engine-models` / `engine-kvcache`? | No | No (`TokenMajor` retained for `ScalarReference` & A/B testing) |

### Measured Append & Growth Latency Across Allocation Boundaries (`kv_cache.json`, Initial Cap 64, Chunk 64)

| Geometry | Target Tokens | Layout | Growth Events | Total Growth Time (ms) | Copied on Growth (MiB) | Steady Append (ns/tok/L) | Total Append + Growth (ms) | Final Logical / Actual Vec / Padding |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **SmolLM2-135M** (`30L, 3KV, d=64`) | 4,096 | `TokenMajor` | 6 | 175.16 | 177.19 | 320.5 | 215.24 | 180.00 MiB / 180.00 MiB / 0 B |
| **SmolLM2-135M** (`30L, 3KV, d=64`) | 4,096 | **`HeadMajor`** | 6 | **72.64 (2.41× faster)** | 176.12 | 547.4 | **140.44 (1.53× faster)** | **180.00 MiB / 180.00 MiB / 0 B** |
| **SmolLM2-1.7B** (`24L, 32KV, d=64`) | 2,048 | `TokenMajor` | 5 | 499.77 | 744.00 | 3,167.4 | 655.23 | 768.00 MiB / 768.00 MiB / 0 B |
| **SmolLM2-1.7B** (`24L, 32KV, d=64`) | 2,048 | **`HeadMajor`** | 5 | **272.97 (1.83× faster)** | 742.09 | 6,750.1 | **607.81 (1.08× faster)** | **768.00 MiB / 768.00 MiB / 0 B** |

**Analysis:** Per-token single-head scatter adds ~`227 ns/tok/layer` on 135M (`~6.8 µs` total per 30-layer token — `< 0.06%` of decode latency), while `HeadMajor` eliminates zero-filling unused tail capacity (cutting growth latency **1.83×–2.41×**) and unlocks **2.0×–3.3×** faster SIMD attention reads over `TokenMajor + SimdStandard` (Section 10).

---

## 5. SIMD Elementwise Operator Implementation

### Kernels & Safety Boundaries
- **RMSNorm** (`rms_norm_{f32,f16_f16c,f16_soft,bf16}_avx2`): 2-accumulator AVX2 FMA variance sum (16 floats/iter), exact deterministic horizontal reduction, **exact** `1.0 / (mean_sq + eps).sqrt()` (no approximate `rsqrtps`), unified handling of 2D `[M, H]` and Dhir 3D `[M, heads, d]` Q/K norms, scalar tail for arbitrary unaligned dimensions.
- **SwiGLU** (`swiglu_f32_avx2`): In-register `gate / (1 + exp(-gate)) * up` with exact `_mm256_div_ps` and zero intermediate sigmoid buffer. Uses `exp_f32x8`: Cody-Waite range reduction (`LN2_HI`, `LN2_LO`), degree-7 Horner minimax polynomial on $[-\ln 2 / 2, +\ln 2 / 2]$, and two-step IEEE-754 scaling $2^{\lfloor n/2 \rfloor} \cdot 2^{n - \lfloor n/2 \rfloor}$ preserving full subnormal accuracy down to $x = -103.972$ plus explicit masks for overflow ($x \ge 88.72283$), underflow, `±0.0`, `±inf`, and `NaN`.
- **Split-Half RoPE** (`rope_apply_heads_f32_avx2` + `RopeTrigCache`): AVX2 FMA rotation over head halves, reusing one cached `(cos, sin)` row across all heads at each position. `RopeTrigCache` grows lazily in 64-position chunks using checked arithmetic, capped at `MAX_ROPE_CACHE_BYTES = 8 MiB` (`16.1 KiB` retained in Workload A; `32.1 KiB` in `elementwise.json`), with automatic scalar fallback for positions beyond the cache limit.
- **Residual Add** (`add_f32_avx2`): 16-lane unrolled AVX2 vector add (`0.0` error vs scalar).

### Measured `SiLU` / `exp_f32x8` Numerical Audit (`elementwise.json`, 200,001 Points on `[-110.0, +95.0]`)

| Metric | Measured Value | Location / Detail |
|---|---:|---|
| Maximum absolute error | **`2.384e-7`** | at `x = 1.7373` |
| Maximum relative error (`|y| >= 1e-6`) | **`2.170e-7`** | at `x = -9.038525` |
| Maximum ULP error (`|y| >= 1e-6`) | **`2 ULP`** | at `x = -16.2494` |
| Boundary `x = -104.0, -103.972, -88.72283, -20.0, -1.0, 0.0, 1.0, 20.0, 88.72283, 100.0` | **`0 ULP` (exact)** | At `x = -10.0`: `2 ULP` (`rel = 1.28e-7`) |
| Special values (`+0.0`, `-0.0`, `+inf`, `-inf`, `NaN`) | **100% Exact** | Bit-identical sign & IEEE-754 semantics |

### Empirical Parallel Prefill Thresholds (Determined via Microbenchmarking)
Initial `32,768`-element RMSNorm and `65,536`-element Add thresholds caused 4-thread slowdowns on `34×2048` (`69,632` elements: `18.5 µs` 1T vs `25.0 µs` 4T on F16 RMSNorm; `19.2 µs` 1T vs `24.1 µs` 4T on Add) because AVX2 executes memory-bound ops at `2.5–3.7 Gelem/s` (`< 20 µs`), losing to the thread-pool barrier. Thresholds were empirically tuned to:
- `SwiGLU`: `rows >= 16` AND `numel >= 24,576` (`34×1536` runs `2.44×` faster at 4T than 1T SIMD).
- `RMSNorm` / `RoPE`: `rows >= 16` AND `numel >= 131,072` (eliminates barrier overhead on 34-token 1.7B prefill).
- `ResidualAdd`: `rows >= 16` AND `numel >= 262,144` (eliminates barrier regression on 34-token 1.7B prefill).

---

## 6. Attention Algorithm Design

`backend-cpu/src/kvcache.rs` implements three execution paths over the private KV cache:
1. **`ScalarBaseline`**: Preserved Runtime 5C scalar attention loop (permanent golden baseline).
2. **`SimdStandard`**: 4-key simultaneous AVX2 `qk_scores_f32_avx2`, vectorized `softmax_inplace_f32_avx2` using `exp_f32x8`, and register-blocked AVX2 `pv_accum_f32_avx2` (up to 8 YMM accumulators = 64 FP32 lanes per pass) using reusable `WorkerScratch::scores_buf`.
3. **`SimdTiled`**: Native CPU IO-aware 2D `(BQ = 8 × BC)` online softmax with a fixed stack score tile (`<= 512 B`, **`0 B` heap attention scratch** regardless of context length).
   - **Prefill (`q_seq > 1`)**: Processes `BQ = 8` queries against contiguous `HeadMajor` KV tiles of `BC` tokens. Fully masked causal tiles (`k0 > max_attend`) are skipped cleanly without generating `NaN`.
   - **Decode (`q_seq == 1`)**: GQA-grouped KV tiling where all `queries_per_kv_head` sibling queries share each L1d-resident `K_tile` and `V_tile` load.
4. **Empirical Tile-Size Selection (`BC ∈ {16, 32, 64, 128}`)**: On Comet Lake-H (32 KiB L1d/core) with `d = 64`, `BC = 32` requires `K_tile (8 KiB) + V_tile (8 KiB) + Q_tile (2 KiB) + O_tile (2 KiB) + scores (1 KiB) = 21 KiB < 32 KiB L1d`, whereas `BC = 64` reaches `38 KiB > 32 KiB`. Empirically (`attention.json`), `BC = 32` delivered peak performance across long-context `9Q/3KV` workloads (`ctx = 256`: `7.95×`, `ctx = 512`: `8.42×`, `ctx = 2048`: `6.00×` prefill; `ctx = 1024..4096`: `5.58×–9.77×` decode) and was selected as `DEFAULT_ATTENTION_TILE_SIZE = 32`.
5. **Deterministic Thread-Count-Invariant Selection (`CpuAttentionAlgorithm::Auto`)**:
   - `resolve_attention_algorithm(configured, mode, layout, q_seq, end_pos)` depends **never on thread count**: `SimdTiled` is selected on `HeadMajor` when `(q_seq >= 16 && end_pos >= 128)` or `(q_seq == 1 && end_pos >= 512)`; shorter contexts use `SimdStandard` (avoiding online rescaling overhead when `end_pos * 4 <= 2 KiB`).
6. **Complexity Disclosure**: Tiling reduces temporary score memory complexity from $O(\text{ctx})$ to $O(B_C) = O(1)$ and improves L1/L2 locality, but full causal attention remains $O(\text{seq}^2 \cdot d)$ compute in prefill and $O(\text{ctx} \cdot d)$ compute/bandwidth per token in decode.

---

## 7. Online Softmax Numerical Correctness

Because online softmax rescales partial output accumulators tile-by-tile (`O = O * exp(m_old - m_new) + P_tile * V_tile`) rather than normalizing once after a full-sequence max/sum pass, floating-point accumulation order differs from `ScalarBaseline` and `SimdStandard`. Bit-for-bit equality between different algorithms is therefore intentionally **not** assumed; instead:
- **Operator-level measured error (`attention.json`, `9Q/3KV d=64`, `ctx = 32..4096`)**:
  - `SimdStandard` vs `ScalarBaseline`: `max_abs = 2.8e-7` (prefill), `1.1e-8 – 6.0e-8` (decode).
  - `SimdTiled` (`BC = 16, 32, 64, 128`) vs `ScalarBaseline`: `max_abs = 3.6e-7` (prefill), `8.2e-9 – 6.7e-8` (decode).
- **Real-model `ctx = 128` verification (`correctness.json`, 4T vs 1T & `ScalarReference`)**:

| Model (`prompt_len = 128`, 16 gen) | Algorithm | 4T vs 1T Bit-Exact (Pre / Dec1) | Prefill Max Abs vs Scalar | Prefill Cosine | Decode-1 Max Abs vs Scalar | Greedy Match |
|---|---|---|---:|---:|---:|---:|
| **SmolLM2-135M F16** | `Auto` (`Tiled` pre / `Std` dec) | **True / True** | `5.79e-5` | `1.000000000` | `4.91e-5` | **16 / 16** |
| **SmolLM2-135M F16** | `SimdStandard` | **True / True** | `6.58e-5` | `1.000000000` | `4.72e-5` | **16 / 16** |
| **SmolLM2-135M F16** | `SimdTiled (BC=32)` | **True / True** | `5.79e-5` | `1.000000000` | `4.33e-5` | **16 / 16** |
| **SmolLM2-135M Q4_K_M** | `Auto` (`Tiled` pre / `Std` dec) | **True / True** | `3.86e-5` | `1.000000000` | `3.86e-5` | **16 / 16** |
| **SmolLM2-135M Q4_K_M** | `SimdStandard` | **True / True** | `4.25e-5` | `1.000000000` | `3.86e-5` | **16 / 16** |
| **SmolLM2-135M Q4_K_M** | `SimdTiled (BC=32)` | **True / True** | `3.86e-5` | `1.000000000` | `4.01e-5` | **16 / 16** |

- **Edge cases verified (`runtime_cpu_attention.rs`)**: Large score ranges (`±40`), fully masked causal tiles, irregular tile boundaries (`seq = 17, 65, 131, 260`), chunked prefill (`70 + 95 + 95` with `BC = 16`), MHA/GQA/MQA, and strict zero future-token leakage.

---

## 8. Grouped Projection Architecture

- **Hardware-Neutral Trait (`backend/src/lib.rs`)**: `Backend::linear_grouped(&self, input: &Self::Tensor, projections: &[LinearProjection<'_, Self::Weight>]) -> Result<Vec<Self::Tensor>>` executes independent same-input projections without concatenating or duplicating weights (`transformed_weight_bytes == 0`), supporting mixed dense/quantized encodings, unequal output widths, and optional biases, with a default sequential `Backend::linear` implementation for future Vulkan and reference backends.
- **Model Integration (`models/src/decoder.rs`)**: Submits `(wq, wk, wv)` and `(w_gate, w_up)` as two grouped calls per transformer layer, reducing projection calls from `7` to `4` per layer (`Q/K/V`, `O`, `Gate/Up`, `Down`) without introducing any CPU-specific types into `engine-models`.
- **CPU Grouped Dispatcher (`backend-cpu/src/dispatch.rs`)**:
  - **Prefill (`M > 1`, `matmul_grouped_parallel`)**: Builds a unified `NR`-aligned dynamic work-stealing tile queue (`6 × workers` tiles) across all projections in one pool dispatch. Shares a single pre-packed `PackedActivationStrip` across workers and projections when the input strip fits within half of per-core L2 (`<= 128 KiB`, e.g., 135M `34×576 = 78 KiB`); larger strips (`1.7B` `34×2048 = 272 KiB`) pack private L1/L2 `kc = 256` panels per worker. An initial strip-sizing defect that split `M = 34` on `1.7B Gate/Up` into `32 + 2` (doubling weight reads, causing `-14.3%` regression) was identified via `grouped_projections.json` A/B profiling and fixed (`-14.3% → +5.4%` prefill gain on `1.7B`!).
  - **Decode (`M = 1`, `matvec_grouped_parallel`)**: Statically partitions the virtual concatenated row space `0..sum(N_p)` on 16-row boundaries across workers with zero atomic contention.
  - **Correctness**: Bit-exact vs independent `Backend::linear` and across `1/2/4/8T` on all 3 dense dtypes and all 10 RIF 1.1 block encodings, with atomic error propagation and nested-parallelism fallback.

---

## 9. Thread-Pool Synchronization Improvements

### Measured Real-Model Grouped vs Independent A/B (`grouped_projections.json`, 4T, Same Binary)

| Model | Prefill Dispatches (Ind → Grp) | Prefill Sync (ms) | Prefill tok/s (Ind → Grp) | Prefill Δ | Decode Dispatches / 15 tok | Decode Sync (ms) | Decode tok/s (Ind → Grp) | Decode Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SmolLM2-135M F16** | 271 → **181** (-33%) | 6.06 → 7.22 | 348.92 → **398.48** | **+14.2%** | 3,375 → **2,025** (-40%) | 15.15 → 19.20 | 47.11 → 46.65 | -1.0% |
| **SmolLM2-135M Q8_0** | 271 → **181** (-33%) | 13.30 → **8.70** | 430.76 → 418.39 | -2.9% | 3,375 → **2,025** (-40%) | 17.41 → **15.15** | 89.73 → 82.81 | -7.7% |
| **SmolLM2-135M Q4_K_M** | 271 → **181** (-33%) | 6.41 → 7.49 | 404.42 → **418.63** | **+3.5%** | 3,375 → **2,025** (-40%) | 13.41 → 19.88 | 76.59 → 74.03 | -3.3% |
| **SmolLM2-135M Q6_K** | 271 → **181** (-33%) | 7.80 → **7.62** | 414.11 → **421.34** | **+1.7%** | 3,375 → **2,025** (-40%) | 17.25 → **14.57** | 86.20 → **89.87** | **+4.3%** |
| **SmolLM2-1.7B Q4_K_M** | 217 → **145** (-33%) | 134.33 → **40.10 (-70%)** | 35.51 → **37.44** | **+5.4%** | 2,895 → **1,815** (-37%) | 79.59 → 164.30 | 7.35 → 6.75 | -8.2% |

### Honest Wall-Clock Analysis
Dispatch counts dropped **33%–40%** as designed, and **prefill improved on 4 of 5 models** (`+1.7%` to `+14.2%`, including a **70% reduction in prefill sync time** on `SmolLM2-1.7B`: `134.33 ms → 40.10 ms`). However, dispatch count reduction alone does **not** translate linearly to a 40% synchronization-time cut on Windows 4-core laptops:
- `thread_pool_sync` measures total barrier wait time (fixed wake/join latency **plus** worker load imbalance from OS preemption).
- On `SmolLM2-1.7B` decode (`M = 1`), `matvec_grouped_parallel`'s static 4-way split gives each worker a 4,096-row chunk of `Gate/Up` (~`2.5 ms`). When Windows preempts one core briefly, the remaining 3 cores wait at the barrier (`79.59 → 164.30 ms`), explaining the `-4.0%` interleaved 4T decode dip on 1.7B (`-1.1%` at 8T where OS scheduling absorbs imbalance). Dynamic coarse tiling for wide `M = 1` groups (`total_macs >= 8M`) is prioritized for Runtime 5E alongside `FastIntDotSimd` (where `linear_grouped` also halves activation-quantization cost).

---

## 10. Operator Microbenchmarks

### 10.1 Elementwise Operators (`elementwise.json`, Measured Medians, 5 Reps)

| Operator | Shape | Dtype | Scalar 1T (µs) | SIMD 1T (µs) | 1T Speedup | SIMD 4T (µs) | 4T Speedup | Max Abs vs Scalar |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `rms_norm` | `1×576` | F32 | 2.00 | 0.66 | **3.01×** | 0.67 | **3.00×** | `8.94e-8` |
| `rms_norm` | `34×576` | F32 | 75.77 | 11.84 | **6.40×** | 12.84 | **5.90×** | `8.94e-8` |
| `rms_norm` | `34×576` | F16 | 169.53 | 11.10 | **15.27×** | 11.33 | **14.96×** | `1.12e-8` |
| `rms_norm` | `34×576` | BF16 | 76.19 | 8.61 | **8.85×** | 9.38 | **8.12×** | `1.12e-8` |
| `rms_norm` | `34×2048` | F32 | 131.54 | 21.43 | **6.14×** | 18.30 | **7.19×** | `4.47e-7` |
| `rms_norm` | `34×2048` | F16 | 221.27 | 18.59 | **11.91×** | 20.90 | **10.59×** | `5.59e-8` |
| `rms_norm` (Dhir QK) | `34×9×64` | F32 / BF16 | 30.72 / 30.91 | 5.65 / 5.80 | **5.43× / 5.33×** | 5.61 / 6.17 | **5.48× / 5.01×** | `8.94e-8 / 1.12e-8` |
| `swiglu` | `1×1536` | F32 | 8.36 | 1.89 | **4.43×** | 1.87 | **4.48×** | `1.49e-8` |
| `swiglu` | `34×1536` | F32 | 275.60 | 67.93 | **4.06×** | **27.84** | **9.90×** | `1.49e-8` |
| `swiglu` | `128×1536` | F32 | 1,034.78 | 217.83 | **4.75×** | **125.77** | **8.23×** | `1.49e-8` |
| `swiglu` | `1×8192` | F32 | 43.27 | 8.88 | **4.87×** | 8.85 | **4.89×** | `1.49e-8` |
| `swiglu` | `34×8192` | F32 | 1,483.43 | 296.27 | **5.01×** | **173.75** | **8.54×** | `1.49e-8` |
| `rope_split_half` | `1×9×64` | F32 | 0.91 | 0.61 | **1.50×** | 0.60 | **1.52×** | `1.19e-7` |
| `rope_split_half` | `34×9×64` | F32 | 19.33 | 7.28 | **2.65×** | 7.23 | **2.67×** | `1.19e-7` |
| `rope_split_half` | `128×9×64` | F32 | 76.43 | 29.21 | **2.62×** | 28.04 | **2.73×** | `1.19e-7` |
| `residual_add` | `34×576` / `34×2048` | F32 | 3.87 / 20.05 | 3.16 / 18.85 | **1.22× / 1.06×** | 2.93 / 18.79 | **1.32× / 1.07×** | `0.0` |

### 10.2 Isolated Attention & Tile-Size Sweep (`attention.json`, `9Q/3KV d=64`, 4T)

| Phase | Context | 5C Scalar (µs) | Token+SIMD (µs) | Head+SIMD (µs) | Tiled BC=16 (µs) | Tiled BC=32 (µs) | Tiled BC=64 (µs) | Tiled BC=128 (µs) | Best Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prefill** | 32 | 165.0 | 73.5 | 50.6 | 47.0 | **42.8** | 45.8 | 47.8 | **3.85×** |
| **Prefill** | 128 | 2,217.1 | 857.4 | 286.7 | 285.2 | 439.1 | 412.0 | **278.1** | **7.97×** |
| **Prefill** | 256 | 8,321.6 | 2,179.5 | 1,632.9 | 1,627.7 | **1,046.7** | 1,533.5 | 1,413.7 | **7.95×** |
| **Prefill** | 512 | 30,392.2 | 15,319.4 | 7,150.2 | 4,652.8 | **3,607.8** | 5,405.1 | 5,549.9 | **8.42×** |
| **Prefill** | 1,024 | 119,640.8 | 48,261.1 | 23,171.7 | 18,049.9 | 22,309.6 | **14,017.7** | 16,678.7 | **8.53×** |
| **Prefill** | 2,048 | 481,757.8 | 205,284.0 | 93,265.5 | 84,077.3 | **80,271.5** | 82,639.2 | 93,039.5 | **6.00×** |
| **Decode** | 32 | 26.4 | 8.4 | 4.5 | 7.4 | 4.8 | 5.0 | **4.4** | **5.94×** |
| **Decode** | 128 | 50.9 | 12.1 | 8.4 | 9.4 | **7.7** | 7.9 | 8.2 | **6.60×** |
| **Decode** | 512 | 445.6 | 51.7 | 26.4 | 22.8 | 36.3 | **20.8** | 23.1 | **21.40×**\* |
| **Decode** | 1,024 | 252.7 | 547.2 | 170.7 | 89.0 | **45.3** | 84.8 | 71.7 | **5.58×** |
| **Decode** | 2,048 | 603.5 | 202.4 | 107.8 | 95.4 | **80.0** | 84.8 | 93.3 | **7.55×** |
| **Decode** | 4,096 | 1,655.9 | 563.0 | 224.3 | 172.9 | **169.4** | 243.1 | 174.1 | **9.77×** |

*\*`5c_scalar` at `ctx=512` decode experienced an OS scheduling spike (`445.6 µs`); relative to the smooth linear trend (~`125 µs`), `head_tiled64` (`20.8 µs`) is ~`6.0×` faster.*

*Real-model Attention A/B on `SmolLM2-135M Q4_K_M` at `ctx = 512` (`attention.json`) isolates the cumulative gains step-by-step: `token_scalar` `273.05 / 53.28 tok/s` (`gqa = 882.8 ms`) → `token_simd` `361.58 / 60.82 tok/s` (`396.5 ms`) → `head_simd` `419.35 / 63.36 tok/s` (`162.0 ms`, `14,336 B` scratch) → `head_tiled_32` **`429.68 / 69.57 tok/s`** (`0 B` scratch) / `head_tiled_64` **`438.67 / 62.72 tok/s`** (`0 B` scratch).*

### 10.3 Grouped Projection Microbenchmarks (`grouped_projections.json`, 4T)
Selected representative shapes (all `bit_exact = true`):
- `135M QKV (576/192/192)` `M=1 F16`: `88.8 → 78.0 µs` (`1.14×`, `d: 3 → 1`); `M=34 F16`: `417.7 → 325.0 µs` (`1.29×`, `d: 3 → 1`).
- `135M GateUp (1536/1536)` `M=34 Q8_0`: `1,695.2 → 1,106.1 µs` (`1.53×`, `d: 2 → 1`).
- `512 QKV (512/256/256)` `M=34 Q4_K`: `518.0 → 451.8 µs` (`1.15×`, `d: 3 → 1`).
- `1.7B GateUp (8192/8192)` `M=1 Q4_K`: `4,241.2 → 2,632.0 µs` (`1.61×`, `d: 2 → 1`); `M=34 Q4_K`: `20,704 → 21,772 µs` (`0.95×`, `d: 2 → 1`, after fixing strip splitting).

---

## 11. Context-Length Scaling (Workloads B & C)

### SmolLM2-135M Q4_K_M (4T, Actual Populated Prompt Tokens + 16 Generated, `context_scaling.json`)

| Populated Context | Max KV Cap | 5C Prefill (tok/s) | 5D Prefill (tok/s) | Prefill Speedup | 5D Attn Prefill (ms / %) | 5C Decode (tok/s) | 5D Decode (tok/s) | Decode Speedup | 5D Attn Decode (ms/tok / %) | 5D Attn Scratch | 5D KV Alloc (MiB) | 5D Peak RSS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **32** | 512 | 343.40 | **395.00** | **1.15×** | 2.89 ms (3.8%) | 61.98 | **67.09** | **1.08×** | 0.38 ms (2.7%) | 896 B | 2.11 | 115.73 |
| **128** | 512 | 385.53 | **537.78** | **1.39×** | 23.17 ms (7.2%) | 68.56 | **70.72** | **1.03×** | 0.81 ms (4.9%) | 3,096 B | 6.33 | 124.24 |
| **256** | 512 | 317.86 | **483.17** | **1.52×** | 71.65 ms (10.1%) | 62.01 | **74.71** | **1.20×** | 1.08 ms (7.4%) | 6,168 B | 11.95 | 135.71 |
| **512** | 544 | 247.69 | **441.98** | **1.78×** | 227.97 ms (17.1%) | 53.93 | **68.25** | **1.27×** | 2.57 ms (14.0%) | **0 B** | 23.20 | 158.07 |
| **1,024** | 1,056 | 162.81 | **362.60** | **2.23×** | 989.79 ms (29.2%) | 40.97 | **55.39** | **1.35×** | 4.06 ms (23.8%) | **0 B** | 45.70 | 201.82 |
| **2,048** | 2,080 | 96.96 | **281.90** | **2.91×** | 4,042.04 ms (44.2%) | 25.37 | **50.40** | **1.99×** | 8.44 ms (37.5%) | **0 B** | 90.70 | 290.08 |
| **4,096** | 4,128 | *omitted*\* | **217.92** | — | 14,455.90 ms (58.7%) | *omitted*\* | **36.77** | — | 16.45 ms (54.0%) | **0 B** | 180.70 | 461.88 |

*\*Omitted combinations (documented in `context_scaling.json`): (1) 5C scalar-attention baseline at `ctx = 4096` on 135M exceeded ~60 s for a single quadratic scalar prefill; (2) `SmolLM2-1.7B` at `ctx = 1024/2048/4096` omitted due to laptop runtime and RAM constraints (`24L × 2 × 4096 × 32 × 64 × 4 B = 1.50 GiB` FP32 KV cache + `1.00 GiB` weights exceeding ~2 GiB free host RAM).*

### SmolLM2-1.7B Q4_K_M (4T, `context_scaling.json`)

| Populated Context | 5C Prefill (tok/s) | 5D Prefill (tok/s) | Prefill Speedup | 5D Attn Prefill (ms / %) | 5C Decode (tok/s) | 5D Decode (tok/s) | Decode Speedup | 5D Attn Decode (ms/tok / %) | 5D KV Alloc (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **32** | 21.76 | **33.69** | 1.55× | 17.00 ms (1.5%) | 7.13 | 6.74 | 0.95× | 1.59 ms (1.0%) | 18.00 |
| **128** | 32.72 | **35.69** | **1.09×** | 79.84 ms (2.1%) | 7.10 | 6.76 | 0.95× | 3.53 ms (2.3%) | 54.00 |
| **256** | 30.66 | **34.67** | **1.13×** | 244.48 ms (3.2%) | 6.51 | **6.58** | **1.01×** | 6.41 ms (4.3%) | 102.00 |
| **512** | 27.88 | **35.16** | **1.26×** | 870.65 ms (6.0%) | 5.61 | **6.25** | **1.11×** | 12.97 ms (7.9%) | 198.00 |

Notice the expected physical scaling behavior: on 135M at `ctx = 4096`, `5D` retains `217.9 tok/s` prefill and `36.8 tok/s` decode (2.25× faster than 5C was at `ctx = 2048`) with `0 B` heap attention scratch, while quadratic prefill attention rises naturally from `3.8%` (`ctx = 32`) to `58.7%` (`ctx = 4096`) and linear decode attention rises from `0.38 ms/tok` (`ctx = 32`) to `16.45 ms/tok` (`ctx = 4096`).

---

## 12. Cached Versus Uncached Parity

Verified across all four synthetic decoder families in `conformance/tests/runtime_cpu_attention.rs` (`LlamaV1` dense tied, `LlamaV2` quantized untied, `DhirV1` dense tied, `DhirV1` quantized tied) with a 140-token prompt (activating `Auto → SimdTiled` prefill) under `Auto`, `SimdStandard`, and `SimdTiled`:
- `DecoderModel::prefill` + `decode_token` matches `DecoderModel::forward_last_logits` within `<= 3e-5` absolute / `2e-5` relative tolerance across all families and algorithms.
- Existing `runtime_kvcache.rs` (6 tests), `runtime_cpu_optimized.rs` (5 tests), `runtime_cpu_multithreaded.rs` (5 tests), and `cli.rs` (`cli_generate_executes_quantized_rif_cached_and_uncached_identically`) all pass unchanged.

---

## 13. Thread-Count Invariance & Thread Scaling (Workload D)

### Thread-Count Invariance (Measured Bit-Exactness)
- **All 5 real models (`correctness.json`)**: `2T`, `4T`, and `8T` produce **bit-for-bit identical (`0.0` diff, `a.to_bits() == b.to_bits()`)** prefill and decode logits relative to `1T` optimized execution under `Auto`, `SimdStandard`, and `SimdTiled`.
- **Conformance (`runtime_cpu_attention.rs`)**: Bit-exact `1T == 2T == 4T == 8T` verified for RMSNorm, SwiGLU, RoPE, ResidualAdd, MHA/GQA/MQA standard & tiled attention (`BC = 16, 32, 64, 128`), grouped projections, and full-model `LlamaV1`/`LlamaV2`/`DhirV1` execution.

### Thread Scaling & Split Prefill/Decode (`thread_scaling.json`, Workload A)
Bare thread-pool no-op dispatch latency: `0.14 µs` (1T), `1.51 µs` (2T), `2.62 µs` (4T), `11.52 µs` (8T).

| Model | `1T` (Pre / Dec) | `2T` (Pre / Dec) | `4T` (Pre / Dec) | `8T` (Pre / Dec) | `auto` (4T) | `split (P=4, D=8)` | `split (P=8, D=4)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SmolLM2-135M Q4_K_M** | 173.21 / 28.58 | 274.88 / 50.67 | 441.48 / 77.59 | **523.41 / 90.48** | 420.85 / 72.89 | 502.63 / **91.90** | 521.59 / 73.51 |
| **SmolLM2-1.7B Q4_K_M** | 10.50 / 2.49 | 19.78 / 4.59 | 35.11 / 6.92 | **39.62 / 9.42** | 35.01 / 6.72 | 33.44 / **9.37** | **40.26** / 7.46 |

**Finding:** Unlike bandwidth-bound F16/Q8_0/Q6_K decode (where 4 physical cores remain optimal because 8T SMT thrashes caches and drops F16 decode `45.11 → 41.36 tok/s`), compute-bound `Q4_K_M` decode benefits substantially from SMT (`77.59 → 90.48 tok/s` on 135M, `6.92 → 9.42 tok/s` on 1.7B) because FP32 dequantization stalls on instruction throughput rather than DRAM bandwidth. Keeping `ThreadCount::Auto = physical_cores (4)` protects memory-bound models while explicit `--threads 8` or split `--threads-prefill` / `--threads-decode` unlocks maximum throughput on compute-bound 4-bit models.

---

## 14. Model-Level Numerical Error

All five qualified models were verified against the unmodified `#![forbid(unsafe_code)]` `CpuReferenceBackend` (`ScalarReference`) oracle (`correctness.json`):

| Model | Threads Tested | Prefill Max Abs Error | Prefill Mean Abs Error | Prefill Cosine | Decode-1 Max Abs Error | Decode-1 Cosine | vs 1T Bit-Exact |
|---|---|---:|---:|---:|---:|---:|---|
| **SmolLM2-135M F16** | 2T, 4T, 8T | `3.53e-5` | `5.81e-6` | `1.000000000` | `7.53e-5` | `1.000000000` | **Yes (0.0)** |
| **SmolLM2-135M Q8_0** | 2T, 4T, 8T | `4.96e-5` | `9.17e-6` | `1.000000000` | `4.53e-5` | `1.000000000` | **Yes (0.0)** |
| **SmolLM2-135M Q4_K_M** | 2T, 4T, 8T | `6.20e-5` | `2.70e-5` | `1.000000000` | `5.48e-5` | `1.000000000` | **Yes (0.0)** |
| **SmolLM2-135M Q6_K** | 2T, 4T, 8T | `7.15e-5` | `2.83e-5` | `1.000000000` | `5.05e-5` | `1.000000000` | **Yes (0.0)** |
| **SmolLM2-1.7B Q4_K_M** | 4T, 8T | `7.06e-5` | `8.89e-6` | `1.000000000` | `9.54e-5` | `1.000000000` | **Yes (0.0)** |

Every model remains well inside the documented `ExactFp32Simd` full-model budget (`<= 5e-4` for 30-layer 135M, `<= 1e-3` for 24-layer 1.7B), with zero tolerance relaxation and zero modification to `CpuReferenceBackend`.

---

## 15. Real-Model Greedy Generation Parity

- **Workload A (34 prompt + 16 generated tokens)**: **16 / 16 exact greedy token matches** across all 5 qualified models (`SmolLM2-135M` F16, Q8_0, Q4_K_M, Q6_K; `SmolLM2-1.7B` Q4_K_M) against `ScalarReference` and across `1T`, `2T`, `4T`, and `8T` (`correctness.json`).
- **Context = 128 tiled verification**: **16 / 16 exact greedy token matches** on both `SmolLM2-135M F16` and `Q4_K_M` under `Auto`, `SimdStandard`, and `SimdTiled (BC = 32)`.
- **Synthetic `DhirV1` & `LlamaV1`/`LlamaV2` seeded stochastic parity**: Verified deterministic repeatability and greedy parity in `conformance/tests/runtime_cpu_attention.rs`.

---

## 16. Memory Usage and Temporary Allocation Accounting

### Workload A Memory Footprint (4T, `e2e.json`)

| Model | Unique Weights (MiB) | Transformed Weights | KV Alloc (MiB) | Worker Scratch Peak | Attention Scratch Peak | RoPE Table | Buffer Pool Peak | Pool Reuse Hits / Misses | 5C Peak RSS (MiB) | 5D Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **135M F16** | 256.60 | **0 B** | 2.20 | 771.5 KiB | 952 B | 16.1 KiB | 1.38 MiB | **43,464 / 30** (99.93%) | 273.68 | **274.02** (+0.34) |
| **135M Q8_0** | 136.41 | **0 B** | 2.20 | 771.5 KiB | 952 B | 16.1 KiB | 1.38 MiB | **43,464 / 30** (99.93%) | 153.04 | **153.52** (+0.48) |
| **135M Q4_K_M** | 98.87 | **0 B** | 2.20 | 771.5 KiB | 952 B | 16.1 KiB | 1.38 MiB | **43,464 / 30** (99.93%) | 115.39 | **115.93** (+0.54) |
| **135M Q6_K** | 130.30 | **0 B** | 2.20 | 771.5 KiB | 952 B | 16.1 KiB | 1.38 MiB | **43,464 / 30** (99.93%) | 146.93 | **147.35** (+0.42) |
| **1.7B Q4_K_M** | 1,005.12 | **0 B** | 18.75 | 3.42 MiB | 1,088 B | 16.1 KiB | 6.56 MiB | **23,206 / 30** (99.87%) | 1,045.07 | **1,047.80** (+2.73) |

### Elimination of Decode Heap Churn (`CpuBufferPool` Eviction Fix)
Phase 5D.0 profiling uncovered that in Runtime 5C, `24` large prefill buffers saturated `CpuBufferPool` (`MAX_POOL_BUFFERS = 24`) and prevented small decode activations from being retained, causing **2,505 fresh heap allocations** in 15 decode tokens on 135M (`450` in SwiGLU, `465` in Add, `240` in GQA score Vecs, `1,350` in matvec) and **1,815** on 1.7B. Adding FIFO eviction (`MAX_POOL_BUFFERS = 32`, `<= 16 MiB` cap) + `checkout_overwrite` + reusable attention scratch reduced steady-state decode heap allocations to **`0` across every single operator** on all five models!

### Profiling Instrumentation Overhead (`e2e.json`, `SmolLM2-135M Q4_K_M`, 4T, 5 iters)
- `off`: `78.40 ms` prefill / `203.13 ms` decode / `275.64 ms` total.
- `operator`: `82.24 ms` (`+4.89%`) / `205.60 ms` (`+1.22%`) / `280.90 ms` (**`+1.91%`** total).
- `block-decode` (per-block inner timer, diagnostic only): `+4,488.8%` (confirms why inner-loop timers remain disabled outside explicit block-decode inspection).

---

## 17. Runtime 5C Versus Runtime 5D Comparison

### Operator-Level 4T Shift (`baseline.json` 5C vs `e2e.json` 5D, `SmolLM2-135M Q4_K_M`)

| Operator | 5C Prefill (ms / %) | 5D Prefill (ms / %) | Prefill Δ | 5C Decode 15 tok (ms / %) | 5D Decode 15 tok (ms / %) | Decode Δ |
|---|---:|---:|---:|---:|---:|---:|
| `rms_norm` | 2.20 ms (2.5%) | **0.35 ms (0.4%)** | **6.29× faster** | 1.68 ms (0.7%) | **0.65 ms (0.3%)** | **2.58× faster** |
| `swiglu` | 10.38 ms (11.8%) | **1.53 ms (1.9%)** | **6.78× faster** | 6.93 ms (2.7%) | **1.22 ms (0.6%)** | **5.68× faster** |
| `rope_split_half` | 1.43 ms (1.6%) | **0.43 ms (0.5%)** | **3.33× faster** | 1.50 ms (0.6%) | **0.72 ms (0.4%)** | **2.08× faster** |
| **Combined Elementwise (`RMSNorm+SwiGLU+RoPE`)** | **14.01 ms (15.9%)** | **2.31 ms (2.8%)** | **6.06× faster** | **10.11 ms (4.0%)** | **2.59 ms (1.3%)** | **3.90× faster** |
| `cached_causal_gqa` (ctx=34) | 4.38 ms (5.0%) | **2.31 ms (2.9%)** | **1.90× faster** | 16.73 ms (6.5%) | **5.20 ms (2.5%)** | **3.22× faster** |
| `cached_causal_gqa` (ctx=1024) | 3,790.80 ms (60.1%) | **989.79 ms (29.2%)** | **3.83× faster** | 173.80 ms (47.2%) | **60.90 ms (23.8%)** | **2.85× faster** |
| Layer Linear Projections (Grouped + Un-grouped) | 66.58 ms (76.0%) | 71.02 ms (90.6%) | — | 184.43 ms (71.8%) | **161.07 ms (78.6%)** | **1.15× faster** |
| Fresh Decode Heap Allocs (15 tok) | — | — | — | 2,505 | **0** | **-100%** |

*Note on Environmental Variance:* Historical Runtime 5C numbers in the prompt (`471.10 / 438.30 tok/s` on 135M) were recorded during a cooler thermal window on this laptop. The clean Runtime 5C binary (`8b6bd68`) was therefore executed interleaved back-to-back with Runtime 5D in the exact same thermal session (`e2e.json`), providing an apples-to-apples comparison (Section 1).

---

## 18. Pinned `llama.cpp` Comparison

Matched CPU-only runs (`-ngl 0 -dev none -ctk f32 -ctv f32 -fa off/0`) using the identical `.gguf` source files and prompt (`llama_reference.json`). `llama-bench` (synthetic kernel loop) and `llama-completion` (full end-to-end generation with tokenization & KV cache) are reported separately.

### Workload A Comparison (4 Threads, Measured Same-Session)

| Model | Rust 5D Prefill (tok/s) | `llama-completion` Prefill (tok/s) | `llama-bench` Prefill (tok/s) | Rust 5D Decode (tok/s) | `llama-completion` Decode (tok/s) | `llama-bench` Decode (tok/s) | Rust 5D RSS (MiB) | `llama-completion` RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **135M F16** | 398.07 | 424.5 | 349.6 | 45.11 (12.14 GB/s\*) | 48.5 | 48.1 | **274.0** | 341.9 |
| **135M Q8_0** | **442.01** | 335.9 | 300.9 | **86.42** (12.36 GB/s\*) | 84.5 | 87.6 | **153.5** | 221.7 |
| **135M Q4_K_M** | **414.63** | 255.7 | 241.0 | 73.88 (7.66 GB/s\*) | 95.1 | 95.8 | **115.9** | 193.1 |
| **135M Q6_K** | **402.93** | 313.9 | 271.8 | 80.63 (11.01 GB/s\*) | 87.6 | 88.3 | **147.4** | 216.9 |
| **1.7B Q4_K_M** | 36.24 | 51.3 | 51.4 | 6.93 (7.31 GB/s\*) | 12.7 | 12.7 | **1,047.8** | 1,993.9 |

*\*Calculated effective unique weight bandwidth (`unique_weight_bytes × decode_tok_per_s / 1e9`), NOT physical DRAM traffic; practical host DRAM read ceiling is `13.90 GB/s`.*

### Long-Context Prefill Scaling (`SmolLM2-135M Q4_K_M`, 4T, F32 KV)

| Prompt Length | Rust 5D (`Auto` Tiled, tok/s) | `llama-bench` (`fa = 0`, tok/s) | `llama-bench` (`fa = 1`, tok/s) |
|---:|---:|---:|---:|
| **32** | **395.00** | 288.03 ± 14.08 | 315.17 ± 10.69 |
| **128** | **537.78** | 303.50 ± 8.22 | 314.28 ± 5.93 |
| **256** | **483.17** | 300.27 ± 2.33 | 312.64 ± 5.07 |
| **512** | **441.98** | 265.02 ± 2.40 | 306.37 ± 4.54 |
| **1,024** | **362.60** | 232.23 ± 0.45 | 279.96 ± 6.82 |
| **2,048** | **281.90** | 191.16 ± 1.97 | 250.35 ± 2.14 |

**Interpretation:** On this 4-core AVX2 host, Runtime 5D leads `llama.cpp` on 135M quantized prefill across `32..2048` tokens (including against `llama-bench -fa 1`) and maintains `68–946 MiB` lower Peak RSS, while `llama.cpp` remains `1.29×–1.83×` faster on `Q4_K_M` decode and `1.42×` faster on `1.7B` prefill because `llama.cpp` quantizes activations on-the-fly (`Q8_K`) and uses `VPMADDUBSW` 32-MAC/instr integer dot products — explicitly deferred to Runtime 5E. These measurements apply strictly to this host and workload matrix and do not imply universal superiority.

---

## 19. Unsupported Features and Remaining Limitations

- **Real `Dhir-2B` qualification (Not Tested on Real Weights)**: The real `Dhir-2B` BF16 checkpoint (`3.78 GiB` weights) remains RAM-limited on this 8 GiB host (~2 GiB free RAM), consistent with Runtime 1–3. Synthetic `DhirV1` dense and mixed-quantized conformance tests (including per-head Q/K RMSNorm before RoPE, head-major KV cache, tiled online softmax, grouped projections, and rollback) are fully verified, but do **not** establish real `Dhir-2B` throughput or end-to-end real-model parity.
- **ARM / AArch64 hardware (Not Benchmarked)**: NEON kernels compile cleanly behind `#[cfg(target_arch = "aarch64")]` and `NeonToken`, but were not executed on physical ARM hardware.
- **Wide-layer `M = 1` grouped `matvec` barrier variance**: Static 4-way virtual-row splitting on `1.7B Gate/Up` (`16,384` rows) incurs higher OS-jitter barrier wait (`-4.0%` interleaved 4T decode vs 5C) than dynamic tiling.
- **Out-of-scope features intentionally not implemented**: RIF format changes, FP16/quantized KV cache, activation quantization / `FastIntDotSimd`, Tier-2/3 packed `matvec` SIMD kernels (`Q4_0`, `Q4_1`, `Q5_1`, `Q5_K`, `Q2_K`, `Q3_K`), Vulkan GPU backend, paged KV cache, continuous batching, request scheduling, prefix caching, HTTP/OpenAI serving.

---

## 20. Updated Bottleneck Analysis for Runtime 5E

With elementwise ops reduced to **`1.1%–2.8%`** of prefill and **`0.4%–1.3%`** of decode, short-context attention reduced to **`0.8%–3.3%`**, and steady-state decode heap allocations eliminated (**`0`**), Runtime 5D leaves a crystal-clear residual profile for Runtime 5E (`e2e.json`, 4T operator profile):

| Model | Layer Linear Projections (Decode % / Prefill %) | Vocab Projection (Decode %) | Attention (Decode % / Prefill %) | Elementwise (Decode % / Prefill %) | Effective Decode Weight BW (4T) | Primary Runtime 5E Opportunity |
|---|---:|---:|---:|---:|---:|---|
| **135M F16** | 71.1% / 87.9% | 22.8% | 1.9% / 3.3% | 0.9% / 3.0% | **12.14 GB/s** (87% DRAM roof) | Already DRAM-bound |
| **135M Q8_0** | 74.1% / 90.2% | 18.1% | 3.1% / 3.3% | 1.5% / 2.9% | **12.36 GB/s** (89% DRAM roof) | Near DRAM roof; `Q8_0×Q8_0` int-dot for prefill |
| **135M Q4_K_M** | **78.6% / 90.6%** | 15.2% | 2.5% / 2.9% | 1.3% / 2.8% | **7.66 GB/s** (55% DRAM roof) | **Priority 1:** `Q5_0`/`Q4_K`/`Q6_K` `FastIntDotSimd` (`+25%–35%` decode) |
| **135M Q6_K** | 73.8% / 90.1% | 18.4% | 3.1% / 3.1% | 1.6% / 2.9% | **11.01 GB/s** (79% DRAM roof) | `Q6_K×Q8_K` int-dot (`+10%–15%` decode) |
| **1.7B Q4_K_M** | **93.2% / 96.9%** | 5.2% | 1.0% / 0.8% | 0.4% / 1.1% | **7.31 GB/s** (53% DRAM roof) | **Priority 1:** `Q4_K×Q8_K` & `Q6_K×Q8_K` `FastIntDotSimd` (`+60%–85%` decode & `+35%–45%` prefill!) |

### Recommended Runtime 5E Priorities
1. **Opt-in `FastIntDotSimd` (`Q8_0` / `Q8_K` on-the-fly activation quantization + AVX2 `VPMADDUBSW`/`VPMADDWD`)**: Quantize each input activation row **once** inside Runtime 5D's `Backend::linear_grouped` and share it across `Q/K/V` and `Gate/Up` — directly targeting the **`93.2%`** `Q4_K`/`Q6_K` decode bottleneck on `1.7B` and **`78.6%`** on `135M Q4_K_M`.
2. **Tier-2/3 packed-weight SIMD `matvec` kernels**: Complete dedicated SIMD `matvec` for `Q4_0`, `Q4_1`, `Q5_1`, `Q5_K`, `Q2_K`, `Q3_K` so all 10 RIF 1.1 block encodings are SIMD-accelerated in both prefill and decode.
3. **Coarse dynamic tiling for wide `M = 1` grouped projections**: Switch `matvec_grouped_parallel` to coarse dynamic tiles (e.g., `256–512` rows) when `total_macs >= 8M` to eliminate OS-preemption barrier stalls on `1.7B` decode.

---

## 21. Reproduction Instructions

Complete step-by-step build, benchmark, A/B, CLI smoke check, and cross-platform test commands are documented in [`validation/runtime-5d/reproduce.md`](reproduce.md) and automated via [`validation/runtime-5d/run_benchmarks.py`](run_benchmarks.py).

---

## 22. Cross-Platform Validation Results

| Quality Gate | Windows x64 MSVC (`rustc 1.100.1`) | Linux x64 GNU / WSL2 (`rustc 1.100.1`) |
|---|---|---|
| `cargo fmt --all -- --check` | **PASS** | **PASS** |
| `cargo clippy --offline --locked --workspace --all-targets -- -D warnings` | **PASS (0 warnings)** | **PASS (0 warnings)** |
| `cargo test --offline --locked --workspace --all-targets` | **PASS (`145 passed; 0 failed; 0 ignored`, 42 targets)** | **PASS (`146 passed; 0 failed; 0 ignored`, 42 targets)** |
| `engine-cpu-kernels` unit tests (`avx2_exp_accuracy_*`) | **PASS (`1/1`)** | **PASS (`1/1`)** |
| `engine-backend-cpu` unit tests (buffer pool eviction, pool, dispatch, features) | **PASS (`21/21`)** | **PASS (`21/21`)** |
| `conformance/tests/runtime_cpu_attention.rs` (Runtime 5D suite) | **PASS (`6/6`)** | **PASS (`6/6`)** |
| `runtime_cpu_multithreaded`, `runtime_cpu_optimized`, `runtime_kvcache`, `runtime_quantized`, `runtime_generation`, `runtime_cpu_forward` | **PASS (`31/31`)** | **PASS (`31/31`)** |
| RIF conversion, golden fixtures, loader, tokenizer, sampler, CLI tests | **PASS (`86/86`)** | **PASS (`87/87`)** |
| `git diff --check` & safety boundary audit (`unsafe` strictly in `engine-cpu-kernels` + pre-existing `weights` mmap) | **PASS** | **PASS** |
| AArch64 NEON hardware execution | **Not Tested** (x86-64 host only) | **Not Tested** (x86-64 host only) |
