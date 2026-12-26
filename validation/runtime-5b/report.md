# Runtime 5B: Single-Threaded CPU Kernel Optimization & Qualification Report

## Scope & Deliverables

Runtime Milestone 5B optimizes single-threaded dense (`F32`, `F16`, `BF16`) and prioritized quantized (`Q8_0`, `Q5_0`, `Q4_K`, `Q6_K`) matrix computation kernels while preserving canonical RIF 1.1 weight storage, hardware-neutral model execution, portable release executables (`sse2`/`sse3` baseline), and the permanent bit-exact `#![forbid(unsafe_code)]` scalar reference implementation.

| Deliverable | Location | Safety / Policy |
|---|---|---|
| Isolated leaf SIMD kernel crate (`AVX2 + FMA + F16C`, `AVX2 + FMA`, `AArch64 NEON`, conflict-free `A_pack`) | [`cpu-kernels/`](../../cpu-kernels/src/lib.rs) (`engine-cpu-kernels`) | Approved isolated boundary (`#![deny(unsafe_code)]`, token-gated `#[target_feature]`, 0 external deps) |
| Encoding- & operation-aware CPU kernel dispatcher (`CpuExecutionMode`, `CpuKernelReport`, `CpuBackend`) | [`backend-cpu/src/dispatch.rs`](../../backend-cpu/src/dispatch.rs), [`backend-cpu/src/lib.rs`](../../backend-cpu/src/lib.rs) | `#![forbid(unsafe_code)]` |
| CLI `--cpu-mode <auto\|scalar\|optimized>` & active CPU/kernel reporting | [`cli/src/main.rs`](../../cli/src/main.rs) | `#![forbid(unsafe_code)]` |
| Benchmark & real-model parity harness (`micro`, `verify`, `e2e`) | [`conformance/examples/bench_cpu_profile.rs`](../../conformance/examples/bench_cpu_profile.rs) | `#![forbid(unsafe_code)]` |
| Operator & end-to-end conformance suite (all 10 encodings, dense boundaries, Llama/Dhir, rollback, isolation) | [`conformance/tests/runtime_cpu_optimized.rs`](../../conformance/tests/runtime_cpu_optimized.rs) | `#![forbid(unsafe_code)]` |
| Reproducible 5B qualification runner & raw measured JSON artifacts | [`validation/runtime-5b/run_benchmarks.py`](run_benchmarks.py), [`results/`](results/) (`micro.json`, `verify.json`, `e2e.json`) | Windows x64 MSVC (`rustc 1.100.1`) |
| Updated CPU Optimization Architecture & Runtime 5C Bottleneck Plan | [`docs/CPU_OPTIMIZATION_ARCHITECTURE.md`](../../docs/CPU_OPTIMIZATION_ARCHITECTURE.md) | Architecture spec |

All 14 pre-existing workspace crates retain `#![forbid(unsafe_code)]`. RIF 1.1 binary framing, Vulkan (`backend-vk`), concurrent serving (`scheduler`/`server`), multithreading (Runtime 5C), and activation quantization remain untouched.

---

## 1. CPU Kernel Dispatch & Safety Boundary Verification

### 1.1 Portable Binary Baseline vs Runtime-Dispatched Kernels

Verified from `validation/runtime-5b/results/micro.json` on the test host (**Intel Core i5-10300H**, Comet Lake-H, 4 physical cores / 8 logical threads, 32 KiB L1d / 256 KiB L2 / 8 MiB L3, single-channel 8 GiB DDR4-2933, Windows x64 MSVC `rustc 1.100.1`, `[profile.release]` `lto = "thin"`, `codegen-units = 1`):

| Property | `ScalarReference` (`--cpu-mode scalar`) | `Optimized` / `Auto` (`--cpu-mode optimized`) |
|---|---|---|
| **Compiled Baseline Features** | `sse2`, `sse3` (`compiled_baseline_tier = scalar`) | `sse2`, `sse3` (`compiled_baseline_tier = scalar`) |
| **Runtime-Detected Features** | `sse2, sse3, ssse3, sse4.1, sse4.2, avx, avx2, fma, f16c, bmi1, bmi2` | `sse2, sse3, ssse3, sse4.1, sse4.2, avx, avx2, fma, f16c, bmi1, bmi2` |
| **Best Hardware Tier** | `x86_64-avx2-fma-f16c` | `x86_64-avx2-fma-f16c` |
| **Active Execution Tier** | `scalar` | `x86_64-avx2-fma-f16c` |
| **Dense `matvec` (`F32` / `F16` / `BF16`)** | `scalar-ref` | `avx2-fma-nr4` / `avx2-fma-f16c-nr4` / `avx2-fma-bf16-nr4` |
| **Dense `matmul` (`F32` / `F16` / `BF16`)** | `scalar-ref` | `avx2-fma-apack-mr6nr2` / `avx2-fma-f16c-apack-mr6nr2` / `avx2-fma-bf16-apack-mr6nr2` |
| **Quant `matvec` (`Q8_0` / `Q5_0` / `Q4_K` / `Q6_K`)** | `scalar-ref` | `avx2-fma-f16c-fused-q8_0-nr4`, `avx2-fma-f16c-fused-q5_0-nr4`, `avx2-fma-fused-q4_k-nr4`, `avx2-fma-fused-q6_k-nr4` |
| **Quant `matvec` (remaining 6 encodings)** | `scalar-ref` | `scalar-ref` (automatic per-encoding fallback) |
| **Quant `matmul` (`Q8_0` / `Q5_0` / `Q4_K` / `Q6_K`)** | `scalar-ref` | `avx2-fma-apack-{q8_0,q5_0,q4_k,q6_k}-mr6nr2` |
| **Quant `matmul` (remaining 6 encodings)** | `scalar-ref` | `avx2-fma-apack-scalar-decode-mr6nr2` (conflict-free `A_pack` + AVX2 FMA) |
| **Additional Transformed Weight Memory** | `0 B` | **`0 B`** (canonical RIF 1.1 weights consumed in-place) |
| **Peak Temporary Buffer Memory (`A_pack`)** | `0 B` | **`35.1 KiB`** (`prompt = 34`) / **`66.0 KiB`** (`prompt = 128`, `MC = 64, KC = 256, stride = 264`) |

### 1.2 Key Algorithmic Optimizations Implemented

1. **Multi-row `NR = 4` `matvec` with 2× K-unrolling**: Processes 4 weight rows simultaneously against shared `x` loads with 8 independent YMM accumulators (`F32`, `F16` via hardware `F16C` `_mm256_cvtph_ps`, `BF16` via exact 16-bit shift) + software prefetch (`_mm_prefetch::<_MM_HINT_T0>`), saturating both Comet Lake FMA ports and the 1T DRAM read ceiling.
2. **Cache-blocked `MC=64 × KC=256 × NC=64` `matmul` with conflict-free `A_pack` & `MR=6, NR=2` micro-kernel**:
   - Eliminates Runtime 5A's 34× dense `F16` weight re-streaming: each weight tile is read and converted once across `MC = 64` tokens (`1×` total weight pass for `prompt <= 64`).
   - Breaks power-of-two L1d set-associativity conflict misses for K-quantized (`B = 256`) prefill matrices (`K = 2048`, `K = 8192`) by packing `X[m0..m0+mc, k0..k0+kc]` into contiguous `kc_stride = 264` floats (`1,056 B/row`, non-power-of-two).
   - Uses 12 YMM accumulators + 2 weight vectors + 1 activation vector = 15 YMM registers (zero spills), reaching **42.2–50.5 GFLOP/s single-threaded**!
3. **Fused `ExactFp32Simd` Quantized `matvec` (`Q8_0`, `Q5_0`, `Q4_K`, `Q6_K`)**:
   - Zero `[f32; B]` intermediate memory materialization and zero activation quantization.
   - `Q8_0` / `Q5_0`: Hardware `F16C` block-scale conversion + branchless AVX2 5-bit unpacking (`low4 + (bit == 0 ? -16 : 0)` via `_mm256_cmpeq_epi32` + `_mm256_slli_epi32::<4>`).
   - `Q4_K`: Algebraic scale/minimum factoring $\sum (d_s q_j - d_m) x_j = d_s \sum q_j x_j - d_m \sum x_j$ with precomputed 32-element activation sums reused across all $N$ output rows.
   - `Q6_K`: 256-bit parallel 4-plane unpacking (3 AVX2 loads per 128 weights) with per-16-element int8 scale factoring.
4. **Structural overhead reductions (`#![forbid(unsafe_code)]`)**: Workspace thin LTO (`lto = "thin"`, `codegen-units = 1`), zero-copy `Arc<[f32]>` `reshape`, reusable `A_pack` scratch buffer, and cached RoPE `inv_freq`.

---

## 2. Isolated Operator Microbenchmark Results (1T, Median of 3 Runs)

Measured with `bench_cpu_profile micro --cpu-mode scalar` vs `--cpu-mode optimized` (`validation/runtime-5b/results/micro.json`), compared against the Runtime 5A baseline (`validation/runtime-5a/results/micro.json`):

| Operator | Shape | Encoding | 5A Scalar (µs) | 5B Scalar (µs) | **5B Opt (µs)** | **vs 5A** | **vs 5B Scalar** | **5B Opt Rate** | **5B Opt Eff. BW** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_matvec` | `1×1536 · 1536×1536` | **F32** | 3,760.2 | 2,892.8 | **395.1** | **9.5×** | **7.3×** | **11.94 GFLOP/s** | 23.89 GB/s (L3) |
| `dense_matvec` | `1×1536 · 1536×1536` | **F16** | 6,715.4 | 4,741.3 | **224.8** | **29.9×** | **21.1×** | **20.99 GFLOP/s** | 20.99 GB/s (L3) |
| `dense_matvec` | `1×1536 · 1536×1536` | **BF16** | 3,902.2 | 2,751.3 | **275.3** | **14.2×** | **10.0×** | **17.14 GFLOP/s** | 17.14 GB/s (L3) |
| `dense_matmul` | `32×1536 · 1536×1536` | **F32** | 128,112 | 94,292 | **3,363.4** | **38.1×** | **28.0×** | **44.89 GFLOP/s** | 2.81 GB/s (wt) |
| `dense_matmul` | `32×1536 · 1536×1536` | **F16** | 288,737 | 149,397 | **3,507.3** | **82.3×** | **42.6×** | **43.05 GFLOP/s** | 1.35 GB/s (wt) |
| `dense_matmul` | `32×1536 · 1536×1536` | **BF16** | 189,081 | 88,570 | **3,576.7** | **52.9×** | **24.8×** | **42.22 GFLOP/s** | 1.32 GB/s (wt) |
| `quant_matvec` | `1×1536 · 1536×1536` | **Q8_0** | 4,542.3 | 2,910.6 | **196.8** | **23.1×** | **14.8×** | **23.97 GFLOP/s** | 12.73 GB/s (L3) |
| `quant_matvec` | `1×1536 · 1536×1536` | **Q5_0** | 5,612.6 | 6,989.1 | **426.0** | **13.2×** | **16.4×** | **11.08 GFLOP/s** | 3.81 GB/s |
| `quant_matvec` | `1×1536 · 1536×1536` | **Q4_K** | 5,020.1 | 3,359.0 | **394.5** | **12.7×** | **8.5×** | **11.96 GFLOP/s** | 3.36 GB/s |
| `quant_matvec` | `1×1536 · 1536×1536` | **Q6_K** | 5,896.4 | 4,697.0 | **313.2** | **18.8×** | **15.0×** | **15.07 GFLOP/s** | 6.18 GB/s |
| `quant_matmul` | `32×1536 · 1536×1536` | **Q8_0** | 65,754 | 43,260 | **3,566.1** | **18.4×** | **12.1×** | **42.34 GFLOP/s** | 0.70 GB/s (wt) |
| `quant_matmul` | `32×1536 · 1536×1536` | **Q5_0** | 74,422 | 45,561 | **3,121.4** | **23.8×** | **14.6×** | **48.37 GFLOP/s** | 0.52 GB/s (wt) |
| `quant_matmul` | `32×1536 · 1536×1536` | **Q4_K** | 123,033 | 84,964 | **3,247.0** | **37.9×** | **26.2×** | **46.50 GFLOP/s** | 0.41 GB/s (wt) |
| `quant_matmul` | `32×1536 · 1536×1536` | **Q6_K** | 119,749 | 81,673 | **2,988.3** | **40.1×** | **27.3×** | **50.53 GFLOP/s** | 0.65 GB/s (wt) |
| `vocab_proj` | `1×576 · 49152×576` | **F16** | — | 55,974.6 | **5,599.4** | — | **10.0×** | **10.11 GFLOP/s** | **10.11 GB/s (DRAM)** |
| `vocab_proj` | `1×576 · 49152×576` | **Q8_0** | — | 32,163.5 | **4,714.5** | — | **6.8×** | **12.01 GFLOP/s** | **6.38 GB/s (DRAM)** |
| `rope_split_half` | `1×9×64` | F32 | 88.2 | 1.86 | **1.42** | **62.1×** | 1.3× | 405.7 Melem/s | 3.25 GB/s |
| `reshape_copy` | `32×576 → 32×9×64` | F32 | 20.5 | 0.10 | **0.09** | **234×** | 1.2× | zero-copy `Arc` | — |

Notice that `Q4_K` and `Q6_K` `quant_matmul` (`46.5` and `50.5 GFLOP/s`) now **outperform** `Q8_0` `quant_matmul` (`42.3 GFLOP/s`), confirming that the Runtime 5A power-of-two L1d cache conflict aliasing in K-quantized prefill matrices has been completely eliminated.

---

## 3. End-to-End Qualification Across All Five Models (1T, Repeated Medians)

Executed using the exact Runtime 5A workload (`34`-token `STANDARD_PROMPT`, `16` generated tokens = `1` prefill + `15` incremental decode steps, `max_context = 512`, greedy, `profile = off`, repeated runs: 3× optimized / 2× scalar for 135M models; 2× optimized / 1× scalar for 1.7B).

### 3.1 Throughput, TTFT, Bandwidth & Memory Footprint (5A vs 5B Scalar vs 5B Optimized vs `llama.cpp` 1T)

| Model (RIF 1.1) | 5A Prefill (tok/s) | 5B Scalar Prefill (tok/s) | **5B Opt Prefill (tok/s)** | **Prefill vs 5A / 5B-S** | `llama.cpp` 1T Prefill | 5A Decode (tok/s) | 5B Scalar Decode (tok/s) | **5B Opt Decode (tok/s)** | **Decode vs 5A / 5B-S** | `llama.cpp` 1T Decode | **5B Decode Eff. BW** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SmolLM2-135M F16** | 4.63 | 4.73 | **144.97** | **31.3× / 30.6×** | 145.95 | 3.75 | 3.61 | **31.06** | **8.3× / 8.6×** | 24.62 *(+26% faster)* | **8.36 GB/s** (90% 1T roof) |
| **SmolLM2-135M Q8_0** | 15.29 | 16.45 | **150.12** | **9.8× / 9.1×** | 150.78 | 5.37 | 5.87 | **42.23** | **7.9× / 7.2×** | 50.66 | **6.04 GB/s** (65% 1T roof) |
| **SmolLM2-135M Q4_K_M** | 10.75 | 12.52 | **145.92** | **13.6× / 11.7×** | 106.17 *(+37% faster)* | 4.75 | 3.43 | **29.91** | **6.3× / 8.7×** | 41.20 | **3.10 GB/s** (33% 1T roof) |
| **SmolLM2-135M Q6_K** | 12.32 | 12.84 | **151.83** | **12.3× / 11.8×** | 142.90 *(+6% faster)* | 4.39 | 5.33 | **41.59** | **9.5× / 7.8×** | 50.74 | **5.68 GB/s** (61% 1T roof) |
| **SmolLM2-1.7B Q4_K_M** | 0.51 | 0.55 | **10.01** | **19.8× / 18.1×** | 17.49 | 0.33 | 0.36 | **2.73** | **8.3× / 7.7×** | 7.02 | **2.88 GB/s** (31% 1T roof) |

### 3.2 Latency (TTFT, Decode ms/tok) & Memory Residency (Peak RSS, Transformed & Temp Buffers)

| Model | 5A TTFT (s) | **5B Opt TTFT (s)** | **TTFT Speedup** | 5A Decode (ms/tok) | **5B Opt Decode (ms/tok)** | 5A Peak RSS (MiB) | **5B Opt Peak RSS (MiB)** | `llama.cpp` 1T RSS (MiB) | Transformed Weights | Peak Temp Buffer (`A_pack`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SmolLM2-135M F16** | 7.349 | **0.235** | **31.3×** | 266.90 | **32.20** | 272.48 | **272.66** | 340.91 | `0 B` | `35.1 KiB` |
| **SmolLM2-135M Q8_0** | 2.224 | **0.227** | **9.8×** | 186.14 | **23.68** | 151.90 | **151.93** | 220.71 | `0 B` | `35.1 KiB` |
| **SmolLM2-135M Q4_K_M** | 3.164 | **0.233** | **13.6×** | 210.66 | **33.43** | 114.41 | **114.32** | 191.31 | `0 B` | `35.1 KiB` |
| **SmolLM2-135M Q6_K** | 2.759 | **0.224** | **12.3×** | 227.98 | **24.04** | 145.82 | **146.00** | 215.00 | `0 B` | `35.1 KiB` |
| **SmolLM2-1.7B Q4_K_M** | 67.265 | **3.397** | **19.8×** | 3,028.67 | **366.34** | 1,043.11 | **1,043.89** | 1,991.45 | `0 B` | `35.1 KiB` |

Peak working set RSS changed by **< 0.8 MiB (< 0.1%)** across all five models relative to Runtime 5A, retaining the **68–948 MiB RSS advantage** over `llama.cpp`.

### 3.3 Post-5B Operator-Level Breakdown (`ProfilingMode::Operator`, 5B Optimized)

#### Prompt Prefill (`34` tokens, 1 forward pass)

| Operator | 135M F16 (ms / %) | 135M Q8_0 (ms / %) | 135M Q4_K_M (ms / %) | 135M Q6_K (ms / %) | 1.7B Q4_K_M (ms / %) |
|---|---:|---:|---:|---:|---:|
| **Layer `matmul` (dense / quant)** | 182.89 (83.60%) | 205.29 (83.53%) | 199.26 (83.77%) | 173.47 (83.40%) | 3,508.93 (94.00%) |
| **`cached_causal_gqa`** | **14.42 (6.59%)** | **16.66 (6.78%)** | **16.68 (7.01%)** | **14.43 (6.94%)** | 56.86 (1.52%) |
| **`swiglu`** | **8.94 (4.09%)** | **11.04 (4.49%)** | **9.96 (4.19%)** | **8.77 (4.21%)** | 48.15 (1.29%) |
| **`vocab_output_projection`** | 5.53 (2.53%) | 5.31 (2.16%) | 4.68 (1.97%) | 4.71 (2.26%) | 37.34 (1.00%) |
| **`rms_norm`** | 1.79 (0.82%) | 2.01 (0.82%) | 2.10 (0.88%) | 1.80 (0.87%) | 8.80 (0.24%) |
| **`rope_split_half`** | 1.22 (0.56%) | 1.47 (0.60%) | 1.49 (0.63%) | 1.29 (0.62%) | 3.21 (0.09%) |
| **`reshape_copy`** | **0.00 (0.00%)** | **0.00 (0.00%)** | **0.00 (0.00%)** | **0.00 (0.00%)** | **0.00 (0.00%)** |
| **Phase Wall Total** | **218.76 ms** | **245.76 ms** | **237.87 ms** | **208.01 ms** | **3,733.06 ms** |

#### Incremental Decoding (`15` steps, positions `34..48`)

| Operator | 135M F16 (ms / %) | 135M Q8_0 (ms / %) | 135M Q4_K_M (ms / %) | 135M Q6_K (ms / %) | 1.7B Q4_K_M (ms / %) |
|---|---:|---:|---:|---:|---:|
| **Layer `matvec` (dense / quant)** | 369.73 (74.41%) | 244.81 (72.69%) | 387.33 (79.89%) | 273.38 (73.75%) | 5,059.40 (92.76%) |
| **`vocab_output_projection`** | **94.89 (19.10%)** | **64.10 (19.03%)** | **67.28 (13.88%)** | **67.32 (18.16%)** | **297.91 (5.46%)** |
| **`cached_causal_gqa`** | **17.35 (3.49%)** | **15.24 (4.52%)** | **16.53 (3.41%)** | **16.43 (4.43%)** | 59.34 (1.09%) |
| **`swiglu`** | 4.37 (0.88%) | 3.85 (1.14%) | 4.23 (0.87%) | 4.24 (1.14%) | 17.41 (0.32%) |
| **`rms_norm` + `rope_split_half`** | 2.69 (0.54%) | 2.19 (0.65%) | 2.38 (0.50%) | 2.37 (0.64%) | 5.55 (0.11%) |
| *Embedded `tensor_alloc_scratch`* | *2.23 ms (9,060 allocs)* | *1.90 ms (9,060 allocs)* | *1.93 ms (9,060 allocs)* | *1.95 ms (9,060 allocs)* | *4.27 ms (7,260 allocs)* |
| **Phase Wall Total (15 steps)** | **496.92 ms** | **336.76 ms** | **484.82 ms** | **370.67 ms** | **5,454.38 ms** |

### 3.4 Context-Length (`ctx = 128`) & Stochastic Sampling Sensitivity

| Run (`SmolLM2-135M`, 5B Optimized) | Prefill (5A → 5B Opt) | Decode (5A → 5B Opt) | **`cached_causal_gqa` Share (Pre / Dec)** | **Sample Time (16 tok)** |
|---|---:|---:|---:|---:|
| `Q4_K_M` Greedy (`ctx = 128`) | 11.44 → **134.83 tok/s (11.8×)** | 4.78 → **26.83 tok/s (5.6×)** | **17.98% / 9.54%** | 2.02 ms (0.13 ms/tok) |
| `F16` Greedy (`ctx = 128`) | 4.75 → **121.54 tok/s (25.6×)** | 3.63 → **23.40 tok/s (6.4×)** | **18.73% / 8.97%** | 2.15 ms (0.13 ms/tok) |
| `Q4_K_M` Stochastic (`T=0.7,k=40,p=0.9,rp=1.1`) | 12.37 → **143.43 tok/s (11.6×)** | 4.58 → **29.12 tok/s (6.4×)** | 6.44% / 3.46% | **60.60 ms (3.79 ms/tok)** |

---

## 4. Numerical Correctness & Documented Tolerances

### 4.1 Real-Model Parity (`bench_cpu_profile verify`, 5B Optimized vs Scalar Reference)

| Qualified Model | Active Tier | Prefill Max Abs Err | Prefill Mean Abs Err | Prefill Cosine Sim | Top-1 / Top-5 Match | Decode Step-1 Max Abs Err | Greedy Token Parity |
|---|---|---:|---:|---:|---|---:|---:|
| **SmolLM2-135M F16** | `x86_64-avx2-fma-f16c` | **`4.10e-5`** | `3.59e-6` | **`1.000000000`** | Exact / Exact | **`6.96e-5`** | **`16 / 16`** |
| **SmolLM2-135M Q8_0** | `x86_64-avx2-fma-f16c` | **`3.91e-5`** | `3.18e-6` | **`1.000000000`** | Exact / Exact | **`4.96e-5`** | **`16 / 16`** |
| **SmolLM2-135M Q4_K_M** | `x86_64-avx2-fma-f16c` | **`6.87e-5`** | `4.54e-6` | **`1.000000000`** | Exact / Exact | **`5.05e-5`** | **`16 / 16`** |
| **SmolLM2-135M Q6_K** | `x86_64-avx2-fma-f16c` | **`6.48e-5`** | `4.19e-6` | **`1.000000000`** | Exact / Exact | **`6.01e-5`** | **`16 / 16`** |
| **SmolLM2-1.7B Q4_K_M** | `x86_64-avx2-fma-f16c` | **`5.72e-5`** | `2.65e-6` | **`1.000000000`** | Exact / Exact | **`6.87e-5`** | **`16 / 16`** |

### 4.2 Documented Numerical Tolerance Contract (`ExactFp32Simd`)

1. **`ScalarReference` mode**: `0.0` (bit-for-bit identical to independent RIF 1.1 FP32 decoding and Runtime 4).
2. **Dense & Quantized `ExactFp32Simd` (`AVX2 + FMA + F16C` / `AVX2 + FMA` / `NEON`)**:
   - **Sources of difference vs scalar**: (a) single-rounding hardware FMA (`_mm256_fmadd_ps`) vs separate binary32 multiply + add, (b) 8-lane SIMD horizontal tree reduction vs sequential column accumulation, and (c) algebraic factoring of `Q4_K` sub-block scale/minimum and `Q6_K` block scale `d`.
   - **No activation quantization** is introduced in Runtime 5B.
   - **Verified operator bounds**: `<= 5e-5` absolute + `2e-5` relative for `F32`/`F16`/`BF16` and `Q4_0`–`Q5_K`/`Q8_0`; `<= 2.5e-4` (synthetic random large-scale cancellation) for `Q6_K`/`Q3_K` (`<= 1 ULP` of the dot-product L1 norm).
   - **Verified 24–30 layer real-model bounds**: `<= 7.0e-5` max abs error across 49,152 vocabulary logits (`cos >= 0.999999999`, `16/16` exact greedy match across all 5 models).

---

## 5. Remaining Bottleneck Analysis for Runtime 5C

With single-threaded dense and Tier-1 quantized matrix kernels now running at `42–50.5 GFLOP/s` in prefill and up to `90%` of the 1T DRAM roof on `F16` decode, the post-5B operator profile reveals the exact next bottlenecks for **Runtime 5C (Multithreading + Secondary Bottlenecks)**:

| Rank | Remaining Bottleneck (Measured Post-5B) | Empirical Impact After 5B | Recommended Action (Runtime 5C+) |
|---:|---|---|---|
| **1** | **Single-threaded execution (1 of 4 physical cores)** | Still `73%–94%` of phase wall time in matrix projections; `1.7B Q4_K_M` decode runs at `2.88 GB/s` (vs `13.9 GB/s` 4T DRAM roof = `4.8×` headroom!) and `135M Q4_K_M` decode at `3.10 GB/s`. | **Runtime 5C**: Persistent `CpuThreadPool` (physical-core default `P = 4` for decode, configurable up to `8` for prefill, caller-as-worker-0, cache-line-aligned row/tile partitioning with bit-identical `1T` vs `NT` determinism). Expected `~2.8×–3.6×` speedup on prefill and `~2.5×–3.3×` on compute-bound quantized decode! |
| **2** | **Scalar `cached_causal_gqa` attention at medium/long context** | Already **6.6%–7.0%** of prefill at `ctx = 34`, jumping to **18.0%–18.7%** of prefill and **9.0%–9.5%** of decode at **`ctx = 128`** (projected `> 40%` at `ctx = 512` once 4T GEMM accelerates `3×`!). | **Runtime 5C/5D**: Parallelize across query heads (grouped by `kv_head`) + AVX2 `QK^T` dot / `PV` axpy / vectorized softmax + head-major private `CpuKvCache` layout `[kv_heads, capacity, head_dim]`. |
| **3** | **Scalar `swiglu` + `rms_norm` + `rope_split_half`** | `swiglu` is now **4.1%–4.5%** of 135M prefill (`8.8–11.0 ms`); combined elementwise ops are **5.5%–6.0%** of 135M prefill and will double in share after 4T GEMM. | **Runtime 5C/5D**: AVX2 `rms_norm`, vectorized `swiglu` (degree-5 polynomial `exp_f32x8`), and precomputed RoPE `(cos, sin)` tables. |
| **4** | **Stochastic sampler (`O(V log V)` full sort + `HashSet`)** | **`3.79 ms/tok`** (`60.6 ms` / 16 tok) — now **~11% of 135M decode latency** and will jump to **~25%–35%** once 4T decode reaches `~80–90 tok/s`! | **Runtime 5C**: `O(V)` `select_nth_unstable_by` for `top_k` + zero-`HashSet` repetition penalty (`< 0.15 ms/tok`, `#![forbid(unsafe_code)]`, bit-exact!). |
| **5** | **Activation heap allocation churn (`~604 allocs/tok`)** | `9,060` heap allocations / `24.4 MiB` across 15 decode steps (`~2 ms` now; contention risk across threads in 5C). | **Runtime 5C**: Bounded reusable `CpuBufferPool` slab (zero steady-state decode allocations). |
| **6** | **4-bit/5-bit `ExactFp32Simd` decode compute density (`Q4_K`, `Q5_0`)** | On `1.7B Q4_K_M`, 1T decode runs at `2.73 tok/s` (`2.88 GB/s`) vs `llama.cpp` 1T `7.02 tok/s` (`7.39 GB/s`) because `ExactFp32Simd` unpacks to 8× FP32 lanes while `llama.cpp` quantizes activations to `Q8_K` and executes 32× int8 MACs/instruction (`VPMADDUBSW`). | **Runtime 5C** 4T parallelism lifts `ExactFp32Simd` `1.7B Q4_K_M` to `~8.5–10 tok/s` (`~9–10.5 GB/s`, 70–75% of DRAM roof with zero activation quant error!). **Runtime 5E**: Optional, explicitly selectable `FastIntDotSimd` (`Q8_0`/`Q8_K` activation quantization + `VPMADDUBSW`) to close the final bandwidth gap on 1T/4T. |

---

## 6. Cross-Platform Workspace Validation

Verified across all 15 workspace crates (with `#![forbid(unsafe_code)]` preserved on all 14 existing crates and `#![deny(unsafe_code)]` + token-gated leaf intrinsics isolated inside `cpu-kernels/`):

| Check | Windows x64 MSVC (`rustc 1.100.1`) | Linux x64 GNU / WSL (`rustc 1.100.1`) |
|---|---|---|
| `cargo fmt --all -- --check` | Passed | Passed |
| `cargo clippy --offline --locked --workspace --all-targets -- -D warnings` | Passed (0 warnings) | Passed (0 warnings) |
| `cargo test --offline --locked --workspace --all-targets` | **Passed (124 passed, 0 failed)** | **Passed (125 passed, 0 failed)** |

