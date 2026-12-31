# CPU Optimization Architecture & Runtime 5B–5E Implementation Plan

**Status:** Runtime 5A–5E complete (final CPU optimization milestone qualified; ready for Runtime Milestone 6 native Vulkan GPU backend)
**Scope:** Independent Rust CPU backend (`engine-backend-cpu`), approved isolated leaf SIMD crate (`engine-cpu-kernels`), hardware-neutral `engine-backend` boundary, and `engine-sampler`
**Non-Goals (preserved unchanged):** RIF 1.1 wire format (`engine-format`), Vulkan execution (`backend-vk`), concurrent serving (`scheduler` / `server`), new quantization formats.

---

## 1. Measurement-Driven Problem Statement

Runtime Milestone 5A profiled the verified scalar CPU reference engine across all five qualified models (`SmolLM2-135M` F16, Q8_0, Q4_K_M, Q6_K; `SmolLM2-1.7B` Q4_K_M) on the test host (**Intel Core i5-10300H**, 4 physical cores / 8 logical threads, AVX2 + FMA + F16C, 32 KiB L1d / 256 KiB L2 / 8 MiB shared L3, single-channel 8 GiB DDR4-2933, Windows x64 MSVC `rustc 1.100.1` / LLVM 23.1.5). See [Runtime 5A Profiling Report](../validation/runtime-5a/report.md) for full empirical tables.

### 1.1 Dominant Bottlenecks Quantified

| Rank | Bottleneck | Empirical Measurement (Runtime 5A) | Root Cause |
|---:|---|---|---|
| **1** | **Matrix-vector & matrix-matrix linear projections (layers + vocab head)** | **98.4%–99.8%** of total forward wall time across all 5 models (prefill: 98.5%–99.8%; decode: 98.9%–99.8%). | Single-threaded scalar loop `acc += w * xv` stalls on the 4-cycle Skylake/Comet Lake FADD latency chain (`0.70–1.25 GFLOP/s` vs ~160+ GFLOP/s AVX2+FMA 4-core compute roof), and baseline release build only enables `sse2`/`sse3`. |
| **2** | **Quantized block decoding & intermediate `[f32; B]` materialization** | **32.1%–59.3%** of incremental decode time (`Q8_0`: 32.1%, `1.7B Q4_K_M`: 33.9%, `135M Q6_K`: 35.3%, `135M Q4_K_M`: 59.3% dominated by `Q5_0`). | Unpacks packed nibbles/bit-planes into a stack `[f32; B]` array first, performs scalar software `f16_bits_to_f32`, then makes a second scalar pass to multiply-accumulate. |
| **3** | **Vocabulary output projection (`output.weight`) on small/medium models** | **18.3%–20.9%** of incremental decode on `SmolLM2-135M` (`[49152, 576]`), **6.8%** on `SmolLM2-1.7B` (`[49152, 2048]`). | Executes the same unparallelized, scalar single-row `matvec` over 49,152 vocabulary rows every decode step. |
| **4** | **Single-threaded execution & suboptimal thread utilization** | `0.52–0.78` average active cores (6.5%–9.8% of 8-thread capacity); compute phases peg exactly 1 logical core. | No worker thread pool or parallel row/tile partitioning. |
| **5** | **Cache-unaware prefill `matmul` (F16 weight re-streaming + L1d conflict aliasing)** | Dense `F16` prefill re-streams 6,885 MiB (34× weight size) at `4.63 tok/s` (`31.6×` behind `llama.cpp` 1T). `1.7B Q4_K` prefill runs at `0.51 tok/s` (`34.6×` behind `llama.cpp` 1T) and `Q4_K` `matmul` is `2×` slower per FLOP than `Q8_0` `matmul`. | Dense `matmul` loops token-major (`for t in 0..m`) instead of tiling weights across tokens. Quantized `matmul` for `B = 256` (`Q4_K`/`Q6_K`) walks `x[t * k + col]` across `t = 0..m` with power-of-2 stride `k * 4` (`8 KiB` for `K=2048`, `32 KiB` for `K=8192`), triggering L1d 8-way set-associativity conflict misses without activation packing. |
| **6** | **Secondary bottlenecks exposed once GEMM/GEMV accelerates 10×–30×** | (a) Stochastic sampler: **6.19–9.43 ms/tok** (`O(V log V)` full sort of 49,152 logits + per-step `HashSet`).<br>(b) Heap churn: **628–784 heap allocations/tok** (`1.8–5.8 MiB/tok`), including **96–120 full `reshape_copy` clones/tok**.<br>(c) `rope_split_half`: **88 µs/call** (`32` `powf` calls + 4 heap allocs repeated 60×/tok).<br>(d) `cached_causal_gqa`: `1.6%–1.8%` at `ctx = 128`, growing `O(ctx)` in decode and `O(seq²)` in prefill with strided token-major KV reads. | Acceptable while scalar decode takes `200–3,000 ms/tok`, but will consume **30%–60%** of decode latency once matrix projections drop to `11–80 ms/tok`. |

### 1.2 Hardware Roofline Analysis (Host Machine)

Empirical measurements from `bench_cpu_profile hardware` and `llama.cpp` (`ggml-cpu-haswell.dll`, build 13171) establish the exact physical limits of the single-channel DDR4-2933 host:

- **Theoretical DRAM peak** (1× 64-bit Micron DDR4-2933 DIMM): `23.47 GB/s`.
- **Empirical sustained DRAM read bandwidth** (64 MiB out-of-L3 buffer): **9.33 GB/s (1T)**, **13.40 GB/s (2T)**, **13.90 GB/s (8T)**.
- **Current scalar engine effective weight bandwidth** during decode: **0.26–0.70 GB/s** (**2%–5%** of the 13.9 GB/s practical DRAM roof).
- **Reference `llama.cpp` 4-thread decode effective weight bandwidth**: **10.05–13.01 GB/s** (**72%–94%** of the 13.9 GB/s practical DRAM roof!).
- **Hyper-Threading (SMT) divergence**: On `llama-bench`, 8 logical threads improve compute-bound prefill (`+14%` to `+75%` vs 4 threads), but **regress bandwidth-bound decode by `-2%` to `-16%`** on 4 of 5 models because SMT siblings thrash L1/L2 caches and add barrier synchronization on an already-saturated single memory channel.

**Architectural Consequence:** Decode optimization must first break the scalar compute/decode bottleneck via SIMD + fused dequantization (lifting single-thread effective throughput ~7×–15×) and then use **physical-core parallelism (`P = 4`)** to reach the ~11–13 GB/s DRAM bandwidth ceiling without SMT contention. Prefill optimization is compute- and cache-bound and scales across both SIMD width (`8×` FP32 lanes / `32×` int8 lanes on AVX2) and all available cores.

---

## 2. CPU Kernel Dispatch Architecture

### 2.1 Portable Runtime Feature Detection (Implemented in Runtime 5A)

Runtime feature detection is implemented in [`backend-cpu/src/features.rs`](../backend-cpu/src/features.rs) under `#![forbid(unsafe_code)]` using `std::arch::is_x86_feature_detected!` / `std::arch::is_aarch64_feature_detected!`, cached once per process via `std::sync::OnceLock`:

```text
CpuCapabilities::detect()
 ├── arch: X86_64 | Aarch64 | Other
 ├── logical_threads: available_parallelism()
 ├── runtime_features (CPUID / HWCAP) vs compiled_features (cfg!(target_feature))
 ├── best_hardware_tier:
 │     x86_64 : Avx512Vnni > Avx512 > Avx2FmaF16c > Avx2Fma > Sse42 > Scalar
 │     aarch64: NeonDotProd > Neon > Scalar
 │     other  : Scalar
 └── active_tier: resolved via ExecutionPolicy (Scalar in 5A; Auto/Override in 5D+)
```

### 2.2 Proof-Token Kernel Dispatcher (`CpuKernelDispatcher`)

> **Architectural reconciliation note:** Early Runtime 5A planning sketched a conceptual function-pointer struct (`CpuKernelTable`). The checked-in implementation (`backend-cpu/src/dispatch.rs`) instead uses an immutable `CpuKernelDispatcher` holding zero-sized capability proof tokens (`Option<Avx2FmaF16cToken>`, `Option<Avx2FmaToken>`, `Option<NeonToken>`) resolved once at `CpuBackend` construction via `CpuCapabilities::detect()`.

```text
CpuKernelDispatcher (immutable per CpuBackend, #![forbid(unsafe_code)])
 ├── mode: Auto | ScalarReference | Optimized
 ├── active_tier: SimdTier (runtime-detected or explicit override)
 ├── proof tokens: Option<Avx2FmaF16cToken>, Option<Avx2FmaToken>, Option<NeonToken>
 ├── Matrix ops: dense_matvec / dense_matmul / quant_matvec / quant_matmul
 ├── Grouped ops: matvec_grouped_parallel / matmul_grouped_parallel
 ├── Elementwise ops: rms_norm_parallel / swiglu_parallel / rope_parallel / add_parallel
 └── Attention primitives: dot_f32 / qk_scores_f32 / exp_sub_max_sum_f32 / softmax_inplace_f32 / scale_slice_f32 / pv_accum_f32
```

Key design properties:
1. **Portable single binary**: Default `cargo build --release` compiles without `-C target-cpu=native` (portable x86-64 / AArch64 baseline) while automatically dispatching `AVX2 + FMA + F16C`, `AVX2 + FMA`, or `NEON` at runtime via token-gated `#[target_feature(enable = "...")]` leaf functions in `engine-cpu-kernels`.
2. **Per-operator graceful fallback**: Any operator, dtype, or block encoding not specialized for the active tier automatically falls back to the `#![forbid(unsafe_code)]` scalar implementation, so all 10 RIF 1.1 block encodings and all 3 dense dtypes execute on every platform.
3. **Zero inner-loop dispatch overhead**: Feature detection runs once per process (`OnceLock`); token inspection happens once per operator/tile call rather than per element or block.
4. **Diagnostics (`CpuKernelReport`)**: Reports active tier, detected vs compiled features, per-encoding matrix kernels, elementwise kernels (`rms_norm` for F32/F16/BF16, `swiglu`, `rope`, `add`), KV cache layout, attention algorithm & tile size, grouped-projection toggle, and auxiliary memory counters (`transformed_weight_bytes == 0`, `peak_temp_buffer_bytes`, `peak_worker_scratch_bytes`, `peak_attention_scratch_bytes`, `rope_table_bytes`, `buffer_pool_*`).

---

## 3. Evaluation of Stable Rust, Safe SIMD, and the `unsafe` Code Policy

The workspace currently enforces `#![forbid(unsafe_code)]` across every crate, plus workspace lints `unsafe_op_in_unsafe_fn = "deny"` and `clippy::undocumented_unsafe_blocks = "deny"`. Before changing that policy for Runtime 5D, we evaluated all four implementation strategies available on stable Rust (`1.85` MSRV / `1.100.1` current toolchain):

| Approach | Stable Rust? | Runtime ISA Dispatch in Portable Binary? | Supports F16C / FMA / `VPMADDUBSW` / `VPSHUFB`? | `unsafe` Required? | Assessment |
|---|---|---|---|---|---|
| **1. `std::simd` (`portable_simd`)** | **No** (nightly-only) | Needs `#[target_feature]` wrappers | No `F16C`, no `VPMADDUBSW` | No (inside std) | **Rejected**: Violates stable Rust requirement and lacks quantized integer dot-product instructions. |
| **2. Pure safe auto-vectorized Rust** | **Yes** | **No** (LLVM only emits `sse2`/`sse3` unless compiled with `-C target-cpu=native` or called through `#[target_feature]` entry points) | Partial (cannot emit `F16C` from software `f16_bits_to_f32`; poor codegen for 4-bit/5-bit/6-bit K-quant bit-plane unpacking) | **No** | **Recommended for Runtime 5B & 5C** (cache blocking, buffer reuse, multi-threading, safe micro-restructuring) and as the permanent scalar fallback, but **insufficient alone** to close the 8×–35× single-threaded gap on quantized/F16 kernels. |
| **3. Safe SIMD crates (`wide`, `pulp`, `fearless_simd`)** | **Yes** | `wide`: No (compile-time only). `pulp`: Yes (internally uses `unsafe` `#[target_feature]` dispatch) | Limited: `wide` lacks `F16C` and quantized `u8×i8` dot intrinsics; `pulp` exposes raw intrinsics inside safe dispatch tokens | Encapsulated in external crate | **Not preferred as core dependency**: Adds external supply-chain dependency and still cannot express fused `Q4_K`/`Q6_K`/`Q5_0` `VPSHUFB`+`VPMADDUBSW`+`F16C` kernels cleanly without reaching into `std::arch`. |
| **4. Isolated `std::arch` intrinsics (`x86_64` / `aarch64`)** | **Yes** (100% stdlib, zero extra crates) | **Yes** (via `CpuCapabilities::detect()` + `#[target_feature(enable = "...")]`) | **Full**: `F16C`, `AVX2`, `FMA`, `VPSHUFB`, `VPMADDUBSW`, `VPMADDWD`, `AVX-512 VNNI`, `NEON`, `SDOT` | **Yes**, strictly localized to audited leaf SIMD functions | **Recommended for Runtime 5D–5E** with a strict, auditable safety boundary. |

### 3.1 Approved Safety Boundary Architecture (`engine-cpu-kernels`, Implemented in Runtime 5B)

Approved and implemented in Runtime Milestone 5B to enable runtime-dispatched `std::arch` SIMD intrinsics without weakening workspace-wide memory safety:

1. **Preserve `#![forbid(unsafe_code)]` across all 13 non-SIMD, non-snapshot workspace crates**:
   - `engine-backend-cpu`, `engine-tensor`, `engine-format`, `engine-kvcache`, `engine-backend`, `engine-models`, `engine-tokenizer`, `engine-sampler`, `engine-cli`, `engine-conformance`, `engine-backend-vk`, `engine-scheduler`, and `engine-server` all retain `#![forbid(unsafe_code)]`.
   - As of Runtime 5D.2.1, `engine-weights` enforces `#![deny(unsafe_code)]` and isolates the single audited read-only `MmapOptions::map` call exclusively inside `weights/src/snapshot.rs` (`PrivateSnapshot::into_readonly_map`, reused by both `MappedRifWeightSource` and `MappedSafetensors`; see [Weight Residency Architecture](WEIGHT_RESIDENCY_ARCHITECTURE.md)).
2. **Isolate intrinsics in the dedicated zero-dependency leaf crate `cpu-kernels/` (`engine-cpu-kernels`)**:
   - Enforces `#![deny(unsafe_code)]` at crate root, inherits workspace lints `unsafe_op_in_unsafe_fn = "deny"` and `clippy::undocumented_unsafe_blocks = "deny"`, and permits `#[allow(unsafe_code)]` exclusively on audited `#[target_feature]` leaf functions (`x86_64` `avx2,fma,f16c` / `avx2,fma` and `aarch64` `neon`) and their single-line dispatch calls.
3. **Mandatory safety invariants enforced on every leaf SIMD kernel**:
   - **Capability proof token gating**: Every SIMD entry point is a safe Rust function requiring a zero-sized capability proof token (`Avx2FmaF16cToken`, `Avx2FmaToken`, `NeonToken`) constructible *only* via `std::arch::is_*_feature_detected!`.
   - **Pre-validated bounds**: Safe wrappers assert exact slice lengths (`w.len() == n * row_bytes`, `x.len() == m * k`, `out.len() == m * n`, `k % block_elements == 0`) before entering any `unsafe` block.
   - **Unaligned loads by default**: Always use `_mm256_loadu_ps` / `_mm256_loadu_si256` / `_mm_loadu_si128` / `vld1q_f32` (eliminating UB on unaligned packed block strides such as 22-byte `Q5_0` or 144-byte `Q4_K` blocks).
   - **Zero `transmute` or lifetime fabrication**: All memory accesses use bounds-checked `.as_ptr()` / `.as_mut_ptr()` offsets with mandatory `// SAFETY:` documentation.
   - **Mandatory differential oracle**: Verified against the `#![forbid(unsafe_code)]` `CpuReferenceBackend` scalar oracle across all 10 block encodings, all 3 dense dtypes, vector/tile boundaries, Llama & Dhir models, and all 5 qualified SmolLM2 checkpoints (`max_abs <= 6.96e-5`, `cos = 1.000000000`, `16/16` greedy match).

---

## 4. Cache-Aware Dense and Quantized Matrix Operations

### 4.1 Decode (`M = 1`, `matvec`) — Multi-Row Output Tiling & Latency Hiding

In single-token decode, each weight matrix `[N, K]` is streamed once from L3/DRAM while the activation vector `x[K]` (`2.25 KiB` for `K=576`, `8 KiB` for `K=2048`, `32 KiB` for `K=8192`) stays resident in L1d/L2.

- **Problem in current scalar code**: Processes 1 output row at a time with 1 scalar `f32` accumulator (`acc += w * xv`). On Comet Lake-H, FADD/FMA has 4-cycle latency and 2/cycle throughput, so 1 accumulator utilizes at most `1/8 = 12.5%` of even a single scalar lane's FMA capacity!
- **Optimized design (`NR = 4` output rows per inner K loop)**:
  - Process `NR = 4` weight rows simultaneously against the same loaded `x` chunk (`x[c..c+32]` loaded once into 4 YMM registers, reused 4× across 4 weight rows).
  - Maintain `4` independent `ymm` vector accumulators (`acc0..acc3`, each 8 FP32 lanes = 32 partial sums, or 8 accumulators for `NR = 4` × 2 unroll) → completely hides the 4-cycle FMA latency and saturates both Port 0 and Port 1 FMA units!
  - Software prefetch (`_mm_prefetch::<_MM_HINT_T0>`) 2–4 blocks ahead in each of the 4 weight rows to hide DRAM row-buffer latency.
  - At row end, perform a single deterministic horizontal reduction (`hsum256_ps`) per accumulator.

### 4.2 Prefill (`M > 1`, `matmul`) — BLIS-Style Cache Blocking & Activation Packing

Runtime 5A exposed two severe prefill pathologies:
1. Dense `F16` `matmul` loops token-major (`for t in 0..m`), streaming 202.5 MiB of weights 34 times (**6,885 MiB** instead of 202.5 MiB).
2. Quantized `B = 256` `matmul` (`Q4_K`/`Q6_K`) accesses `x[t * k + col_start]` with power-of-2 row stride `k * 4` (`8 KiB` for `K=2048`, `32 KiB` for `K=8192`), thrashing the 8-way 32 KiB L1d cache and running `2×` slower per FLOP than `Q8_0` (`B = 32`).

- **Optimized design (`MC × KC × NC` blocked GEMM with packed activations `A_pack`)**:
  - Choose tile sizes targeting the Comet Lake-H cache hierarchy (parameterized at runtime by L1d/L2 size):
    - **`KC = 256`** (exact match to K-quant super-block size `256` and `8×` the `32`-element legacy block size!).
    - **`MR = 4`**, **`NR = 8`** (or **`MR = 6, NR = 8`**) register micro-kernel: holds `MR` activation broadcasts/vectors and `NR` decoded weight vectors / `MR × NR` accumulators in YMM registers (for `MR = 4, NR = 3` or `MR = 4, NR = 2` on 16-register AVX2, 8–12 accumulators + 4 scratch registers with zero spills!).
    - **`MC = 64`** (or `min(M, 64)`): Packed activation panel `A_pack` of size `MC × KC × 4 B = 64 × 256 × 4 = 64 KiB` — fits completely inside the **256 KiB per-core L2 cache**, with contiguous `MR`-interleaved layout `[KC, MR]` that **completely eliminates power-of-2 L1d conflict misses**!
    - **`NC = 64`** (per worker thread): Decoded/packed weight tile fits in L1d/L2 (`64 × 256 × 0.56 B = 9 KiB` packed `Q4_K`, or `64 × 256 × 2 B = 32 KiB` `F16`) and is read **exactly once** across all `MC` tokens!
  - **Dense `F16` / `BF16` / `F32` prefill**: Uses the exact same blocked `A_pack` loop — immediately eliminating `34×` redundant F16 weight streaming even before SIMD (Runtime 5B), and combining with `F16C` `_mm256_cvtph_ps` + AVX2 `FMA` in Runtime 5D!

---

## 5. Fused Quantized Computation Kernels

### 5.1 Eliminating Intermediate Block Materialization

In Runtime 4, `quant::matvec` calls `decode_*_block(block, &mut [f32; B])` and then loops over `buf[0..B]` to accumulate `acc += w * xv`. This incurs two L1 store/load passes per element and prevents keeping unpacked nibbles in registers.

Runtime 5D–5E introduces **two cleanly separated fused quantized kernel families**:

#### Mode A: `ExactFp32Simd` (Fused On-the-Fly Dequant + FP32 FMA — Default for Runtime 5D)
- **Inputs**: Packed RIF 1.1 weight block (`&[u8]`) + unquantized FP32 activation vector (`&[f32]`).
- **Operation**: Loads packed bytes into XMM/YMM registers, extracts nibbles/bit-planes/scales via AVX2 integer ops (`VPSHUFB`, `VPSRLW`, `VPAND`, `VPMOVSXBD`), converts scales via hardware `F16C` (`_mm256_cvtph_ps` / `_mm_cvtph_ps`), converts quants to FP32 (`_mm256_cvtepi32_ps`), and immediately fuses into `_mm256_fmadd_ps(w_f32, x_f32, acc)` **without writing `[f32; B]` to memory**.
- **Algebraic factoring**: For affine formats (`Q4_K`, `Q5_K`, `Q4_1`, `Q5_1`, `Q2_K`) where `w_i = ds * q_i - dm`, factor out the block/sub-block scale and minimum:
  $$\sum_{i=0}^{31} (d_s \cdot q_i - d_m) x_i = d_s \sum_{i=0}^{31} q_i x_i - d_m \sum_{i=0}^{31} x_i$$
  This moves scale multiplication and offset subtraction **out of the inner element loop** (saving ~50% of FP32 operations per block while preserving full FP32 activation accuracy!).
- **Accuracy**: Zero activation quantization error (`max_abs_err <= 3e-4` across 30 layers vs `ScalarReference`).

#### Mode B: `FastIntDotSimd` (On-the-Fly `Q8_0`/`Q8_K` Activation Quantization + Integer SIMD Dot — Runtime 5E)
- **Inputs**: Quantizes each activation row `x[K]` **once** per linear layer (shared across Q/K/V and across Gate/Up!) into `Q8_0` (for `Q4_0`/`Q5_0`/`Q8_0`) or `Q8_K` (for `Q4_K`/`Q5_K`/`Q6_K`/`Q2_K`/`Q3_K`) in the reusable scratch workspace.
- **Operation**: Computes 8-bit × 8-bit integer dot products in AVX2 using `VPMADDUBSW` (`_mm256_maddubs_epi16`, 32 MACs/instruction!) + `VPMADDWD` (`_mm256_madd_epi16`) + `VCVTDQ2PS` + `VFMADD231PS` per sub-block (and `VPDPBUSD` on AVX-512 VNNI or `SDOT` on AArch64 NEON).
- **Throughput**: Doubles/quadruples inner-loop throughput over FP32 FMA (`32` int8 MACs vs `8` FP32 MACs per instruction) — matching `llama.cpp`'s `ggml_vec_dot_q4_K_q8_K` / `ggml_vec_dot_q6_K_q8_K` / `ggml_vec_dot_q8_0_q8_0` compute efficiency while staying explicitly selectable against `ExactFp32Simd` and `ScalarReference`.

### 5.2 Empirical Encoding Priority Order

Derived directly from Runtime 5A per-encoding time breakdowns across all five qualified models:

| Priority Tier | Encodings | Measured Share Across Qualified Models (Runtime 5A) | Target Milestone |
|---|---|---|---|
| **Tier 1 (Critical)** | `F16`, `Q4_K`, `Q8_0`, `Q6_K`, `Q5_0` | Covers **>99.5%** of compute across all 5 qualified models:<br>• `SmolLM2-1.7B Q4_K_M`: `Q4_K` (76%–84%) + `Q6_K` (15%–24%)<br>• `SmolLM2-135M Q4_K_M`: `Q5_0` (56%) + `Q8_0` (19%) + `Q6_K` (12%–19%) + `Q4_K` (12%–21%)<br>• `SmolLM2-135M Q8_0`: `Q8_0` (99%)<br>• `SmolLM2-135M Q6_K`: `Q8_0` (57%–72%) + `Q6_K` (27%–40%)<br>• `SmolLM2-135M F16`: `F16` (99%) | **Runtime 5D** (`ExactFp32Simd`) + **Runtime 5E** (`FastIntDotSimd`) |
| **Tier 2 (High)** | `F32`, `BF16`, `Q4_0`, `Q4_1`, `Q5_1`, `Q5_K` | Covers dense HF checkpoints (`BF16`/`F32`, e.g. `Dhir-2B`) and `Q5_K_M` / legacy 4-bit/5-bit GGUFs | **Runtime 5D** (`F32`/`BF16`) + **Runtime 5E** (`Q4_0`–`Q5_K`) |
| **Tier 3 (Completeness)** | `Q2_K`, `Q3_K` | Extreme low-bit K-quants; retain exact scalar fallback until specialized | **Runtime 5E** |

---

## 6. Reusable Worker Thread Pool & Parallel Work Partitioning

### 6.1 Thread-Pool Architecture (`CpuThreadPool`)

Spawning OS threads per operator (`std::thread::scope`) is prohibitive for LLM decode: a 30-layer model executes **211 projections + 30 attention layers** per token; at 60 tok/s (`16.7 ms/tok`), each projection takes only **~70 µs**, whereas Windows thread spawn costs `30–100 µs`.

**Design (`backend-cpu/src/thread_pool.rs`, `#![forbid(unsafe_code)]`)**:
- **Persistent worker pool** owned by `CpuBackend` (or shared `Arc<CpuThreadPool>`), with `N - 1` background worker threads + the calling thread participating as worker `0` (zero main-thread handoff latency!).
- **Topology-aware default thread counts**:
  - **Decode default**: Physical core count (`4` on i5-10300H — avoiding the `-2%` to `-16%` SMT decode regression measured in Runtime 5A!). Detected via platform physical-core query with safe fallback to `(available_parallelism / 2).max(1)` when SMT is suspected, overridable via `CpuBackendConfig { decode_threads, prefill_threads }`.
  - **Prefill default**: Physical core count (configurable up to logical threads, since compute-bound prefill benefited from `-t 8` in `llama-bench`).
- **Low-latency hybrid spin-park dispatch**:
  - Shared `JobState` protected by an `AtomicU64` generation counter (padded to 64-byte cache lines via `#[repr(align(64))]` to eliminate false sharing).
  - Workers spin briefly (`~50–100 µs` using `std::hint::spin_loop()`) between consecutive operators within a single forward pass for **sub-microsecond dispatch latency**, then park on a `Condvar` when idle so an idle CLI/server consumes `0%` CPU.
  - Because the calling thread waits until the barrier completes before returning from each operator, job payloads can be scoped cleanly using a safe task-descriptor slot + `Mutex`/`AtomicPtr`-free indexed slice splitting (or `Send`-safe scoped dispatch), keeping `#![forbid(unsafe_code)]` intact.

### 6.2 Per-Operator Work Partitioning & Minimum Parallel Thresholds

| Operator | Partition Dimension | Tile Alignment | Minimum Work Threshold (1T fallback below) | False-Sharing Prevention |
|---|---|---|---|---|
| `matvec` (`M = 1`, layers + vocab head) | Output rows `0..N` | Multiples of `max(NR, 16)` (= 64 B output cache line!) | `N * K >= 65_536` MACs (always parallel on 135M+ layers; 1T on tiny unit-test fixtures) | Each worker writes a disjoint 64-byte-aligned slice of `&mut out[row_start..row_end]` |
| `matmul` (`M > 1`, prefill) | Output rows `N` (when `M < 32`) or 2D `(N_tiles, M_tiles)` (when `M >= 32`) | `NC` (multiple of `NR`), `MC` | `M * N * K >= 262_144` MACs | Disjoint output row ranges or tiled writes; `A_pack` shared read-only across workers |
| `cached_causal_gqa` (decode `q_seq = 1`) | Query heads `0..q_heads` (grouped by `kv_head` so sibling query heads share cached K/V in L1/L2!) | 1 `kv_head` group per chunk when `kv_heads >= P`, else 1 `q_head` | `q_heads * attend_len * head_dim >= 32_768` | Disjoint `[qh * head_dim .. (qh + 1) * head_dim]` output slices (64 B aligned for `head_dim >= 16`) |
| `cached_causal_gqa` (prefill `q_seq > 1`) | `(q_head, q_token_tile)` with dynamic scheduling (causal triangle load balancing!) | `16` query tokens per tile | `q_heads * q_seq * attend_len >= 16_384` | Dynamic atomic tile counter balances short early-token rows vs long late-token rows |
| `rms_norm`, `rope`, `swiglu`, `add` | Token rows `0..M` (prefill only; 1T for `M = 1` decode) | 16-element / 64 B chunks | `numel >= 16_384` | Disjoint row slices |

**Determinism Guarantee**: Every parallel operator partitions strictly along independent output elements (output rows `n` for GEMV/GEMM, query heads/tokens for attention) and never changes the inner reduction order along `K` or `head_dim`. Consequently, **1-thread and N-thread runs produce bit-for-bit identical floating-point results**!

---

## 7. Tensor & Activation Buffer Reuse

Runtime 5A measured **784 heap allocations / 1.81 MiB per decoded token** on `SmolLM2-135M` and **628 heap allocations / 5.80 MiB per decoded token** on `SmolLM2-1.7B` (plus **183.5 MiB** across 797 allocations during a single 34-token prefill on 1.7B), including **96–120 full `reshape_copy` `Vec::clone()` calls per token**.

### 7.1 Zero-Copy `reshape`

Change `CpuTensor` internal storage from `Vec<f32>` to a shared or move-friendly representation, or introduce `Arc<[f32]>` / `Cow`-like buffer sharing (while preserving `Backend::reshape(&self, input: &Self::Tensor, shape: Vec<usize>) -> Result<Self::Tensor>`):
- Storing `data: Arc<Vec<f32>>` (or `Arc<[f32]>`) inside `CpuTensor` makes `Backend::reshape` an **`O(1)` atomic refcount increment with ZERO data copy and ZERO heap allocation**, immediately eliminating all 1,440–1,800 `reshape_copy` clones per 15 decode tokens without modifying the hardware-neutral `Backend` trait!
- `slice_last_row` can similarly be zero-copy via `(data: Arc<[f32]>, offset: usize, len: usize)`!

### 7.2 Reusable Per-Execution Scratch Workspace (`CpuScratchPool`)

To eliminate the remaining ~500–650 `vec![0.0f32; ...]` allocations per token while preserving the immutable `&self` `Backend` trait signature:
- Maintain a **thread-local or backend-owned lock-free/pooled slab (`CpuBufferPool`)** of size-bucketed `Vec<f32>` buffers (and `Vec<u8>` buffers for `A_pack` and `Q8_K` quantized activations) that automatically return to the pool via a custom `Drop` handle (`PooledBuffer`) when intermediate `CpuTensor`s go out of scope!
- Because a transformer layer's intermediate tensors (`normed`, `q`, `k`, `v`, `attn`, `attn_out`, `gate`, `up`, `gated`, `mlp_out`) have only **4–5 distinct sizes** (`[m, hidden]`, `[m, q_width]`, `[m, kv_width]`, `[m, intermediate]`, `[1, vocab]`), a small pool of ~8 reusable buffers satisfies **100% of steady-state decode and prefill activations with ZERO OS/allocator calls**!
- Keep `PooledBuffer` cap bounded (e.g. `<= 64 MiB` cached scratch) so peak RSS does not inflate after a long prefill.

### 7.3 Precomputed RoPE Frequency & Trigonometric Cache

Runtime 5A showed `rope_split_half` spending **88 µs/call** (`5.3 ms/token` at 60 calls/token!) recomputing `theta.powf(...)` and allocating 4 `Vec<f32>`s on every single call.
- Cache `(theta_bits, head_dim) -> Arc<RopeCache>` inside `CpuBackend`, storing `inv_freq: Vec<f32>` and lazily extending precomputed `(cos[pos][i], sin[pos][i])` tables up to `max_context_len` (`2048 × 32 × 4 × 2 = 512 KiB` total for SmolLM2-135M!).
- Reduces `rope_split_half` per-token cost by **~50×** (from ~5.3 ms/tok in microbenchmark down to `< 0.1 ms/tok`).

---

## 8. Runtime 5D: SIMD Elementwise Kernels, Head-Major KV Cache, Tiled Attention & Grouped Projections

Runtime 5D eliminates the three non-GEMM bottlenecks surfaced by Runtime 5C profiling — scalar elementwise operators (`14.7%–15.7%` of 135M prefill), strided scalar attention (`15.6%` at `ctx = 128`, `60.1%` at `ctx = 1024`), and per-layer thread-pool synchronization (`4.3%–11.2%`) — plus a prefill-to-decode `CpuBufferPool` starvation defect (`2,520` fresh decode heap allocations in 5C reduced to `0`).

### 8.1 SIMD Elementwise Kernel Architecture & Numerical Approximation Policy

All AVX2/FMA elementwise and attention vector leaf kernels reside in `cpu-kernels/src/x86_avx2_elem.rs` (with NEON attention/vector primitives in `cpu-kernels/src/aarch64_neon.rs`) behind zero-sized capability proof tokens, preserving `#![forbid(unsafe_code)]` in `engine-backend-cpu` and all other crates:

1. **RMSNorm (`rms_norm_{f32,f16_f16c,f16_soft,bf16}_avx2`)**:
   - Handles both 2D `[seq, hidden]` layer norms and 3D `[seq, heads, head_dim]` Dhir per-head Q/K RMSNorm uniformly by reshaping logically to `[num_rows, last_dim]`.
   - Uses two independent AVX2 FMA accumulators (`sum0`, `sum1`, 16 floats/iter) with exact deterministic horizontal reduction and **exact** FP32 `1.0 / (mean_sq + eps).sqrt()` (no approximate `rsqrtps`).
   - Supports F32, F16 (`_mm256_cvtph_ps` with F16C, or software fallback without F16C), BF16 (`_mm256_slli_epi32(_, 16)`), unaligned slices, and arbitrary non-multiple-of-8 tails (`max_abs <= 4.47e-7` vs scalar).
2. **SwiGLU & Vectorized `exp_f32x8` Numerical Approximation Policy (`swiglu_f32_avx2`)**:
   - Computes `SwiGLU(gate, up) = (gate / (1 + exp(-gate))) * up` directly in registers with zero intermediate sigmoid tensor and exact `_mm256_div_ps`.
   - **Range-reduced `exp_f32x8`**: Uses two-part Cody-Waite range reduction (`r = (x - n * LN2_HI) - n * LN2_LO`), a **degree-7 Horner minimax polynomial** for $e^r$ on $[-\ln(2)/2, +\ln(2)/2]$, and **two-step exponent scaling** ($2^{n_{\text{hi}}} \cdot 2^{n_{\text{lo}}}$ with $n_{\text{hi}} = n / 2, n_{\text{lo}} = n - n_{\text{hi}}$) so full IEEE-754 subnormals down to $x \approx -103.972$ are reproduced accurately without premature underflow.
   - **Exceptional & boundary semantics**: Explicitly masks overflow ($x \ge 88.72283 \Rightarrow +\infty$), underflow ($x \le -103.972 \Rightarrow +0.0$), `NaN` propagation, and signed zeros (`±0.0`).
   - **Measured accuracy across 200,001 samples in `[-110.0, +95.0]`**: `max_abs = 2.38e-7`, `max_rel (nonzero) = 2.17e-7`, **`max_ulp = 2 ULP`**, exact `±0.0`, `±inf`, and `NaN`.
   - **Policy**: Any future approximation must be empirically audited against `CpuReferenceBackend` for max abs, max rel, ULP, boundary/special-value behavior, and full-model logit error; no approximate `rcp`/`rsqrt` substitutions are enabled without explicit tolerance verification.
3. **Split-Half RoPE & Bounded Lazy Trig Cache (`rope_apply_heads_f32_avx2`, `RopeTrigCache`)**:
   - Computes `(x0 * cos - x1 * sin, x1 * cos + x0 * sin)` across 8 lanes per half using AVX2 FMA, reusing one `(cos[pos], sin[pos])` row across all heads at each token position.
   - `CpuBackend` owns a bounded per-backend `RopeTrigCache` keyed by `(theta_bits, head_dim)` that grows lazily in `64`-position chunks using checked arithmetic, capped strictly at **`MAX_ROPE_CACHE_BYTES = 8 MiB`** (typical 135M/1.7B usage: `16–32 KiB`). Positions beyond the cached limit fall back cleanly to on-the-fly scalar `sin_cos()` without allocating or failing. Rotated Q/K tensors are never cached globally.
4. **Empirical Parallel Elementwise Thresholds (`backend-cpu/src/dispatch.rs`)**:
   - All parallel elementwise ops require `rows >= 16` (preventing parallel dispatch on single-token decode) plus empirically tuned element thresholds:
     - `SwiGLU` (compute-heavy `exp`/`div`): `>= 24,576` elements (`34×1536` achieves `2.28×` 4T speedup over 1T SIMD, `9.90×` over scalar).
     - `RMSNorm` / `RoPE` (2.5–3.7 Gelem/s AVX2 bandwidth-limited): `>= 131,072` elements (avoids 4T barrier overhead on `34×2048` where 1T takes `18.6 µs`).
     - `ResidualAdd` (memory-bandwidth bound): `>= 262,144` elements (avoids 4T barrier overhead on `34×2048` where 1T takes `18.8 µs`).

### 8.2 CPU-Private Head-Major KV Cache, Growth Strategy & Memory Accounting

`CpuKvCache` (`backend-cpu/src/kvcache.rs`) remains completely private behind `engine_backend::Backend::KvCache` and supports two layouts selectable in `CpuBackendConfig` (never exposed in `engine-models`):

- **`CpuKvCacheLayout::HeadMajor` (5D default for `Auto`/`Optimized`)**:
  - Per layer stores `kv_heads` independent `Arc<Vec<f32>>` key buffers and `kv_heads` value buffers (`[kv_heads][capacity_tokens, head_dim]`).
  - Logical length invariant: `vec.len() == layer.len * head_dim`, with pre-reserved capacity `>= capacity_tokens * head_dim`.
  - **Locality**: Every KV head streams at unit stride (`head_dim` floats/token) during both `QK^T` and `PV`, eliminating the `kv_heads × head_dim × 4 B` stride (`8 KiB`/token on `SmolLM2-1.7B`).
  - **Growth strategy**: Bounded geometric chunked growth (`plan_growth_capacity` via `KvCacheSpec`, checked arithmetic, `try_reserve_exact` across all layers/heads before updating `capacity_tokens`). Because unused tail slots are reserved rather than zero-filled, growth latency drops **1.8×–2.4×** vs `TokenMajor` (`72.6 ms` vs `175.2 ms` growing to `4,096` tokens on 135M; `273.0 ms` vs `499.8 ms` to `2,048` tokens on 1.7B) with **`0 B` physical padding** (`actual_vec_capacity_bytes == total_logical_allocated_bytes`).
  - **Memory accounting (`CpuKvCacheMemoryDetails`)**: Preserves exact logical FP32 sizing `layers × 2 × capacity_tokens × kv_heads × head_dim × 4` (sized strictly from `kv_heads`, never `query_heads`), while tracking committed tokens, allocated capacity, key bytes, value bytes, physical padding (`0 B`), actual `Vec` capacity bytes, growth count, bytes copied on relocation, and growth wall time.
  - **Transactional semantics**: Atomic `commit` / `O(1)` `truncate` `rollback`, `SequenceId` isolation, `reset` / `reset_for_sequence` capacity reuse, post-RoPE key storage, and strict budget/context/overflow error propagation.
- **`CpuKvCacheLayout::TokenMajor` (permanent `ScalarReference` & A/B baseline)**: Retains `[capacity_tokens, kv_heads, head_dim]` contiguous buffers.

### 8.3 Native SIMD & Tiled Online Softmax Grouped-Query Attention

`backend-cpu/src/kvcache.rs` implements three execution algorithms selectable via `CpuAttentionAlgorithm` (`Auto`, `ScalarBaseline`, `SimdStandard`, `SimdTiled`):

1. **`SimdStandard` (Conventional Vectorized Stable Softmax)**:
   - Uses 4-key simultaneous AVX2 `qk_scores_f32_avx2` (`score = dot(q, k) * scale`), vectorized `softmax_inplace_f32_avx2` (AVX2 max + `exp_f32x8` + sum + exact scale), and register-blocked AVX2 `pv_accum_f32_avx2` (`64`/`32`/`8` lane unrolling holding up to 8 YMM output accumulators across `V` rows).
   - Uses reusable per-worker `WorkerScratch::scores_buf` (zero heap allocation inside hot loops).
2. **`SimdTiled` (Native IO-Aware Bounded-Tile Online Softmax)**:
   - Avoids materializing `[q_heads, q_seq, context_tokens]` score matrices by using a fixed stack score tile `[f32; MAX_ATTENTION_TILE_SIZE]` (`<= 512 B`, **`0 B` dynamic heap attention scratch** regardless of context length!).
   - **Prefill (`q_seq > 1`)**: 2D `(BQ = 8 × BC)` blocking per query head. For each KV tile `[k0..k1)` (`BC = DEFAULT_ATTENTION_TILE_SIZE = 32`, empirically selected from `{16, 32, 64, 128}` because `K_tile + V_tile = 16 KiB` fits cleanly inside the 32 KiB L1d cache alongside `Q_tile` and `O_tile`), computes causal-masked scores, updates per-row running maximum $m' = \max(m, m_{\text{tile}})$, rescales previous $l$ and output accumulator by $\alpha = \exp(m - m')$, evaluates tile weights $p_j = \exp(s_j - m')$, accumulates $l' = \alpha l + \sum p_j$ and $O' = \alpha O + \sum p_j V_j$, and divides once by $l$ at the end. Fully masked causal tiles are skipped without producing `NaN`.
   - **Decode (`q_seq == 1`)**: GQA-grouped tiling (`queries_per_kv_head` query heads share each `K_tile` / `V_tile` load in L1d).
3. **Deterministic Thread-Count-Invariant Selection (`Auto`)**:
   - `resolve_attention_algorithm(configured, mode, layout, q_seq, end_pos)` depends **strictly on workload geometry and backend policy — never on thread count**:
     - `ScalarReference` → `ScalarBaseline`.
     - `TokenMajor` → `SimdStandard`.
     - `HeadMajor` + `Auto` → `SimdTiled` when `(q_seq >= 16 && end_pos >= 128)` or `(q_seq == 1 && end_pos >= 512)`, else `SimdStandard`.
   - Online softmax changes floating-point accumulation order relative to `SimdStandard`/`ScalarBaseline`, so `SimdTiled` is **not** bit-identical to `ScalarBaseline`, but satisfies `max_abs <= 6.58e-5`, `cos = 1.000000000`, `16/16` greedy match on real models, AND stays **bit-exact across 1/2/4/8 threads** for the same resolved algorithm!
   - **Complexity note**: Tiling reduces temporary score memory from $O(\text{ctx})$ to $O(B_C) = O(1)$ and improves L1/L2 cache locality, but full causal attention remains $O(\text{seq}^2 \cdot d)$ FLOPs in prefill and $O(\text{ctx} \cdot d)$ FLOPs/bytes per token in decode.

### 8.4 Hardware-Neutral Grouped Linear Projections & Activation Traffic Optimization

1. **Hardware-neutral `Backend::linear_grouped` (`backend/src/lib.rs`)**:
   - `LinearProjection<'a, W> { weight: &'a W, bias: Option<&'a W> }` allows `DecoderModel` (`models/src/decoder.rs`) to submit same-input independent projections (`Q/K/V` and `Gate/Up`) in one backend call without introducing CPU-specific types, concatenating weights, or breaking future Vulkan backends.
   - Provides a default sequential `Backend::linear` fallback (preserving full compatibility with `CpuReferenceBackend` and mock test backends).
   - Reduces per-layer projection dispatches from **7 to 4** (`Q/K/V` grouped, `O`, `Gate/Up` grouped, `Down`), cutting 30-layer 135M dispatches from `271 → 181` in prefill (`-33%`) and `3,375 → 2,025` across 15 decode tokens (`-40%`), and 24-layer 1.7B dispatches from `217 → 145` (`-33%`) and `2,895 → 1,815` (`-37%`).
2. **CPU grouped dispatcher (`backend-cpu/src/dispatch.rs`)**:
   - **Prefill (`M > 1`, `matmul_grouped_parallel`)**: Builds a unified `NR`-aligned dynamic tile queue across all projections in one pool dispatch (`6× workers` tiles), bounding per-worker output scratch to `<= 1 MiB` without splitting moderate prompts across extra `m`-strips. When the input strip fits within half of per-core L2 (`<= 128 KiB`), prepacks a single shared `PackedActivationStrip` (`cpu-kernels/src/lib.rs`) reused across all workers and projections; larger strips keep per-worker `kc = 256` L1/L2 panels hot privately.
   - **Decode (`M = 1`, `matvec_grouped_parallel`)**: Partitions the virtual concatenated row space `0..sum(N_p)` statically on 16-row boundaries across workers with zero atomic stealing and contiguous per-projection streaming. Preserves bit-exact parity vs independent execution and across `1/2/4/8T`, with `0 B` weight duplication.
3. **Activation memory traffic (`backend-cpu/src/buffer_pool.rs`)**:
   - Fixed Runtime 5C prefill-to-decode pool starvation by adding FIFO/LRU eviction (`MAX_POOL_BUFFERS = 32`, `<= 16 MiB` retained) so stale large prefill buffers no longer block small decode activations from returning to the pool, plus `checkout_overwrite(len)` to avoid redundant zero-fill on reused buffers under `#![forbid(unsafe_code)]`.
   - Steady-state decode heap allocations dropped from **2,505–2,520** per 15 tokens (5C) down to **`0`** (`99.93%` pool reuse hit rate).

### 8.5 Stochastic Sampler Optimization (`engine-sampler`, Completed in Runtime 5C)

- `Sampler::sample` applies repetition penalty in `O(|history|)` via sorted/deduped history indices and selects top-k candidates in `O(V)` via `slice::select_nth_unstable_by` before sorting only the top `k` logits, reducing stochastic sampling on `V = 49,152` from `9.43 ms` (5A) down to `0.22 ms/tok` (bit-exact, `#![forbid(unsafe_code)]`).

### 8.6 Compiler & Release Build Configuration

Workspace `[profile.release]` uses `opt-level = 3`, `lto = "thin"`, `codegen-units = 1` while keeping the target portable (no hardcoded `-C target-cpu=native`), relying exclusively on runtime CPU feature detection (`CpuCapabilities`).

---

## 9. Scalar Fallback & Reference Modes

To ensure correctness never regresses during optimization:

1. **`CpuReferenceBackend` remains permanently available** (`#![forbid(unsafe_code)]`, exact RIF 1.1 sequential binary32 accumulation) as the golden oracle for all tests and conformance tools.
2. **Explicit runtime execution modes** (`CpuExecutionMode`):
   - `Auto`: Selects `ExactFp32Simd` (Runtime 5D) or `FastIntDotSimd` (Runtime 5E, opt-in or validated default) using `CpuCapabilities::detect()`, falling back automatically to `ScalarReference` on unsupported ISAs or unspecialized encodings.
   - `ScalarReference`: Forces 100% `#![forbid(unsafe_code)]` scalar reference execution (`SimdTier::Scalar`, 1 thread).
   - `ExactFp32Simd`: Uses SIMD + threads with unquantized FP32 activations (strict accuracy mode).
   - `FastIntDotSimd`: Uses SIMD + threads with on-the-fly `Q8_0`/`Q8_K` activation quantization (maximum throughput mode).
3. **CLI & benchmark integration**: Expose `--cpu-mode <auto|scalar|fp32-simd|int-dot>`, `--threads <N>`, and `--threads-prefill <N>` in `engine generate` and `bench_cpu_profile` so users and CI can always compare optimized output directly against `scalar` on the exact same binary.

---

## 10. Prioritized Implementation Plan & Progress (Runtime 5B–5E)

```mermaid
flowchart LR
    M5A["5A: Profiling & Arch<br/>(Complete)"] --> M5B["5B: 1T Dispatch, Dense &<br/>Tier-1 Quant SIMD (Complete)"]
    M5B --> M5C["5C: Worker Thread Pool,<br/>Sampler & Buffer Pool (Complete)"]
    M5C --> M5D["5D: SIMD Attention, Elementwise<br/>& Head-Major KV Cache"]
    M5D --> M5E["5E: Optional FastIntDotSimd &<br/>Tier-2/3 Encoding Qualification"]
```

### Runtime 5B — Single-Threaded Dispatch, Dense & Tier-1 Quantized SIMD (**Complete**)
- **Delivered**:
  1. Approved isolated leaf crate `cpu-kernels/` (`engine-cpu-kernels`, `AVX2 + FMA + F16C`, `AVX2 + FMA`, `AArch64 NEON`), preserving `#![forbid(unsafe_code)]` across all 14 existing crates.
  2. Encoding- and operation-aware `CpuKernelDispatcher` + `CpuBackend` (`Auto`, `ScalarReference`, `Optimized`, explicit tier override, `CpuKernelReport`) with permanent `CpuReferenceBackend` scalar oracle.
  3. Dense `F32` / `F16` / `BF16` `NR = 4` `matvec` and conflict-free `A_pack` (`MC = 64, KC = 256, NC = 64`, `kc_stride = 264`, `MR = 6, NR = 2`) blocked `matmul` — eliminating 34× F16 weight re-streaming.
  4. Prioritized quantized `ExactFp32Simd` kernels (`Q8_0`, `Q5_0`, `Q4_K`, `Q6_K`) with fused `NR = 4` `matvec`, branchless `Q5_0` bit unpacking, `Q4_K` algebraic scale/min factoring, `Q6_K` 256-bit plane unpacking, and conflict-free `A_pack` `matmul` across all 10 encodings (with `0 B` transformed weights and `35.1 KiB` peak temp buffer).
  5. Workspace thin LTO (`lto = "thin"`, `codegen-units = 1`), zero-copy `Arc<[f32]>` `reshape`, and cached RoPE `inv_freq`.
- **Measured Single-Threaded Impact (i5-10300H, see [Runtime 5B Report](../validation/runtime-5b/report.md))**:
  - `SmolLM2-135M F16`: prefill `4.63 → 144.97 tok/s` (**31.3×**), decode `3.75 → 31.06 tok/s` (**8.3×**, **+26% faster than `llama.cpp` 1T**, `8.36 GB/s` = 90% of 1T DRAM roof).
  - `SmolLM2-135M Q8_0`: prefill `15.29 → 150.12 tok/s` (**9.8×**), decode `5.37 → 42.23 tok/s` (**7.9×**).
  - `SmolLM2-135M Q4_K_M`: prefill `10.75 → 145.92 tok/s` (**13.6×**, **+37% faster than `llama.cpp` 1T**), decode `4.75 → 29.91 tok/s` (**6.3×**).
  - `SmolLM2-135M Q6_K`: prefill `12.32 → 151.83 tok/s` (**12.3×**, **+6% faster than `llama.cpp` 1T**), decode `4.39 → 41.59 tok/s` (**9.5×**).
  - `SmolLM2-1.7B Q4_K_M`: prefill `0.51 → 10.01 tok/s` (**19.8×**, TTFT `67.3s → 3.40s`), decode `0.33 → 2.73 tok/s` (**8.3×**).
  - Real-model numerical accuracy: `max_abs <= 6.96e-5`, `cos = 1.000000000`, `16/16` exact greedy match across all 5 models, `< 0.1%` RSS delta.

### Runtime 5C — Reusable Worker Thread Pool, `O(V)` Sampler & Activation Buffer Pool (**Complete**)
- **Delivered**:
  1. Persistent reusable `CpuThreadPool` (`backend-cpu/src/thread_pool.rs`, `#![forbid(unsafe_code)]`) with caller-as-worker-0, `0` background OS threads at `1T`/`scalar`, 64-byte-aligned `WorkerSlot`s, Dekker `SeqCst` spin-park (`0.59 µs` 2T / `0.82 µs` 4T / `1.75 µs` 8T bare dispatch latency, `0%` idle CPU), `catch_unwind` panic/error propagation, safe nested-parallelism degradation, and clean `Drop` join.
  2. Physical-core-aware `ThreadCount::Auto` (`4` on 4C/8T i5-10300H; exact via Linux sysfs `/proc/cpuinfo` and safe SMT-aware estimation on Windows), plus explicit `--threads <auto|N>`, `--threads-prefill`, and `--threads-decode` CLI controls and full worker/scratch diagnostics.
  3. Workload-aware parallel execution with dynamic atomic tile work-stealing across dense & quantized `matvec`, `matmul` (`PartitionN` with `M`-strip bounding + `PartitionM` fallback), large `vocab_output_projection`, and `cached_causal_gqa` (grouped by `kv_head` in decode, causal-weight-balanced tiles in prefill) — **bit-for-bit identical (`0.0` diff)** across `1T`, `2T`, `4T`, and `8T`.
  4. Bounded reusable `CpuBufferPool` (`backend-cpu/src/buffer_pool.rs`, `<= 16 MiB` retained) eliminating `Arc::from(Vec)` double-allocations and reducing decode allocations by `72%`, plus bounded per-worker `WorkerScratch` (`<= 66 KiB` `a_pack`, `<= 1 MiB` `out_buf`, `<= 64 KiB` `scores_buf`) and stack-allocated `Q4_K` activation sums in `cpu-kernels`.
  5. `O(V)` `Sampler::sample` (`select_nth_unstable_by` + sorted-deduped repetition penalty), cutting `V = 49,152` stochastic sampling from `9.43 ms` (5A) / `3.79 ms` (5B) down to **`0.22 ms/tok`** (bit-exact).
- **Measured 4-Thread Physical-Core Impact (i5-10300H, see [Runtime 5C Report](../validation/runtime-5c/report.md))**:
  - `SmolLM2-135M F16`: prefill `165.23 → 471.10 tok/s` (**2.85× vs 1T, +2.7% faster than `llama-completion` 4T**), decode `31.02 → 47.37 tok/s` (`12.75 GB/s` = **92% of empirical DRAM roof**).
  - `SmolLM2-135M Q8_0`: prefill `187.69 → 428.03 tok/s` (**2.28× vs 1T, +10.8% faster than `llama-completion` 4T**), decode `48.95 → 76.50 tok/s` (`10.94 GB/s`).
  - `SmolLM2-135M Q4_K_M`: prefill `184.23 → 438.30 tok/s` (**2.38× vs 1T, +40.0% faster than `llama-completion` 4T**), decode `37.63 → 81.39 tok/s` (`86.44 tok/s` at 8T).
  - `SmolLM2-135M Q6_K`: prefill `209.78 → 444.33 tok/s` (**2.12× vs 1T, +24.6% faster than `llama-completion` 4T**), decode `48.24 → 89.96 tok/s` (**`12.29 GB/s`, matching `llama-completion` 4T `89.80 tok/s`**).
  - `SmolLM2-1.7B Q4_K_M`: prefill `14.71 → 39.01 tok/s` (**2.65× vs 1T**, TTFT `2.31s → 0.87s`), decode `3.39 → 8.67 tok/s` (`9.55 tok/s` / `10.06 GB/s` at 8T).
  - **Optimal default thread count**: Empirically confirmed at **physical core count (`4`)**, which beats `8T` on prefill for all `5 / 5` models (`+2%` to `+22%`) and on decode for all bandwidth-bound models (`F16`, `Q8_0`, `Q6_K`), with `< 1.7 MiB` RSS overhead vs `1T` (`69–949 MiB` smaller RSS than `llama.cpp`).

### Runtime 5D — SIMD Attention, Elementwise Kernels, Head-Major KV Cache & Grouped Projections (**Complete**)
- **Delivered**:
  1. AVX2+FMA+F16C SIMD elementwise & attention kernels (`cpu-kernels/src/x86_avx2_elem.rs`) + NEON attention primitives (`cpu-kernels/src/aarch64_neon.rs`): F32/F16/BF16 RMSNorm (`2.9×–15.3×`), SwiGLU with degree-7 Cody-Waite `exp_f32x8` (`max_ulp = 2`, `4.4×–9.9×`), split-half RoPE with bounded lazy `RopeTrigCache` (`<= 8 MiB`, `1.5×–2.7×`), residual add, 4-key `QK^T`, vectorized softmax, and register-blocked `PV`.
  2. CPU-private `HeadMajor` FP32 KV cache (`[kv_heads][capacity_tokens, head_dim]`) with `0 B` physical padding, `1.8×–2.4×` faster capacity growth, full memory/growth accounting, and atomic `O(1)` rollback (`TokenMajor` retained for `ScalarReference` & A/B testing).
  3. Native SIMD (`SimdStandard`) and 2D `(BQ=8 × BC=32)` KV-tiled online softmax (`SimdTiled`, `0 B` dynamic heap attention scratch) GQA with thread-count-invariant `Auto` selection (`3.3×–9.8×` faster attention in microbenchmarks).
  4. Hardware-neutral `Backend::linear_grouped` (Q/K/V and Gate/Up grouping in `DecoderModel`), CPU grouped dispatcher with shared `PackedActivationStrip`, and `CpuBufferPool` eviction + `checkout_overwrite` eliminating steady-state decode heap allocations (`2,505 → 0`).
  5. Extended `CpuProfiler` (`KvCacheGrowth`, `GroupedLinearProjection`, attention stage breakdown) and `CpuKernelReport` diagnostics (`+1.91%` overall operator profiling overhead).
- **Measured Impact (i5-10300H, same-session interleaved 5C vs 5D, see [Runtime 5D Report](../validation/runtime-5d/report.md))**:
  - **Short-prompt Workload A (34 prompt + 16 gen, 4T)**: Prefill improved across all 5 models by **`+5.9%` to `+23.1%`** (`+17.6%` to `+36.1%` at 8T); 135M decode improved `+1.7%` to `+11.3%` at 4T (`+3.9%` to `+23.5%` at 8T). Combined elementwise share of 135M 4T prefill dropped from **`15.1%–16.2%` → `2.8%–3.0%`**.
  - **Long-context scaling (`SmolLM2-135M Q4_K_M`, 4T)**: `ctx = 512` prefill `247.7 → 442.0 tok/s` (`+78.4%`), decode `53.9 → 68.3 tok/s` (`+26.6%`); `ctx = 1024` prefill `162.8 → 362.6 tok/s` (`2.23×`), decode `41.0 → 55.4 tok/s` (`+35.1%`); `ctx = 2048` prefill `97.0 → 281.9 tok/s` (**`2.91×`**, outperforming `llama-bench` `fa=0` `191.2` and `fa=1` `250.4 tok/s`), decode `25.4 → 50.4 tok/s` (**`1.98×`**); `ctx = 4096` achieves `217.9 tok/s` prefill and `36.8 tok/s` decode with **`0 B` heap attention scratch**.
  - **Correctness & memory**: `100%` bit-exact `2T/4T/8T vs 1T` across all 5 models and across `Auto`/`SimdStandard`/`SimdTiled`; `max_abs <= 9.54e-5`, `cos = 1.000000000`, `16/16` exact greedy match vs `ScalarReference`; `0 B` transformed weights; `< 0.5 MiB` (135M) / `< 2.8 MiB` (1.7B) RSS delta vs 5C.

### Known Limitations & Runtime 5E Integration Points
- **Remaining decode bottleneck (primary Runtime 5E target)**: On `SmolLM2-135M Q4_K_M` (`73.9 tok/s`, `7.66 GB/s` 4T), `SmolLM2-1.7B Q4_K_M` (`6.93 tok/s`, `7.31 GB/s` 4T / `9.42 tok/s`, `9.49 GB/s` 8T), and real **`Dhir-2B Q4_K_M`** (`5.17 tok/s`, `6.61 GB/s` 4T / `5.56 tok/s`, `7.11 GB/s` at split `P=4, D=8` — see [Runtime 5D.2 Report](../validation/runtime-5d2/report.md)), packed 4-bit/5-bit weight projections (`Q4_K`/`Q5_0`/`Q6_K`) remain compute-bound in FP32 dequantization at ~48%–68% of the `13.9 GB/s` DRAM roof. By contrast, real **`Dhir-2B Q8_0`** (`2.01 GiB` weights) reaches **`5.47 tok/s` (`11.80 GB/s`, 85% of DRAM roof)** at 4T physical cores and regresses `-14.1%` (`4.70 tok/s`) under 8T SMT, confirming the physical-core default for bandwidth-bound models and the value of Runtime 5E `FastIntDotSimd` for 4-bit models.
- **Grouped `matvec` load-balancing refinement (confirmed on real `Dhir-2B`)**: Static virtual-row partitioning in `matvec_grouped_parallel` cuts projection dispatches per layer from `7 → 4` (`-33%` to `-40%`) and improves prefill (`+1.3%` to `+2.4%` with `-20%` to `-43%` lower prefill sync on `Dhir-2B`), but on wide compute-heavy layers (`SmolLM2-1.7B` and `Dhir-2B` `Gate/Up`, `16,384` virtual rows at `K = 2,048`) causes decode barrier-wait amplification under OS jitter (`-3.4%` to `-5.3%` at 4T and `-10.1%` at 8T on `Dhir-2B Q4_K_M`, `-0.5%` at 4T / `-3.1%` at 8T on `Dhir-2B Q8_0`). Switching wide `M = 1` groups (`total_macs >= 8M`) to coarse dynamic tiles alongside Runtime 5E `FastIntDotSimd` kernels will recover that variance.
- **ARM hardware qualification**: AArch64 NEON elementwise/attention and GEMM kernels compile cleanly behind `#[cfg(target_arch = "aarch64")]` / `NeonToken`, but performance has not been benchmarked on ARM hardware in this milestone.
- **Unaccelerated Tier-2/3 `matvec` encodings**: `Q4_0`, `Q4_1`, `Q5_1`, `Q5_K`, `Q2_K`, `Q3_K` execute via the validated blocked SIMD `matmul` path for prefill and scalar-dequantized `matvec` for decode; Runtime 5E will add dedicated fused SIMD `matvec` kernels for all six plus opt-in `FastIntDotSimd` (`Q8_0`/`Q8_K` activation quantization + `VPMADDUBSW`/`VPMADDWD`, reusing `Backend::linear_grouped` so each input row is quantized **once** across `Q/K/V` and `Gate/Up`!).

### Runtime 5D.2.1 — Native Weight Residency, Private-Snapshot Mapping & Bounded Streaming (**Complete**)
- **CPU backend & kernel integration**:
  - `CpuWeight` (`backend-cpu/src/lib.rs`) wraps `engine_backend::SharedWeightBytes` so existing dense (`F32`/`F16`/`BF16`) and 10 packed block (`Q4_0`..`Q6_K`) scalar and AVX2/FMA/F16C/NEON kernels operate identically over owned `Vec<u8>` allocations (`Resident`/`Streaming`/`Hybrid`) and validated zero-copy `MappedPrivateSnapshot` slices (`Mapped`) with `0 B` transformed weights and zero hot-path overhead on the default `Resident` path.
  - `WeightResidencyManager`'s depth-1 asynchronous prefetch worker (`rif-weight-prefetch`) stages raw bytes completely outside `CpuBackend` and `CpuThreadPool`, eliminating any cross-pool lock inversion or deadlock while overlapping background snapshot reads with multithreaded CPU layer execution.
  - Tight-budget `OperatorGroup` streaming preserves `Backend::linear_grouped` when `Q/K/V` or `Gate/Up` fit the budget and falls back cleanly to equivalent sequential `Backend::linear` projections otherwise. See [Weight Residency Architecture](WEIGHT_RESIDENCY_ARCHITECTURE.md) and [Runtime 5D.2.1 Qualification Report](../validation/runtime-5d2-1/report.md).

### Runtime 5D.3 — Native Mixture of Experts (MoE) & Sparse CPU Execution (**Complete**)
- **Zero-regression dense preservation & kernel reuse**:
  - Sparse MoE execution reuses the existing scalar and AVX2/FMA/F16C/NEON dense (`F32`/`F16`/`BF16`) and 10 packed block (`Q4_0`..`Q6_K`) `matvec`, `matmul`, `linear_grouped`, `rms_norm`, `rope_split_half`, `swiglu`, and tiled `cached_causal_gqa` kernels verbatim with zero new `unsafe` code and zero overhead on dense decoder execution.
  - Adds three hardware-neutral `Backend` primitives (`zeros`, `gather_rows`, `scatter_add_weighted_rows`) implemented on `CpuBackend` via `CpuBufferPool::checkout_zeroed`, an `O(1)` zero-copy `Arc` clone fast-path for single-token `gather_rows`, and in-place `Arc::get_mut` accumulation for `scatter_add_weighted_rows`.
  - **Expert-grouped prefill (`seq_len > 1`)**: Gathers contiguous token batches per active expert and dispatches existing blocked SIMD `matmul` + grouped `Gate/Up` once per used expert while skipping all unused experts.
  - **Incremental decode (`seq_len == 1`)**: When all selected experts are resident (Resident mode or cached hits in Hybrid mode), dispatches all selected experts' `Gate/Up` projections in one `Backend::linear_grouped` call over the shared `[1, hidden]` input vector, cutting thread-pool wakeups while maintaining bit-exact parity across `1/2/4/8` threads and ascending-`expert_id` output aggregation. See [MoE Runtime Architecture](MOE_RUNTIME_ARCHITECTURE.md) and [Runtime 5D.3 Qualification Report](../validation/runtime-5d3/report.md).

### Runtime 5D.4 — Cross-Architecture Qualification, Hardening & Final Pre-5E CPU Baseline (**Complete**)
- **CPU Runtime Hardening**:
  - Fixed a multi-token thread-determinism edge case in `CpuKernelDispatcher::quant_matmul_prepacked` (`backend-cpu/src/dispatch.rs`): when wide quantized matrices (e.g., `Qwen2.5-0.5B` `V = 151,936`, `m = 7`, `m_strip = 3` → strips `3, 3, 1`) left a remainder strip of `ms == 1`, diverting `ms == 1` onto `quant_matvec` caused a `5.2e-6` (`1–2` ULP) 1T-vs-4T discrepancy on row `6` only. Keeping `ms == 1` remainder strips on the blocked GEMM kernel (while keeping true `m == 1` decode on `matvec_parallel`) restored `100%` (`0.0` diff) bit-exact `1T`/`2T`/`4T`/`8T` determinism across all quantized encodings (`Q8_0`, `Q5_0`, `Q4_K`, `Q6_K`).
  - Added Q/K/V additive bias support inside `Backend::linear_grouped` without allocating or cloning outputs (`backend-cpu/src/lib.rs`), keeping bias-free paths untouched (`0` regression on all 7 prior resident dense checkpoints and `+13.1%` decode / `+18.9%` prefill on `Dhir-5B MoE Q4_K_M` `2 GiB` hybrid).
- **Evidence-Based Runtime 5E Bottleneck Baseline (`validation/runtime-5d4/results/runtime_5e_baseline.json`, i5-10300H 4T)**:
  1. **Packed 4/5/6-bit `ExactFp32Simd` `matvec` compute roof**: On `1x1536 * 1536x1536`, `BF16` reaches `33.63 GB/s` and `Q8_0` reaches `12.77 GB/s` (~92% of the `13.9 GB/s` DDR4 roof), whereas **`Q4_K` reaches only `3.26 GB/s` (`11.60 GF/s`, `406.7 µs`)**, **`Q5_0` reaches `3.61 GB/s` (`10.51 GF/s`, `449.0 µs`)**, and **`Q6_K` reaches `5.57 GB/s` (`13.59 GF/s`, `347.3 µs`)** — **2.5×–4.3× below the DRAM bandwidth roof**. Real-model block-decode profiles confirm `Q5_0` accounts for **`63.4%`** of `Qwen2.5-0.5B Q4_K_M` decode (`vocab Q8_0 = 25.9%`, `Q6_K = 5.6%`, `Q4_K = 4.7%`), and `Q4_K` + `Q6_K` + `Q8_0` account for **`99.8%`** of `Dhir-5B MoE Q4_K_M` decode.
  2. **Grouped-projection static-partitioning decode regression**: End-to-end `--grouped-proj on` vs `off` measurements confirm decode slowdowns from static virtual-row partitioning in `matvec_grouped_parallel` (vs dynamic atomic tiles in `matvec_parallel`): `Qwen2.5-0.5B Q4_K_M` **`-5.56%` at 4T** (`sync 62.5 vs 52.9 ms`) and **`-14.83%` at 8T** (`sync 154.2 vs 93.3 ms`); `Dhir-2B Q4_K_M` **`-10.66%` at 4T** (`sync 213.8 vs 117.6 ms`, ~1.8× barrier stall); `Dhir-5B MoE Q4_K_M` (100% cache hit) **`-1.77%` at 4T** (`sync 170.4 vs 139.9 ms`).
  3. **MoE compute-bound vs storage-bound separation**: When experts fit in cache (`Dhir-5B MoE Q4_K_M` `2 GiB`, `100%` hit rate), router + top-k + dispatch + aggregation consume `< 0.1%` (`8.83 ms` total vs `21.37 s` scalar-profiled compute, `8.45 tok/s` SIMD 4T). When expert payload exceeds cache on SATA HDD (`OLMoE-1B-7B Q4_K_M`, `3.79 GiB` experts in `2 GiB` cache, `57.8%` hit rate), `expert_acquisition` (`126.95 s`) dominates compute (`23.20 s` scalar / `~1.9 s` SIMD) — strictly storage-bound, not a SIMD or router bottleneck.
  4. **Unaccelerated Tier-2/3 encodings**: `Q4_0`, `Q4_1`, `Q5_1`, `Q5_K`, `Q2_K`, `Q3_K` remain on scalar block-decode (`343–1,359 Melem/s`).

### Runtime 5E — Dynamic CPU Scheduling, Complete 10/10 Exact SIMD & Opt-In `FastIntDotSimd` (**Complete**)
- **Delivered**:
  1. **Phase 5E.0 (Baseline & 5D.4 Reconciliation)**: Captured fresh release baseline (`validation/runtime-5e/results/baseline.json`), verified independent pure-NumPy 4-step greedy parity for `OLMoE-1B-7B` (`[187, 187, 48062, 414]`, `4/4` exact), added 47 multi-codepoint Unicode 15.0 NFC conformance vectors + exhaustive 11,172 Hangul syllable round-trip tests in `tokenizer/src/nfc.rs`, and preserved `--allow-experimental-mapped` fail-closed pending maintainer approval.
  2. **Phase 5E.1 (Dynamic Workload-Aware CPU Scheduling & MoE Parallelism)**: Extended `CpuThreadPool` (`is_smt_oversubscribed`, zero-overhead-when-unprofiled `worker_imbalance_ratio`) and `CpuKernelDispatcher` (`GroupedScheduleStrategy::{DirectSerial, IndependentParallel, GroupedDynamic}`, `estimate_row_compute_cost`, `build_cost_weighted_tiles` with projection-boundary-preserving aligned dynamic tile work-stealing, `abort: AtomicBool` error cancellation). Added hardware-neutral `Backend::linear_batch` and `Backend::linear_exact` so MoE routers stay permanently exact while decode expert `down` projections and budget-headroom-bounded prefill expert waves run concurrently with deterministic ascending `expert_id` aggregation. Eliminated the 5D.4 grouped decode regression (`Dhir-2B Q4_K_M` grouped ON `7.07 tok/s` now beats OFF `6.98 tok/s`).
  3. **Phase 5E.2 (Complete 10/10 Exact FP32 SIMD Coverage)**: Completed native AVX2+FMA (+F16C) fused `NR=4` `matvec` and AVX2-decoded conflict-free `A_pack` (`MR=6, NR=2`) `matmul` for all 6 remaining encodings (`Q4_0`, `Q4_1`, `Q5_1`, `Q5_K`, `Q2_K`, `Q3_K`) in `cpu-kernels/src/x86_avx2_quant_ext.rs` (`25.9×–58.0×` matvec and `31.5×–100.1×` matmul speedups over scalar; `60/60` operator parity `PASS`; `transformed_weight_bytes == 0`).
  4. **Phase 5E.3 (Temporary Activation Quantization & Opt-In `FastIntDotSimd`)**: Implemented `Q8_0ActBlock` (`44 B / 32 elems`) and `Q8_KActBlock` (`292 B / 256 elems`) with strict `[-127, +127]` clamping, bit-exact `round_ties_even` AVX2 packers, non-finite rejection without clamping, saturation-free `VPMADDUBSW`+`VPMADDWD` AVX2 `NR=4` `hsum4` `matvec` and `MC=32` weight-reuse `matmul` kernels for **all 10 RIF 1.1 block encodings** (`0` integer error vs pure-safe `i64` reference on adversarial boundaries), execution-scoped `SharedPackedActivations` reuse (`0.15%–0.90%` packing overhead; `54.8–584 KiB` bounded scratch independent of context length up to `16,384` tokens), profiler telemetry, and opt-in CLI flag `--cpu-mode int-dot`. `Auto` remains `ExactFp32Simd`.
- **Measured Impact (i5-10300H 4T, see [Runtime 5E Report](../validation/runtime-5e/report.md) and [Performance Comparison](../validation/runtime-5e/performance-comparison.md))**:
  - **Alternating A/B/C (`5D.4 Exact` → `5E Exact` → `5E IntDot`)**:
    - `SmolLM2-135M Q4_K_M`: Decode `79.60 → 80.08 (+0.6%) → 113.21 tok/s` (**`1.41×`** vs 5E Exact; WL-A `126.70 tok/s`, `13.13 GB/s` = **94.5% of host DRAM roof**, beating `llama-bench` `104.47 tok/s` by `1.17×` on WL-B!).
    - `Qwen2.5-0.5B Q4_K_M`: Decode `23.29 → 23.76 (+2.0%) → 30.98 tok/s` (**`1.30×`**; WL-A `32.42 tok/s`; WL-B prefill `158.1 tok/s` = **`1.92×`** vs `llama-bench` `82.52 tok/s`).
    - `Dhir-2B Q4_K_M`: Prefill `32.19 → 33.40 (+3.8%) → 36.07 tok/s` (**`1.08×`**); Decode `6.57 → 7.04 (+7.1%) → 8.64 tok/s` (**`1.23×`** vs 5E Exact, **`1.31×`** vs 5D.4).
    - `SmolLM2-1.7B Q4_K_M` (WL-A/B): Prefill `35.0–36.2 → 38.8–40.8 tok/s` (`1.07×–1.17×`); Decode `8.07–8.26 → 10.12–10.16 tok/s` (`1.23×–1.25×`, `10.71 GB/s`, `89%` of `llama-bench` without weight repacking).
    - `Dhir-5B MoE Q4_K_M` (2 GiB hybrid): 5E Exact improved **`+19.4%`** prefill and **`+23.9%`** decode vs 5D.4; `int-dot` cut MoE `expert_compute_ms` by `1.26×` (`802.4 → 635.5 ms`), while overall hybrid decode stays storage-I/O-bound (`~51%` acquisition time).
  - **Accuracy & Qualification Gate**: `60/60` exact operator parity `PASS`; `60/60` integer-dot math parity `PASS` (`0` integer error); all 10 dense checkpoints and `Dhir-5B MoE` pass the `<= 2.0%` PPL gate (`SmolLM2-1.7B` passes at `+1.44%` / `0.9981` cosine on positions `1..62`, with position-0 massive-activation behavior isolated and documented); `OLMoE-1B-7B` (`64` experts, top-8 unnormalized) remains `EXPERIMENTAL` on `FastIntDotSimd` (`+3.81%..+5.41%` PPL shift, `FAIL` vs `<= 2.0%` gate) and `PASS` on `ExactFp32Simd`.
  - **Companion docs**: [CPU Execution Modes](CPU_EXECUTION_MODES.md) · [CPU Kernel Compatibility](CPU_KERNEL_COMPATIBILITY.md) · [Activation Quantization](ACTIVATION_QUANTIZATION.md) · [CPU Optimization Handoff](../validation/runtime-5e/cpu-optimization-handoff.md).

---

## 11. Correctness & Numerical Tolerance Strategy

Every optimization milestone (5B–5E) must satisfy a three-tier verification contract before merging:

### 11.1 Tolerance Budgets by Execution Mode

| Mode | Oracle | Operator-Level Max Abs Error | 30-Layer Full-Model Logit Error | Cosine Similarity | Greedy Token Parity Policy |
|---|---|---:|---:|---:|---|
| **`ScalarReference`** | Independent RIF 1.1 FP32 decode | **`0.0` (bit-exact)** | **`0.0` (bit-exact)** | `1.000000` | 100% bit-exact |
| **5B/5C Safe Blocked + Multi-threaded** (`1T` vs `NT`) | `ScalarReference` | `<= 1e-5` (reassociation) | `<= 2e-4` (and **`0.0`** between `1T` and `NT`!) | `>= 0.999999` | 100% match on top-1 margins `> 1e-2` |
| **5D `ExactFp32Simd`** (AVX2+FMA+F16C / NEON) | `ScalarReference` | `<= 5e-5` (FMA contraction + horizontal reduction + poly `exp`) | `<= 5e-4` (30-layer 135M), `<= 1e-3` (24-layer 1.7B) | `>= 0.99999` | 100% match on top-1 margins `> 2e-2`; exact top-5 set match |
| **5E `FastIntDotSimd`** (`Q8_0`/`Q8_K` act quant) | `ScalarReference` & `llama.cpp` | `<= 5e-3` (activation quantization noise) | `<= 5e-2` (expected; matches `llama.cpp` quantization error band) | `>= 0.999` | Top-1 match whenever top-1/top-2 margin `> 0.15`; perplexity delta `<= 0.05` vs `ScalarReference` |

### 11.2 Mandatory Conformance Gates per Milestone

1. **Differential kernel fuzzing**: For every dense dtype and all 10 block encodings, test randomized shapes (including non-multiple-of-`NR` tail rows, `M = 1, 2, 3, 7, 16, 33, 64`, `K = B, 2B, 3B`, finite subnormal scales, signed zeros, negative scales) against `ScalarReference`.
2. **Thread-count invariance test**: Assert bit-for-bit equality (`a.to_bits() == b.to_bits()`) between `threads = 1`, `threads = 2`, `threads = 4`, and `threads = 8` for every parallelized operator and full cached generation.
3. **Cached vs uncached parity**: Verify `prefill` + `decode_token` matches `forward_last_logits` within the mode's tolerance budget on both Llama (`LlamaV1`/`LlamaV2`) and Dhir (`DhirV1`, per-head Q/K RMSNorm before RoPE).
4. **Memory & rollback invariants**: Verify zero whole-model FP32 weight expansion (peak RSS overhead remains bounded), zero steady-state decode allocations in `CpuBufferPool`, and atomic KV rollback on fault injection.
5. **Cross-platform CI**: Run `cargo test --offline --locked --workspace --all-targets`, `cargo fmt --all -- --check`, and `cargo clippy --offline --locked --workspace --all-targets -- -D warnings` on both Windows x64 MSVC and Linux x64 (plus scalar-forced mode `--cpu-mode scalar`).
