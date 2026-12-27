# CPU Optimization Architecture & Runtime 5B–5E Implementation Plan

**Status:** Runtime 5A baseline, Runtime 5B single-threaded SIMD kernels, and Runtime 5C native multithreaded CPU inference complete; Runtime 5D SIMD attention & elementwise next  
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

### 2.2 Static Function-Pointer Kernel Table (`CpuKernelTable`)

Rather than branching on CPU features inside hot loops or requiring users to compile non-portable `-C target-cpu=native` binaries, `CpuBackend` will construct an immutable `CpuKernelTable` once at backend initialization:

```rust
pub struct CpuKernelTable {
    pub tier: SimdTier,
    pub mode: CpuExecutionMode,
    // Dense projections
    pub dot_f32: fn(&[u8], &[f32]) -> f32,
    pub dot_f16: fn(&[u8], &[f32]) -> f32,
    pub dot_bf16: fn(&[u8], &[f32]) -> f32,
    pub gemv_dense_rows: fn(DType, &[u8], &[f32], &mut [f32], usize, usize),
    pub gemm_dense_panel: fn(DType, &[u8], &[f32], &mut [f32], usize, usize, usize),
    // Quantized projections indexed by BlockEncoding (10 entries)
    pub quant_gemv_rows: [QuantGemvRowFn; 10],
    pub quant_gemm_tile: [QuantGemmTileFn; 10],
    // Activation / attention kernels
    pub rms_norm_row: fn(&[f32], &[u8], DType, f32, &mut [f32]),
    pub rope_apply_head: fn(&[f32], &[f32], &[f32], &mut [f32]),
    pub swiglu_slice: fn(&[f32], &[f32], &mut [f32]),
    pub add_slice: fn(&[f32], &[f32], &mut [f32]),
    pub attn_qk_dot: fn(&[f32], &[f32]) -> f32,
    pub attn_pv_axpy: fn(&mut [f32], &[f32], f32),
    pub softmax_inplace: fn(&mut [f32]),
}
```

Key design properties:
1. **Portable single binary**: Default `cargo build --release` works on any x86-64 / AArch64 host while automatically dispatching `AVX2 + FMA + F16C` (or `AVX-512` / `NEON`) at runtime via `#[target_feature(enable = "...")]` specialized leaf functions.
2. **Per-operator graceful fallback**: Any encoding or operator not yet specialized for a given SIMD tier automatically binds its `Scalar` entry in `CpuKernelTable`, so incremental rollouts across Runtime 5D–5E never break any of the 10 RIF 1.1 encodings.
3. **Zero dispatch overhead in inner loops**: Dispatch happens once per tile/row-block (not per element or per block).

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

1. **Preserve `#![forbid(unsafe_code)]` across all 14 existing workspace crates**:
   - `engine-backend-cpu`, `engine-tensor`, `engine-format`, `engine-weights`, `engine-kvcache`, `engine-backend`, `engine-models`, `engine-tokenizer`, `engine-sampler`, `engine-cli`, `engine-conformance`, `engine-backend-vk`, `engine-scheduler`, and `engine-server` all retain `#![forbid(unsafe_code)]`.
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

## 8. Optimized Prefill, Attention, Elementwise & Sampling

### 8.1 Head-Major KV Cache & Tiled Attention (Private to `CpuKvCache`)

Because `CpuKvCache` layout is completely private behind `Backend::KvCache`, we can optimize its layout without changing `engine-kvcache` or `engine-models`:
- **Current layout**: Token-major `[capacity_tokens, kv_heads, head_dim]`. During attention for a single KV head `kvh`, reading `s = 0..attend_len` jumps by `kv_heads * head_dim * 4` bytes every token (e.g., `8 KiB` stride on `SmolLM2-1.7B` with `32` KV heads!), wasting hardware prefetcher streams and L1d lines.
- **Optimized layout (Runtime 5E)**: Head-major `[kv_heads, capacity_tokens, head_dim]` (with `V` optionally stored transposed in `head_dim`-blocked tiles `[kv_heads, capacity_tokens/8, head_dim, 8]` or contiguous `[kv_heads, capacity_tokens, head_dim]` for AVX2 FMA `axpy`).
  - Appending 1 token copies `kv_heads` small contiguous `head_dim` vectors (`256 B` each).
  - Attending over `s = 0..attend_len` streams `K[kvh][0..attend_len]` and `V[kvh][0..attend_len]` with **unit stride (100% L1/L2 hardware prefetcher efficiency)**!
- **Online Tiled Softmax (FlashAttention-style) for Prefill**: For `q_seq >= 64`, tile `K/V` in blocks of `BC = 64` tokens (`64 × 64 × 4 = 16 KiB` fits in L1d) using online running `(max_m, sum_l)` rescaling — avoiding `O(seq_len)` score buffer growth and keeping attention cache-resident up to `ctx = 16,384`.
- **Vectorized `exp` in Softmax & SwiGLU**: Fast range-reduced degree-5 minimax polynomial `exp_f32x8` (max relative error `< 5e-7`, ~8× faster than scalar `libm::expf`).

### 8.2 Stochastic Sampler Optimization (`engine-sampler`)

Runtime 5A exposed `Sampler::sample` taking **6.19–9.43 ms/token** in stochastic mode (`T=0.7, top_k=40, top_p=0.9, rp=1.1`) on `V = 49,152`.
- **Fix 1 (Repetition penalty)**: Instead of allocating a `HashSet<u32>` and probing it `49,152` times per token, copy/adjust logits in one pass and apply repetition penalty only to the unique indices in `history_tokens` (using a small sorted/deduped `Vec<u32>` or reusable `Vec<u64>` visited bitset — `O(|history|)` instead of `O(V)`!).
- **Fix 2 (Top-k partial selection)**: When `top_k = Some(k)` with `k < V`, use `slice::select_nth_unstable_by(k - 1, ...)` in **`O(V)`** time, then sort only the top `k` candidates (`k = 40`) instead of sorting all `49,152` elements (`O(V log V)`)!
- **Fix 3 (Greedy + Top-p fast path)**: Only sort the subset of logits above `max_logit - 20.0` (since `exp(-20) ≈ 2e-9` cannot affect `top_p <= 0.9999`!) when `top_k` is `None`.
- **Expected impact**: Reduces stochastic sampling on `V = 49,152` from **~6.2–9.4 ms/tok** down to **< 0.15 ms/tok** (**>40× speedup**, 100% `#![forbid(unsafe_code)]`, bit-identical output!).

### 8.3 Compiler & Release Build Configuration

Current `[profile.release]` uses Cargo defaults (`opt-level = 3`, `lto = false`, `codegen-units = 16`), which prevents cross-crate inlining between `engine-tensor::quant::decode_*_block` and `engine-backend-cpu::quant::matvec_fixed`!
- **Recommended workspace `[profile.release]` (Runtime 5B)**:
  ```toml
  [profile.release]
  opt-level = 3
  lto = "thin"
  codegen-units = 1
  ```
- Keep the default target portable (do **not** hardcode `-C target-cpu=native` in `.cargo/config.toml`), relying on runtime CPU feature dispatch (`CpuCapabilities`) so release artifacts remain portable across all x86_64 / AArch64 hosts.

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

### Runtime 5D — SIMD Attention, Elementwise Kernels & Head-Major KV Cache (Next)
- **Scope (informed by post-5C 4T operator profile)**:
  1. Vectorize and parallelize `swiglu` (now **`10.9%–11.6%` of `135M` 4T prefill**!), `rms_norm`, and `rope_split_half` (`(cos, sin)` caching), targeting the combined **`14.7%–15.7%` scalar elementwise share** of 4T prefill.
  2. Address the remaining `ctx = 128` attention bottleneck (`15.4%–15.6%` of 4T prefill, `10.9%` of 4T decode) with head-major private `CpuKvCache` `[kv_heads, capacity, head_dim]`, AVX2 `QK^T` dot + `PV` axpy, vectorized softmax, and Flash-style tiled online softmax for long contexts (`ctx = 512..4096`).
  3. Batch same-input projections (`Q/K/V` and `Gate/Up`) to cut per-layer thread-pool barriers (`4.3%–11.2%` sync overhead at 4T) by `~40%`.

### Runtime 5E — Optional `FastIntDotSimd` & All-Encoding Qualification
- **Scope**:
  1. Complete SIMD `matvec` kernels for Tier-2/3 encodings (`Q4_0`, `Q4_1`, `Q5_1`, `Q5_K`, `Q2_K`, `Q3_K`) so all 10 RIF 1.1 encodings are SIMD-accelerated for both `matvec` and `matmul`.
  2. Implement opt-in `FastIntDotSimd` (`Q8_0` / `Q8_K` activation quantization + `VPMADDUBSW`/`VPMADDWD` on AVX2, `VPDPBUSD` on AVX-512 VNNI, `SDOT` on AArch64) behind an explicit `--cpu-mode int-dot` flag, closing the final compute gap on 4-bit/5-bit decode while keeping `ExactFp32Simd` and `ScalarReference` permanently available.
  3. Full Runtime 5 qualification report across `ScalarReference`, `ExactFp32Simd`, `FastIntDotSimd`, and upstream `llama.cpp` across all 5 models and context lengths `32`, `128`, `512`, `2048`.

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
