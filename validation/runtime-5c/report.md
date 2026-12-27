# Runtime 5C: Native Multithreaded CPU Inference Qualification Report

## Scope & Deliverables

Runtime Milestone 5C adds native, portable, reusable multithreaded CPU execution on top of Runtime 5B's SIMD kernels while preserving canonical RIF 1.1 weight storage, bit-for-bit floating-point invariance across thread counts (`1T` vs `2T`/`4T`/`8T`), the isolated SIMD `unsafe` boundary (`engine-cpu-kernels` only), and `#![forbid(unsafe_code)]` across all 14 remaining workspace crates.

| Deliverable | Location | Safety / Policy |
|---|---|---|
| Persistent reusable CPU worker thread pool (`CpuThreadPool`, `ThreadCount`, `WorkerScratch`, Dekker spin-park, panic/error isolation) | [`backend-cpu/src/thread_pool.rs`](../../backend-cpu/src/thread_pool.rs) | `#![forbid(unsafe_code)]` |
| Physical-core-aware topology detection (`physical_cores`, Linux sysfs `/proc/cpuinfo` exact + safe SMT fallback, `recommended_default_threads`) | [`backend-cpu/src/features.rs`](../../backend-cpu/src/features.rs) | `#![forbid(unsafe_code)]` |
| Bounded activation buffer reuse pool (`CpuBufferPool`, `PooledBuffer`, zero-copy `Arc` reshape) | [`backend-cpu/src/buffer_pool.rs`](../../backend-cpu/src/buffer_pool.rs) | `#![forbid(unsafe_code)]` |
| Workload-aware parallel matrix & vocab dispatcher (`ParallelWorkload`, dynamic atomic tile work-stealing, `PartitionN` / `PartitionM`) | [`backend-cpu/src/dispatch.rs`](../../backend-cpu/src/dispatch.rs), [`backend-cpu/src/lib.rs`](../../backend-cpu/src/lib.rs) | `#![forbid(unsafe_code)]` |
| Parallel causal GQA attention (grouped by `kv_head` in decode, causal-weight-balanced tiles in prefill, zero-copy `Arc` KV layers) | [`backend-cpu/src/kvcache.rs`](../../backend-cpu/src/kvcache.rs) | `#![forbid(unsafe_code)]` |
| Stack-allocated Q4_K activation sums (eliminating multi-worker heap contention) | [`cpu-kernels/src/x86_avx2.rs`](../../cpu-kernels/src/x86_avx2.rs) | Isolated leaf SIMD boundary |
| `O(V)` stochastic sampler (`select_nth_unstable_by` + sorted-deduped repetition penalty, bit-exact) | [`sampler/src/lib.rs`](../../sampler/src/lib.rs) | `#![forbid(unsafe_code)]` |
| CLI `--threads <auto\|N>`, `--threads-prefill`, `--threads-decode` & worker/scratch diagnostics | [`cli/src/main.rs`](../../cli/src/main.rs), [`cli/tests/cli.rs`](../../cli/tests/cli.rs) | `#![forbid(unsafe_code)]` |
| Multithreaded conformance & regression suite (all 3 dense dtypes, all 10 encodings, Llama/Dhir, tied/untied, error/panic handling, rollback, isolation) | [`conformance/tests/runtime_cpu_multithreaded.rs`](../../conformance/tests/runtime_cpu_multithreaded.rs) | `#![forbid(unsafe_code)]` |
| Reproducible 5C qualification harness & raw measured JSON artifacts | [`validation/runtime-5c/run_benchmarks.py`](run_benchmarks.py), [`results/`](results/) (`threading.json`, `verify.json`, `scaling.json`, `llama_reference.json`) | Windows x64 MSVC (`rustc 1.100.1`) |

RIF 1.1 binary framing (`engine-format`), Vulkan (`backend-vk`), concurrent request scheduling / continuous batching (`scheduler` / `server`), and precision-changing activation quantization (`FastIntDotSimd`) remain intentionally untouched.

---

## 1. Architecture Summary & Memory Safety Guarantees

### 1.1 Persistent Worker Pool & Scheduling Design

- **Zero per-op / per-token OS thread creation**: `CpuThreadPool::try_new(worker_count)` spawns `worker_count - 1` persistent background OS threads once at `CpuBackend` initialization (`0` background OS threads when `worker_count == 1` or `--cpu-mode scalar`). Calling thread `0` always executes directly inline, eliminating main-thread handoff latency.
- **Cache-line-isolated worker slots**: Each background worker owns a `#[repr(align(64))]` `WorkerSlot` with private atomic generation counters (`job_gen`, `done_gen`) and a single uncontended `Mutex<WorkerState>` combining mailbox and reusable `WorkerScratch` (eliminating false sharing and cutting lock operations in half).
- **Hybrid spin-park wakeup (Dekker `SeqCst` + `Condvar`)**: Workers spin briefly using `std::hint::spin_loop()` (`200 µs` on physical-core pools, `60 µs` on SMT-oversubscribed pools) to achieve **sub-microsecond 2T/4T dispatch latency**, then park at `0%` idle CPU without missed wakeups.
- **Dynamic tile work-stealing with aligned output regions**: Large `matvec` (`N >= workers * 128 && N * K >= 262_144`) and `matmul` `PartitionN` dynamically claim cache-line- and `NR`-aligned row tiles via a shared `AtomicUsize` cursor. This absorbs OS preemption jitter while keeping every output row's inner reduction **bit-for-bit identical** to single-threaded execution.
- **Workload-aware dispatch policies**:
  - `SingleTokenDecode` (`M = 1`): Encoding-aware `min_macs_per_worker` (`49,152` for dense/`Q8_0`, `32,768` for `Q4_K`/`Q5_0`/`Q6_K`, `16,384` for scalar-fallback encodings) prevents small projection tensors from paying barrier overhead.
  - `VocabProjection` (`M = 1, N >= 8,192`): Partitioned across `decode_threads` in aligned output tiles with reusable per-worker output slices (zero giant heap clones).
  - `PromptPrefill` (`M > 1`): `PartitionN` with `M`-strip bounding (`<= 1 MiB` per worker scratch) and automatic `PartitionM` fallback for narrow-`N` shapes; `A_pack` activation panels are computed once per strip per worker inside bounded `66.0 KiB` scratch.
- **Safe re-entrancy, error & panic propagation, and shutdown**: Thread-local `IN_WORKER_EXECUTION` and atomic `busy` guards degrade nested or concurrent parallel calls cleanly to inline serial execution (zero deadlocks, zero oversubscription). Worker `Err(BackendError)` and panics (`catch_unwind`) propagate cleanly as `BackendError::Execution` without hanging any barrier. `Drop` signals shutdown, wakes all parked workers, and joins every thread cleanly.

### 1.2 Memory Sharing & Bounded Scratch Invariants

- **Shared immutable weights & tied ownership**: All workers borrow `&[u8]` directly from shared immutable model weight slices; `transformed_weight_bytes = 0 B` and tied embedding/output `Arc` pointer equality is preserved unchanged.
- **Bounded per-worker scratch**: `WorkerScratch` caps retained `a_pack` at `66.0 KiB`, `out_buf` at `1.0 MiB` (`262,144` floats), and `scores_buf` at `64.0 KiB` (`16,384` floats) per worker, automatically shrinking oversized one-off buffers after completion.
- **Bounded activation buffer pool**: `CpuBufferPool` recycles intermediate `CpuTensor` allocations across layers/tokens (`MAX_POOL_RETAINED_BYTES = 16 MiB`, `MAX_POOL_BUFFERS = 24`, `MAX_SINGLE_POOLED_BYTES = 4 MiB`), eliminating hidden `Arc::<[f32]>::from(Vec<f32>)` double-allocations while preserving `O(1)` zero-copy `reshape`.

---

## 2. Thread-Pool Dispatch Overhead & Isolated Operator Micro-Scaling

Measured on the qualification host (**Intel Core i5-10300H**, Comet Lake-H, 4 physical cores / 8 logical threads, AVX2 + FMA + F16C, 32 KiB L1d / 256 KiB L2 / 8 MiB shared L3, single-channel 8 GiB DDR4-2933, empirical DRAM read roof `9.33 GB/s` 1T / `13.40 GB/s` 2T / `13.90 GB/s` 8T, Windows x64 MSVC `rustc 1.100.1`, portable release binary with `lto = "thin"`). Raw artifacts: [`validation/runtime-5c/results/threading.json`](results/threading.json).

### 2.1 Bare Thread-Pool Dispatch + Barrier Latency (`2,000` iterations, median of 3 runs)

| Active Workers | Background OS Threads | Dispatch + Barrier Overhead | Notes |
|---:|---:|---:|---|
| **1T** | 0 | **`0.031 µs`** (`31 ns`) | Direct inline execution (no pool wakeup or barrier) |
| **2T** | 1 | **`0.591 µs`** (`591 ns`) | Sub-microsecond spin-wake dispatch |
| **4T** | 3 | **`0.819 µs`** (`819 ns`) | Sub-microsecond physical-core dispatch |
| **8T** | 7 | **`1.753 µs`** (`1,753 ns`) | Hardware `PAUSE` SMT-friendly spin-wake |

### 2.2 Parallel Matrix & Vocabulary Operator Micro-Scaling (Median of 3 Runs)

| Operator | Shape | Encoding | 1T (µs) | 2T (µs / Spd / Eff) | **4T (µs / Spd / Eff)** | 8T (µs / Spd / Eff) | Peak Eff. BW |
|---|---|---|---:|---:|---:|---:|---:|
| `dense_matvec` | `1×1536 · 1536×1536` | **F16** | 231.9 | 96.9 (`2.39×`, L3) | **89.2 (`2.60×`, 65%)** | 57.6 (`4.03×`, 50%) | 81.97 GB/s (L3) |
| `quant_matvec` | `1×1536 · 1536×1536` | **Q8_0** | 235.5 | 103.1 (`2.29×`, L3) | **75.4 (`3.13×`, 78%)** | 49.8 (`4.73×`, 59%) | 50.32 GB/s (L3) |
| `quant_matvec` | `1×1536 · 1536×1536` | **Q5_0** | 453.2 | 309.1 (`1.47×`, 73%) | **174.4 (`2.60×`, 65%)** | 116.8 (`3.88×`, 49%) | 13.88 GB/s |
| `quant_matvec` | `1×1536 · 1536×1536` | **Q4_K** | 401.0 | 227.0 (`1.77×`, 88%) | **148.9 (`2.69×`, 67%)** | 87.8 (`4.57×`, 57%) | 15.12 GB/s |
| `quant_matvec` | `1×1536 · 1536×1536` | **Q6_K** | 315.0 | 225.3 (`1.40×`, 70%) | **130.0 (`2.42×`, 61%)** | 80.1 (`3.93×`, 49%) | 24.15 GB/s |
| `dense_matmul` | `32×1536 · 1536×1536` | **F16** | 4,226.3 | 2,788.0 (`1.52×`, 76%) | **1,532.1 (`2.76×`, 69%)** | 920.6 (`4.59×`, 57%) | 5.13 GB/s (wt) |
| `quant_matmul` | `32×1536 · 1536×1536` | **Q8_0** | 4,256.1 | 2,566.3 (`1.66×`, 83%) | **1,609.8 (`2.64×`, 66%)** | 1,004.4 (`4.24×`, 53%) | 2.50 GB/s (wt) |
| `quant_matmul` | `32×1536 · 1536×1536` | **Q4_K** | 3,422.5 | 2,024.5 (`1.69×`, 85%) | **1,398.3 (`2.45×`, 61%)** | 1,135.5 (`3.01×`, 38%) | 1.17 GB/s (wt) |
| `quant_matmul` | `32×1536 · 1536×1536` | **Q6_K** | 3,562.2 | 1,999.0 (`1.78×`, 89%) | **1,450.7 (`2.46×`, 61%)** | 1,355.3 (`2.63×`, 33%) | 1.43 GB/s (wt) |
| `vocab_proj` | `1×576 · 49152×576` | **F16** | 5,615.2 | 4,688.7 (`1.26×`, 63%) | **4,088.8 (`1.37×`, 34%)** | 4,146.2 (`1.35×`, 17%) | **13.85 GB/s (100% DRAM)** |
| `vocab_proj` | `1×576 · 49152×576` | **Q8_0** | 4,842.1 | 2,980.1 (`1.62×`, 81%) | **2,372.9 (`2.04×`, 51%)** | 1,860.5 (`2.60×`, 33%) | **16.17 GB/s (DRAM+L3)** |

### 2.3 `O(V)` Stochastic Sampler Improvement (`V = 49,152`)

| Sampler Benchmark (`V = 49,152`) | Runtime 5A (µs/call) | Runtime 5B (µs/call) | **Runtime 5C (µs/call)** | **Speedup vs 5A / 5B** |
|---|---:|---:|---:|---:|
| `sampler_greedy` | 78.0 | 74.1 | **71.7** | 1.09× / 1.03× |
| `sampler_stochastic` (`T=0.7, k=40, p=0.9, rp=1.1`) | 9,430.0 | 3,790.0 *(e2e)* | **219.6** (`0.22 ms`) | **42.9× vs 5A / 17.3× vs 5B** |

---

## 3. End-to-End Thread Scaling Across All Five Qualified Models (1, 2, 4, 8 Threads)

Executed with the identical Runtime 5A/5B workload (`34`-token `STANDARD_PROMPT`, `16` generated tokens = `1` prefill + `15` incremental decode steps, `max_context = 512`, greedy, `profile = off`, in-process `warmup = 1`, repeated medians: `5` reps for `135M` models, `3` reps for `1.7B`). Inference-only CPU utilization is measured from OS `GetProcessTimes` (`(total_cpu_s - load_only_cpu_s) / total_inference_wall_s`). Raw artifacts: [`validation/runtime-5c/results/scaling.json`](results/scaling.json).

### 3.1 Complete Thread-Scaling Matrix (`1T`, `2T`, `4T`, `8T`)

| Model (RIF 1.1) | Thr | Prefill (tok/s) | Pre Spd / Eff | TTFT (ms) | Decode (tok/s) | Dec (ms/t) | Dec Spd / Eff | Eff. Wt BW | Inf. CPU Util | Peak RSS (MiB) | Peak Worker Scratch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SmolLM2-135M F16** | 1 | 165.23 | 1.00× (100%) | 205.8 | 31.02 | 32.24 | 1.00× (100%) | 8.35 GB/s | 0.91c (11%) | 272.94 | 35.1 KiB |
| *(269.1 MiB)* | 2 | 283.94 | 1.72× (86%) | 119.9 | 44.86 | 22.29 | 1.45× (72%) | 12.07 GB/s | 1.89c (24%) | 273.20 | 308.8 KiB |
| | **4** | **471.10** | **2.85× (71%)** | **72.3** | **47.37** | **21.11** | **1.53× (38%)** | **12.75 GB/s** | **3.78c (47%)** | **273.82** | **669.1 KiB** |
| | 8 | 386.30 | 2.34× (29%) | 88.1 | 39.71 | 25.18 | 1.28× (16%) | 10.69 GB/s | 6.74c (84%) | 274.20 | 1,109.1 KiB |
| **SmolLM2-135M Q8_0** | 1 | 187.69 | 1.00× (100%) | 181.3 | 48.95 | 20.43 | 1.00× (100%) | 7.00 GB/s | 0.93c (12%) | 152.36 | 35.1 KiB |
| *(143.0 MiB)* | 2 | 280.67 | 1.50× (75%) | 121.2 | 70.28 | 14.23 | 1.44× (72%) | 10.05 GB/s | 1.93c (24%) | 152.76 | 308.8 KiB |
| | **4** | **428.03** | **2.28× (57%)** | **79.5** | **76.50** | **13.07** | **1.56× (39%)** | **10.94 GB/s** | **3.63c (45%)** | **153.00** | **465.3 KiB** |
| | 8 | 367.92 | 1.96× (25%) | 92.5 | 68.71 | 14.55 | 1.40× (18%) | 9.83 GB/s | 6.33c (79%) | 153.38 | 769.1 KiB |
| **SmolLM2-135M Q4_K_M** | 1 | 184.23 | 1.00× (100%) | 184.6 | 37.63 | 26.57 | 1.00× (100%) | 3.90 GB/s | 1.01c (13%) | 114.82 | 35.1 KiB |
| *(103.7 MiB)* | 2 | 315.75 | 1.71× (86%) | 107.8 | 61.75 | 16.19 | 1.64× (82%) | 6.40 GB/s | 1.97c (25%) | 115.22 | 308.8 KiB |
| | **4** | **438.30** | **2.38× (60%)** | **77.7** | **81.39** | **12.29** | **2.16× (54%)** | **8.44 GB/s** | **3.96c (50%)** | **115.29** | **464.7 KiB** |
| | 8 | 419.76 | 2.28× (29%) | 81.1 | **86.44** | **11.57** | **2.30× (29%)** | **8.96 GB/s** | 6.56c (82%) | 115.61 | 577.8 KiB |
| **SmolLM2-135M Q6_K** | 1 | 209.78 | 1.00× (100%) | 162.1 | 48.24 | 20.73 | 1.00× (100%) | 6.59 GB/s | 0.99c (12%) | 146.28 | 35.1 KiB |
| *(136.6 MiB)* | 2 | 317.32 | 1.51× (76%) | 107.2 | 69.81 | 14.32 | 1.45× (72%) | 9.54 GB/s | 1.94c (24%) | 146.62 | 308.8 KiB |
| | **4** | **444.33** | **2.12× (53%)** | **76.6** | **89.96** | **11.12** | **1.86× (47%)** | **12.29 GB/s** | **3.78c (47%)** | **146.89** | **464.7 KiB** |
| | 8 | 434.63 | 2.07× (26%) | 78.3 | 86.42 | 11.57 | 1.79× (22%) | 11.80 GB/s | 6.70c (84%) | 147.00 | 533.9 KiB |
| **SmolLM2-1.7B Q4_K_M** | 1 | 14.71 | 1.00× (100%) | 2,311.1 | 3.39 | 294.81 | 1.00× (100%) | 3.57 GB/s | 0.98c (12%) | 1,043.29 | 35.1 KiB |
| *(1,053.7 MiB)* | 2 | 22.11 | 1.50× (75%) | 1,538.6 | 5.39 | 185.57 | 1.59× (79%) | 5.68 GB/s | 1.92c (24%) | 1,044.34 | 990.8 KiB |
| | **4** | **39.01** | **2.65× (66%)** | **871.6** | **8.67** | **115.28** | **2.56× (64%)** | **9.14 GB/s** | **3.88c (49%)** | **1,044.95** | **1,355.2 KiB** |
| | 8 | 36.80 | 2.50× (31%) | 923.9 | **9.55** | **104.76** | **2.81× (35%)** | **10.06 GB/s** | 6.55c (82%) | 1,045.61 | 1,761.9 KiB |

**Memory invariants verified across all 5 models and all thread counts**:
- `transformed_weight_bytes = 0 B` (zero weight duplication or repacking).
- `peak_temp_buffer_bytes = 35.1 KiB` per worker (`a_pack`), identical to Runtime 5B.
- `buffer_pool_peak_bytes = 1,423.5 KiB` (`135M`) and `6,672.0 KiB` (`1.7B`), independent of thread count.
- **Peak RSS delta (`4T` vs `1T`)**: **`+0.47 MiB` to `+1.66 MiB` (`< 0.32%`)**; even at `8T`, RSS grows by `< 2.4 MiB`.

### 3.2 Comparison vs Runtime 5A, Runtime 5B & Pinned Upstream `llama.cpp` (Matching Thread Counts)

Pinned upstream `llama.cpp` (build 13171, AVX2 `ggml-cpu-haswell.dll`, matched CPU-only `-ngl 0 -dev none -fa off -ctk f32 -ctv f32`) measured at `1, 2, 4, 8` threads (`validation/runtime-5c/results/llama_reference.json`).

#### Prefill Throughput Comparison (`tok/s`, `4T` Default & All Thread Counts)

| Model | 5A (1T) | 5B (1T) | **5C (4T)** | **5C 4T vs 5A / 5B** | `llama-bench` 4T (`pp32`) | `llama-completion` 4T | **5C 4T vs `llama-completion` 4T** | 5C 8T vs `llama-completion` 8T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SmolLM2-135M F16** | 4.63 | 144.97 | **471.10** | **101.7× / 3.25×** | 484.41 | 458.68 | **`1.03×` (+2.7% faster)** | 386.30 vs 553.14 (`0.70×`) |
| **SmolLM2-135M Q8_0** | 15.29 | 150.12 | **428.03** | **28.0× / 2.85×** | 351.42 | 386.17 | **`1.11×` (+10.8% faster)** | 367.92 vs 380.70 (`0.97×`) |
| **SmolLM2-135M Q4_K_M** | 10.75 | 145.92 | **438.30** | **40.8× / 3.00×** | 329.11 | 313.08 | **`1.40×` (+40.0% faster)** | 419.76 vs 434.28 (`0.97×`) |
| **SmolLM2-135M Q6_K** | 12.32 | 151.83 | **444.33** | **36.1× / 2.93×** | 399.55 | 356.57 | **`1.25×` (+24.6% faster)** | 434.63 vs 540.59 (`0.80×`) |
| **SmolLM2-1.7B Q4_K_M** | 0.51 | 10.01 | **39.01** | **76.5× / 3.90×** | 59.65 | 56.35 | **`0.69×`** *(ExactFp32 vs Q8_K)* | 36.80 vs 73.29 (`0.50×`) |

#### Incremental Decode Throughput & Peak RSS Comparison (`tok/s` & `MiB`)

| Model | 5A (1T) | 5B (1T) | **5C (4T)** | **5C 4T vs 5A / 5B** | `llama-bench` 4T (`tg16`) | `llama-completion` 4T | **5C 4T vs `llama-completion` 4T** | 5C 4T RSS | `llama.cpp` 4T RSS | **RSS Advantage** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SmolLM2-135M F16** | 3.75 | 31.06 | **47.37** | **12.6× / 1.53×** | 56.52 | 55.25 | `0.86×` (`12.75 GB/s`) | **273.8 MiB** | 342.4 MiB | **-68.6 MiB** |
| **SmolLM2-135M Q8_0** | 5.37 | 42.23 | **76.50** | **14.2× / 1.81×** | 95.98 | 89.10 | `0.86×` (`10.94 GB/s`) | **153.0 MiB** | 222.1 MiB | **-69.1 MiB** |
| **SmolLM2-135M Q4_K_M** | 4.75 | 29.91 | **81.39** | **17.1× / 2.72×** | 112.74 | 109.62 | `0.74×` (`0.79×` at 8T) | **115.3 MiB** | 193.4 MiB | **-78.1 MiB** |
| **SmolLM2-135M Q6_K** | 4.39 | 41.59 | **89.96** | **20.5× / 2.16×** | 100.79 | 89.80 | **`1.00×` (+0.2% faster!)** | **146.9 MiB** | 217.2 MiB | **-70.3 MiB** |
| **SmolLM2-1.7B Q4_K_M** | 0.33 | 2.73 | **8.67** | **26.3× / 3.18×** | 14.04 | 13.94 | `0.62×` (`0.69×` at 8T) | **1,045.0 MiB** | 1,994.2 MiB | **-949.2 MiB** |

> **Key takeaway**: Under matched 4-thread physical-core execution, Runtime 5C **outperforms `llama-completion` on prefill across all four `SmolLM2-135M` models (`+2.7%` to `+40.0%`)**, **matches `llama-completion` on `135M Q6_K` decode (`89.96` vs `89.80 tok/s`)**, saturates **79%–92% of the host's empirical DRAM read roof** on `F16` (`12.75 GB/s`), `Q6_K` (`12.29 GB/s`), and `Q8_0` (`10.94 GB/s`) with **zero activation quantization**, and uses **69–949 MiB less RAM** than `llama.cpp`.

### 3.3 Optimal Default Thread Count Analysis

Empirical comparison across all five models on the 4-physical-core / 8-logical-thread i5-10300H (single-channel DDR4-2933) establishes **physical core count (`4`) as the clear optimal default (`--threads auto`)**:

1. **Prefill (`5 / 5` models favor 4T over 8T)**: `4T` beats `8T` on every single model by `+2.2%` to `+22.0%` (`135M F16`: `471.1` vs `386.3`; `Q8_0`: `428.0` vs `367.9`; `Q4_K_M`: `438.3` vs `419.8`; `Q6_K`: `444.3` vs `434.6`; `1.7B Q4_K_M`: `39.01` vs `36.80`). Two SMT threads sharing a single 32 KiB L1d / 256 KiB L2 cache contend on the `66 KiB` `A_pack` panels and double barrier sync overhead (`11%–17%` vs `5%–11%`).
2. **Decode (`3 / 5` models favor 4T over 8T; `2 / 5` see marginal 8T gains at +67% CPU cost)**:
   - Bandwidth-bound models (`135M F16`, `Q8_0`, `Q6_K`) peak at **4 physical cores** (`10.94–12.75 GB/s`) and **regress `-4%` to `-16%` at 8T** (matching `llama.cpp`, where `llama-bench` decode ALSO peaks at 4T and regresses at 8T on **all 5 models**!).
   - Compute-bound 4-bit `ExactFp32Simd` models (`135M Q4_K_M`, `1.7B Q4_K_M`) gain `+6.2%` to `+10.1%` decode throughput at 8T (`81.39 → 86.44`, `8.67 → 9.55 tok/s`) by hiding unpack latency across SMT siblings, at the cost of `+66%–69%` higher CPU utilization (`6.55c` vs `3.88c`), slower prefill, and `+24%–30%` more worker scratch.
3. **Workload configurability**: `ThreadCount::Auto` therefore resolves to `physical_cores` (`4` on this host, exact via Linux sysfs `/sys/devices/system/cpu/cpu*/topology` and safe SMT-aware estimation on Windows), while users running compute-bound 4-bit workloads can explicitly opt into `--threads 8` or split policies (`--threads-prefill 4 --threads-decode 8`).

### 3.4 Operator-Level Breakdown & Thread Synchronization Overhead (`ProfilingMode::Operator`)

#### Prompt Prefill (`34` tokens, `4T` vs `8T`)

| Operator | 135M F16 (4T ms / %) | 135M Q8_0 (4T ms / %) | 135M Q4_K_M (4T ms / %) | 135M Q6_K (4T ms / %) | 1.7B Q4_K_M (4T ms / %) |
|---|---:|---:|---:|---:|---:|
| **Layer `matmul`** | 56.43 (74.6%) | 76.69 (76.7%) | 55.39 (75.8%) | 66.84 (76.2%) | 771.69 (91.7%) |
| **`swiglu` (scalar 1T)** | **8.30 (11.0%)** | **10.89 (10.9%)** | **8.46 (11.6%)** | **9.68 (11.0%)** | **36.40 (4.3%)** |
| **`cached_causal_gqa` (parallel)** | 3.61 (4.8%) | 5.45 (5.5%) | 3.59 (4.9%) | 4.43 (5.0%) | 14.05 (1.7%) |
| **`rms_norm` + `rope` (scalar 1T)** | 2.96 (3.9%) | 3.86 (3.9%) | 3.03 (4.1%) | 3.29 (3.7%) | 8.56 (1.0%) |
| *Sub-stage `thread_pool_sync` (4T)* | *5.41 ms (7.2%)* | *11.21 ms (11.2%)* | *3.66 ms (5.0%)* | *8.22 ms (9.4%)* | *70.73 ms (8.4%)* |
| *Sub-stage `thread_pool_sync` (8T)* | *12.33 ms (16.8%)* | *15.47 ms (16.1%)* | *13.70 ms (16.9%)* | *12.99 ms (16.4%)* | *94.53 ms (11.0%)* |
| **Phase Wall Total (4T)** | **75.67 ms** | **99.97 ms** | **73.04 ms** | **87.78 ms** | **841.13 ms** |

#### Incremental Decoding (`15` steps, `4T` vs `8T`)

| Operator | 135M F16 (4T ms / %) | 135M Q8_0 (4T ms / %) | 135M Q4_K_M (4T ms / %) | 135M Q6_K (4T ms / %) | 1.7B Q4_K_M (4T ms / %) |
|---|---:|---:|---:|---:|---:|
| **Layer `matvec`** | 249.94 (74.6%) | 134.12 (70.2%) | 128.60 (69.9%) | 116.60 (68.9%) | 1,529.56 (90.6%) |
| **`vocab_output_projection`** | 62.94 (18.8%) | 32.34 (16.9%) | 32.19 (17.5%) | 29.97 (17.7%) | 104.25 (6.2%) |
| **`cached_causal_gqa` (parallel)** | 11.39 (3.4%) | 12.68 (6.6%) | 12.00 (6.5%) | 11.81 (7.0%) | 26.57 (1.6%) |
| **`swiglu` + `rms_norm` + `rope`** | 6.49 (1.9%) | 7.03 (3.7%) | 6.68 (3.6%) | 6.47 (3.8%) | 22.10 (1.3%) |
| *Sub-stage `thread_pool_sync` (4T)* | *15.43 ms (4.6%)* | *15.06 ms (7.9%)* | *13.63 ms (7.4%)* | *13.34 ms (7.9%)* | *73.31 ms (4.3%)* |
| *Sub-stage `thread_pool_sync` (8T)* | *44.81 ms (11.7%)* | *88.97 ms (33.3%)* | *26.02 ms (14.2%)* | *21.47 ms (12.1%)* | *96.56 ms (6.1%)* |
| **Phase Wall Total (4T)** | **335.16 ms** | **191.02 ms** | **184.02 ms** | **169.18 ms** | **1,687.60 ms** |

### 3.5 Context Length (`ctx = 128`), Stochastic Sampling & Auto/Hybrid Sensitivity

| Sensitivity Case | Config | Prefill (tok/s) | Decode (tok/s) | `cached_causal_gqa` (Pre / Dec) | Sample Time (16 tok) | Peak Worker Scratch |
|---|---|---:|---:|---:|---:|---:|
| `135M Q4_K_M` (`ctx = 128`) | `1T` | 145.54 | 37.29 | 198.8 ms (22.6%) / 37.8 ms (9.4%) | 1.15 ms (`0.07 ms/t`) | 66.0 KiB |
| `135M Q4_K_M` (`ctx = 128`) | **`4T`** | **410.82 (`2.82×`)** | **76.32 (`2.05×`)** | **48.6 ms (`4.09×`!) (15.6%) / 21.3 ms (10.9%)** | 1.58 ms (`0.10 ms/t`) | 1,484.1 KiB |
| `135M F16` (`ctx = 128`) | **`4T`** | **404.84** | **44.00** | 48.7 ms (15.4%) / 20.9 ms (6.1%) | 1.42 ms (`0.09 ms/t`) | 1,484.1 KiB |
| `135M Q4_K_M` Stochastic | **`4T`** | 312.41 | 64.22 | 5.1 ms (4.7%) / 14.8 ms (6.3%) | **7.52 ms (`0.47 ms/t`)** *(down from 60.6 ms in 5B!)* | 464.7 KiB |
| `135M Q4_K_M` `--threads auto` | **`auto → 4T`** | **423.83** | **73.87** | — | 1.85 ms (`0.12 ms/t`) | 464.7 KiB |
| `1.7B Q4_K_M` Hybrid | `pre=8, dec=4` | 34.19 | **9.03** | — | 1.48 ms (`0.09 ms/t`) | 2,371.5 KiB |

---

## 4. Numerical Correctness & Accumulation Order Verification

### 4.1 Bit-Exact Thread Invariance (`2T` / `4T` / `8T` vs `1T`) & Scalar Reference Parity

Verified via `bench_cpu_profile verify` across all five qualified models (`validation/runtime-5c/results/verify.json`):

| Qualified Model | Threads Verified | Bit-Exact vs 1T (Prefill & Decode-1) | Max Abs Diff vs 1T | Greedy Match vs 1T | Max Abs vs Scalar (Pre / Dec-1) | Cosine Sim vs Scalar | Greedy Match vs Scalar |
|---|---|---|---:|---:|---:|---:|---:|
| **SmolLM2-135M F16** | `2T`, `4T`, `8T` | **`true` / `true`** | **`0.0` (`0 ULPs`)** | **`16 / 16`** | `4.10e-5` / `6.96e-5` | **`1.000000000`** | **`16 / 16`** |
| **SmolLM2-135M Q8_0** | `2T`, `4T`, `8T` | **`true` / `true`** | **`0.0` (`0 ULPs`)** | **`16 / 16`** | `3.91e-5` / `4.96e-5` | **`1.000000000`** | **`16 / 16`** |
| **SmolLM2-135M Q4_K_M** | `2T`, `4T`, `8T` | **`true` / `true`** | **`0.0` (`0 ULPs`)** | **`16 / 16`** | `6.87e-5` / `5.05e-5` | **`1.000000000`** | **`16 / 16`** |
| **SmolLM2-135M Q6_K** | `2T`, `4T`, `8T` | **`true` / `true`** | **`0.0` (`0 ULPs`)** | **`16 / 16`** | `6.48e-5` / `6.01e-5` | **`1.000000000`** | **`16 / 16`** |
| **SmolLM2-1.7B Q4_K_M** | `4T`, `8T` | **`true` / `true`** | **`0.0` (`0 ULPs`)** | **`16 / 16`** | `5.72e-5` / `6.87e-5` | **`1.000000000`** | **`16 / 16`** |

### 4.2 Documented Accumulation Order & Tolerance Contract

- **Zero accumulation-order change across thread counts**: Every parallel operator partitions strictly across independent output elements — output rows `n` for `matvec` and `matmul` `PartitionN` (aligned to `NR = 4`/`2` and `16` so SIMD row-blocks match `1T` exactly), output token rows `m` for `matmul` `PartitionM` (aligned to `MR = 6` / `MC = 64`), and independent `(query_head, token)` slices for `cached_causal_gqa`. Inner reductions along `K` and `head_dim` are never split across workers, guaranteeing **`0.0` (`to_bits()` bit-exact) invariance** across `1`, `2`, `4`, and `8` threads and across repeated executions.
- **Tolerance vs `ScalarReference`**: Unchanged from Runtime 5B (`ExactFp32Simd` FMA contraction + 8-lane horizontal tree reduction + algebraic `Q4_K`/`Q6_K` factoring): `<= 7.0e-5` max absolute logit error across 24–30 layers (`cos = 1.000000000`, `16/16` exact greedy parity).
- **Conformance coverage** (`conformance/tests/runtime_cpu_multithreaded.rs`): All 3 dense dtypes (`F32`, `F16`, `BF16`), all 10 RIF 1.1 block encodings (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`), uneven partition boundaries (`n = 1, 3, 17, 257, 273, 1029`, `m = 1, 5, 19, 37`), large vocabulary projections, dense & mixed quantized `LlamaV2` and `DhirV1` models (tied & untied), cached vs uncached parity, repeated deterministic runs, thread-pool worker error & panic propagation, `--cpu-mode scalar` single-thread pinning, KV cache rollback, and multi-sequence isolation.

---

## 5. Remaining Bottleneck Analysis for Runtime 5D

With multithreaded 4-core execution now saturating up to `92%` of the host DRAM roof on dense/Q6_K decode and beating `llama.cpp` 4T prefill on all `135M` models, the post-5C operator breakdown clearly identifies the next four bottlenecks for **Runtime 5D** (and **5E**):

| Rank | Remaining Bottleneck (Post-5C 4T Profile) | Empirical Impact After 5C | Recommended Target Milestone |
|---:|---|---|---|
| **1** | **Scalar single-threaded elementwise ops (`swiglu`, `rms_norm`, `rope_split_half`)** | Now **`14.7%–15.7%` of `135M` 4T prefill** (`swiglu` alone jumped from `3.3%–3.8%` at 1T to **`10.9%–11.6%`** at 4T!) and **`5.3%` of `1.7B` 4T prefill** (`45.0 ms`). | **Runtime 5D**: AVX2 `swiglu` (degree-5 polynomial `exp_f32x8`), AVX2 `rms_norm`, precomputed RoPE `(cos, sin)` tables, and parallel row-slicing for `M >= 16`. |
| **2** | **Scalar inner loops & token-major KV layout in `cached_causal_gqa`** | Despite `4.09×` parallel speedup at `ctx = 128`, attention remains **`15.4%–15.6%` of `ctx = 128` 4T prefill** (`48.6 ms`) and **`10.9%` of 4T decode** (`21.3 ms`), and will grow linearly/quadratically at `ctx = 512..4096`. | **Runtime 5D**: Head-major private `CpuKvCache` `[kv_heads, capacity, head_dim]` + AVX2 `QK^T` dot / `PV` axpy / vectorized online tiled Flash-style softmax. |
| **3** | **Per-projection barrier count (`thread_pool_sync` = `4.3%–11.2%` at 4T)** | Each transformer layer currently executes `7` independent matrix dispatches (`q`, `k`, `v`, `o`, `gate`, `up`, `down`) + `1` attention dispatch (`211` matrix dispatches/token on `135M`). | **Runtime 5D**: Batch independent same-input projections (`Q/K/V` and `Gate/Up`) into a single thread-pool dispatch without changing weight storage (cutting barriers per layer by `~40%`). |
| **4** | **4-bit/5-bit `ExactFp32Simd` decode throughput (`Q4_K`, `Q5_0`) & Tier-2/3 encodings** | `1.7B Q4_K_M` 4T decode runs at `8.67 tok/s` (`9.14 GB/s`, 66% DRAM roof) vs `llama.cpp` 4T `13.94 tok/s` (`Q8_K` act quant + `VPMADDUBSW` `32` int8 MACs/inst); Tier-2/3 encodings (`Q4_0`, `Q4_1`, `Q5_1`, `Q5_K`, `Q2_K`, `Q3_K`) still use scalar `matvec`. | **Runtime 5E**: SIMD `matvec` for remaining 6 encodings + optional explicitly selectable `FastIntDotSimd` (`--cpu-mode int-dot`) to close the final 4-bit decode gap while preserving `ExactFp32Simd` and `ScalarReference`. |

---

## 6. Cross-Platform Workspace Validation

Verified across all 15 workspace crates (`#![forbid(unsafe_code)]` preserved on all 14 non-kernel crates; isolated SIMD `unsafe` confined strictly to `cpu-kernels/`):

| Check | Windows x64 MSVC (`rustc 1.100.1`) | Linux x64 GNU / WSL (`rustc 1.100.1`) |
|---|---|---|
| `cargo fmt --all -- --check` | Passed | Passed |
| `cargo clippy --offline --locked --workspace --all-targets -- -D warnings` | Passed (0 warnings) | Passed (0 warnings) |
| `cargo test --offline --locked --workspace --all-targets` | **Passed (137 passed, 0 failed)** | **Passed (138 passed, 0 failed)** |
