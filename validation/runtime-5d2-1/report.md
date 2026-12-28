# Runtime Milestone 5D.2.1 Qualification Report — Native Weight Residency Management, Memory Mapping & Streaming Inference

**Status:** Complete and qualified across Windows x64 MSVC and Linux x64 GNU (WSL)  
**Primary Real-Model Deliverable:** Actual pinned original **Dhir-2B BF16** (`zenteiq-ai/Dhir-2B@7cbe444cd1e45e25197cfa0f683b2cb575858169`, `4,060,334,080 B` = `3.78 GiB` unique BF16 weights) executed natively under bounded streaming and hybrid budgets from **`256 MiB`** to **`2 GiB`** (and via zero-copy validated private-snapshot memory mapping), matching the pinned independent NumPy FP32 reference across all 53 captured layer boundaries and all 128 positions (`ScalarReference` 32/32 top-1, `max_abs = 1.75e-4`; `ExactFp32Simd 4T` 128/128 top-1, `max_abs = 6.20e-5`, `cosine = 1.000000000000`).  
**Architecture Doc:** [WEIGHT_RESIDENCY_ARCHITECTURE.md](../../docs/WEIGHT_RESIDENCY_ARCHITECTURE.md) · **Audit:** [weight-residency-audit.md](weight-residency-audit.md) · **Matrix:** [qualification-matrix.md](qualification-matrix.md) · **Reproduce:** [reproduce.md](reproduce.md)

---

## 1. Test Environment & Artifact Provenance

- **Host hardware** ([results/hardware.json](results/hardware.json)): Intel Core i5-10300H (4 physical cores / 8 logical threads, AVX2 + FMA + F16C), `7.84 GiB` usable physical RAM (`0.6–4.5 GiB` available across sessions; single-channel DDR4-2933, `13.90 GB/s` practical read roof), Windows 11 x64 MSVC (`rustc 1.100.1`, LLVM `23.1.5`).
- **Storage devices**: `C:` NVMe SSD (`WDC PC SN530`, ~`466 MB/s` seq write / `573 MB/s` seq read, used for `--snapshot-dir`); `D:` 7200 RPM SATA HDD (`ST1000LM049`, ~`71 MB/s` seq read, evaluated separately in Workload G).
- **Primary BF16 artifact**: `target/rif-2c6/dhir.rif` (`4,067,196,523` bytes, verified SHA-256 `0feb5af5be8796d6e89999afacbc14d687e1ddb07985f5f4fc76e422d5a497e5`), compared against all 54 SHA-256-verified independent NumPy FP32 reference `.npy` arrays from Runtime 5D.1 ([reference.json](../runtime-5d1/results/reference.json)).
- **Pinned real cohort** ([model-manifest.json](model-manifest.json)): `SmolLM2-135M` (`F16`, `Q8_0`, `Q4_K_M`, `Q6_K`), `SmolLM2-1.7B Q4_K_M`, `Dhir-2B Q4_K_M`, `Dhir-2B Q8_0`, and `Dhir-2B BF16`.

---

## 2. Architecture Summary & Safety Verification

Runtime 5D.2.1 introduces a layered, hardware-neutral weight residency architecture while leaving RIF 1.1, golden fixtures, `Cargo.lock`, FP32 activations/KV cache, and all CPU scalar/SIMD kernels unchanged:

1. **Private-Snapshot Mapping Boundary (`weights/src/snapshot.rs`)**: `PrivateSnapshot` wraps OS-private anonymous temporary storage (`tempfile::tempfile_in`, exclusive `share_mode(0) | FILE_FLAG_DELETE_ON_CLOSE` on Windows; unlinked `0600` / `O_TMPFILE` on Linux). `into_readonly_map(expected_len)` checks exact length, maps read-only (`no_probe_handle()`), and drops the sole writable `File` handle immediately. This is the **only** `unsafe` mmap call in the workspace; all 13 non-SIMD, non-snapshot crates retain `#![forbid(unsafe_code)]`.
2. **Validated `WeightSource` (`engine-format/src/source.rs`)**: Reuses the validated `RifReader` index for checked range reads, alias-to-owner resolution, physical-offset-sorted coalesced group reads, `EINTR`/short-read retries, truncation detection, and immutable `MappedRifWeightSource` views.
3. **Zero-Copy Shared Backend Weights (`backend/src/lib.rs`, `backend-cpu/src/lib.rs`)**: `SharedWeightBytes` + `Backend::upload_shared_weight` let `CpuWeight` consume owned `Vec<u8>` allocations and validated mapped slices directly (`0 B` heap copy in `Mapped` mode, `0 B` transformed weights).
4. **Weight Residency Manager (`models/src/residency/`)**: Implements `Resident` (default, zero-overhead direct handles), `Mapped`, `Streaming` (`FullLayer` and tight-budget `OperatorGroup` with grouped->sequential fallback, coalesced range embedding lookup, 64-row-aligned tiled vocab projection, and depth-1 single-thread background prefetch), and `Hybrid` (`StablePinned` deterministic subset + streamed remainder, plus `Lru` baseline).

---

## 3. Resident Mode Regression (Workload A, 34 -> 16, 4T)

Same-session comparison of the archived Runtime 5D.2 binary (`bench_cpu_profile_5d2.exe`) vs the Runtime 5D.2.1 binary (`bench_cpu_profile.exe`, default `resident` mode) across all 7 fitting real models ([results/resident_regression.json](results/resident_regression.json)):

| Model | Previous 5D.2 Decode | New 5D.2.1 Resident Decode | Change | Previous WS | New WS | Exact Tokens |
|---|---:|---:|---:|---:|---:|:---:|
| `SmolLM2-135M F16` | `46.91 tok/s` | `47.28 tok/s` | `+0.78%` | `273.8 MiB` | `274.2 MiB` | Exact |
| `SmolLM2-135M Q8_0` *(3-rep / 7-rep)* | `87.14` / `49.75` | `81.16` / `49.28` | `-6.85%` / **`-0.94%`** | `153.2 MiB` | `153.5 MiB` | Exact |
| `SmolLM2-135M Q4_K_M` | `71.64 tok/s` | `71.29 tok/s` | `-0.49%` | `115.9 MiB` | `116.1 MiB` | Exact |
| `SmolLM2-135M Q6_K` | `87.92 tok/s` | `86.62 tok/s` | `-1.47%` | `147.1 MiB` | `147.4 MiB` | Exact |
| `SmolLM2-1.7B Q4_K_M` | `6.69 tok/s` | `6.86 tok/s` | `+2.59%` | `1,047.2 MiB` | `1,048.5 MiB` | Exact |
| `Dhir-2B Q4_K_M` | `5.65 tok/s` | `5.77 tok/s` | `+2.13%` | `1,271.8 MiB` | `1,271.5 MiB` | Exact |
| `Dhir-2B Q8_0` | `5.65 tok/s` | `5.68 tok/s` | `+0.64%` | `2,108.6 MiB` | `2,109.0 MiB` | Exact |

*Note on `SmolLM2-135M Q8_0`*: The initial 3-rep short burst (`~180 ms`/rep) showed laptop turbo variance (`old [78.8, 87.1, 87.4]` vs `new [80.8, 84.0, 81.2]`); a follow-up 7-rep interleaved recheck (`warmup=2, reps=7`) confirmed `-0.94%` decode and `+9.32%` prefill — zero systematic resident regression across all 7 models (within the 3% threshold).

---

## 4. Real-Model Residency Parity Across All 7 Fitting Models

Every fitting model (`SmolLM2-135M F16/Q8_0/Q4_K_M/Q6_K`, `SmolLM2-1.7B Q4_K_M`, `Dhir-2B Q4_K_M`, `Dhir-2B Q8_0`) was evaluated across `Resident`, `Streaming` (sync & prefetch=1), `Hybrid` (`StablePinned` & `Lru`), `Mapped`, and `1T vs 4T` streaming ([results/residency_correctness.json](results/residency_correctness.json), [results/streaming_correctness.json](results/streaming_correctness.json)):

- **32 / 32 real-model policy comparisons achieved `max_abs = 0.00e+00` (100% bit-for-bit identical full vocabulary logits)** and **100% exact greedy token sequences**.
- `Dhir-2B Q4_K_M` (`1,220.4 MiB` weights) executed bit-exact under `streaming_sync` with **`210.0 MiB` peak live weights** and **`227.5 MiB` peak OS working set** (`5.5×` working-set reduction).
- `Dhir-2B Q8_0` (`2,057.5 MiB` weights) executed bit-exact under `streaming_sync` with **`272.0 MiB` peak live weights** and **`287.7 MiB` peak OS working set** (`7.3×` working-set reduction).

---

## 5. Primary Deliverable — Actual Dhir-2B BF16 Beyond-Budget Qualification

Executed the complete original BF16 checkpoint (`4,060,334,080 B` = `3,872.2 MiB` unique BF16 weights, `0 B` transformed weights, `shared_output_handle = true`) under a **`1 GiB` (`1,073,741,824 B`)** explicit streaming budget (`3.78×` smaller than total model weights) ([results/dhir_bf16_scalar.json](results/dhir_bf16_scalar.json), [results/dhir_bf16_simd.json](results/dhir_bf16_simd.json), [results/layerwise_parity.json](results/layerwise_parity.json)):

### 5.1 Full-Vocabulary Logits vs Independent NumPy FP32 Reference

| Execution Mode | Weight Budget | Peak Live Weights | Peak OS WS | Prefixes | Max Abs Error | Mean Abs Error | RMSE | Cosine | Top-1 | Top-5 Set | NaN / Inf |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`ScalarReference`** | `1,024 MiB` | `1,024.0 MiB` | `1,045.1 MiB` | `1, 4, 16, 32` | `1.75e-4` | `1.49e-5` | `1.93e-5` | `0.999999999999` | **`32 / 32`** | **`32 / 32`** | `0 / 0` |
| **`ExactFp32Simd` (4T)** | `1,024 MiB` | `1,024.0 MiB` | `1,049.2 MiB` | `1, 4, 16, 32, 128` | **`6.20e-5`** | **`3.50e-6`** | **`4.56e-6`** | **`1.000000000000`** | **`128 / 128`** | **`128 / 128`** | `0 / 0` |

- **Cached vs Uncached (pos 32)**: `ScalarReference` achieved **`max_abs = 0.0` (bit-exact)**; `ExactFp32Simd` achieved `max_abs = 2.86e-6`, `top1 = 1/1`.
- **4-Step Greedy Token Parity**: Both `ScalarReference` and `ExactFp32Simd` generated identical token IDs `[1579, 1080, 1825, 1579]` (`greedy_4_matches_scalar = true`).
- **KV Invariants on Dhir-2B BF16 Streaming**: `reset_reuse_bit_exact = true`, `rollback_bit_exact = true`, `sequence_isolation_bit_exact = true`, `context_limit_rejected_and_clean = true`, `memory_budget_rejected_and_clean = true`.
- **128-Token Forward Speed (`ExactFp32Simd 4T`, 1 GiB Streaming)**: `10.98 s` (`11.66 tok/s`).

### 5.2 Layerwise Numerical Parity (53 Captured Boundaries vs Independent NumPy FP32)

| Boundary | Scalar (32 tok) Max Abs | Scalar Cosine | SIMD 4T (128 tok) Max Abs | SIMD 4T Cosine | NaN / Inf |
|---|---:|---:|---:|---:|---:|
| `embedding` | **`0.000e+00`** *(bit-exact)* | `1.000000000000` | **`0.000e+00`** *(bit-exact)* | `1.000000000000` | `0 / 0` |
| `layer_0.query_norm` | `2.384e-5` | `1.000000000000` | `5.722e-6` | `1.000000000000` | `0 / 0` |
| `layer_0.key_norm` | `1.526e-5` | `1.000000000000` | `4.768e-6` | `1.000000000000` | `0 / 0` |
| `layer_0.query_rope` | `2.384e-5` | `1.000000000000` | `5.722e-6` | `1.000000000000` | `0 / 0` |
| `layer_0.key_rope` | `1.526e-5` | `1.000000000000` | `5.722e-6` | `1.000000000000` | `0 / 0` |
| `layer_0.output` | `1.953e-3` | `1.000000000000` | `2.930e-3` | `1.000000000000` | `0 / 0` |
| `layer_14.output` | `6.445e-2` | `1.000000000000` | `1.526e-4` | `1.000000000000` | `0 / 0` |
| `layer_27.output` | `3.516e-2` | `0.999999999999` | `3.711e-2` | `1.000000000000` | `0 / 0` |
| `final_norm` | `7.480e-6` | `0.999999999986` | `5.320e-6` | `0.999999999999` | `0 / 0` |

### 5.3 Actual End-to-End Text Generation on Original Dhir-2B BF16

Using `engine.exe generate --weight-residency hybrid --weight-memory-budget 1073741824 --weight-prefetch-depth 1` ([results/generation.json](results/generation.json)):

- **Greedy 4 tokens**: `"Photosynthesis is the"` (`wall = 65.0 s`, `peak_res = 992.2 MiB`, `peak_ws = 985.9 MiB`)
- **Greedy 8 tokens**: `"Photosynthesis is the process by which green"` (`wall = 91.7 s`, `peak_ws = 991.9 MiB`)
- **Greedy 16 tokens**: `"Photosynthesis is the process by which green plants, algae, and some bacteria convert light"` (`wall = 132.5 s`, `decode = 0.18 tok/s`, **`prefetch_hit_rate = 100.0%`**, `fg_load_ms = 0.00 ms`, `overlapped_io_ms = 75,274 ms`, `peak_ws = 989.1 MiB`)
- **Exact greedy prefix consistency (`4 ⊂ 8 ⊂ 16`)**: `true`.
- **Seeded stochastic repeatability (`seed=123, T=0.7, top_k=40, top_p=0.9`, 2 runs)**: `true` (`"The monsoon rains descend, a vibrant"`).
- **Dhir-2B Q4_K_M 4-policy generation parity**: `Resident`, `Streaming`, `Hybrid`, and `Mapped` produced the exact identical 16-token sentence (`all_four_policies_identical_text = true`).

---

## 6. Budget Scaling, Prefetch, Hybrid Cache Policy & Memory Mapping

### 6.1 Weight Budget Scaling (Workload C, [results/budget_scaling.json](results/budget_scaling.json), [results/memory_accounting.json](results/memory_accounting.json))

Every tested budget enforced `peak_explicitly_resident_bytes <= configured_budget_bytes` (`all_within_configured_budget = true`):

| Model | Budget | Pinned Weights (Layers) | Peak Live Weights | Peak OS WS | Read / Decode Tok | Prefill tok/s | Decode tok/s | TTFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Dhir-2B BF16`** (`3,872 MiB`) | `256 MiB` | `0.2 MiB` (`0L`, norms) | `240.2 MiB` | **`280.1 MiB`** | `3,992.0 MiB` | `2.80` | `0.149` | `5,715 ms` |
| `Dhir-2B BF16` | `512 MiB` | `240.2 MiB` (`2L`) | `480.2 MiB` | `491.9 MiB` | `3,632.0 MiB` | `2.85` | `0.155` | `5,622 ms` |
| `Dhir-2B BF16` | `768 MiB` | `512.2 MiB` (emb/out) | `752.2 MiB` | `791.7 MiB` | `4,520.0 MiB`* | `3.22` | `0.154` | `4,967 ms` |
| `Dhir-2B BF16` | `1,024 MiB` | `752.2 MiB` (emb+`2L`) | `992.2 MiB` | `1,007.2 MiB` | `3,120.0 MiB` | `3.43` | `0.178` | `4,670 ms` |
| `Dhir-2B BF16` | `1,536 MiB` | `1,232.2 MiB` (emb+`6L`) | `1,472.2 MiB` | `1,490.9 MiB` | `2,640.0 MiB` | `3.69` | `0.210` | `4,341 ms` |
| `Dhir-2B BF16` | `2,048 MiB` | `1,712.2 MiB` (emb+`10L`) | `1,952.2 MiB` | `1,972.5 MiB` | `2,160.0 MiB` | `3.81` | **`0.245`** | `4,203 ms` |
| **`Dhir-2B Q4_K_M`** (`1,220 MiB`) | `256 MiB` | `149.4 MiB` (`4L`) | `226.2 MiB` | `276.6 MiB` | `1,071.0 MiB` | `17.14` | `0.929` | `1,985 ms` |
| `Dhir-2B Q4_K_M` | `512 MiB` | `431.5 MiB` (emb+`6L`) | `508.3 MiB` | `559.0 MiB` | `788.9 MiB` | `23.20` | `1.189` | `1,466 ms` |
| `Dhir-2B Q4_K_M` | `768 MiB` | `677.1 MiB` (emb+`13L`) | `753.8 MiB` | `805.7 MiB` | `543.4 MiB` | `24.28` | `1.447` | `1,401 ms` |
| `Dhir-2B Q4_K_M` | `1,024 MiB` | `922.6 MiB` (emb+`20L`) | `999.4 MiB` | `1,050.7 MiB` | `297.8 MiB` | `27.18` | `1.839` | `1,289 ms` |
| `Dhir-2B Q4_K_M` | `1,536 MiB` | `1,220.4 MiB` (`28L`, all) | `1,220.4 MiB` | `1,271.9 MiB` | **`0.0 MiB`** | `31.16` | **`5.372`** | `1,092 ms` |

*\*At `768 MiB`, pinning the `512 MiB` tied embedding/output leaves exactly `240 MiB` (`2 × 120 MiB` layers) for active + depth-1 prefetch, causing occasional speculative prefetch eviction/re-read on layer boundaries; increasing to `1,024 MiB` eliminates prefetch contention completely (`3,120 MiB/tok`, `100%` hit rate).*

### 6.2 Asynchronous Prefetch Depth 0 vs 1 (Workload D, [results/prefetch.json](results/prefetch.json))

| Model (Budget) | Depth-0 Prefill / Decode / TTFT | Depth-1 Prefill / Decode / TTFT | Decode Speedup | Prefetch Hit Rate | Overlapped I/O |
|---|---|---|---:|---:|---:|
| `Dhir-2B Q4_K_M` (`512 MiB`) | `14.18` / `0.774` / `2,399 ms` | `19.27` / `0.850` / `1,765 ms` | **`+9.76%`** (`-26.4%` TTFT) | `95.0%` | `14,594 ms` |
| `Dhir-2B Q8_0` (`768 MiB`) | `11.37` / `0.489` / `2,990 ms` | `14.70` / `0.489` / `2,313 ms` | `-0.14%` (`-22.6%` TTFT) | `84.0%` | `20,189 ms` |
| `Dhir-2B BF16` (`1,024 MiB`) | `2.38` / `0.138` / `6,718 ms` | `2.89` / `0.158` / `5,541 ms` | **`+14.89%`** (`-17.5%` TTFT) | **`98.1%`** | `19,725 ms` |

### 6.3 Hybrid Cache Policy — Empirical Proof of `StablePinned` vs `Lru` Thrashing ([results/cache_policy.json](results/cache_policy.json))

| Model (Budget) | Strategy | Read / Token | Cache Hit Rate | Prefetch Hit Rate | Decode tok/s | I/O Saved vs Streaming |
|---|---|---:|---:|---:|---:|---:|
| `Dhir-2B Q4_K_M` (`768 MiB`) | Pure Streaming (`d=0`) | `1,220.4 MiB` | `0.0%` | `0.0%` | `0.774` | `0.0%` |
| `Dhir-2B Q4_K_M` (`768 MiB`) | Hybrid `Lru` (`d=0`) | `1,220.4 MiB` | `0.3%` *(cyclic thrash)* | `0.0%` | `0.760` | `0.0%` |
| `Dhir-2B Q4_K_M` (`768 MiB`) | **Hybrid `StablePinned` (`d=1`)** | **`543.4 MiB`** | **`66.2%`** | **`100.0%`** | **`1.461`** | **`-55.5%`** |
| `Dhir-2B Q8_0` (`1,280 MiB`) | Pure Streaming (`d=0`) | `2,057.5 MiB` | `0.0%` | `0.0%` | `0.491` | `0.0%` |
| `Dhir-2B Q8_0` (`1,280 MiB`) | Hybrid `Lru` (`d=0`) | `2,057.5 MiB` | `0.3%` *(cyclic thrash)* | `0.0%` | `0.390` | `0.0%` |
| `Dhir-2B Q8_0` (`1,280 MiB`) | **Hybrid `StablePinned` (`d=1`)** | **`956.2 MiB`** | **`66.2%`** | **`100.0%`** | **`1.000`** | **`-53.5%`** |
| `Dhir-2B BF16` (`1,536 MiB`) | Pure Streaming (`d=0`) | `3,872.2 MiB` | `0.0%` | `0.0%` | `0.144` | `0.0%` |
| `Dhir-2B BF16` (`1,536 MiB`) | Hybrid `Lru` (`d=0`) | `3,872.2 MiB` | `0.2%` *(cyclic thrash)* | `0.0%` | `0.135` | `0.0%` |
| `Dhir-2B BF16` (`1,536 MiB`) | **Hybrid `StablePinned` (`d=1`)** | **`2,640.0 MiB`** | **`50.5%`** | **`100.0%`** | **`0.209`** | **`-31.8%`** |

### 6.4 Validated Private-Snapshot `Mapped` Execution ([results/mapped.json](results/mapped.json))

| Model | Mapped Virtual Size | Explicit Heap Weights | Private Commit (`PeakPagefile`) | Peak OS Working Set | Page Faults | Cold / Warm Decode |
|---|---:|---:|---:|---:|---:|---:|
| `SmolLM2-135M F16` | `258.4 MiB` | **`0 B`** | `14.1 MiB` | `273.8 MiB` | `72,735` | `46.60` / `45.99 tok/s` |
| `SmolLM2-1.7B Q4_K_M` | `1,006.7 MiB` | **`0 B`** | `42.5 MiB` | `1,047.6 MiB` | `300,952` | `6.24` / `6.62 tok/s` |
| `Dhir-2B Q4_K_M` | `1,226.5 MiB` | **`0 B`** | `47.5 MiB` | `1,271.5 MiB` | `339,442` | `5.65` / `5.75 tok/s` |
| `Dhir-2B Q8_0` | `2,063.6 MiB` | **`0 B`** | `51.3 MiB` | `2,107.5 MiB` | `546,990` | `5.32` / `5.40 tok/s` |
| **`Dhir-2B BF16`** | **`3,878.8 MiB`** | **`0 B`** | **`70.3 MiB`** | `3,912.0 MiB` *(OS file-backed pages)* | `1,024,575` | `1.35` / **`2.58 tok/s`** |

*Honest RSS reporting*: `Mapped` reduces private commit (`PeakPagefile`) by `20×–55×` (`70.3 MiB` for 3.78 GiB BF16) and eliminates model-prepare weight copies (`0.53 ms` prepare), but clean file-backed pages still count toward OS `PeakWorkingSetSize` (`3,912 MiB` when free RAM permits OS page caching) and are reclaimed by the OS rather than hard-capped in user space. For a guaranteed low working set (`<= 280–1,049 MiB`), use `Streaming` or `Hybrid`.

---

## 7. Storage I/O, Prefill Amortization & Long-Context Scaling

### 7.1 Prefill Amortization & Storage Comparison ([results/storage_io.json](results/storage_io.json))

- **Prefill amortization (`Dhir-2B Q4_K_M`, `512 MiB` streaming)**: Across prompt lengths `1 → 16 → 32 → 128 → 512`, user-space bytes read remained flat at **`1.03×–1.20×` model size** (`1,258.9 MiB` at `512` tokens = `30.28 tok/s`!), proving zero per-token layer reloads.
- **SSD (`C:` NVMe) vs HDD (`D:` 7200 RPM SATA)**: Snapshot creation was **`11.4×` faster on NVMe** (`1.21 s` vs `13.83 s`; total open `5.10 s` vs `20.78 s`). Steady-state decode on the 1.28 GB snapshot ran at `0.871 tok/s` (SSD) vs `0.850 tok/s` (HDD) because Windows standby page cache served the recently written snapshot from RAM (non-privileged session cannot purge OS standby cache; user-space bytes read != physical media bytes).
- **Storage-bound roofline confirmation**: On `Dhir-2B BF16` (`1 GiB` Hybrid, `3.27 GB` streamed per token, `C:` NVMe ~`573 MB/s`), the theoretical storage-only upper bound is `573 / 3,271.5 = 0.175 tok/s`, closely matching our measured `0.178–0.18 tok/s` (`100%` prefetch hit rate, `0.00 ms` foreground stall).

### 7.2 Long-Context & KV Cache Scaling ([results/context_scaling.json](results/context_scaling.json))

| Model (Weight Budget) | Populated Context | Peak Live Weights | KV Allocated (FP32) | Buffer Pool Peak | Worker Scratch | Peak OS WS | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Dhir-2B Q4_K_M` (`512 MiB`) | `32` | `421.1 MiB` | `7.9 MiB` | `6.3 MiB` | `2.3 MiB` | `467.7 MiB` | `18.55` | `0.885` |
| `Dhir-2B Q4_K_M` (`512 MiB`) | `128` | `420.0 MiB` | `28.9 MiB` | `16.0 MiB` | `5.4 MiB` | `498.1 MiB` | `27.01` | `0.834` |
| `Dhir-2B Q4_K_M` (`512 MiB`) | `512` | `420.0 MiB` | `112.9 MiB` | `16.0 MiB` | `12.4 MiB` | `581.4 MiB` | `28.77` | `0.854` |
| `Dhir-2B Q4_K_M` (`512 MiB`) | `1,024` | `420.0 MiB` | `224.9 MiB` | `16.0 MiB` | `24.4 MiB` | `691.4 MiB` | `29.85` | `0.841` |
| `Dhir-2B Q4_K_M` (`512 MiB`) | `2,048` | `458.4 MiB` | `448.9 MiB` | `0.7 MiB` | `48.4 MiB` | `962.4 MiB` | `27.52` | `0.876` |
| `Dhir-2B BF16` (`1,024 MiB`) | `32` | `1,024.0 MiB` | `7.4 MiB` | `6.3 MiB` | `2.3 MiB` | `1,070.1 MiB` | `4.84` | `0.167` |
| `Dhir-2B BF16` (`1,024 MiB`) | `128` | `1,024.0 MiB` | `28.4 MiB` | `16.0 MiB` | `6.4 MiB` | `1,101.9 MiB` | `17.94` | `0.150` |
| `Dhir-2B BF16` (`1,024 MiB`) | `512` | `1,024.0 MiB` | `112.4 MiB` | `16.0 MiB` | `12.4 MiB` | `1,185.2 MiB` | `24.48` | `0.125` |
| `Dhir-2B BF16` (`1,024 MiB`) | `1,024` | `1,024.0 MiB` | `224.4 MiB` | `16.0 MiB` | `24.4 MiB` | `1,297.0 MiB` | `25.79` | `0.145` |

---

## 8. Error Handling, Conformance & Cross-Platform Verification

- **Synthetic conformance** ([results/tensor_source.json](results/tensor_source.json), [results/failure_injection.json](results/failure_injection.json)): All 3 `runtime_weight_residency` tests, all 3 `runtime_streaming_inference` tests (covering all 3 dense dtypes, all 10 block encodings, tied/untied, Llama/Dhir, OperatorGroup fallback, KV rollback at Q/K/V, post-attention, Gate/Up, output, prefetch failure, and fatal truncation session invalidation), and all 8 `cli` tests passed. All 7 real-artifact CLI resource/failure rejection tests passed with actionable diagnostics.
- **Cross-platform verification** ([results/workspace.json](results/workspace.json)):
  - **Windows x64 MSVC (`rustc 1.100.1`)**: `cargo fmt --all -- --check` **PASS**, `cargo clippy --offline --locked --workspace --all-targets -- -D warnings` **PASS**, `cargo test --offline --locked --workspace --all-targets` **`168 passed, 0 failed, 0 ignored`** (46 targets).
  - **Linux x64 GNU / WSL (`rustc 1.100.1`)**: `cargo fmt --all -- --check` **PASS**, `cargo clippy --offline --locked --workspace --all-targets -- -D warnings` **PASS**, `cargo test --offline --locked --workspace --all-targets` **`169 passed, 0 failed, 0 ignored`** (46 targets).
  - **`git diff --check`**: **PASS**; `Cargo.lock` unchanged; golden RIF fixtures unchanged.
