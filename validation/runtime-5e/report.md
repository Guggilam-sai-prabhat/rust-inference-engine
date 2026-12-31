# Runtime Milestone 5E — Final Qualification Report

**Milestone:** Runtime Milestone 5E — Advanced Quantized CPU Execution and Final CPU Optimization  
**Status:** **QUALIFIED** (with explicit opt-in policy for `FastIntDotSimd`, `EXPERIMENTAL` classification for `OlmoeV1` `FastIntDotSimd`, and `PENDING MAINTAINER APPROVAL` preserved for experimental `--weight-residency mapped`)  
**Host:** Intel Core i5-10300H (4 physical cores / 8 logical threads, x86_64 `AVX2 + FMA + F16C`, no AVX-512/VNNI, 7.84 GiB DDR4-2933, ~13.90 GB/s sustained DRAM roof)  
**Companion artifacts:** [reproduce.md](reproduce.md) · [qualification-matrix.md](qualification-matrix.md) · [numerical-accuracy.md](numerical-accuracy.md) · [integer-kernel-safety-review.md](integer-kernel-safety-review.md) · [performance-comparison.md](performance-comparison.md) · [cpu-optimization-handoff.md](cpu-optimization-handoff.md) · `results/*.json`.

---

## 1. Executive Summary

Runtime Milestone 5E completes the native Rust CPU inference optimization sequence before native Vulkan GPU backend development (Runtime Milestone 6), while preserving RIF 1.1 unchanged, zero whole-model FP32 expansion, zero persistent repacked weights (`transformed_weight_bytes == 0`), and strict workspace safety (`#![forbid(unsafe_code)]` across all 13 non-kernel, non-snapshot crates):

1. **Phase 5E.0 (Fresh Baseline & 5D.4 Reconciliation):** Captured a fresh pre-5E baseline (`results/baseline.json`), verified independent pure-NumPy 4-step greedy parity for `OLMoE-1B-7B` (`[187, 187, 48062, 414]`, `4/4` exact), added 47 multi-codepoint Unicode 15.0 NFC vectors plus exhaustive 11,172 Hangul syllable round-trip tests in `tokenizer/src/nfc.rs`, and preserved `--allow-experimental-mapped` fail-closed pending maintainer approval.
2. **Phase 5E.1 (Dynamic CPU Workload Scheduling & MoE Batching):** Implemented cost-weighted, projection-boundary-preserving dynamic tile work-stealing across mixed dense/quantized grouped projections (`DirectSerial` / `IndependentParallel` / `GroupedDynamic`), worker imbalance telemetry (`worker_imbalance_ratio = 0.08–0.13`), atomic error cancellation, and hardware-neutral `Backend::linear_batch` / `Backend::linear_exact` for concurrent budget-bounded MoE expert waves and permanently exact router projections. Completely eliminated the Runtime 5D.4 grouped decode regressions (`Dhir-2B Q4_K_M` grouped ON `7.07` vs OFF `6.98 tok/s`; `Dhir-5B MoE` 5E Exact `+19.4%` prefill / `+23.9%` decode over 5D.4).
3. **Phase 5E.2 (Complete 10/10 Exact FP32 SIMD Coverage):** Completed native AVX2+FMA (+F16C) fused `NR=4` `matvec` and AVX2-decoded conflict-free `A_pack` (`MR=6, NR=2`) `matmul` across all ten RIF 1.1 block encodings (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`), achieving `25.9×–58.0×` matvec and `31.5×–100.1×` matmul speedups over scalar with `60/60` operator parity `PASS`.
4. **Phase 5E.3 (Native Temporary Activation Quantization & Opt-In `FastIntDotSimd`):** Implemented bit-exact `Q8_0` (`44 B / 32 elems`) and `Q8_K` (`292 B / 256 elems`) temporary activation packers with strict `[-127, +127]` clamping, non-finite rejection, saturation-free `VPMADDUBSW`+`VPMADDWD` AVX2 `NR=4` `hsum4` `matvec` and `MC=32` weight-reuse `matmul` kernels for all ten RIF 1.1 encodings (`0` integer error vs pure-safe `i64` reference on adversarial boundaries), execution-scoped packing reuse (`0.15%–0.90%` packing overhead; `54.8–584 KiB` bounded scratch constant up to `16,384` tokens), profiler attribution, and opt-in `--cpu-mode int-dot` CLI selection (`Auto` remains `ExactFp32Simd`).
5. **Phase 5E.4 (Qualification & External Comparison):** Delivered up to **`1.44×`** decode speedup over 5E `ExactFp32Simd` (`SmolLM2-135M Q4_K_M`: `126.70 tok/s`, `13.13 GB/s` = `94.5%` of host DRAM roof; `Qwen2.5-0.5B Q4_K_M`: `32.42 tok/s`, `1.38×`; `SmolLM2-1.7B Q4_K_M`: `10.16 tok/s`, `1.25×`; `Dhir-2B Q4_K_M`: `8.64 tok/s`, `1.23×` alternating / `1.31×` vs 5D.4), outperforming pinned CPU-only `llama.cpp` (`build 13171`) on `SmolLM2-135M` (`1.41×` PP / `1.17×` TG) and `Qwen2.5-0.5B Q4_K_M` prefill (`1.92×` PP, `0.93×` TG) while maintaining `0 B` persistent weight repacking.

---

## 2. Summary of Verification & Qualification Gates

| Gate | Status | Evidence |
|---|---|---|
| **Exact SIMD 10-encoding operator parity (Comparison A)** | **PASS (`60/60`)** | `results/operator_parity.json`, `runtime_simd_encodings.rs` (6/6) |
| **Activation packing parity & edge cases (`Q8_0`/`Q8_K`)** | **PASS** | `results/activation_quantization.json`, `runtime_activation_quantization.rs` (3/3) |
| **Integer-dot math parity (Comparison B, adversarial `-128`)** | **PASS (`60/60`, `0` int err)** | `results/integer_dot_parity.json`, `runtime_integer_dot.rs` (2/2) |
| **Controlled alternating A/B Exact regression check (`<=3%`)** | **PASS** | `results/scheduling.json` (restoring `workers*6` eliminated `-4.7%/-5.9%` tail stall -> `+3.8%/+19.4%`) |
| **Dense real-model `<= 2.0%` PPL gate (Comparison C)** | **PASS (`10/10`)** | `results/dense_models.json` (`SmolLM2-1.7B` `+1.44%` / `0.9981` cos on pos `1..62`; pos-0 outlier isolated) |
| **Sparse MoE `<= 2.0%` PPL gate (`DhirMoeV1`)** | **PASS (`-0.963%`)** | `results/moe_models.json` (`99.16%` exact route set, `12/12` greedy match, `11/11` margins `<0.05`) |
| **Sparse MoE `<= 2.0%` PPL gate (`OlmoeV1`, 64E top-8 unnorm)** | **FAIL → `EXPERIMENTAL`** | `results/moe_models.json` (`+3.81%` @32 / `+5.41%` @64; `0` kernel bug; `98.55%` slot overlap; gate NOT relaxed) |
| **Independent 4-step `OLMoE` NumPy parity** | **PASS (`4/4` exact)** | `results/olmoe_multistep_ref.json` |
| **Unicode 15.0 NFC multi-codepoint + Hangul conformance** | **PASS (`47` + `11,172`)** | `tokenizer/src/nfc.rs` (`engine-tokenizer`: 6/6 PASS) |
| **Long-context scaling (`128..16,384` tokens)** | **PASS (within limits)** | `results/long_context.json` (`SmolLM2-135M` to `8,192`; `Qwen2.5-0.5B` to `16,384`; `1.7B` to `2,048`; `4096/8192` `BLOCKED`) |
| **Memory-constrained residency (Workload E, `128 MiB..2 GiB`)** | **PASS (`24/24` within budget)** | `results/memory.json` (`transformed_weight_bytes = 0`, `TempAct <= 584 KiB`) |
| **Experimental mapped storage safety review** | **`PENDING MAINTAINER APPROVAL`** | Untouched fail-closed gate `--allow-experimental-mapped`; unused by 5E |

---

## 3. Cross-Platform Workspace Verification (Exact Tool Outputs)

| Platform | OS / Kernel | Toolchain | `cargo fmt --check` | `cargo clippy --all-targets -D warnings` | `cargo test --workspace --all-targets` | `cargo build --release --workspace` |
|---|---|---|---|---|---|---|
| **Windows x64 MSVC** | Windows 11 x86_64 | `rustc 1.100.1 (20ddd0171 2026-11-25)` / `LLVM 23.1.5` (`stable-x86_64-pc-windows-msvc`) | **PASS** | **PASS (0 warnings)** | **PASS (`219 passed, 0 failed, 0 ignored` across 62 binaries/doc-suites)** | **PASS** |
| **Debian x64 WSL** | Linux `4.4.0-19041-Microsoft` x86_64 GNU/Linux | `rustc 1.100.1 (20ddd0171 2026-11-25)` / `LLVM 23.1.5` (`x86_64-unknown-linux-gnu`) | **PASS** | **PASS (0 warnings)** | **PASS (`220 passed, 0 failed, 0 ignored` across 62 binaries/doc-suites)** | **PASS** |

- `Cargo.lock` and `conformance/fixtures/` remain completely untouched (`--offline --locked`).
- Release `engine.exe generate` CLI smoke tests verified identical stdout (`"In essence, a neural network is a mathematical model"`) across `--cpu-mode scalar`, `--cpu-mode simd`, and `--cpu-mode int-dot` with full diagnostics emitted strictly to `stderr`.

---

## 4. Remaining Limitations & Next Milestone Readiness

1. **Opt-in approximate mode policy:** `FastIntDotSimd` remains opt-in (`--cpu-mode int-dot`), and `OlmoeV1` (`64` experts, top-8 unnormalized) remains `EXPERIMENTAL` on `int-dot` (`+3.81%..+5.41%` PPL shift).
2. **Workloads where `FastIntDotSimd` yields no gain or regresses (disclosed):** DRAM-saturated `Q8_0` (`Dhir-2B Q8_0`: `0.83×` PP / `0.86×` decode), legacy `m=32` prefill on non-VNNI AVX2 (`Q4_0`/`Q4_1`/`Q5_1`/`Q8_0` microbenchmarks `0.67×–0.92×`), storage-I/O-bound tight-budget streaming/hybrid decode (`256 MiB–2 GiB`), and very long context (`ctx = 16,384`) where quadratic attention & FP32 KV reads dominate.
3. **Hardware / ISA scope:** Only x86_64 `AVX2 + FMA + F16C` and scalar paths are hardware-qualified; AArch64 NEON is compile-only (`NOT TESTED` on ARM hardware), and AVX-512 / VNNI / AMX / NEON `SDOT` remain future CPU opportunities.
4. **Resource-blocked host cases:** `SmolLM2-1.7B` at `ctx = 4,096 / 8,192` and full-resident `Dhir-5B MoE` / `OLMoE-1B-7B` are `BLOCKED` by the host's 7.84 GiB RAM.
5. **Runtime Milestone 6 (Native Vulkan GPU Backend):** All hardware-neutral `Backend`, `ExecutionCapabilities`, `WeightSource`, `KvCache`, and `DecoderModel` contracts are verified and ready for Vulkan implementation; see [cpu-optimization-handoff.md](cpu-optimization-handoff.md).
