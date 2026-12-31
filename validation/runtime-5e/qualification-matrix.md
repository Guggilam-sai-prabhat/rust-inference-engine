# Runtime Milestone 5E — Final Compatibility & Qualification Matrix

**Status Legend:** `PASS` | `FAIL` | `BLOCKED` | `UNSUPPORTED` | `NOT TESTED` | `EXPERIMENTAL`

## 1. Model, Architecture, Mode & Feature Matrix (x86_64 AVX2+FMA+F16C, Windows MSVC)

| Architecture Profile | Model Artifact | Weight Encoding | CPU Mode | CPU ISA | Operator Avail. | Scalar Parity (A) | Int Math Parity (B) | Approx Quality (C, `<=2%` PPL) | Cached / Uncached | MoE Routing | MT Determ. (`1/2/4/8T`) | Resident | Streaming | Hybrid | Long-Context | Perf Status | Platform Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `LlamaV2` | `SmolLM2-135M F16` | `F16` | `ExactFp32Simd` | AVX2+FMA+F16C | PASS | PASS (`1.36e-4`) | N/A (dense) | N/A (exact) | PASS / PASS | N/A | PASS | PASS | PASS | PASS | PASS (`4096`) | PASS | PASS (Win+WSL) |
| `LlamaV2` | `SmolLM2-135M Q8_0` | `Q8_0` | `ExactFp32Simd` | AVX2+FMA+F16C | PASS | PASS (`1.07e-4`) | N/A | N/A | PASS / PASS | N/A | PASS | PASS | PASS | PASS | PASS | PASS | PASS (Win+WSL) |
| `LlamaV2` | `SmolLM2-135M Q8_0` | `Q8_0` | `FastIntDotSimd` | AVX2+FMA+F16C | PASS | N/A | PASS (`0` int) | PASS (`+0.28%`) | PASS / PASS | N/A | PASS | PASS | PASS | PASS | PASS | PASS | PASS (Win+WSL) |
| `LlamaV2` | `SmolLM2-135M Q6_K` | `Q6_K`+`Q8_0` | `ExactFp32Simd` / `FastIntDotSimd` | AVX2+FMA+F16C | PASS | PASS (`9.06e-5`) | PASS (`0` int) | PASS (`-0.81%`) | PASS / PASS | N/A | PASS | PASS | PASS | PASS | NOT TESTED | PASS | PASS |
| `LlamaV2` | `SmolLM2-135M Q5_K_M` | `Q5_K`+`Q6_K`+`Q8_0` | `ExactFp32Simd` / `FastIntDotSimd` | AVX2+FMA+F16C | PASS | PASS (`7.67e-5`) | PASS (`0` int) | PASS (`-0.43%`) | PASS / PASS | N/A | PASS | PASS | PASS | PASS | NOT TESTED | PASS (`1.29×` dec) | PASS |
| `LlamaV2` | `SmolLM2-135M Q4_K_M` | `Q4_K`+`Q5_0`+`Q6_K`+`Q8_0` | `ExactFp32Simd` | AVX2+FMA+F16C | PASS | PASS (`1.13e-4`) | N/A | N/A | PASS / PASS | N/A | PASS | PASS | PASS (`128M`) | PASS | PASS (`128..8192`; `16384` UNSUPPORTED) | PASS | PASS (Win+WSL) |
| `LlamaV2` | `SmolLM2-135M Q4_K_M` | `Q4_K`+`Q5_0`+`Q6_K`+`Q8_0` | `FastIntDotSimd` | AVX2+FMA+F16C | PASS | N/A | PASS (`0` int) | PASS (`-0.08%`) | PASS / PASS | N/A | PASS | PASS | PASS (`128M`) | PASS | PASS (`128..8192`; `16384` UNSUPPORTED) | PASS (`1.44×` dec) | PASS (Win+WSL) |
| `Qwen2V1` | `Qwen2.5-0.5B BF16` | `BF16` | `ExactFp32Simd` | AVX2+FMA+F16C | PASS | PASS (5D.4 contract) | N/A (dense) | N/A | PASS / PASS | N/A | PASS | PASS | NOT TESTED | NOT TESTED | NOT TESTED | PASS | PASS |
| `Qwen2V1` | `Qwen2.5-0.5B Q8_0` | `Q8_0` | `ExactFp32Simd` / `FastIntDotSimd` | AVX2+FMA+F16C | PASS | PASS (`2.19e-4`) | PASS (`0` int) | PASS (`-1.15%`) | PASS / PASS | N/A | PASS | PASS | PASS | PASS | NOT TESTED | PASS (`0.94–1.07×`) | PASS |
| `Qwen2V1` | `Qwen2.5-0.5B Q4_K_M` | `Q4_K`+`Q5_0`+`Q6_K`+`Q8_0` | `ExactFp32Simd` | AVX2+FMA+F16C | PASS | PASS (`4.91e-4`) | N/A | N/A | PASS / PASS | N/A | PASS | PASS | PASS (`128M`) | PASS | PASS (`128..16384`) | PASS | PASS |
| `Qwen2V1` | `Qwen2.5-0.5B Q4_K_M` | `Q4_K`+`Q5_0`+`Q6_K`+`Q8_0` | `FastIntDotSimd` | AVX2+FMA+F16C | PASS | N/A | PASS (`0` int) | PASS (`+0.12%`) | PASS / PASS | N/A | PASS | PASS | PASS (`128M`) | PASS | PASS (`128..16384`) | PASS (`1.38×` dec) | PASS |
| `LlamaV2` | `SmolLM2-1.7B Q4_K_M` | `Q4_K`+`Q6_K` | `ExactFp32Simd` | AVX2+FMA+F16C | PASS | PASS (`3.60e-4`) | N/A | N/A | PASS / PASS | N/A | PASS | PASS | PASS (`256M`) | PASS (`512M,1G`) | PASS (`128..2048`); `4096,8192` **BLOCKED**; `16384` **UNSUPPORTED** | PASS | PASS |
| `LlamaV2` | `SmolLM2-1.7B Q4_K_M` | `Q4_K`+`Q6_K` | `FastIntDotSimd` | AVX2+FMA+F16C | PASS | N/A | PASS (`0` int) | PASS (`+1.44%` pos `1..62`; pos-0 outlier documented) | PASS / PASS | N/A | PASS | PASS | PASS (`256M`) | PASS (`512M,1G`) | PASS (`128..2048`); `4096,8192` **BLOCKED**; `16384` **UNSUPPORTED** | PASS (`1.25×` dec) | PASS |
| `DhirV1` | `Dhir-2B Q8_0` | `Q8_0` | `ExactFp32Simd` / `FastIntDotSimd` | AVX2+FMA+F16C | PASS | PASS (5D.2) | PASS (`0` int) | NOT TESTED (PPL) | PASS / PASS | N/A | PASS | PASS | NOT TESTED | NOT TESTED | NOT TESTED | Exact PASS / IntDot `0.83–0.86×` (BW-bound) | PASS |
| `DhirV1` | `Dhir-2B Q4_K_M` | `Q4_K`+`Q6_K` | `ExactFp32Simd` / `FastIntDotSimd` | AVX2+FMA+F16C | PASS | PASS (5D.2) | PASS (`0` int) | PASS (`-0.17%`, `16/16` greedy) | PASS / PASS | N/A | PASS | PASS | PASS (`256M`) | PASS (`512M`) | NOT TESTED | PASS (`1.23×` dec) | PASS |
| `DhirMoeV1` | `Dhir-5B-A1.7B Q4_K_M` | `Q4_K`+`Q6_K` | `ExactFp32Simd` | AVX2+FMA+F16C | PASS | PASS (5D.3) | N/A | N/A | PASS / PASS | PASS (exact) | PASS | BLOCKED (RAM + OS) | PASS (`512M`) | PASS (`1G,2G`) | NOT TESTED | PASS (`+23.9%` vs 5D.4) | PASS |
| `DhirMoeV1` | `Dhir-5B-A1.7B Q4_K_M` | `Q4_K`+`Q6_K` | `FastIntDotSimd` | AVX2+FMA+F16C | PASS | N/A | PASS (`0` int) | PASS (`-0.96%`, `12/12` greedy) | PASS / PASS | PASS (`99.16%` exact set, `11/11` `<0.05` margin) | PASS | BLOCKED (RAM + OS) | PASS (`512M`) | PASS (`1G,2G`) | NOT TESTED | PASS (`1.26×` expert compute; I/O-bound overall) | PASS |
| `OlmoeV1` | `OLMoE-1B-7B Q4_K_M` | `Q4_K`+`Q6_K` | `ExactFp32Simd` | AVX2+FMA+F16C | PASS | PASS (`4/4` NumPy ref) | N/A | N/A | PASS / PASS | PASS (exact) | PASS | BLOCKED (4.2G > free RAM) | NOT TESTED | PASS (`1G,2G`) | NOT TESTED | PASS | PASS |
| `OlmoeV1` | `OLMoE-1B-7B Q4_K_M` | `Q4_K`+`Q6_K` | `FastIntDotSimd` | AVX2+FMA+F16C | PASS | N/A | PASS (`0` int) | **FAIL** (`+3.81%` @32 / `+5.41%` @64) | PASS / PASS | `98.55%` slot overlap (`88.5%` set, all `<0.10` margin) | PASS | BLOCKED | NOT TESTED | PASS (`1G,2G`) | NOT TESTED | PASS (`1.18×` PP / `1.17×` dec) | **EXPERIMENTAL** |
| Synthetic (all 10) | Synthetic 10-encoding models | `Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K` | All 3 modes | AVX2+FMA+F16C & Scalar | PASS (10/10) | PASS (`60/60`) | PASS (`60/60`, `0` int err) | PASS (`cos > 0.998`) | PASS / PASS | PASS (`runtime_moe_integer`) | PASS | PASS | PASS | PASS | PASS | PASS | PASS (Win+WSL) |

## 2. Platform & Experimental Features Status

| Component / Target | Status | Notes |
|---|---|---|
| **Windows x64 MSVC (`AVX2 + FMA + F16C`)** | **PASS** | Hardware-qualified across all suites and 13 RIF 1.1 models |
| **Debian x64 WSL (`AVX2 + FMA + F16C`)** | **PASS** | Workspace `fmt`, `clippy -D warnings`, `test --all-targets`, `build --release` verified |
| **x86_64 Scalar Fallback (`--cpu-mode scalar`)** | **PASS** | Hardware-qualified on Windows & Linux (`#![forbid(unsafe_code)]`) |
| **AArch64 NEON** | **NOT TESTED** (Compile-only) | Preserved behind `NeonToken`; no ARM hardware available for qualification |
| **x86_64 AVX-512 / VNNI / AMX** | **UNSUPPORTED** (native kernels) | Safely falls back to `AVX2 + FMA + F16C` via runtime feature detection |
| **`--weight-residency mapped`** | **EXPERIMENTAL** | Fail-closed behind `--allow-experimental-mapped`; safety review remains `PENDING MAINTAINER APPROVAL` |
| **Vulkan GPU backend (`backend-vk`)** | **UNSUPPORTED** (Out of Scope for 5E) | Bounded handoff published in `cpu-optimization-handoff.md` for Runtime Milestone 6 |
