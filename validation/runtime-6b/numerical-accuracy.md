# Runtime Milestone 6B — Numerical Accuracy & Parity Qualification

**Primary Semantic Oracle:** `CpuReferenceBackend` (`CpuExecutionMode::ScalarReference`, `#![forbid(unsafe_code)]`)  
**Secondary Cross-Check:** `CpuBackend::new()` (`ExactFp32Simd`, AVX2+FMA+F16C)  
**Baseline Vulkan Numerical Policy:** Original `F32`/`F16`/`BF16` dense weight storage · `FP32` activations · `FP32` arithmetic · `FP32` accumulation · `FP32` outputs.

---

## 1. Exhaustive Packed Dense Decoding Verification (`results/dense_storage.json`)

Verified independently from downstream arithmetic via `dense_decode_verify.comp` across **all 65,536** 16-bit patterns at both even (`start_elem = 0`) and odd (`start_elem = 1`) halfword indices:

| Device | Format | Total Patterns | Bit-Exact Non-NaN | NaN Preserved | BF16 Subnormal FTZ | Mismatches | Status |
|---|---|---:|---:|---:|---:|---:|---|
| **NVIDIA GTX 1650 Ti** | `F16` | `65,536` | `63,488` | `2,048` | N/A | `0` | **PASS** |
| **NVIDIA GTX 1650 Ti** | `BF16` | `65,536` | `65,282` | `254` | `0 / 254` | `0` | **PASS** |
| **Intel UHD Graphics** | `F16` | `65,536` | `63,488` | `2,048` | N/A | `0` | **PASS** |
| **Intel UHD Graphics** | `BF16` | `65,536` | `65,282` | `254` | `0 / 254` | `0` | **PASS** |

---

## 2. Per-Operator Numerical Parity Summary (`results/*_parity.json`)

All acceptance thresholds were defined prior to execution based on FP32 accumulation order bounds and IEEE-754 precision limits. **Zero** non-finite outputs occurred across every test case on both GPUs.

| Operator | Tested Dimensions & DTypes | Contract / Tolerance | NVIDIA GTX 1650 Ti Worst `max_abs` / `RMSE` | Intel UHD Graphics Worst `max_abs` / `RMSE` | Result |
|---|---|---|---|---|---|
| **Embedding lookup** (`24` cases) | `F32`/`F16`/`BF16`; `[17,1]`..`[1024,513]`, odd widths, repeats, tied | Bit-exact (`0.0`) | `0.000e0` / `0.000e0` | `0.000e0` / `0.000e0` | **PASS** |
| **Matvec** (`60` cases, portable + subgroup) | `F32`/`F16`/`BF16`; `(1,1)`..`(2048,2048)`, odd row halfwords | `max(1e-4, 5e-6*sqrt(K))` | `1.860e-5` / `1.618e-6` | `1.907e-5` / `1.630e-6` | **PASS** |
| **Large Vocab Matvec** (`8` cases) | `32K×1024` (`F16`/`BF16`), `49K×1024` (`F16`), `152K×1536` (`F16`, `445.1 MiB`) | `max_abs <= 1e-4` | `1.043e-6` (152K F16) | `1.073e-6` (152K F16) | **PASS** |
| **Matmul** (`60` cases, `16x64` & `64x64`) | `F32`/`F16`/`BF16`; `m=1..128`, odd `(n,k)` up to `(128,512,768)` | `max(1e-4, 5e-6*sqrt(K))` | `1.550e-6` / `2.523e-7` | `1.550e-6` / `2.523e-7` | **PASS** |
| **Linear & `linear_exact`** (`48` cases) | All 9 mixed `(w_dt, b_dt)` + `None`, `m=1, 7, 32` | `max_abs <= 1e-4`; `linear == linear_exact` bit-exact | `9.537e-7` / `1.404e-7` | `9.537e-7` / `1.389e-7` | **PASS** |
| **RMSNorm** (`48` cases) | `F32`/`F16`/`BF16`; 1D `[1]`, `[127]`, 2D up to `[4,4096]`, 3D `[16,16,128]` | `max_abs <= 1e-5` | `1.907e-6` / `4.621e-7` | `2.146e-6` / `4.871e-7` | **PASS** |
| **Split-Half RoPE** (`16` cases) | `FP32`; `head_dim=2..128`, `theta=10K/1M`, `pos=0..131,072` | `max_abs <= 1e-5` | `1.341e-7` / `2.826e-8` | `1.192e-7` / `2.276e-8` | **PASS** |
| **SwiGLU** (`6` cases) | `FP32`; `±1000`, `±89`, `±88`, `±0`, `±1e-6`, `n=257, 16385` | `max_abs <= 1e-5` / `max_rel <= 1e-5` | `9.537e-7` / `7.986e-8` | `9.537e-7` / `8.064e-8` | **PASS** |
| **Residual Add** (`4` cases) | `FP32`; `n=257, 16385` + sliced views | Bit-exact (`0.0`) | `0.000e0` / `0.000e0` | `0.000e0` / `0.000e0` | **PASS** |
| **Grouped & Batched Linear** | Mixed `F32`/`F16`/`BF16` QKV + biases, heterogeneous batch | `max_abs <= 1e-4`; grouped == single bit-exact | `1.252e-6` / `2.281e-7` | `1.252e-6` / `2.261e-7` | **PASS** |
| **Synthetic MLP+Vocab Chain** (`6` cases) | `F32`/`F16`/`BF16`; 11-token prefill, 9 dispatches, 1 submission | `max_abs <= 1e-3`, `cos >= 0.99999`, exact argmax | `3.576e-6`, `cos=0.99999999999986`, argmax exact | `3.815e-6`, `cos=0.99999999999986`, argmax exact | **PASS** |
| **Synthetic QKV+RoPE Chain** (`6` cases) | `F32`/`F16`/`BF16`; 11-token prefill, `pos=37..47` | `max_abs <= 1e-4` | `2.384e-6`, `cos=0.99999999999996` | `2.384e-6`, `cos=0.99999999999996` | **PASS** |

---

## 3. Empirical Hardware Finding & Shader Fix: GPU Trigonometric Approximation in RoPE

During initial physical qualification of `dense_rope_split_half.comp` using GLSL built-in `cos(angle)` / `sin(angle)`:
- **NVIDIA GTX 1650 Ti** drifted to `max_abs = 1.387e-4` at `pos = 1,024` due to hardware fast range reduction for large angles (`|angle| >> pi`).
- **Intel UHD Graphics (Gen9.5)** exhibited `max_abs = 2.092e-5` **even at `pos = 0` (`angle = 0.0`)** because Gen9.5 Extended Math `MATH.SIN`/`MATH.COS` uses a fast ~15.5-bit lookup table (permitted by the Vulkan 1.2 SPIR-V GLSL.std.450 spec tolerance of `2^-11 ≈ 4.88e-4`).

Rather than widening numerical tolerances, we replaced hardware `sin()`/`cos()` in `dense_rope_split_half.comp` with a **portable exact 5-bit Cody-Waite quadrant reduction modulo `pi/2` (`HALF_PI_C0..C4` with `precise` `NoContraction`) + degree-9/10 FP32 minimax polynomials on `[-pi/4, +pi/4]`**. Re-qualification across **both** GPUs immediately reduced RoPE error to **`0.000e0` at `pos = 0`** and **`<= 1.341e-7` (~1 ULP of FP32) all the way to `pos = 131,072`**, and brought Intel QKV+RoPE chain parity down from `1.290e-4` to **`2.384e-6`**.
