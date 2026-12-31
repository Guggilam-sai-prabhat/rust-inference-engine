# CPU Kernel Compatibility Matrix

**Crate boundary:** All unsafe SIMD intrinsics are isolated strictly inside `cpu-kernels/` (`engine-cpu-kernels`), gated by zero-sized runtime capability proof tokens (`Avx2FmaF16cToken`, `Avx2FmaToken`, `NeonToken`). All other execution crates retain `#![forbid(unsafe_code)]`.  
**Model format:** RIF 1.1 unchanged (`transformed_weight_bytes == 0`; canonical block layouts consumed directly in-place).  
**Preset note:** `Q4_K_M` and `Q5_K_M` are mixed-tensor quantization presets composed of the ten canonical RIF 1.1 block encodings below, not separate tensor encodings.

---

## 1. Quantized Block Encoding Support Matrix (All 10 RIF 1.1 Encodings)

Key:
- **Ref (Scalar)**: `#![forbid(unsafe_code)]` canonical binary32 scalar oracle (`backend-cpu/src/quant.rs` + `engine-tensor::quant::decode_*_block`).
- **Opt (AVX2 Exact)**: Fused `NR=4` `matvec` and AVX2-decoded conflict-free `A_pack` (`MR=6, NR=2`) `matmul` in `cpu-kernels/src/{x86_avx2.rs,x86_avx2_quant_ext.rs}`.
- **Opt (AVX2 IntDot)**: Native saturation-free `VPMADDUBSW`+`VPMADDWD` integer SIMD `matvec` (`NR=4` + `hsum4`) and `MC=32` weight-reuse `matmul` in `cpu-kernels/src/x86_avx2_intdot.rs` (`Q8_0` or `Q8_K` temporary activations).
- **Int Ref (Scalar `i64`)**: Independent `#![forbid(unsafe_code)]` pure-`i64` scalar integer-dot reference in `cpu-kernels/src/act_quant.rs` used for Comparison B mathematical verification.

| Encoding | Block Elems / Bytes | Act Format | Scalar Matvec (Ref) | Exact SIMD Matvec (AVX2+FMA) | Exact SIMD Matmul (AVX2+FMA) | IntDot SIMD Matvec (AVX2+FMA) | IntDot SIMD Matmul (AVX2+FMA) | Scalar Fallback | x86_64 AVX2 Hardware Status | AArch64 NEON Status |
|---|---:|---|---|---|---|---|---|---|---|---|
| **Q4_0** | 32 / 18 B | `Q8_0` | Ref | **Opt** (`NR=4`, F16C/soft) | **Opt** (`A_pack` `MR=6,NR=2`) | **Opt** (`NR=4` `hsum4`) | **Opt** (`MC=32` `hsum4`) | Yes (always) | **PASS** (HW-qualified) | Scalar fallback (`NOT TESTED` HW) |
| **Q4_1** | 32 / 20 B | `Q8_0` | Ref | **Opt** (`NR=4`, F16C/soft) | **Opt** (`A_pack` `MR=6,NR=2`) | **Opt** (`NR=4` `hsum4`) | **Opt** (`MC=32` `hsum4`) | Yes (always) | **PASS** (HW-qualified) | Scalar fallback (`NOT TESTED` HW) |
| **Q5_0** | 32 / 22 B | `Q8_0` | Ref | **Opt** (`NR=4`, F16C/soft) | **Opt** (`A_pack` `MR=6,NR=2`) | **Opt** (`NR=4` `hsum4`) | **Opt** (`MC=32` `hsum4`) | Yes (always) | **PASS** (HW-qualified) | Scalar fallback (`NOT TESTED` HW) |
| **Q5_1** | 32 / 24 B | `Q8_0` | Ref | **Opt** (`NR=4`, F16C/soft) | **Opt** (`A_pack` `MR=6,NR=2`) | **Opt** (`NR=4` `hsum4`) | **Opt** (`MC=32` `hsum4`) | Yes (always) | **PASS** (HW-qualified) | Scalar fallback (`NOT TESTED` HW) |
| **Q8_0** | 32 / 34 B | `Q8_0` | Ref | **Opt** (`NR=4`, F16C/soft) | **Opt** (`A_pack` `MR=6,NR=2`) | **Opt** (`NR=4` `hsum4`) | **Opt** (`MC=32` `hsum4`) | Yes (always) | **PASS** (HW-qualified) | NEON `matvec` (compile-only, `NOT TESTED` HW) |
| **Q2_K** | 256 / 84 B | `Q8_K` | Ref | **Opt** (`NR=4`) | **Opt** (`A_pack` `MR=6,NR=2`) | **Opt** (`NR=4`) | **Opt** (`MC=32` `hsum4`) | Yes (always) | **PASS** (HW-qualified) | Scalar fallback (`NOT TESTED` HW) |
| **Q3_K** | 256 / 110 B | `Q8_K` | Ref | **Opt** (`NR=4`) | **Opt** (`A_pack` `MR=6,NR=2`) | **Opt** (`NR=4`) | **Opt** (`MC=32` `hsum4`) | Yes (always) | **PASS** (HW-qualified) | Scalar fallback (`NOT TESTED` HW) |
| **Q4_K** | 256 / 144 B | `Q8_K` | Ref | **Opt** (`NR=4`) | **Opt** (`A_pack` `MR=6,NR=2`) | **Opt** (`NR=4`) | **Opt** (`MC=32` `hsum4`) | Yes (always) | **PASS** (HW-qualified) | Scalar fallback (`NOT TESTED` HW) |
| **Q5_K** | 256 / 176 B | `Q8_K` | Ref | **Opt** (`NR=4`) | **Opt** (`A_pack` `MR=6,NR=2`) | **Opt** (`NR=4`) | **Opt** (`MC=32` `hsum4`) | Yes (always) | **PASS** (HW-qualified) | Scalar fallback (`NOT TESTED` HW) |
| **Q6_K** | 256 / 210 B | `Q8_K` | Ref | **Opt** (`NR=4`) | **Opt** (`A_pack` `MR=6,NR=2`) | **Opt** (`NR=4`) | **Opt** (`MC=32` `hsum4`) | Yes (always) | **PASS** (HW-qualified) | Scalar fallback (`NOT TESTED` HW) |

> **Embedding lookups:** All 10 block encodings support bounded block-by-block `embedding_lookup` (`backend-cpu/src/quant.rs`) decoding only the requested token rows with zero full-table expansion.  
> **RMSNorm / linear bias:** Quantized block encodings are rejected fail-closed at `DecoderPreflight::check_tensor` and runtime dispatch (`BackendError::UnsupportedEncoding`).

---

## 2. Dense & Non-GEMM Operator Support Matrix

| Operator | DTypes | Scalar Reference | x86_64 AVX2+FMA (+F16C) | AArch64 NEON | Notes |
|---|---|---|---|---|---|
| `matvec` (dense) | `F32`, `F16`, `BF16` | Ref | **Opt** (`NR=4`, F16C or soft F16) | Opt (`f32`/`f16`/`bf16`, compile-only) | Stays exact in `int-dot` mode |
| `matmul` (dense) | `F32`, `F16`, `BF16` | Ref | **Opt** (`A_pack` `MR=6, NR=2`) | Opt (`gemm_panel_pair`, compile-only) | Shared `PackedActivationStrip` `<= 128 KiB` |
| `rms_norm` (2D & 3D per-head) | `F32`, `F16`, `BF16` | Ref | **Opt** (dual-acc AVX2+FMA, exact `sqrt`) | Scalar fallback | Supports Q/K per-head & full-proj norm |
| `swiglu` | `F32` | Ref | **Opt** (`exp_f32x8` degree-7, `<= 2 ULP`) | Scalar fallback | Exact `_mm256_div_ps`, parallel `>= 24,576` elems |
| `rope_split_half` | `F32` | Ref | **Opt** (AVX2+FMA + `<= 8 MiB` trig cache) | Scalar fallback | Head-reused `(cos, sin)` row |
| `add` | `F32` | Ref | **Opt** (AVX2) | Opt (NEON, compile-only) | Parallel `>= 262,144` elems |
| `cached_causal_gqa` | `F32` KV | Ref (`TokenMajor`) | **Opt** (`HeadMajor`, `SimdStandard` + `SimdTiled` `BC=32`) | Opt (NEON dot/PV, compile-only) | Deterministic thread-count-invariant `Auto` |
| `pack_q8_0` / `pack_q8_k` | `F32 -> i8` | Ref (bit-exact) | **Opt** (AVX2 `round_ties_even`, bit-exact) | Scalar fallback | Strictly `[-127, +127]`, rejects non-finite |

---

## 3. Target ISA & Hardware Qualification Status

| Target / ISA Tier | Runtime Detection | Qualification Status | Evidence |
|---|---|---|---|
| **x86_64 Windows MSVC (`AVX2 + FMA + F16C`)** | `is_x86_feature_detected!` | **HARDWARE QUALIFIED (PASS)** | Intel Core i5-10300H (4C/8T); full workspace tests, 60/60 operator & int-dot parity, 13 real RIF models |
| **x86_64 Linux GNU / Debian WSL (`AVX2 + FMA + F16C`)** | `is_x86_feature_detected!` | **HARDWARE QUALIFIED (PASS)** | Same host under Debian WSL2; full workspace tests + strict Clippy + release build |
| **x86_64 without F16C (`AVX2 + FMA` soft F16)** | `Avx2FmaToken` | **CODE-QUALIFIED (PASS)** | Tested via explicit `SimdTier::X86Avx2Fma` dispatcher override in conformance tests |
| **Portable Scalar (`SimdTier::Scalar`)** | Always available | **HARDWARE QUALIFIED (PASS)** | Verified on Windows x64 & Debian x64 via `--cpu-mode scalar` & `CpuReferenceBackend` |
| **AArch64 NEON** | `is_aarch64_feature_detected!` | **COMPILE-ONLY / `NOT TESTED` ON HW** | Preserved behind `#[cfg(target_arch = "aarch64")]` + `NeonToken`; no ARM hardware present on qualification host |
| **x86_64 AVX-512 / AVX-512 VNNI / AMX** | Detected in `CpuCapabilities`, falls back to `AVX2+FMA+F16C` | **FUTURE OPPORTUNITY (`UNSUPPORTED` native kernels)** | `VPDPBUSD` / 512-bit lanes would eliminate the non-VNNI `Q8_0` prefill instruction-rate gap on newer CPUs |
| **AArch64 NEON DotProd (`SDOT` / `I8MM`)** | Detected in `CpuCapabilities`, falls back to `NEON`/`Scalar` | **FUTURE OPPORTUNITY (`UNSUPPORTED` native kernels)** | Natural target for `Q8_0`/`Q8_K` integer dot kernels once ARM64 CI hardware is available |

---

## 4. Runtime Dispatch Priority & Fallback Rules

```text
Validated CpuWeight + Input Tensor
        |
        v
CpuKernelDispatcher (immutable per CpuBackend, #![forbid(unsafe_code)])
        |
        +-- CpuExecutionMode::ScalarReference ---> Scalar Reference (1T, #![forbid(unsafe_code)])
        |
        +-- Dense Weight (F32/F16/BF16) ---------> ExactFp32Simd (AVX2+FMA[+F16C] -> NEON -> Scalar)
        |
        +-- Quantized Weight (Q4_0..Q6_K)
                |
                +-- ExactFp32Simd (Auto / Optimized / linear_exact)
                |       --> AVX2+FMA[+F16C] Exact -> NEON (Q8_0) -> Scalar Reference
                |
                +-- FastIntDotSimd (opt-in --cpu-mode int-dot)
                        --> Pack temporary Q8_0 / Q8_K (once per shared input)
                            |-- Ok & AVX2+FMA present --> Native Integer SIMD Dot (10/10 encodings)
                            |-- Err / Non-AVX2 & strict=false --> ExactFp32Simd fallback (counted!)
                            |-- Err / Non-AVX2 & strict=true  --> BackendError::InvalidArgument
```
