# CPU Execution Modes

**Applies to:** `engine-backend-cpu`, `engine-cpu-kernels`, `engine-cli`  
**Status:** Runtime Milestone 5E qualified  
**Default Policy:** `Auto` resolves to `ExactFp32Simd` (`Optimized`). `FastIntDotSimd` (`int-dot`) is explicitly **opt-in**.

---

## 1. Execution Mode Overview

The CPU backend exposes four logical variants in `CpuExecutionMode` (`backend-cpu/src/lib.rs`) covering three distinct numerical execution paths:

| Rust Variant | CLI `--cpu-mode` Flag | Numerical Path | Threading | Activation Storage | Default? |
|---|---|---|---|---|---|
| `CpuExecutionMode::ScalarReference` | `scalar` | Pure-safe `#![forbid(unsafe_code)]` scalar RIF 1.1 reference | Always `1T` | FP32 | No |
| `CpuExecutionMode::Auto` | `auto` | Resolves to `ExactFp32Simd` (`Optimized`) on AVX2/NEON hosts, falling back to `ScalarReference` on scalar-only hosts | Physical-core aware (`ThreadCount::Auto`) | FP32 | **Yes** |
| `CpuExecutionMode::Optimized` | `simd`, `optimized` | `ExactFp32Simd` (fused on-the-fly block decode + FP32 FMA across all 10 RIF 1.1 encodings + dense F32/F16/BF16) | Multi-threaded (`CpuThreadPool`) | FP32 | Alias for `Auto` on SIMD hosts |
| `CpuExecutionMode::FastIntDotSimd` | `int-dot` | Opt-in native integer SIMD dot products (`VPMADDUBSW` + `VPMADDWD`) using temporary `Q8_0` / `Q8_K` packed activations | Multi-threaded (`CpuThreadPool`) | FP32 hidden state + temporary `Q8_0`/`Q8_K` scratch | **No (opt-in only)** |

### Why `Auto` Remains `ExactFp32Simd`

1. `ExactFp32Simd` preserves the existing full-FP32 activation numerical contract (`max_abs_err <= 4.91e-4` vs `ScalarReference` across all dense models) with zero activation quantization error and full 10/10 RIF 1.1 AVX2+FMA coverage.
2. `FastIntDotSimd` introduces a bounded approximation from temporary 8-bit activation quantization:
   - Passes the conservative `<= 2.0%` relative perplexity degradation gate across all 10 dense qualification checkpoints (including `SmolLM2-1.7B` on positions `1..62`, `+1.44%`, with position-0 massive-activation behavior documented separately) and normalized sparse MoE (`Dhir-5B-A1.7B`, `-0.963%`).
   - Remains **`EXPERIMENTAL`** on 64-expert top-8 unnormalized MoE (`OLMoE-1B-7B-0125-Instruct-Q4_K_M`, `+3.81%..+5.41%` PPL shift driven by tight-margin `< 0.097` expert slot flips despite `98.55%` slot overlap and `8/8` greedy match).
   - Provides major decode speedups (`1.23×–1.53×` end-to-end on resident Q4_K_M models) and K-quant prefill gains (`1.05×–1.38×`), while memory-I/O-bound streaming/hybrid workloads and non-VNNI `Q8_0` prefill show small or no gains.
3. Keeping `FastIntDotSimd` explicitly opt-in guarantees zero silent behavioral change for existing callers and lets a future milestone evaluate default-policy promotion once wider ISA (AVX-512 VNNI / NEON SDOT) and high-expert-count MoE mitigations are qualified.

---

## 2. Numerical Contracts & Determinism

| Property | `ScalarReference` | `ExactFp32Simd` (`simd`/`auto`) | `FastIntDotSimd` (`int-dot`) |
|---|---|---|---|
| **Exact FP32 parity vs Scalar** | Identity (`0.0`) | `max_abs <= 1e-4` or `rel_l2 <= 1e-5` (operator), `<= 5e-4` (30-layer real models) | Not required to be bit-identical (distinct activation representation) |
| **Integer math parity vs `i64` int-dot ref** | N/A | N/A | **Strictly `0` integer error** on all 10 encodings; FP32 rescale `< 1e-4` |
| **Multi-thread determinism (`1T == 2T == 4T == 8T`)** | `1T` only | Bit-exact within same resolved attention algorithm | **Bit-exact** across `1T`, `2T`, `4T`, `8T` |
| **MoE router projection (`Backend::linear_exact`)** | Exact scalar | Exact SIMD | **Always stays on `ExactFp32Simd`** (routers are never activation-quantized) |
| **Dense weights (`F32`/`F16`/`BF16`)** | Scalar exact | Exact SIMD | Exact SIMD (no activation quantization on dense projections) |
| **Non-finite activations (`NaN` / `±Inf`)** | Propagates IEEE-754 | Propagates IEEE-754 | Rejected by packer (never clamped); falls back to `ExactFp32Simd` or fails if `strict_int_dot_policy = true` |

---

## 3. Strict Policy vs Documented Exact Fallback

`CpuBackendConfig` provides two safety controls for `FastIntDotSimd`:

- **`with_strict_int_dot_policy(bool)` (default: `false`)**:
  - When `false` (default): if the host lacks AVX2+FMA, or if an input row has unsupported geometry, non-finite values, or exceeds `max_temp_act_quant_bytes`, the dispatcher increments `int_dot_fallback_to_exact_calls` and executes the exact `ExactFp32Simd` (or `ScalarReference`) kernel cleanly.
  - When `true`: any inability to execute the integer-dot path fails explicitly with `BackendError::InvalidArgument` instead of silently falling back.
- **`with_max_temp_act_quant_bytes(usize)` (default & hard ceiling: `MAX_TEMP_ACT_QUANT_BYTES = 16 MiB`)**:
  - Bounds peak temporary `Q8_0` / `Q8_K` scratch allocations per operation. Exceeding this budget triggers either documented exact fallback (`strict = false`) or an explicit budget error (`strict = true`), releasing any partial reservation cleanly.
- **No silent downgrade from exact to approximate**: `ExactFp32Simd` and `ScalarReference` **never** invoke integer-dot kernels under any configuration.

---

## 4. CLI Usage & Diagnostics

Select the CPU execution mode via `--cpu-mode` on `engine generate`:

```powershell
# Scalar reference (1T, #![forbid(unsafe_code)])
engine generate --model model.rif --prompt "Explain neural networks." --cpu-mode scalar

# Exact FP32 SIMD (default; alias: auto, optimized)
engine generate --model model.rif --prompt "Explain neural networks." --cpu-mode simd

# Opt-in native integer SIMD dot products
engine generate --model model.rif --prompt "Explain neural networks." --cpu-mode int-dot
```

Diagnostic telemetry is emitted exclusively to `stderr` (never polluting generated text on `stdout`) when `--diagnostics` is active:

- Requested execution mode (`requested_mode`) and active ISA tier (`active_tier`, compiled vs runtime features).
- Effective `prefill_threads` and `decode_threads`.
- Supported integer-dot encodings (`Q4_0,Q4_1,Q5_0,Q5_1,Q8_0,Q2_K,Q3_K,Q4_K,Q5_K,Q6_K` on x86-64 AVX2+FMA; `none` on scalar/NEON).
- Actual runtime kernel usage counters: `int_dot_calls`, `exact_simd_calls`, `scalar_calls`, `int_dot_fallback_calls`.
- Activation packing telemetry: `act_pack_calls`, `act_pack_reuses`, `peak_temp_act_quant_bytes`, and `ActivationQuantPack` profiler timing.
- Memory & residency summary: `transformed_weight_bytes=0`, `peak_worker_scratch_bytes`, `weight_residency`, and quantized resident bytes.

See also: [CPU Kernel Compatibility Matrix](CPU_KERNEL_COMPATIBILITY.md) · [Temporary Activation Quantization](ACTIVATION_QUANTIZATION.md) · [Runtime 5E Numerical Accuracy](../validation/runtime-5e/numerical-accuracy.md).
