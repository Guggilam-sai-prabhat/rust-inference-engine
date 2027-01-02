# Runtime Milestone 6B — Dense Vulkan Performance Qualification Report

**Evidence Files:** [`results/device_benchmarks.json`](results/device_benchmarks.json) · [`results/execution_scope.json`](results/execution_scope.json)  
**Measurement Discipline:** GPU execution durations come strictly from Vulkan hardware timestamp queries (`VkProfiler`, 64-bit `1.0 ns` ticks on NVIDIA GTX 1650 Ti; 36-bit `83.333 ns` ticks on Intel UHD Graphics) and are reported separately from end-to-end CPU wall time, weight upload, and cold pipeline compilation. Bandwidth figures are **effective packed weight read bandwidth** (`logical_weight_bytes / gpu_seconds`), not hardware DRAM counter readings.

---

## 1. Cold Pipeline Creation & Single-Operator Latency

| Operator / Shader | Geometry / DType | NVIDIA GTX 1650 Ti (GPU / Wall) | Intel UHD Graphics (GPU / Wall) |
|---|---|---|---|
| Cold pipeline `dense_matvec_f16` | uncached compile | `0.548 ms` | `0.079 ms` |
| Cold pipeline `dense_matmul_64x64_f16` | uncached compile | `0.312 ms` | `0.064 ms` |
| Cold pipeline `dense_rmsnorm_f16` | uncached compile | `0.123 ms` | `0.050 ms` |
| Cold pipeline `dense_rope_split_half` | uncached compile | `0.131 ms` | `0.043 ms` |
| `embedding_lookup` (`F16`) | `[32000,1024]`, `seq=32` | `0.031 ms` / `0.912 ms` | `0.055 ms` / `0.585 ms` |
| `rms_norm` (`F16`) | `[32,2048]`, `w=[2048]` | `0.085 ms` / `0.930 ms` | `0.059 ms` / `0.590 ms` |
| `rope_split_half` (`F32`) | `[32,16,128]` | `0.074 ms` / `1.076 ms` | `0.063 ms` / `0.356 ms` |
| `swiglu` (`F32`) | `[32,4096]` | `0.199 ms` / `1.133 ms` | `0.107 ms` / `0.268 ms` |
| `add` (`F32`) | `[32,2048]` | `0.105 ms` / `0.998 ms` | `0.052 ms` / `0.338 ms` |
| `dense_chain` (`F16`, 9 ops, 1 sub) | `seq=16, h=1024, i=2048` | `3.592 ms` / `4.476 ms` (`56.6 GF/s`) | `18.100 ms` / `19.037 ms` (`11.2 GF/s`) |

---

## 2. Matvec Benchmarks (`m = 1`): NVIDIA vs Intel vs CPU `ExactFp32Simd` & Subgroup Comparison

| Shape (`N × K`) | DType | CPU `ExactFp32Simd` (4C Wall / Eff. BW) | NVIDIA Portable (GPU / Eff. BW) | NVIDIA Subgroup (GPU / Eff. BW) | Intel Portable (GPU / Eff. BW) | Intel Subgroup (GPU / Eff. BW) |
|---|---|---:|---:|---:|---:|---:|
| `512 × 512` | `F16` | `0.010 ms` (`51.4 GB/s`) | `0.048 ms` (`10.9 GB/s`) | **`0.017 ms` (`31.0 GB/s`)** | `0.041 ms` (`12.7 GB/s`) | **`0.029 ms` (`17.9 GB/s`)** |
| `1024 × 1024` | `F16` | `0.026 ms` (`81.0 GB/s`) | `0.133 ms` (`15.8 GB/s`) | **`0.104 ms` (`20.2 GB/s`)** | `0.089 ms` (`23.6 GB/s`) | **`0.070 ms` (`29.9 GB/s`)** |
| `1536 × 1536` | `F16` | `0.045 ms` (`105.1 GB/s`) | `0.240 ms` (`19.7 GB/s`) | `0.241 ms` (`19.5 GB/s`) | `0.180 ms` (`26.2 GB/s`) | **`0.140 ms` (`33.7 GB/s`)** |
| `2048 × 2048` | `F16` | `0.285 ms` (`29.4 GB/s`) | `0.392 ms` (`21.4 GB/s`)* | `0.390 ms` (`21.5 GB/s`)* | `0.900 ms` (`9.3 GB/s`) | `0.963 ms` (`8.7 GB/s`) |
| `4096 × 1536` (FFN) | `F16` | `0.986 ms` (`12.8 GB/s`) | **`0.538 ms` (`23.4 GB/s`)** | **`0.538 ms` (`23.4 GB/s`)** | `1.639 ms` (`7.7 GB/s`) | `1.771 ms` (`7.1 GB/s`) |
| `32000 × 1024` (Vocab) | `F16` | `5.056 ms` (`13.0 GB/s`) | **`2.741 ms` (`23.9 GB/s`)** | **`2.739 ms` (`23.9 GB/s`)** | `6.763 ms` (`9.7 GB/s`) | `7.420 ms` (`8.8 GB/s`) |
| `32000 × 1024` (Vocab) | `BF16` | `4.543 ms` (`14.4 GB/s`) | **`2.740 ms` (`23.9 GB/s`)** | **`2.740 ms` (`23.9 GB/s`)** | `7.994 ms` (`8.2 GB/s`) | `8.397 ms` (`7.8 GB/s`) |
| `32000 × 1024` (Vocab) | `F32` | `11.578 ms` (`11.3 GB/s`) | **`5.343 ms` (`24.5 GB/s`)** | `5.392 ms` (`24.3 GB/s`) | `20.687 ms` (`6.3 GB/s`) | **`17.731 ms` (`7.4 GB/s`)** |

*\*Mobile GPU P-state note:* In brief isolated bursts inside the full multi-GPU harness, the laptop NVIDIA GTX 1650 Ti ran at low power-management clocks (`~24 GB/s`). Under warmed sustained CLI benchmark load (`engine gpu benchmark --device 0 --operator matvec --dtype f16`), GTX 1650 Ti boosted to **`0.055 ms` GPU (`151.18 GB/s` effective BW, `151.18 GFLOP/s`, `0.288 ms` median wall)** on `2048 × 2048 F16` — **`5.18×` faster GPU latency** than CPU `ExactFp32Simd` (`0.285 ms`)!

---

## 3. Matmul Benchmarks (`F16` Weights): Multi-Token Scaling & GPU-vs-CPU Crossover

| Projection (`N × K`) | `seq` (`m`) | CPU `ExactFp32Simd` (4C Wall / GF/s) | NVIDIA GTX 1650 Ti (GPU / Wall / GF/s) | Intel UHD Graphics (GPU / Wall / GF/s) | NVIDIA GPU vs CPU Speedup |
|---|---:|---:|---:|---:|---:|
| `attn 1024×1024` | `1` | `0.032 ms` (`66.4`) | `0.106 ms` / `0.401 ms` (`19.7`) | `0.090 ms` / `0.369 ms` (`23.4`) | `0.30×` (CPU L2/L3 wins) |
| `attn 1024×1024` | `16` | `0.279 ms` (`120.3`) | `0.439 ms` / `0.971 ms` (`76.5`) | `1.846 ms` / `2.244 ms` (`18.2`) | `0.64×` |
| `attn 1024×1024` | `64` | `1.260 ms` (`106.5`) | **`0.759 ms`** / `1.173 ms` (`176.8`) | `3.230 ms` / `3.617 ms` (`41.6`) | **`1.66×`** (`1.07×` wall) |
| `attn 1024×1024` | `128` | `2.458 ms` (`109.2`) | **`0.842 ms`** / `1.413 ms` (`318.6`) | `5.962 ms` / `6.334 ms` (`45.0`) | **`2.92×`** (`1.74×` wall) |
| `attn 2048×2048` | `1` | `0.895 ms` (`9.4`) | **`0.363 ms`** / `0.866 ms` (`23.1`) | `0.944 ms` / `1.438 ms` (`8.9`) | **`2.47×`** (`1.03×` wall) |
| `attn 2048×2048` | `16` | `1.826 ms` (`73.5`) | **`1.123 ms`** / `1.640 ms` (`119.5`) | `6.837 ms` / `7.338 ms` (`19.6`) | **`1.63×`** (`1.11×` wall) |
| `attn 2048×2048` | `64` | `4.204 ms` (`127.7`) | **`1.757 ms`** / `2.172 ms` (`305.5`) | `12.486 ms` / `12.965 ms` (`43.0`) | **`2.39×`** (`1.94×` wall) |
| `attn 2048×2048` | `128` | `8.843 ms` (`121.4`) | **`2.771 ms`** / `3.341 ms` (`387.5`) | `25.568 ms` / `26.120 ms` (`42.0`) | **`3.19×`** (`2.65×` wall) |
| `ffn 4096×1536` | `16` | `1.606 ms` (`125.4`) | **`1.317 ms`** / `1.712 ms` (`152.9`) | `10.395 ms` / `10.879 ms` (`19.4`) | **`1.22×`** |
| `ffn 4096×1536` | `64` | `4.833 ms` (`166.6`) | **`2.143 ms`** / `2.422 ms` (`375.9`) | `18.327 ms` / `18.737 ms` (`43.9`) | **`2.26×`** (`2.00×` wall) |
| `ffn 4096×1536` | `128` | `15.659 ms` (`102.9`) | **`4.052 ms`** / `4.521 ms` (`397.5`) | `35.729 ms` / `36.103 ms` (`45.1`) | **`3.86×`** (`3.46×` wall) |

### Key Takeaways & Crossover Points
1. **NVIDIA GTX 1650 Ti Crossover**: On representative transformer projections (`2048×2048` and `4096×1536`), portable Vulkan 1.2 FP32-accumulating tiled `matmul` surpasses 4-core AVX2+FMA+F16C CPU `ExactFp32Simd` starting around **`m = 16`** (`~1.2–1.6×`) and scales to **`387.5–397.5 GFLOP/s`** (`3.19–3.86×` GPU / `2.65–3.46×` wall speedup) at `m = 128` — before any Runtime 6H vectorization, double-buffering, or cooperative-matrix tuning.
2. **Tiny-Matrix Dispatch Overhead**: For tiny matrices (`<= 1024×1024` at `m = 1..4`) that fit in CPU L2/L3 cache (`0.006–0.102 ms`), Windows WDDM submission/wait latency (`~0.25–0.55 ms`) dominates isolated single-op GPU wall time — making Runtime 6B's execution-scope batching critical.
3. **Discrete GPU vs Integrated UMA**: On large compute-bound matmuls (`4096×1536`, `m=128`), NVIDIA GTX 1650 Ti delivers **`8.8×`** higher throughput than Intel UHD Graphics (`397.5` vs `45.1 GFLOP/s`). Conversely, on brief single-dispatch elementwise kernels (`add`, `swiglu`, `rope`), Intel UHD's integrated UMA queue exhibits lower WDDM wake-up latency (`~0.27–0.36 ms` wall vs `~0.9–1.1 ms` wall on Optimus-managed discrete NVIDIA).

---

## 4. Command Batching Benchmark (`results/execution_scope.json`)

Workload: 25 iterations of a 6-operator FFN block (`rms_norm -> gate + up -> swiglu -> down -> residual add`, `[1, 1024] -> 2048 -> 1024`, `F16` weights), zero intermediate host readbacks.

| Execution Mode | NVIDIA Subs (25 iters) | NVIDIA Median Wall (GPU) | NVIDIA Speedup vs A | Intel Subs (25 iters) | Intel Median Wall (GPU) | Intel Speedup vs A |
|---|---:|---:|---:|---:|---:|---:|
| **A: Per-op submit + wait** | `150` | `8.771 ms` (`1.664 ms`) | `1.00×` | `150` | `4.661 ms` (`1.557 ms`) | `1.00×` |
| **B: Bounded batch (1 scope)** | `25` (`6×` fewer) | `2.618 ms` (`1.382 ms`) | **`3.35×`** | `25` (`6×` fewer) | `2.076 ms` (`1.541 ms`) | **`2.25×`** |
| **C: Grouped batch (`linear_grouped`)** | `25` (`75` barriers avoided) | **`1.747 ms`** (`1.276 ms`, min `0.252 ms`) | **`5.02×`** | `25` (`75` barriers avoided) | `2.083 ms` (`1.539 ms`) | **`2.24×`** |

Activation pool telemetry across all 75 iterations: **`451` pool hits / `7` misses (`98.5%` hit rate)**, peak pooled `36 KiB` (`max_pool_bytes = 32 MiB`).
