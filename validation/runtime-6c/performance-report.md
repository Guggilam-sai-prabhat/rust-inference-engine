# Runtime Milestone 6C — Performance Characterization Report

**Hardware Under Test (`results/hardware.json`):**
- **Host CPU**: x86_64 (`4` physical cores / `8` logical threads, `x86_64-avx2-fma-f16c`, `ExactFp32Simd` 4-thread mode)
- **Device 0 (NVIDIA)**: GeForce GTX 1650 Ti (`discrete_gpu`, Vulkan `1.2.133`, Driver `451.67`, `3.87 GiB` dedicated VRAM + `246 MiB` BAR, `64-bit` `1.0 ns` timestamps)
- **Device 1 (Intel)**: Intel(R) UHD Graphics (`integrated_gpu` UMA, Vulkan `1.3.215`, Driver `"Intel driver"`, `3.92 GiB` shared heap, `36-bit` `83.333 ns` timestamps)

All GPU inference measurements below execute with **portable Vulkan 1.2 shaders**, **validation layers disabled**, **warmed steady-state trials** (`n = 3` repeated runs for Workload A, reporting median/mean/P95/stdev), using the **exact same RIF 1.1 model artifacts and identical prompt token IDs** across CPU, NVIDIA, and Intel.

---

## 1. Controlled CPU vs GPU Comparison (`results/cpu_gpu_comparison.json`, `results/inference_benchmarks.json`)

### 1.1 Prefill Throughput (Tokens / Second)

| Model | Dtype | Workload (Prompt / Gen) | CPU 4T SIMD | NVIDIA GTX 1650 Ti (Portable) | NVIDIA Speedup vs CPU | Intel UHD (Portable) | Intel vs CPU |
|---|---|---|---:|---:|---:|---:|---:|
| **SmolLM2-135M-Instruct** | `F16+F32` | A (`32 / 32`) | `358.2` | **`1,411.7`** | **`3.94×`** | `93.6` | `0.26×` |
| **SmolLM2-135M-Instruct** | `F16+F32` | B (`128 / 64`) | `431.7` | **`2,991.6`** | **`6.93×`** | `156.1` | `0.36×` |
| **SmolLM2-135M-Instruct** | `F16+F32` | C (`512 / 128` NV, `512 / 32` Intel) | — | **`2,096.9`** | — | `109.2` | — |
| **Qwen2.5-0.5B-Instruct** | `BF16` | A (`32 / 32`) | `134.3` | **`572.2`** | **`4.26×`** | `28.1` | `0.21×` |
| **Qwen2.5-0.5B-Instruct** | `BF16` | B (`128 / 64`) | `130.7` | **`743.6`** | **`5.69×`** | `50.3` | `0.38×` |
| **Qwen2.5-0.5B-Instruct** | `BF16` | C (`512 / 128` NV, `512 / 32` Intel) | — | **`927.8`** | — | `42.2` | — |

### 1.2 Incremental Decode Throughput (Tokens / Second)

| Model | Dtype | Workload (Prompt / Gen) | CPU 4T SIMD | NVIDIA GTX 1650 Ti (Portable) | NVIDIA Speedup vs CPU | Intel UHD (Portable) | Intel vs CPU |
|---|---|---|---:|---:|---:|---:|---:|
| **SmolLM2-135M-Instruct** | `F16+F32` | A (`32 / 32`) | `49.7` | **`188.8`** | **`3.80×`** | `27.9` | `0.56×` |
| **SmolLM2-135M-Instruct** | `F16+F32` | B (`128 / 64`) | `49.2` | **`145.4`** | **`2.96×`** | `23.5` | `0.48×` |
| **SmolLM2-135M-Instruct** | `F16+F32` | C (`512 / 128` NV, `512 / 32` Intel) | — | **`78.2`** | — | `15.2` | — |
| **Qwen2.5-0.5B-Instruct** | `BF16` | A (`32 / 32`) | `13.5` | **`103.3`** (`110.0` subgroup = **`8.14×`**) | **`7.65×`** | `8.7` | `0.65×` |
| **Qwen2.5-0.5B-Instruct** | `BF16` | B (`128 / 64`) | `13.6` | **`91.0`** | **`6.68×`** | `7.2` | `0.53×` |
| **Qwen2.5-0.5B-Instruct** | `BF16` | C (`512 / 128` NV, `512 / 32` Intel) | — | **`63.9`** | — | `6.2` | — |

*Honest observation*: On integrated **Intel UHD Graphics** (24 EUs sharing dual-channel DDR4 memory bandwidth with the CPU, `10.1 GB/s` measured F16 matvec vs `152.9 GB/s` on GTX 1650 Ti), the 4-core AVX2+FMA+F16C CPU remains faster (`0.21×–0.65×` relative speed), confirming the expectation in Section 51/55 while establishing full independent GPU correctness on Intel UMA.

---

## 2. Latency, Preparation, GPU-vs-Wall Time & Submission Breakdown (Workload A: `32 / 32`)

| Metric | SmolLM2-135M (NVIDIA) | SmolLM2-135M (Intel) | Qwen2.5-0.5B (NVIDIA) | Qwen2.5-0.5B (Intel) |
|---|---:|---:|---:|---:|
| **Vulkan init (`vk_init_ms`)** | `45.6 ms` | `18.1 ms` | `714.4 ms` | `31.1 ms` |
| **Model open (`model_open_ms`, incl. RIF open/verify)** | `2,049.4 ms` | `2,080.8 ms` | `19,857.4 ms` | `11,551.8 ms` |
| **Resident weight upload (`weight_upload_ms`)** | `623.3 ms` | `456.3 ms` | `1,566.0 ms` | `1,740.2 ms` |
| **TTFT / Prefill (`32` tokens, warmed)** | `22.7 ms` | `342.0 ms` | `55.9 ms` | `1,137.3 ms` |
| **Inter-token latency P50 / P95 (warmed, `n=93`)** | **`5.27 ms` / `5.67 ms`** (`stdev 0.41`) | `35.66 ms` / `37.62 ms` (`stdev 0.97`) | **`9.66 ms` / `10.07 ms`** (`stdev 0.21`) | `115.36 ms` / `126.60 ms` (`stdev 6.32`) |
| **Total wall time (cold / warmed median)** | `282.8 ms` / `261.9 ms` (`stdev 11.3`) | `1,542.3 ms` / `1,553.2 ms` (`stdev 9.6`) | `620.1 ms` / `623.4 ms` (`stdev 6.0`) | `5,109.9 ms` / `5,092.4 ms` (`stdev 86.2`) |
| **GPU kernel execution time (`gpu_exec_ms` median)** | `137.9 ms` (`52.7%` of wall) | `1,351.5 ms` (`87.0%` of wall) | `298.5 ms` (`47.9%` of wall) | `4,587.6 ms` (`90.1%` of wall) |
| **CPU recording + queue submit + sync wait overhead** | `~124.0 ms` (`3.88 ms/step`) | `~201.7 ms` | `~324.9 ms` (`10.15 ms/step`) | `~504.8 ms` |
| **Dispatches / Queue submissions (32 steps)** | `15,456` / `160` (`5.0` sub/step) | `15,456` / `160` | `12,384` / `160` (`5.0` sub/step) | `12,384` / `160` |
| **Host logits readback (`host_readback_bytes`)** | `6,291,456 B` (`32` calls, `0` intermed.) | `6,291,456 B` (`32` calls) | `19,447,808 B` (`32` calls, `0` intermed.) | `19,447,808 B` (`32` calls) |
| **Status word readback (`status_readback_bytes`)** | `128 B` (`4 B/step`, tracked separately) | `128 B` | `128 B` (`4 B/step`, tracked separately) | `128 B` |

*CPU Baseline (Workload A `32/32`, `results/baseline.json`)*:
- `SmolLM2-135M`: TTFT `89.3 ms`, P50 ITL `19.98 ms` / P95 `21.64 ms`, total `801.0 ms` (`prep = 137.0 ms`; ScalarRef 6-tok prefill = `981.6 ms`).
- `Qwen2.5-0.5B`: TTFT `238.2 ms`, P50 ITL `73.47 ms` / P95 `82.04 ms`, total `2,854.9 ms` (`prep = 2,489.2 ms`).

---

## 3. Context Scaling (Workload D) & Cache Growth (Workload E)

### 3.1 Context Scaling (`results/context_scaling.json`)

| Model | GPU | Prompt Tokens | KV Cap | Prefill (`tok/s`) | Decode (`tok/s`) | Decode Avg (`ms/tok`) | Peak Live VRAM | Peak Attention Scratch |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **SmolLM2-135M** | NVIDIA | `128` | `144` | `3,018.5` | `152.3` | `6.57 ms` | `705.9 MB` | `2,816 B` |
| **SmolLM2-135M** | NVIDIA | `512` | `528` | `2,693.6` | `82.9` | `12.06 ms` | `705.9 MB` | `2,816 B` |
| **SmolLM2-135M** | NVIDIA | `1,024` | `1,040` | `1,958.8` | `50.9` | `19.66 ms` | `718.5 MB` | `4,864 B` |
| **SmolLM2-135M** | NVIDIA | `2,048` | `2,064` | `1,151.5` | `29.6` | `33.80 ms` | `744.4 MB` | **`8,960 B`** |
| **SmolLM2-135M** | Intel | `128` | `144` | `155.9` | `24.5` | `40.89 ms` | `701.5 MB` | `2,304 B` |
| **SmolLM2-135M** | Intel | `512` | `528` | `109.3` | `15.1` | `66.03 ms` | `701.5 MB` | `2,304 B` |
| **SmolLM2-135M** | Intel | `1,024` | `1,040` | `77.1` | `10.1` | `99.28 ms` | `718.5 MB` | `4,352 B` |
| **SmolLM2-135M** | Intel | `2,048` | `2,064` | `48.3` | `6.2` | `162.03 ms` | `744.4 MB` | **`8,448 B`** |
| **Qwen2.5-0.5B** | NVIDIA | `128` | `144` | `1,218.5` | `93.9` | `10.65 ms` | `1,388.1 MB` | `2,816 B` |
| **Qwen2.5-0.5B** | NVIDIA | `512` | `528` | `1,086.2` | `66.5` | `15.04 ms` | `1,388.1 MB` | `2,816 B` |
| **Qwen2.5-0.5B** | NVIDIA | `1,024` | `1,040` | `935.7` | `47.8` | `20.92 ms` | `1,388.1 MB` | **`4,864 B`** |
| **Qwen2.5-0.5B** | Intel | `128` | `144` | `49.8` | `7.7` | `129.91 ms` | `1,381.6 MB` | `2,304 B` |
| **Qwen2.5-0.5B** | Intel | `512` | `528` | `42.8` | `6.4` | `155.96 ms` | `1,381.6 MB` | `2,304 B` |
| **Qwen2.5-0.5B** | Intel | `1,024` | `1,040` | `36.1` | `4.8` | `207.63 ms` | `1,381.6 MB` | **`4,352 B`** |

### 3.2 Workload E — Repeated Cache Growth Overhead (`results/inference_benchmarks.json`)

- **SmolLM2-135M** (`3` growths across capacity chunks, `6.64 MB` migrated, `13.27 MB` peak transient): **`1.062 ms`** total migration time on NVIDIA (`0.19%` of `569.9 ms` wall), **`4.225 ms`** on Intel (`0.13%` of `3,169.8 ms` wall).
- **Qwen2.5-0.5B** (`3` growths, `3.54 MB` migrated, `7.08 MB` peak transient): **`0.979 ms`** on NVIDIA (`0.07%` of `1,379.3 ms` wall), **`2.632 ms`** on Intel (`0.03%` of `10,328.8 ms` wall).

---

## 4. Isolated Attention Microbenchmarks & Bottleneck Analysis (`results/context_scaling.json`)

| Operator | Geometry | NVIDIA GPU (`ms`) | NVIDIA Wall (`ms`) | NVIDIA Eff. BW / GFLOP/s | Intel GPU (`ms`) | Intel Wall (`ms`) | Intel Eff. BW / GFLOP/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `attention_decode` | `q=[1,9,64], kv=128` | `0.058` | `0.139` | `10.18 GB/s` / `5.09 GF/s` | `0.650` | `1.161` | `0.91 GB/s` / `0.45 GF/s` |
| `attention_decode` | `q=[1,9,64], kv=512` | `0.247` | `0.358` | `9.56 GB/s` / `4.78 GF/s` | `1.754` | `2.515` | `1.35 GB/s` / `0.67 GF/s` |
| `attention_decode` | `q=[1,9,64], kv=1024` | `0.481` | `0.581` | `9.82 GB/s` / `4.91 GF/s` | `2.056` | `2.615` | `2.29 GB/s` / `1.15 GF/s` |
| `attention_decode` | `q=[1,16,64], kv=2048, kvh=4` | `0.968` | `1.636` | `4.33 GB/s` / `8.66 GF/s` | `8.293` | `8.726` | `0.51 GB/s` / `1.01 GF/s` |
| `attention_prefill` | `q=[128,9,64]` | `0.266` | `0.373` | `71.45 GF/s` | `4.563` | `5.118` | `4.17 GF/s` |
| `attention_prefill` | `q=[512,9,64]` | `3.121` | `3.405` | `96.95 GF/s` | `67.660` | `68.150` | `4.47 GF/s` |
| `attention_prefill` | `q=[1024,16,64], kvh=4` | `21.055` | `21.796` | `102.09 GF/s` | `511.616` | `512.238` | `4.20 GF/s` |

### Diagnosed Performance Bottlenecks (Feeding Runtime 6E)
1. **Low-occupancy single-WG decode attention (`attn_decode_gqa`)**: Launching only `q_heads` workgroups (`9` on SmolLM2, `14` on Qwen2.5) under-fills the GTX 1650 Ti's 16 SMs and achieves `~10 GB/s` effective KV bandwidth (compared to `152.9 GB/s` achieved by `dense_matvec_f16` in `results/baseline.json`). At `kv_len = 2048`, 30 layers of decode attention alone account for `~29 ms` out of `33.8 ms/tok` on SmolLM2. **Runtime 6E split-KV decode attention** (splitting `kv_len` across workgroups + merge pass) is the #1 optimization lever for long-context decode.
2. **CPU recording & 5-submission-per-step overhead on small models**: On `SmolLM2-135M` Workload A (`32/32`), NVIDIA GPU kernel time is `137.9 ms` while wall time is `261.9 ms` (`~47%` host command-recording / `5` batches-per-step submission overhead due to `max_batch_dispatches = 128` splitting `~483` dispatches/step). Raising batch limits or fusing QKV/Gate-Up projections in Runtime 6E will substantially cut small-model ITL.
3. **Portable prefill tile size (`BQ=4, BC=8`)**: Chosen strictly for `< 16 KiB` Vulkan 1.2 shared-memory portability (`12,720 B`) and correctness; achieves `~102 GFLOP/s` on GTX 1650 Ti (vs `387.6 GFLOP/s` on `dense_matmul_f16`), leaving headroom for larger subgroup/register-tiled FlashAttention kernels in Runtime 6E.
4. **Laptop GPU P-state behavior**: Cold runs include initial clock ramp and pipeline warmup (`282.8 ms` cold vs `261.9 ms` warmed on SmolLM2; `714 ms` Vulkan init on the second NVIDIA backend context creation). Sustained warmed trials show low variance (`stdev <= 11.3 ms` on NVIDIA, `<= 86.2 ms` on Intel).

---

## 5. Sustained Resource Stability (`results/resource_stability.json`)

| Model | GPU | Independent Requests | Live VRAM (Req 5 -> End) | Peak VRAM (Req 5 -> End) | Post-Teardown Live / In-Flight / Deferred | Status |
|---|---|---:|---:|---:|---:|---:|
| **SmolLM2-135M-Instruct-f16** | NVIDIA | `100` | `292,191,232 B` -> `292,191,232 B` | `744,446,976 B` -> `744,446,976 B` | `0 B` / `0 B` / `0 B` | **PASS** |
| **SmolLM2-135M-Instruct-f16** | Intel | `100` | `292,190,528 B` -> `292,190,528 B` | `744,446,272 B` -> `744,446,272 B` | `0 B` / `0 B` / `0 B` | **PASS** |
| **Qwen2.5-0.5B-Instruct-BF16** | NVIDIA | `25` | `1,008,390,912 B` -> `1,008,390,912 B` | `1,388,106,496 B` -> `1,388,106,496 B` | `0 B` / `0 B` / `0 B` | **PASS** |
| **Qwen2.5-0.5B-Instruct-BF16** | Intel | `25` | `1,008,390,208 B` -> `1,008,390,208 B` | `1,381,554,240 B` -> `1,381,554,240 B` | `0 B` / `0 B` / `0 B` | **PASS** |

Byte-for-byte flat live and peak memory after warmup across all `250` sustained GPU generation requests, with `0 B` leaked on teardown.

---

## 6. External Reference Engine Comparison (`results/external_reference.json`)

**Status:** **NOT TESTED** — No reproducible external `llama.cpp` Vulkan binary (`llama-cli` / `llama-bench`) is installed on this host environment (`Get-Command llama-cli, llama-bench` returned empty).
