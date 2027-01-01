# Runtime Milestone 6A — Performance Characterization Report

**Host System:** Intel Core i5-10300H (4C/8T), 7.84 GiB single-channel DDR4-2933 (~13.90 GB/s CPU read roof), Windows 10 x64 (`10.0.19045`), `rustc 1.100.1` (`--release`, `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`).  
**Raw Evidence:** [`results/transfers.json`](results/transfers.json), [`results/compute_parity.json`](results/compute_parity.json), [`results/resource_stability.json`](results/resource_stability.json).

> **Scope Note:** These are Runtime 6A compute infrastructure and transfer benchmarks. They do **not** claim LLM GPU token throughput (`tok/s`), nor are arbitrary CPU-vs-GPU vector speedups used as correctness gates.

---

## 1. Initialization, Allocation & Pipeline Overhead (GeForce GTX 1650 Ti)

| Phase | Measured Latency | Source |
|---|---:|---|
| Vulkan loader + headless instance init (`VkInstanceContext::new`) | `13.76–13.97 ms` | `transfers.json` / `compute_parity.json` |
| Physical device enumeration & selection | `0.79–0.95 ms` | `compute_parity.json` / `transfers.json` |
| Logical device + compute queue creation | `25.78–36.02 ms` (Intel UHD: `6.08 ms`) | `transfers.json` / `compute_parity.json` |
| Uncached compute pipeline creation (`vector_add`, 5 trials) | **`0.043 ms` median** (`0.039–0.126 ms`, `0.060 ms` mean) | `compute_parity.json` |
| Steady-state command recording (`add + barrier + scale`) | **`5.6–24.5 µs` median** | `compute_parity.json` |
| Steady-state queue submission (`vkQueueSubmit`) | **`14.2–55.8 µs` median** | `compute_parity.json` |
| 1,000 synchronous reusable small dispatches (256 elems, fence wait each) | `68.69 ms` total (**`68.7 µs/dispatch`**) | `resource_stability.json` |

---

## 2. Host<->Device & Device<->Device Transfer Benchmarks

### 2.1 GPU0 — NVIDIA GeForce GTX 1650 Ti (Discrete GPU, 3.87 GiB GDDR6 VRAM, PCIe)

Effective H2D/D2H wall bandwidth includes host `memcpy` into/out of host-visible staging memory + PCIe DMA + WDDM fence synchronization; **GPU Timestamp** isolates the on-device DMA copy interval (`vkCmdCopyBuffer`). Do not confuse effective wall bandwidth with theoretical PCIe link bandwidth.

| Size | Trials | Cold H2D Wall (ms) | Reused H2D Median / P95 (ms) | Reused H2D Eff. BW (GB/s) | H2D GPU TS Median (ms) | Cold D2H Wall (ms) | Reused D2H Median / P95 (ms) | Reused D2H Eff. BW (GB/s) | D2H GPU TS Median (ms) | D2D Median Wall / GPU TS (ms) | D2D Payload / R+W BW (GB/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 KiB | 9 | 14.27 | 0.284 / 106.95* | 0.014 | 0.003 | 2.05 | 0.256 / 0.290 | 0.016 | 0.003 | 0.208 / 0.0025 | 0.020 / 0.039 |
| 64 KiB | 9 | 3.08 | 0.147 / 63.03* | 0.447 | 0.008 | 1.40 | 0.143 / 0.161 | 0.460 | 0.009 | 0.131 / 0.0043 | 0.500 / 1.001 |
| 1 MiB | 9 | 4.43 | 0.315 / 45.13* | 3.330 | 0.093 | 3.25 | 0.332 / 0.382 | 3.157 | 0.098 | 0.182 / 0.0329 | 5.774 / 11.548 |
| 16 MiB | 9 | 6.24 | 4.497 / 54.04* | **3.730** | 1.633 (~10.28 GB/s DMA) | 11.55 | 4.605 / 6.618 | **3.643** | 1.761 (~9.53 GB/s DMA) | 0.891 / 0.494 | 18.838 / 37.676 |
| 64 MiB | 5 | 27.66 | 24.222 / 30.70 | 2.771 | 6.604 (~10.16 GB/s DMA) | 50.68 | 24.477 / 32.63 | 2.742 | 7.491 (~8.96 GB/s DMA) | 2.259 / 1.973 | **29.713 / 59.425** |
| 256 MiB | 3 | 168.92 | 146.678 / 169.10 | 1.830 | 26.825 (~10.01 GB/s DMA) | 195.64 | 139.835 / 140.64 | 1.920 | 33.985 (~7.90 GB/s DMA) | 9.895 / 9.468 | 27.128 / 54.255 |

*\*Note on single-trial P95 H2D spikes (45–107 ms on 1 of 9 trials for small buffers):* Observed on Windows 10 WDDM 2.7 Optimus when the discrete GPU transitions out of or into power states / WDDM preemption; GPU timestamp remains `0.003–1.63 ms` across all trials.  
**Chunked 64 MiB transfer (`4 MiB` bounded staging chunks, `16` chunks, `2` staging allocs + `30` reuses):**
- H2D: `22.92 ms` (**`2.928 GB/s`** — slightly faster than single-shot 64 MiB because 4 MiB chunks stay hot in CPU L3 cache during host staging copy!)
- D2H: `35.83 ms` (`1.873 GB/s`)
- Peak live memory: `68.0 MiB` (`64 MiB` target + `4 MiB` bounded staging, vs `320+ MiB` unchunked!).

### 2.2 GPU1 — Intel(R) UHD Graphics (Integrated UMA GPU, Shared Single-Channel DDR4-2933)

**Memory Topology Explanation:** Intel UHD Graphics has **1 unified memory heap (`3.92 GiB`) backed by host single-channel DDR4-2933** (`~13.90 GB/s` sustained read roof). It does **not** perform discrete PCIe VRAM transfers; instead, `DeviceLocal` copies (`D2D`) read and write the shared DDR4 channel (`~6.66–7.14 GB/s` R+W = ~50% of single-channel DDR4 bandwidth), and H2D/D2H transfers perform two copies through shared DDR4 (`~1.93–2.07 GB/s` at 16–64 MiB).

| Size | Reused H2D Median (ms) | Reused H2D BW (GB/s) | Reused D2H Median (ms) | Reused D2H BW (GB/s) | D2D Median Wall / GPU TS (ms) | D2D Payload / R+W BW (GB/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 4 KiB | 0.173 | 0.024 | 0.170 | 0.024 | 0.171 / 0.010 | 0.024 / 0.048 |
| 64 KiB | 0.379 | 0.173 | 0.324 | 0.202 | 0.323 / 0.030 | 0.203 / 0.406 |
| 1 MiB | 0.884 | 1.186 | 0.655 | 1.602 | 0.581 / 0.307 | 1.804 / 3.608 |
| 16 MiB | 8.143 | 2.060 | 8.679 | 1.933 | 5.536 / 4.836 | 3.031 / 6.061 |
| 64 MiB | 32.411 | **2.071** | 33.447 | **2.006** | 20.146 / 19.040 | 3.331 / 6.662 |
| 256 MiB | 381.246 | 0.704 | 202.296 | 1.327 | 75.221 / 74.162 | **3.569 / 7.137** |

---

## 3. Chained Compute Benchmarks (`(a + b) * 1.5`, GeForce GTX 1650 Ti, 11 Warm Trials)

| Elements (`N`) | Vector Size | Device-Resident Chained GPU TS Median (ms) | Device-Resident Wall Median (ms) | Record / Submit / Wait Median (µs) | Effective Device Buffer BW (GB/s, `5 × N × 4 B`) | Effective Compute (GFLOP/s) | Separate Upload+Compute+Readback Wall (ms) | Single Batched Upload+Compute+Readback Wall (ms) | Batched vs Separate Speedup |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 4,096 | 16 KiB | 0.026 | 0.142 | 9.4 / 24.7 / 101.7 | 3.11 | 0.31 | 0.422 | **0.148** | **2.86×** |
| 65,536 | 256 KiB | 0.065 | 0.156 | 5.6 / 14.2 / 133.7 | 20.05 | 2.00 | 0.777 | 1.514 (0.564 min) | 0.51× (1.38× min) |
| 262,144 | 1 MiB | 0.644* | 0.936 | 9.4 / 24.5 / 890.1 | 8.14* | 0.81* | 6.961 | **2.954** | **2.36×** |
| 1,048,576 | 4 MiB | 2.469* | 2.611 | 14.2 / 32.2 / 2555.3 | 8.49* | 0.85* | 10.895 | **4.203** | **2.59×** |
| 4,194,304 | 16 MiB | **0.497** | **0.919** | 24.5 / 55.8 / 812.9 | **168.92** | **16.89** | 14.144 | **13.004** | **1.09×** |

*\*Note on GTX 1650 Ti P-state clock scaling (`262K`/`1M` vs `4M`):* At `262K`–`1M` elements, the mobile GTX 1650 Ti remained at idle/low-power P8 clocks during short synchronous submissions (`~8.5 GB/s`), then boosted to full GDDR6 P0 clocks at `4,194,304` elements (`0.497 ms` GPU timestamp -> **`168.92 GB/s`** effective buffer bandwidth, **88% of the GTX 1650 Ti's 192 GB/s theoretical GDDR6 peak**!).  
**Key Runtime 6B Takeaway:** Keeping intermediate activations resident in VRAM (`0.497–0.919 ms` wall) is **14×–15× faster** than round-tripping through PCIe host memory (`13.0–14.1 ms`), and batching dependent GPU commands into a single submission cuts host submission/fence latency by up to **2.86×**.

---

## 4. Resource Reuse & Stability Summary (`resource_stability.json`)

- **100 repeated alloc/upload/compute/readback/release cycles:** `post_device_local_bytes = 0 B`, `post_in_flight_bytes = 0 B`, `post_deferred_release_bytes = 0 B`, bounded `post_reusable_staging_bytes = 8 MiB` (2 reused 4 MiB buffers), `peak_live_allocation_bytes = 8.05 MiB`.
- **1,000 synchronous compute dispatches:** `1` pipeline created + `1,099` cache hits; `1` command buffer allocated + `1,399` reuses; `1` descriptor set allocated + `1,099` reuses; `0 B` live and `0 B` backing allocations remaining after `reclaim_idle_memory()`.
- **5 sequential context create -> self-test -> teardown cycles:** `5 / 5 PASS`.
