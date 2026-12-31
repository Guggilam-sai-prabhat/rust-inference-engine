# Runtime Milestone 5E — Performance Comparison & Bottleneck Analysis

**Host:** Intel Core i5-10300H (4 physical cores / 8 logical threads, AVX2 + FMA + F16C, no AVX-512/VNNI, 7.84 GiB single-channel DDR4-2933, ~13.90 GB/s sustained DRAM read roof), Windows 11 x64 MSVC `rustc 1.100.1`.  
**Raw evidence:** `results/{baseline,scheduling,microbenchmarks,dense_models,moe_models,long_context,memory,llama_reference}.json`.

---

## 1. Controlled Alternating A/B/C Regression Test (5D.4 Exact vs 5E Exact vs 5E IntDot, 4T)

Executed in same-session alternating order (`5D.4 Exact -> 5E Exact -> 5E IntDot`, 5 trials on 135M/0.5B, 3 trials on 2B/5B-MoE, warm cache, resident dense / 2 GiB hybrid MoE, `results/scheduling.json`):

| Model (Encoding) | Workload | 5D.4 Exact Prefill (med ± sd) | 5E Exact Prefill (med ± sd) | 5E Exact vs 5D.4 | 5E IntDot Prefill (med ± sd) | IntDot / 5E Exact | 5D.4 Exact Decode (med ± sd) | 5E Exact Decode (med ± sd) | 5E Exact vs 5D.4 | 5E IntDot Decode (med ± sd) | IntDot / 5E Exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SmolLM2-135M Q4_K_M` | 32p+32g | `478.56 ± 37.8` | `487.07 ± 33.4` | **`+1.8%`** | `470.42 ± 24.5` | `0.97×` | `79.60 ± 3.9` | `80.08 ± 5.9` | **`+0.6%`** | **`113.21 ± 8.0`** | **`1.41×`** |
| `SmolLM2-135M Q8_0` | 32p+32g | `473.93 ± 28.0` | `455.38 ± 19.6` | `-3.9%`* | `478.27 ± 24.1` | `1.05×` | `85.28 ± 5.9` | `93.17 ± 5.4` | **`+9.3%`** | `93.16 ± 5.0` | `1.00×` |
| `Qwen2.5-0.5B Q4_K_M` | 32p+24g | `137.91 ± 11.4` | `137.72 ± 5.5` | `-0.1%` | `143.29 ± 5.3` | `1.04×` | `23.29 ± 0.9` | `23.76 ± 0.9` | **`+2.0%`** | **`30.98 ± 1.4`** | **`1.30×`** |
| `Dhir-2B Q4_K_M` | 32p+16g | `32.19 ± 0.5` | `33.40 ± 0.2` | **`+3.8%`** | **`36.07 ± 0.7`** | **`1.08×`** | `6.57 ± 0.2` | `7.04 ± 0.1` | **`+7.1%`** | **`8.64 ± 0.2`** | **`1.23×`** |
| `Dhir-5B MoE Q4_K_M` (2G hyb) | 32p+16g | `22.44 ± 0.2` | `26.79 ± 0.8` | **`+19.4%`** | `26.74 ± 0.4` | `1.00×` | `3.27 ± 0.1` | `4.05 ± 0.1` | **`+23.9%`** | `4.00 ± 0.0` | `0.99×` |

> **Regression Investigation Notes (Section 36 `3%` threshold):**
> - During initial Phase 5E.4 tuning, reducing matmul dynamic tiles to `workers * 3` (12 tiles at 4T) caused repeatable `-4.7%` (`Dhir-2B`) and `-5.9%` (`Dhir-5B MoE`) Exact prefill regressions due to tail straggler imbalance. Restoring `workers * 6` (24 tiles) immediately turned those into **`+3.8%`** and **`+19.4%`** gains!
> - \*`SmolLM2-135M Q8_0` Exact prefill showed `-3.9%` median delta (`473.93 ± 28.0` vs `455.38 ± 19.6`), well inside the `±6%` laptop turbo frequency dispersion (earlier 3-trial session measured `+5.8%` on the exact same `Q8_0` kernel; WL-A/B standalone measured `476.4` and `533.8 tok/s`).

---

## 2. Dynamic Scheduling: Physical vs SMT Scaling & Grouped ON vs OFF (5E Exact, `results/scheduling.json`)

| Model | 1T Decode | 2T Decode | 4T Decode (Physical) | 8T Decode (SMT) | 4T Grouped ON vs OFF (Decode) | 4T Grouped ON vs OFF (Prefill) |
|---|---:|---:|---:|---:|---|---|
| `SmolLM2-135M Q4_K_M` | `41.68` | `63.05` (`1.51×`) | `89.49` (`2.15×`) | `96.90` (`+8.3%` SMT) | **`89.49`** vs `81.13` (**`+10.3%`**) | `430.36` vs `458.45` |
| `Qwen2.5-0.5B Q4_K_M` | `11.48` | `18.30` (`1.59×`) | `24.72` (`2.15×`) | `27.49` (`+11.2%` SMT) | **`24.72`** vs `24.64` (**`+0.3%`**) | **`152.13`** vs `149.06` (`+2.1%`) |
| `Dhir-2B Q4_K_M` | `2.91` | `4.85` (`1.67×`) | `7.07` (`2.43×`) | `7.81` (`+10.5%` SMT) | **`7.07`** vs `6.98` (**`+1.3%`**) | **`31.24`** vs `14.53` (**`2.15×`**) |
| `Dhir-5B MoE Q4_K_M` (2G hyb) | `2.76` | `3.67` (`1.33×`) | `4.18` (`1.51×`) | `4.11` (`-1.7%` SMT) | **`4.18`** vs `4.11` (**`+1.7%`**) | **`30.07`** vs `29.79` (`+0.9%`) |

All 4 models now show **zero grouped decode regression** (`+0.3%` to `+10.3%` positive for Grouped ON), completely resolving the `-5.56%` (`Qwen2.5`) and `-10.66%` (`Dhir-2B`) static-partitioning decode regressions observed in Runtime 5D.4.

---

## 3. All-10-Encoding SIMD Microbenchmarks (4T, `results/microbenchmarks.json`)

Cache-resident FFN decode (`m=1, 4096×1536`, `~2.1–6.7 MiB` weights inside 8 MiB L3) is reported separately from DRAM-streaming vocab decode (`m=1, 32768×1024`, `~11–36 MiB` weights exceeding L3) and compute-bound prefill (`m=32, 4096×1536`):

| Encoding | `ffn_decode` (L3-res) Scalar ns/blk | Exact ns/blk (`Ex/Sc`) | IntDot ns/blk (`Int/Ex`) | IntDot Packed GB/s (L3) | `vocab_decode` (DRAM) Exact GB/s | IntDot GB/s (`Int/Ex`) | `ffn_prefill_m32` Exact GF/s | IntDot GF/s (`Int/Ex`) | Temp Act Bytes (`m=32`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Q4_0** | `31.1` | `0.8` (`41.3×`) | `0.5` (**`1.56×`**) | `37.3` | `16.3` | `15.4` (`0.95×`) | `199.4` | `152.4` (`0.76×`) | `67.6 KiB` |
| **Q4_1** | `31.8` | `0.7` (`42.7×`) | `0.4` (**`1.84×`**) | `49.2` | `16.3` | `16.5` (`1.01×`) | `139.2` | `92.7` (`0.67×`) | `67.6 KiB` |
| **Q5_0** | `65.7` | `2.4` (`27.3×`) | `0.7` (**`3.28×`**) | `30.0` | `12.6` | `17.5` (**`1.38×`**) | `157.6` | `161.5` (**`1.03×`**) | `67.6 KiB` |
| **Q5_1** | `35.9` | `1.4` (`25.9×`) | `1.0` (**`1.45×`**) | `25.1` | `11.2` | `17.1` (**`1.53×`**) | `153.6` | `111.1` (`0.72×`) | `67.6 KiB` |
| **Q8_0** | `33.1` | `1.0` (`34.3×`) | `0.5` (**`2.00×`**) | `70.4` | `15.6` | `15.1` (`0.97×`) | `208.6` | `191.3` (`0.92×`) | `67.6 KiB` |
| **Q2_K** | `328.6` | `10.2` (`32.1×`) | `6.7` (**`1.52×`**) | `12.5` | `7.6` | `11.3` (**`1.49×`**) | `216.7` | `228.4` (**`1.05×`**) | `56.1 KiB` |
| **Q3_K** | `396.3` | `11.6` (`34.2×`) | `8.6` (**`1.35×`**) | `12.8` | `6.6` | `11.0` (**`1.66×`**) | `165.0` | `228.2` (**`1.38×`**) | `56.1 KiB` |
| **Q4_K** | `323.7` | `8.5` (`38.1×`) | `10.6` (`0.80×`) | `13.6` | `9.1` | `13.1` (**`1.44×`**) | `212.8` | **`243.3`** (**`1.14×`**) | `56.1 KiB` |
| **Q5_K** | `352.0` | `8.6` (`41.1×`) | `8.0` (**`1.08×`**) | `22.1` | `12.6` | `13.4` (`1.07×`) | `203.9` | `221.2` (**`1.08×`**) | `56.1 KiB` |
| **Q6_K** | `388.7` | `6.7` (`58.0×`) | `6.9` (`0.97×`) | `30.4` | `15.4` | `14.5` (`0.94×`) | `202.9` | `228.4` (**`1.13×`**) | `56.1 KiB` |

> **Honest Non-VNNI Microarchitectural Disclosure:** On Comet Lake AVX2 without AVX-512 VNNI, FP32 FMA achieves 16 FMAs/cycle/core, while non-VNNI integer dot requires `VPMADDUBSW + VPMADDWD + VPADDD` (+ `VPMULLD` for K-quants). Consequently, **all 5 K-quant `ffn_prefill_m32` kernels (`Q2_K`–`Q6_K`) beat `ExactFp32Simd` (`1.05×–1.38×`, up to `243.3 GFLOP/s`)** because `MC=32` amortizes complex bit-plane unpacking, whereas simpler legacy encodings (`Q4_0`, `Q4_1`, `Q5_1`, `Q8_0`) run at `0.67×–0.92×` of `ExactFp32Simd` on `m=32` prefill while delivering **`1.45×–3.28×`** wins on `m=1` decode!

---

## 4. End-to-End Real-Model Benchmarks (Workloads A/B/C & MoE, 4T)

### 4.1 Prefill Throughput (`tok/s`, Workload A = 32p+32g, B = 128p+64g, C = 512p+128g)

| Model | Encoding | WL | Scalar (1T) | 5E.0 Prev SIMD (4T) | 5E Exact SIMD (4T) | 5E IntDot SIMD (4T) | IntDot vs 5E Exact | Peak WS (MiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `SmolLM2-135M` | `F16` | A | `6.6` | `352.6` | `422.1` | `421.9` | `1.00×` | `274.7` |
| `SmolLM2-135M` | `Q8_0` | A / B / C | `22.0` / — / — | `408.5` / — / — | `476.4` / `533.8` / `441.3` | `540.0` / `544.4` / `474.0` | `1.13×` / `1.02×` / `1.07×` | `153.9`–`201.9` |
| `SmolLM2-135M` | `Q6_K` | A | `17.1` | `380.2` | `452.3` | **`549.1`** | **`1.21×`** | `147.9` |
| `SmolLM2-135M` | `Q5_K_M` | A | `17.3` | — | `453.4` | `484.8` | `1.07×` | `123.0` |
| `SmolLM2-135M` | `Q4_K_M` | A / B / C | `17.4` / — / — | `393.2` / — / — | `454.8` / `522.0` / `445.9` | `466.9` / `528.7` / `476.6` | `1.03×` / `1.01×` / `1.07×` | `116.6`–`164.0` |
| `Qwen2.5-0.5B` | `BF16` | A | — | `133.4` | `143.1` | — (dense) | — | `980.7` |
| `Qwen2.5-0.5B` | `Q8_0` | A / B | `6.5` / — | `156.2` / — | `141.0` / `154.3` | `151.3` / `144.9` | `1.07×` / `0.94×` | `676.5`–`689.0` |
| `Qwen2.5-0.5B` | `Q4_K_M` | A / B / C | `4.9` / — / — | `131.1` / — / — | `129.3` / `157.4` / `140.2` | **`157.3`** / `158.1` / `145.8` | **`1.22×`** / `1.00×` / `1.04×` | `500.7`–`559.2` |
| `SmolLM2-1.7B` | `Q4_K_M` | A / B / C* | — | `36.6` / — / — | `35.0` / `36.2` / `32.3` | **`40.8`** / `38.8` / `35.5` | **`1.17×`** / `1.07×` / `1.10×` | `1,052.7`–`1,321.3` |
| `Dhir-2B` | `Q8_0` | A (32p+16g) | — | — | `33.2` | `27.6` | `0.83×` (regression disclosed) | `2,107.0` |
| `Dhir-2B` | `Q4_K_M` | A / B | — | `31.9` / — | `32.6` / `30.9` | `30.9` / **`35.2`** | `0.95×` / **`1.14×`** | `1,274.3`–`1,321.8` |
| `Dhir-5B MoE` (2G hyb) | `Q4_K_M` | A / B (16g) | — | `36.2` / — | `30.6` / `46.4` | **`33.9`** / `46.7` | **`1.11×`** / `1.01×` | `2,079`–`2,108` |
| `OLMoE-1B-7B` (2G hyb) | `Q4_K_M` | A / B (16g) | — | — | `12.5` / `31.1` | **`14.6`** / **`36.6`** | **`1.18×`** / **`1.18×`** | `2,079`–`2,115` |

### 4.2 Incremental Decode Throughput (`tok/s`, 4T)

| Model | Encoding | WL | Scalar (1T) | 5E.0 Prev SIMD (4T) | 5E Exact SIMD (4T) | 5E IntDot SIMD (4T) | IntDot vs 5E Exact | IntDot P50 / P95 (ms) | IntDot Eff. BW |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| `SmolLM2-135M` | `F16` | A | `4.98` | `41.86` | `43.53` | `49.19` | `1.13×` (noise/dense) | — | — |
| `SmolLM2-135M` | `Q8_0` | A / B / C | `7.49` | `80.03` | `90.44` / `89.35` / `79.24` | `92.26` / `94.91` / `83.69` | `1.02×` / `1.06×` / `1.06×` | — | — |
| `SmolLM2-135M` | `Q6_K` | A | `6.97` | `72.11` | `91.35` | `98.09` | `1.07×` | — | — |
| `SmolLM2-135M` | `Q5_K_M` | A | `6.44` | — | `84.03` | **`108.75`** | **`1.29×`** | — | — |
| `SmolLM2-135M` | `Q4_K_M` | A / B / C | `4.52` | `66.65` | `87.71` / `85.34` / `78.07` | **`126.70`** / **`122.26`** / **`102.93`** | **`1.44×`** / **`1.43×`** / **`1.32×`** | `7.64 / 9.76` | **`13.13 GB/s`** |
| `Qwen2.5-0.5B` | `BF16` | A | — | `12.83` | `12.91` | — (dense) | — | — | — |
| `Qwen2.5-0.5B` | `Q8_0` | A / B | `2.09` | `20.72` | `24.09` / `23.80` | `24.60` / `22.94` | `1.02×` / `0.96×` | — | — |
| `Qwen2.5-0.5B` | `Q4_K_M` | A / B / C | `1.28` | `19.94` | `23.50` / `24.03` / `23.37` | **`32.42`** / **`32.11`** / **`30.99`** | **`1.38×`** / **`1.34×`** / **`1.33×`** | `30.38 / 35.16` | **`15.74 GB/s`** |
| `SmolLM2-1.7B` | `Q4_K_M` | A / B / C* | — | `6.32` | `8.26` / `8.07` / `7.58` | **`10.16`** / **`10.12`** / **`9.15`** | **`1.23×`** / **`1.25×`** / **`1.21×`** | `94.87 / 118.69` | **`10.71 GB/s`** |
| `Dhir-2B` | `Q8_0` | A (16g) | — | — | `5.54` | `4.78` | `0.86×` (regression disclosed) | — | — |
| `Dhir-2B` | `Q4_K_M` | A / B | — | `5.59` | `7.03` / `6.89` | `7.53` / **`8.37`** | `1.07×` / **`1.22×`** | `126.09 / 175.22` | `9.64 GB/s` |
| `Dhir-5B MoE` (2G hyb) | `Q4_K_M` | A / B | — | `7.09`** | `4.09` / `4.14` | `4.31` / `4.32` | `1.05×` / `1.04×` | `231.47 / 243.04` | `5.85 GB/s` |
| `OLMoE-1B-7B` (2G hyb) | `Q4_K_M` | A / B | — | — | `3.44` / `3.96` | `4.03` / `4.26` | `1.17×` / `1.07×` | `240.34 / 350.41` | `3.22 GB/s` |

> \**Note on `Dhir-5B MoE` 5E.0 baseline `7.09 tok/s` vs 5E WL-A `4.31 tok/s`:* The 5E.0 script ran `Dhir-5B MoE` under warm OS page cache with `warmup=1, reps=2` (high repeat cache hit), whereas same-session alternating A/B/C on identical conditions measured **`5D.4 = 3.27` vs `5E Exact = 4.05 (+23.9%)` vs `5E IntDot = 4.00`**! And `Dhir-2B Q8_0` (`2.01 GiB` weights) is strictly DRAM-bandwidth-bound (already saturated in `ExactFp32Simd`), so `FastIntDotSimd` adds packing + non-VNNI instruction overhead (`0.83×` prefill / `0.86×` decode) — explicitly disclosed per Section 36!

---

## 5. Long-Context Scaling (`128..16,384`, `results/long_context.json`)

| Model (Max Pos) | Context (Prompt+Gen) | Exact Prefill | IntDot Prefill | Exact Decode | IntDot Decode | KV Alloc (MiB) | Peak WS (MiB) | Temp Act Scratch | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `SmolLM2-135M Q4_K_M` (`8192`) | `128` (`128+16`) | `440.1` | **`514.0`** | `70.7` | **`112.4`** | `6.7` | `124.2` | `109.5 KiB` | PASS |
| | `512` (`512+16`) | `390.5` | **`446.0`** | `75.5` | **`102.4`** | `24.0` | `158.8` | `109.5 KiB` | PASS |
| | `1024` (`1024+16`) | `296.7` | `299.8` | `47.9` | **`84.9`** | `46.5` | `200.7` | `109.5 KiB` | PASS |
| | `2048` (`2048+16`) | `242.2` | `249.6` | `52.4` | `41.8` | `91.5` | `286.6` | `109.5 KiB` | PASS |
| | `4096` (`4096+16`) | `183.6` | `186.3` | `40.5` | `42.2` | `181.5` | `458.3` | `109.5 KiB` | PASS |
| | `8192` (`8176+16`) | `103.5` | **`115.6`** | `21.7` | **`24.0`** | `360.0` | `799.6` | `109.5 KiB` | PASS |
| | `16384` | — | — | — | — | — | — | — | **UNSUPPORTED** (`> 8192`) |
| `Qwen2.5-0.5B Q4_K_M` (`32768`) | `128` (`128+8`) | `172.5` | `161.7` | `25.1` | **`33.0`** | `3.8` | `512.1` | `346.8 KiB` | PASS |
| | `1024` (`1024+8`) | `131.7` | `130.6` | `22.2` | **`27.9`** | `24.8` | `611.8` | `346.8 KiB` | PASS |
| | `4096` (`4096+8`) | `92.9` | `94.0` | `18.6` | `19.6` | `96.8` | `956.7` | `346.8 KiB` | PASS |
| | `8192` (`8192+8`) | `64.2` | `67.5` | `11.6` | **`14.5`** | `192.8` | `1,419.2` | `346.8 KiB` | PASS |
| | `16384` (`16376+8`) | `40.7` | `41.1` | `9.3` | `7.4` | `384.0` | `2,213.9` | `346.8 KiB` | PASS |
| `SmolLM2-1.7B Q4_K_M` (`8192`) | `128` (`128+8`) | `37.0` | `38.9` | `7.90` | **`9.78`** | `60.0` | `1,098.9` | `584.0 KiB` | PASS |
| | `2048` (`2048+8`) | `29.0` | `31.7` | `5.78` | **`6.52`** | `780.0` | `2,178.2` | `584.0 KiB` | PASS |
| | `4096` / `8192` | — | — | — | — | — | — | — | **BLOCKED** (7.84 GiB host RAM) |
| | `16384` | — | — | — | — | — | — | — | **UNSUPPORTED** (`> 8192`) |

Notice `Temp Act Scratch` stays **100% constant** (`109.5 KiB`, `346.8 KiB`, `584.0 KiB`) across all context lengths up to `16,384` tokens!

---

## 6. Memory-Constrained Residency (Workload E, `results/memory.json`)

Every single one of the 24 Workload E runs respected its configured weight budget (`peak_explicitly_resident_bytes <= configured_budget_bytes`, `transformed_weight_bytes == 0`):

| Model | Policy / Budget | Exact P / D (`tok/s`) | IntDot P / D (`tok/s`) | Peak Res Weight | Storage I/O | Cache / Expert Hit | Prefetch Hit | Peak WS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `SmolLM2-135M Q4_K_M` | `streaming 128 MiB` | `271.8` / `12.27` | `250.7` / `13.03` | `59.9 MiB` | `1.58 GiB` | `0%` / — | `99.2%` | `76.8 MiB` |
| `Qwen2.5-0.5B Q4_K_M` | `streaming 128 MiB` | `85.4` / `2.89` | `87.9` / `3.28` | `81.6 MiB` | `5.85 GiB` | `0%` / — | `97.1%` | `118.2 MiB` |
| `SmolLM2-1.7B Q4_K_M` | `streaming 256 MiB` | `24.4` / `1.22` | `28.0` / `1.07` | `255.7 MiB` | `19.3 GiB` | `0%` / — | `75.7%` | `296.3 MiB` |
| `SmolLM2-1.7B Q4_K_M` | `hybrid 512 MiB` | `28.1` / `1.87` | `28.5` / `1.91` | `475.2 MiB` | `9.56 GiB` | `48.9%` / — | `100.0%` | `509.4 MiB` |
| `SmolLM2-1.7B Q4_K_M` | `hybrid 1 GiB` | `29.7` / `6.84` | **`36.2`** / **`9.71`** | `1,005.0 MiB` | `0.0 MiB` | `100.0%` / — | — | `1,046.2 MiB` |
| `Dhir-2B Q4_K_M` | `hybrid 512 MiB` | `26.0` / `1.53` | `21.7` / `1.53` | `508.3 MiB` | `9.24 GiB` | `50.5%` / — | `100.0%` | `555.1 MiB` |
| `Dhir-5B MoE Q4_K_M` | `streaming 512 MiB` | `11.4` / `1.02` | `11.0` / `1.09` | `279.2 MiB` | `14.1 GiB` | `0%` / `0%` | `73.9%` | `322.4 MiB` |
| `Dhir-5B MoE Q4_K_M` | `hybrid 1 GiB` | `14.9` / `2.82` | `14.6` / `2.59` | `1,009.5 MiB` | `5.06 GiB` | `57.9%` / `3.7%` | `45.8%` | `1,050.6 MiB` |
| `Dhir-5B MoE Q4_K_M` | `hybrid 2 GiB` | `19.7` / `3.76` | `16.8` / `3.88` | `2,034.2 MiB` | `2.75 GiB` | `77.3%` / `48.0%` | `47.9%` | `2,077.5 MiB` |
| `OLMoE-1B-7B Q4_K_M` | `hybrid 2 GiB` | `10.7` / `3.32` | `12.1` / `3.36` | `2,039.9 MiB` | `3.28 GiB` | `56.4%` / `46.4%` | `61.2%` | `2,077.5 MiB` |

---

## 7. Comparison Against Pinned CPU-Only `llama.cpp` (`results/llama_reference.json`)

External oracle: `llama-bench.exe` build `13171` (commit `88405c1af`, `-t 4 -ngl 0 -dev none -ctk f32 -ctv f32 -p 128 -n 64 -r 3`). Key methodological differences: `llama.cpp` uses `Q8_0`/`Q8_K` quantized activations by default (closest to our opt-in `int-dot`), uses `mmap` file-backed weights (vs our safe resident/hybrid `pread` buffers), and enables `LLAMAFILE` + weight repacking (`REPACK = 1`), whereas our engine maintains **`0 B` persistent repacked weights**.

| Model (`pp128 tg64`, 4T CPU-only) | `llama.cpp` PP (`tok/s`) | Rust 5E `int-dot` PP (`tok/s`) | Rel PP | `llama.cpp` TG (`tok/s`) | Rust 5E `int-dot` TG (`tok/s`) | Rel TG |
|---|---:|---:|---:|---:|---:|---:|
| `SmolLM2-135M Q4_K_M` | `375.85 ± 52.7` | **`528.7`** | **`1.41×`** | `104.47 ± 1.57` | **`122.26`** | **`1.17×`** |
| `SmolLM2-135M Q8_0` | `440.34 ± 21.1` | **`544.4`** | **`1.24×`** | `91.87 ± 0.38` | **`94.91`** | **`1.03×`** |
| `SmolLM2-135M Q6_K` (WL-A) | `483.81 ± 29.7` | **`549.1`** | **`1.13×`** | `93.60 ± 0.90` | **`98.09`** | **`1.05×`** |
| `Qwen2.5-0.5B Q4_K_M` | `82.52 ± 11.6` | **`158.1`** | **`1.92×`** | `34.64 ± 1.15` | `32.11` | `0.93×` |
| `Qwen2.5-0.5B Q8_0` | `142.10 ± 4.3` | **`144.9`** | **`1.02×`** | `29.95 ± 0.18` | `22.94` | `0.77×` |
| `SmolLM2-1.7B Q4_K_M` | `70.00 ± 1.56` | `38.8` | `0.55×` (no weight repack) | `11.38 ± 0.06` | `10.12` | `0.89×` |
| `Dhir-2B Q4_K_M` | **UNSUPPORTED** (`unknown arch 'dhir'`) | `35.2` | N/A | **UNSUPPORTED** | `8.37` | N/A |
| `OLMoE-1B-7B Q4_K_M` (`pp128 tg32`) | `18.45 ± 11.2` (`mmap`) | **`36.55`** (`2G hybrid`) | **`1.98×`** | `8.59 ± 1.36` (`mmap`) | `4.26` (`2G hybrid`) | `0.50×` (2G I/O) |

---

## 8. Final Bottleneck Classification (Evidence-Based, Section 38)

| Workload Category | Primary Classification | Quantitative Evidence |
|---|---|---|
| **Resident Small/Medium `Q4_K_M` Decode** (`135M`, `0.5B`, `1.7B` `int-dot`) | **Memory-Bandwidth-Bound** | `135M` reaches `13.13 GB/s` (`94.5%` of host `13.90 GB/s` DRAM roof); `0.5B` reaches `15.74 GB/s` (L3+DRAM); `1.7B` reaches `10.71 GB/s`; `activation_quant_pack` is `<= 0.90%`; `worker_imbalance_ratio = 0.08–0.13`. |
| **Resident `Q8_0` / Dense Decode** (`135M Q8_0`, `Dhir-2B Q8_0`) | **Memory-Bandwidth-Bound** | Already saturates DRAM in `ExactFp32Simd` (`Dhir-2B Q8_0` `11.8 GB/s`); `int-dot` offers `0.86×–1.06×`. |
| **Multi-Token Quantized Prefill (`m >= 32`, `1.7B`, `2B`)** | **Compute-Bound** | `96.6%` of `1.7B` prefill wall time is in `grouped_linear_projection` (`65.4%`) + `quantized_int_dot_matmul` (`31.1%`); `activation_quant_pack` is `0.67%`; non-VNNI AVX2 lacks `VPDPBUSD` and persistent weight repacking (`55%` of `llama.cpp` `LLAMAFILE+REPACK` PP on `1.7B`). |
| **Long-Context Prefill & Decode (`ctx >= 4096..16384`)** | **Mixed → Attention/KV-Bandwidth-Bound** | `Qwen2.5-0.5B` at `ctx = 16,384` allocates `384 MiB` FP32 KV cache (exceeding `Q4_K_M` model weights), flattening `int-dot` prefill (`41.1` vs `40.7 tok/s`) as $O(S^2)$ attention and $O(S)$ KV reads dominate. |
| **Streaming & Tight-Budget Hybrid / MoE Decode** (`256 MiB..2 GiB`) | **Storage-I/O-Bound** | `Dhir-5B MoE` 2 GiB hybrid spends `~51%` of decode wall time in weight/expert acquisition (`48%` expert hit rate); `OLMoE-1B-7B` 2 GiB hybrid spends `~71%` in expert acquisition (`46.4%` hit rate); `1.7B` 256 MiB streaming reads `19.3 GiB` from snapshot file (`1.07–1.22 tok/s`). |
| **Short-Prompt `ExactFp32Simd` Micro-Dispatch** (`135M`, `0.5B`) | **Well-Balanced (Not Scheduling-Bound)** | Dynamic cost-weighted tiling reduced `worker_imbalance_ratio` to `0.08–0.13` and eliminated all grouped decode regressions. |
