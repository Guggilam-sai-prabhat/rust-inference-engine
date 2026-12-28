# Runtime 5D.2.1 — Existing Model-Loading & Weight Residency Audit

This audit documents the pre-5D.2.1 fully resident model-loading architecture, exact per-model memory geometry, physical RIF 1.1 tensor ordering, temporary preparation copies, and pre-change resident benchmark baseline captured before introducing the Weight Residency Manager.

Evidence artifacts:
- Host & storage measurements: [results/hardware.json](results/hardware.json)
- Per-model RIF descriptor & budget audit: [results/minimum_budget.json](results/minimum_budget.json)
- Pre-change resident benchmark baseline (`target/bench-5d2/bench_cpu_profile_5d2.exe`): [results/baseline.json](results/baseline.json)

---

## 1. Existing Allocation & Weight-Lifetime Diagram

```text
RIF 1.1 artifact on disk (e.g. Dhir-2B BF16 = 4,067,196,523 B)
    |
    v  RifReader::open_with_limits()
[1] Private temporary snapshot on disk (1 MiB BufReader + 1 MiB BufWriter; ~2 MiB RAM)
    |
    v  validate() — single sequential pass (1 MiB BufReader + 64 KiB stack scratch)
[2] Validated Index in RAM (metadata + tensor directory: ~15–26 KiB)
    |
    v  DecoderModel::load_from_reader() — loops over ALL unique owners sequentially
    |   for owner_id in unique_owners:
    |     raw = Vec::with_capacity(owner_bytes)     <-- infallible allocation
    |     storage.copy_tensor(owner_id, &mut raw)   <-- 64 KiB stack transfer buffer
    |     weight = backend.upload_weight(..., raw)  <-- moves Vec<u8> into Arc<CpuWeightInner> (0 duplicate copy)
    |     owner_weights.insert(owner_id, weight)    <-- ALL owners retained simultaneously in RAM!
    |
    v  RifReader dropped -> private snapshot file deleted from disk
[3] DecoderModel owns ALL unique weights permanently in physical RAM
    |   - Aliases (e.g. tied output.weight) clone Arc<CpuWeightInner> (0 extra bytes)
    |   - Transformed weights: 0 B (canonical RIF bytes consumed directly by scalar & AVX2 kernels)
    |
    v  Inference (prefill + incremental decode)
    +---> Per-sequence CpuKvCache (FP32 head-major: 224 KiB/tok on Dhir-2B)
    +---> CpuBufferPool (<= 16 MiB retained activation buffers; ~1.4–6.6 MiB typical)
    +---> CpuThreadPool WorkerScratch (<= ~1.14 MiB/worker: 66 KiB A_pack + <= 1 MiB out_buf + <= 64 KiB scores)
    +---> RopeTrigCache (<= 8 MiB hard cap; ~16–33 KiB typical)
    +---> Native Tokenizer (~6.5–25 MiB heap depending on vocab size)
```

### Key Audit Findings

1. **Zero duplicate tensor copies during CPU upload**: `DecoderModel::load_from_reader` streams each unique owner directly into one `Vec<u8>` via a 64 KiB stack buffer and moves ownership of that `Vec<u8>` directly into `Arc<CpuWeightInner>` inside `CpuBackend::upload_dense_weight` / `upload_quantized_weight`. No large tensor is ever duplicated during upload, and `transformed_weight_bytes == 0`.
2. **Infallible allocation gap**: The pre-change loader used `Vec::with_capacity(byte_len_usize)`, which can abort on OOM instead of returning a fallible allocation error via `try_reserve_exact`. Runtime 5D.2.1 replaces this with fallible `try_reserve_exact` everywhere.
3. **Private snapshot dropped after prepare**: Previously, `RifReader` was consumed and dropped at the end of `load_from_reader`, deleting the private temporary snapshot. Non-resident strategies (`Mapped`, `Streaming`, `Hybrid`) must retain the validated private snapshot (or immutable backing) alive for the full lifetime of the model.
4. **RIF physical tensor ordering is converter-incidental and non-sequential across layers**:
   - The RIF 1.1 wire specification (`docs/RIF_FORMAT_SPEC_v1.1.md`) permits core sections (`0x01`, `0x02`, `0x03`) in any physical order and places owner payloads in tensor-directory order with 64-byte alignment gaps.
   - Current converters sort tensor names lexicographically in UTF-8 byte order. Consequently, in every real converted `.rif` artifact, **physical layer order is lexicographic (`[0, 1, 10, 11, 12, 13, ..., 19, 2, 20, ..., 27, 3, ..., 9]`) rather than numeric (`0..27`)**.
   - However, **all tensors within any single transformer layer `layers.N.*` are physically contiguous** (`span_bytes - sum(tensor_bytes) <= 64 * owner_count`), and `token_embedding.weight` lies at the end of the weight section.
   - **Design implication**: The streaming execution plan must never assume physical ordering across sections or layers; it must resolve all roles from validated descriptors and sort each stage/group's owner reads by ascending `payload_offset` to achieve single-sweep sequential I/O within every layer regardless of file layout.

---

## 2. Exact Per-Model Weight & Runtime Memory Breakdown

Measured directly from validated RIF 1.1 headers and directories ([results/minimum_budget.json](results/minimum_budget.json)):

| Model | Unique Stored Weights | Logical Weights (incl. aliases) | Embedding / Tied Output | Largest Tensor | Largest Complete Layer | Q/K/V Group | Gate/Up Group | All Norms | Metadata + Dir + Tok Sections | FP32 KV / tok |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **Dhir-2B BF16** | `4,060,334,080 B` (`3,872.2 MiB`) | `4,597,204,992 B` | `512.00 MiB` (tied) | `token_embedding.weight` (`512.00 MiB`) | `120.01 MiB` (`125,837,824 B`) | `16.00 MiB` | `64.00 MiB` | `228.0 KiB` | `6.54 MiB` | `224.0 KiB` |
| **Dhir-2B Q8_0** | `2,157,416,448 B` (`2,057.5 MiB`) | `2,442,629,120 B` | `272.00 MiB` (tied) | `token_embedding.weight` (`272.00 MiB`) | `63.77 MiB` | `8.50 MiB` | `34.00 MiB` | `456.0 KiB` | `6.08 MiB` | `224.0 KiB` |
| **Dhir-2B Q4_K_M** | `1,279,725,568 B` (`1,220.4 MiB`) | `1,499,926,528 B` | `210.00 MiB` (tied) | `token_embedding.weight` (`210.00 MiB`) | `38.41 MiB` | `5.02 MiB` | `18.00 MiB` | `456.0 KiB` | `6.08 MiB` | `224.0 KiB` |
| **SmolLM2-1.7B Q4_K_M** | `1,053,827,072 B` (`1,005.0 MiB`) | `1,136,402,432 B` | `78.75 MiB` (tied) | `token_embedding.weight` (`78.75 MiB`) | `41.17 MiB` | `7.78 MiB` | `18.00 MiB` | `392.0 KiB` | `1.72 MiB` | `384.0 KiB` |
| **SmolLM2-135M F16** | `269,100,288 B` (`256.6 MiB`) | `325,723,392 B` | `54.00 MiB` (tied) | `token_embedding.weight` (`54.00 MiB`) | `6.75 MiB` | `1.05 MiB` | `3.38 MiB` | `137.3 KiB` | `1.72 MiB` | `45.0 KiB` |
| **SmolLM2-135M Q8_0** | `143,025,408 B` (`136.4 MiB`) | `173,106,432 B` | `28.69 MiB` (tied) | `token_embedding.weight` (`28.69 MiB`) | `3.59 MiB` | `0.56 MiB` | `1.79 MiB` | `137.3 KiB` | `1.72 MiB` | `45.0 KiB` |
| **SmolLM2-135M Q4_K_M** | `103,668,480 B` (`98.9 MiB`) | `133,749,504 B` | `28.69 MiB` (tied) | `token_embedding.weight` (`28.69 MiB`) | `2.48 MiB` | `0.40 MiB` | `1.16 MiB` | `137.3 KiB` | `1.72 MiB` | `45.0 KiB` |
| **SmolLM2-135M Q6_K** | `136,597,248 B` (`130.3 MiB`) | `166,678,272 B` | `28.69 MiB` (tied) | `token_embedding.weight` (`28.69 MiB`) | `3.39 MiB` | `0.56 MiB` | `1.79 MiB` | `137.3 KiB` | `1.72 MiB` | `45.0 KiB` |

Non-weight runtime memory components (independent of weight residency policy):
- **Activation pool (`CpuBufferPool`)**: capped at `16 MiB` retained (`~1.38 MiB` peak on 135M, `~6.56 MiB` on 1.7B, `~2.72–3.03 MiB` on Dhir-2B).
- **Worker scratch (`WorkerScratch`)**: capped at `<= 1.13 MiB/worker` (`66 KiB` `a_pack` + `<= 1 MiB` `out_buf` + `<= 64 KiB` `scores_buf`; `~0.77–3.42 MiB` aggregate across 4 workers).
- **RoPE `(cos, sin)` cache**: capped at `8 MiB` (`16–33 KiB` typical).
- **KV cache (`CpuKvCache`)**: strictly linear in `capacity_tokens × kv_bytes_per_token` (`28 MiB` @ 128 tok, `112 MiB` @ 512 tok, `224 MiB` @ 1,024 tok, `448 MiB` @ 2,048 tok on Dhir-2B).

---

## 3. Host Hardware & Storage Profile

Measured from [results/hardware.json](results/hardware.json):
- **OS**: Windows 10 x64 (`10.0.19045-SP0`), Intel Core i5-10300H (4C/8T, AVX2/FMA/F16C).
- **Physical RAM**: `8,412,778,496 B` (`7.84 GiB`) installed usable; `619–1,200 MiB` immediately free physical RAM at audit time (`4.25–6.2 GiB` available commit headroom).
- **Storage devices**:
  - `C:` (`WDC PC SN530 SDBPNPZ-256G-1014`, 256 GB NVMe SSD, `9.34 GiB` free; `466.2 MB/s` fsync write probe, `573.1 MB/s` cached read probe).
  - `D:` (`ST1000LM049-2GH172`, 1 TB 7200 RPM SATA HDD, `675.5 GiB` free; `71.3 MB/s` buffered sequential read probe).
- **Retained Dhir-2B BF16 RIF 1.1 verification**: `target/rif-2c6/dhir.rif` (`4,067,196,523 B`), SHA-256 `0feb5af5be8796d6e89999afacbc14d687e1ddb07985f5f4fc76e422d5a497e5` (**verified exact match**).

---

## 4. Pre-Change Fully Resident Benchmark Baseline

Captured with the archived pre-change release binary (`target/bench-5d2/bench_cpu_profile_5d2.exe`, 4 threads, `ExactFp32Simd`, Workload A: 34 prompt -> 16 greedy tokens, warmup 1, 3 reps; [results/baseline.json](results/baseline.json)):

| Model | Prefill (tok/s) | Decode (tok/s) | Warm TTFT (ms) | Peak Working Set (MiB) |
|---|---:|---:|---:|---:|
| **SmolLM2-135M F16** | `356.60` | `40.17` | `95.5` | `274.2` |
| **SmolLM2-135M Q8_0** | `362.48` | `81.33` | `93.9` | `153.4` |
| **SmolLM2-135M Q4_K_M** | `367.80` | `57.76` | `92.6` | `116.0` |
| **SmolLM2-135M Q6_K** | `381.09` | `70.13` | `89.3` | `147.1` |
| **SmolLM2-1.7B Q4_K_M** | `27.23` | `5.37` | `1,248.9` | `1,037.1` |
| **Dhir-2B Q4_K_M** | `32.72` | `5.42` | `1,039.6` | `1,271.6` |
| **Dhir-2B Q8_0** | `29.81` | `4.72` | `1,140.8` | `2,080.7` |
| **Dhir-2B BF16** | *BLOCKED (3.78 GiB resident)* | *BLOCKED* | *BLOCKED* | *Exceeds available RAM* |

*(Note: In this baseline pass snapshots were placed on `D:` HDD, producing `81–149 s` load times on 1–2 GiB artifacts due to single-spindle read+write contention; placing `--snapshot-dir` on the `C:` NVMe SSD eliminates that contention.)*
