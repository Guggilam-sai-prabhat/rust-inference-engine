# Runtime 4: Native Quantized CPU Execution — Qualification & Benchmark Report

## Scope & Architecture

Runtime Milestone 4 executes canonical block-quantized **RIF 1.1** models directly on the native Rust CPU backend while preserving packed model weight storage end-to-end across Llama (`org.rif.llama` rev 1 & rev 2) and Dhir (`org.rif.dhir` rev 1), prompt prefill, KV caching, incremental decoding, tokenization, sampling, and streaming text generation.

| Crate | Responsibility | Safety |
|---|---|---|
| `engine-tensor` (`tensor/`) | Owns the device- and format-independent RIF 1.1 block encoding registry (`BlockEncoding`: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`), `WeightEncoding` (`Dense(DType)` / `Block(BlockEncoding)`), checked row/payload sizing, finite binary16 scale validation, and bit-exact scalar reference decoders (`decode_block`, `decode_block_validated`). Zero external dependencies. | `#![forbid(unsafe_code)]` |
| `engine-format` (`engine-format/`) | Re-exports `BlockEncoding`, `BlockSpec`, `BlockField`, and `BlockFieldType` from `engine-tensor` and delegates `reference::decode_block` to `engine-tensor`, preserving RIF 1.1 wire semantics and conversion integrity with a single source of truth. | `#![forbid(unsafe_code)]` |
| `engine-backend` (`backend/`) | Added architecture-independent `WeightOp` (`EmbeddingLookup`, `LinearProjection`, `RmsNorm`, `LinearBias`), per-operation block encoding lists in `ExecutionCapabilities`, `BackendError::UnsupportedEncoding`, and `Backend::{upload_quantized_weight, upload_weight, weight_encoding, weight_shape, weight_byte_len}`. Remains free of format- or device-specific dependencies. | `#![forbid(unsafe_code)]` |
| `engine-backend-cpu` (`backend-cpu/`) | Extended `CpuWeight` to retain either dense (`F32`/`F16`/`BF16`) or packed block (`Q4_0`–`Q6_K`) bytes verbatim inside an `Arc`-shared handle without FP32 expansion. Added scalar packed-weight kernels (`quant.rs`) for `embedding_lookup`, `matvec`, `matmul`, and `linear` (including quantized vocabulary projection and tied embedding/output sharing), while explicitly rejecting quantized `rms_norm` weights and quantized linear biases. | `#![forbid(unsafe_code)]` |
| `engine-models` (`models/`) | Added `DecoderConfig::role_op`, role-aware `DecoderPreflight::check_tensor` validating every logical role (including aliases) against per-operation backend capabilities before allocation, unified `upload_weight` loading for mixed dense/quantized models, and `WeightEncodingSummary` residency reporting. | `#![forbid(unsafe_code)]` |
| `engine-cli` (`cli/`) | Enriched `engine generate` diagnostics to report `dense_bytes`, `quantized_bytes`, and per-encoding unique owner counts alongside KV cache and timing metrics. | `#![forbid(unsafe_code)]` |
| `engine-conformance` (`conformance/`) | Added `tests/runtime_quantized.rs` covering all ten encodings, mixed Llama/Dhir models, `llama-mixed.gguf`, tied/untied quantized weights, streaming generation, KV rollback, and preflight rejections; added `examples/bench_quantized.rs` and `validation/runtime-4/verify_quantized_gguf.py`. | `#![forbid(unsafe_code)]` |

SIMD optimization, multithreading, Vulkan execution, KV cache quantization, and continuous request batching remain intentionally out of scope for this milestone.

## Key Design Properties & Invariants

1. **Zero whole-model FP32 expansion & tied packed ownership**:
   - `CpuWeight` stores canonical packed bytes directly in `Arc<CpuWeightInner>` alongside `WeightEncoding` and logical shape.
   - `upload_quantized_weight` verifies checked rank/shape alignment, exact payload byte length, and finite binary16 scales across every block before accepting the weight.
   - Tied `token_embedding.weight` and `output.weight` share a single `Arc` packed allocation (`ptr_eq == true`) and are consumed directly by both `embedding_lookup` and vocabulary output `linear` projection.
2. **Role-aware preflight admission**:
   - `DecoderPreflight::check_tensor` maps every canonical role to its `WeightOp` and checks `ExecutionCapabilities::supports_weight_encoding(op, encoding)` for every role, including aliases.
   - Quantized RMSNorm weights (`output_norm.weight`, `attention_norm.weight`, `ffn_norm.weight`, Dhir `query_norm.weight`/`key_norm.weight`), dense-only backends, encoding-subset backends, and backends supporting quantized embeddings without quantized linear projections fail explicitly with `AdmissionError::Tensor` before any weights are allocated.
3. **Bounded-buffer scalar reference kernels**:
   - Quantized `embedding_lookup` decodes only the requested token rows block-by-block directly into the `[seq_len, hidden_size]` output activation slice.
   - Quantized `matvec` (`m == 1`) decodes one block (`32` or `256` FP32 values, `<= 1 KiB`) on the stack at a time using exact RIF 1.1 section 3.2 binary32 arithmetic and accumulates `acc += w * xv` in strict column order `0..k`.
   - Quantized `matmul` (`m > 1`, prompt prefill) decodes each weight block **once** into the `<= 1 KiB` stack buffer and accumulates across all `m` prompt rows in an L1-resident `row_acc` slice of length `m`, preserving exact column-order `0..k` binary32 accumulation while eliminating `(m - 1)×` redundant block decoding.

## Numerical Tolerance Policy & Rounding Sensitivity

- **Vs independently decoded FP32 CPU reference (`engine_format::reference::decode_block` -> dense `DType::F32` on `CpuReferenceBackend`)**:
  - **Exact bit-for-bit (`0.0`) equivalence** across all ten block encodings, all operators (`embedding_lookup`, `matvec`, `matmul`, `linear`, tied output projection), and full cached/uncached decoder execution, because reconstructed FP32 block values and sequential column-order `acc += w * xv` accumulation are identical.
- **Cached vs uncached quantized execution**:
  - **Exact bit-for-bit (`0.0`) logit parity** across prefill and every incremental decode step.
- **Vs independent Python/NumPy FP32 reference (`gguf-py`, llama.cpp commit `e75ee11024befa163cbc0398f9e697e4b32c5f2c` / b7642)**:
  - Observed `max_abs_err` is **`6.88e-5` to `1.07e-4`** on 30-layer SmolLM2-135M models (`K = 576..1536`) and **`2.84e-4`** on 24-layer SmolLM2-1.7B (`K = 2048..8192`), arising strictly from floating-point associativity differences between scalar sequential accumulation and BLAS `SGEMM` plus transcendental `cos`/`sin`/`exp` libraries.
- **Vs upstream `llama.cpp` native execution (`llama-completion`, build 13171 / commit `88405c1af`)**:
  - Upstream `llama.cpp` CPU quantized kernels quantize intermediate FP32 activations on the fly (e.g. `Q8_0`/`Q8_K` integer `vec_dot`) and use SIMD FMA, whereas our scalar reference executes exact RIF 1.1 FP32 weight reconstruction against unquantized FP32 activations.
  - On well-separated top-1 margins (observed `0.92–1.97` logits on tested SmolLM2 prefixes), greedy generation achieved **100% exact token parity** across every tested variant and prompt. On very long rollouts or prompts where two candidate tokens have a near-zero top-1/top-2 logit margin (`< ~1e-2`), upstream activation quantization or FMA rounding can flip argmax and cause autoregressive divergence even when per-step logits agree closely; such divergence is expected arithmetic sensitivity rather than a decoding bug.

## Conformance Verification

### 1. Synthetic Architecture & Operator Coverage (`backend-cpu`, `conformance/tests/runtime_quantized.rs`, `cli/tests/cli.rs`)

Synthetic fixtures explicitly cover architecture and encoding combinations not present together in any single real checkpoint:

- **All 10 registered encodings (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`)**: Unit tests in `backend-cpu` and end-to-end decoder tests in `runtime_quantized.rs` verify bit-for-bit (`to_bits()`) parity against independently decoded FP32 tensors across `embedding_lookup`, `matvec`, `matmul`, `linear`, tied output projection, uncached forward, and cached prefill + incremental decode.
- **Mixed dense (`F32`/`F16`/`BF16`) + all 10 block encodings in one model**: Verified bit-for-bit on both **Llama (`org.rif.llama` rev 2, untied `Q8_0` embedding + `Q6_K` output head)** and **Dhir (`org.rif.dhir` rev 1, per-head Q/K RMSNorm before split-half RoPE, tied `Q4_K` embedding/output)**.
- **Real GGUF mixed fixture (`conformance/fixtures/gguf/llama-mixed.gguf`)**: Converted via RIF 1.1 and verified bit-for-bit against independently decoded FP32 reference in both uncached and cached modes.
- **Generation, KV cache isolation & transactional rollback**: Verified greedy and seeded (`temperature`, `top_k`, `top_p`, `repetition_penalty`) streaming generation, independent sequence caches (`SequenceId(1)` / `SequenceId(2)`), and atomic mid-layer KV rollback on quantized weights.
- **Explicit rejections**: Verified preflight rejection of quantized `output_norm.weight` and Dhir `query_norm.weight`, dense-only backend rejection, tied `output.weight` rejection when a backend allows quantized embeddings but not linear projections, and encoding-subset (`Q8_0`-only rejecting `Q4_K`) rejection; verified direct `Backend` rejection of misaligned shapes, wrong byte lengths, non-finite binary16 scales, quantized `rms_norm`, and quantized `linear` bias.
- **End-to-end CLI quantized generation (`cli/tests/cli.rs`)**: Verified `engine generate` on a quantized RIF 1.1 artifact produces identical stdout between cached default and `--uncached` and reports accurate weight residency and encoding histograms on stderr.

### 2. Real-Model Logit Parity vs Pinned Upstream `gguf-py` (b7642)

Verified with [`validation/runtime-4/verify_quantized_gguf.py`](verify_quantized_gguf.py) reading the original `.gguf` files directly via pinned `gguf-py` (`e75ee11024befa163cbc0398f9e697e4b32c5f2c`) and comparing full `[seq_len, vocab_size]` logits against native Rust `run_forward` executing the converted RIF 1.1 artifacts:

| Real Model (GGUF → RIF 1.1) | Encodings Used (Unique Owners) | Unique Weight Bytes | Seq Checked | Max Abs Logit Err | Top-1 Match | Last-Pos Top-1 Margin | Last-Pos Top-5 Match |
|---|---|---:|---|---:|---|---:|---|
| SmolLM2-135M-Instruct **f16** (Dense) | `F16:211, F32:61` (tied) | 256.63 MiB (269,100,288 B) | `[1, 42, 100, 256]` | `7.820e-5` | **4/4 exact** | 0.983 | `[198, 33, 34, 2504, 35]` exact |
| SmolLM2-135M-Instruct **Q8_0** | `F32:61, Q8_0:211` (tied) | 136.40 MiB (143,025,408 B) | `[1, 42, 100, 256]` | `1.070e-4` | **4/4 exact** | 1.005 | `[198, 33, 34, 2504, 35]` exact |
| SmolLM2-135M-Instruct **Q6_K** | `F32:61, Q6_K:30, Q8_0:181` (tied) | 130.27 MiB (136,597,248 B) | `[1, 42, 100, 256]` | `8.678e-5` | **4/4 exact** | 1.113 | `[198, 33, 34, 2504, 35]` exact |
| SmolLM2-135M-Instruct **Q5_K_M** | `F32:61, Q5_1:166, Q5_K:16, Q6_K:14, Q8_0:15` (tied) | 105.21 MiB (110,317,824 B) | `[1, 42, 100, 256]` | `8.982e-5` | **4/4 exact** | 1.071 | `[198, 33, 34, 2504, 32]` exact |
| SmolLM2-135M-Instruct **Q4_K_M** | `F32:61, Q4_K:16, Q5_0:166, Q6_K:14, Q8_0:15` (tied) | 98.87 MiB (103,668,480 B) | `[1, 42, 100, 256]` | `6.878e-5` | **4/4 exact** | 0.921 | `[198, 33, 34, 2504, 32]` exact |
| SmolLM2-1.7B-Instruct **Q4_K_M** | `F32:49, Q4_K:144, Q6_K:25` (tied) | 1,005.01 MiB (1,053,827,072 B) | `[1, 42]` | `2.842e-4` | **2/2 exact** | 1.969 | `[198, 2, 216, 378, 1116]` exact |

### 3. Real-Model Cached vs Uncached Quantized Parity (`bench_kvcache parity`)

Prompt `"Gravity is a fundamental force that"` (7 prompt tokens, 10 checked steps = 1 prefill + 9 incremental decodes):

| Real Model (RIF 1.1) | Steps Checked | Max Abs Err (all steps) | Top-1 / Top-5 Match | KV Utilized / Allocated |
|---|---:|---:|---|---:|
| SmolLM2-135M-Instruct **Q8_0** | 10 | **`0.000000e0`** | **10/10 exact** | 737,280 B / 783,360 B (16 tok) |
| SmolLM2-135M-Instruct **Q6_K** | 10 | **`0.000000e0`** | **10/10 exact** | 737,280 B / 783,360 B (16 tok) |
| SmolLM2-135M-Instruct **Q5_K_M** | 10 | **`0.000000e0`** | **10/10 exact** | 737,280 B / 783,360 B (16 tok) |
| SmolLM2-135M-Instruct **Q4_K_M** | 10 | **`0.000000e0`** | **10/10 exact** | 737,280 B / 783,360 B (16 tok) |

### 4. Real-Model Deterministic Greedy Generation Parity vs Upstream `llama.cpp`

Compared native Rust `engine.exe generate --temperature 0.0` (cached default) against upstream `llama-completion.exe --temp 0 --repeat-penalty 1.0` (build 13171, commit `88405c1af`) reading the original `.gguf` files:

| Real Model | Workload | Tokens Matched | Exact Deterministic Output |
|---|---|---:|---|
| SmolLM2-135M-Instruct **f16** | Raw (`7 → 16`) / ChatML (`36 → 20`) | **16/16** & **20/20** | Raw: `" governs the behavior of matter and energy in the universe. It is a manifestation of"` <br> ChatML: `"Gravity is a fundamental force of nature that attracts objects with mass towards each other, causing them to"` |
| SmolLM2-135M-Instruct **Q8_0** | Raw (`7 → 16`) / ChatML (`36 → 20`) | **16/16** & **20/20** | Identical to `f16` on both prompts; **exact match** with `llama.cpp` |
| SmolLM2-135M-Instruct **Q6_K** | Raw (`7 → 16`) / ChatML (`36 → 20`) | **16/16** & **20/20** | Identical to `f16` on both prompts; **exact match** with `llama.cpp` |
| SmolLM2-135M-Instruct **Q5_K_M** | Raw (`7 → 16`) / ChatML (`36 → 20`) | **16/16** & **20/20** | Raw: `" governs the behavior of matter and energy on large scales. It is responsible for the"` <br> ChatML: `"Gravity is a fundamental force of nature that attracts objects with mass and energy, causing objects to fall"` |
| SmolLM2-135M-Instruct **Q4_K_M** | Raw (`7 → 16`) / ChatML (`36 → 20`) | **16/16** & **20/20** | Raw: `" governs the behavior of matter and energy in the universe. It is responsible for the"` <br> ChatML: `"Gravity is the force that pulls objects towards each other, causing objects to fall towards the ground and"` |
| SmolLM2-1.7B-Instruct **Q4_K_M** | Raw (`7 → 6`) | **6/6** | Raw: `" governs the motion of objects on"` (**exact match** with `llama.cpp`) |

## Performance Qualification (Dense vs Quantized)

Measured on Windows x64 MSVC (`rustc 1.100.1`, `--release`, single-threaded scalar reference kernels) on Intel Core i5-10300H (2.50 GHz), 7.84 GiB physical RAM. Peak working set measured externally per isolated process via `validation/rif-conversion/measure_windows.py` (`GetProcessMemoryInfo::PeakWorkingSetSize`).

### 1. Quantized Block Decoding Overhead & Operator Microbenchmarks (`bench_quantized`)

Pure single-threaded scalar block decoding throughput across 4,194,304 elements, alongside `[N=512, K=1536]` `matvec` (`M=1`) and `matmul` (`M=32`) latency:

| Encoding | B / S (bytes) | Pure Decode (ns/block) | Pure Decode (Melem/s) | Packed Scan (MB/s) | `[512, 1536]` Bytes | `matvec` M=1 (ms) | Standalone Decode / `matvec` | `matmul` M=32 (ms) | `matmul` M=32 (ms/tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **F32** (Dense) | 1 / 4 | — | — | — | 3,145,728 | 0.777 | — | 33.173 | 1.037 |
| **F16** (Dense) | 1 / 2 | — | — | — | 1,572,864 | 1.100 | — | 36.313 | 1.135 |
| **BF16** (Dense) | 1 / 2 | — | — | — | 1,572,864 | 0.755 | — | 37.478 | 1.171 |
| **Q4_0** | 32 / 18 | 10.2 | 3,148.6 | 1,771.1 | 442,368 | 0.771 | 35.6% | 11.259 | 0.352 |
| **Q4_1** | 32 / 20 | 10.8 | 2,955.0 | 1,846.9 | 491,520 | 0.761 | 34.9% | 11.091 | 0.347 |
| **Q5_0** | 32 / 22 | 15.2 | 2,099.7 | 1,443.5 | 540,672 | 0.841 | 42.4% | 10.796 | 0.337 |
| **Q5_1** | 32 / 24 | 15.4 | 2,073.6 | 1,555.2 | 589,824 | 0.928 | 41.5% | 11.048 | 0.345 |
| **Q8_0** | 32 / 34 | 9.0 | 3,566.6 | 3,789.5 | 835,584 | 0.780 | 27.7% | 10.739 | 0.336 |
| **Q2_K** | 256 / 84 | 90.5 | 2,829.0 | 928.3 | 258,048 | 1.019 | 27.4% | 22.307 | 0.697 |
| **Q3_K** | 256 / 110 | 154.3 | 1,659.3 | 713.0 | 337,920 | 1.196 | 42.9% | 22.478 | 0.702 |
| **Q4_K** | 256 / 144 | 74.4 | 3,442.5 | 1,936.4 | 442,368 | 0.960 | 25.1% | 22.193 | 0.694 |
| **Q5_K** | 256 / 176 | 118.1 | 2,168.4 | 1,490.8 | 540,672 | 1.080 | 32.2% | 22.851 | 0.714 |
| **Q6_K** | 256 / 210 | 140.2 | 1,826.0 | 1,497.9 | 645,120 | 1.162 | 40.2% | 22.628 | 0.707 |

### 2. End-to-End Dense vs Quantized Inference (`engine.exe generate`, Cached Mode)

#### Workload A: Raw Greedy (`"Gravity is a fundamental force that"`, 7 prompt → 16 generated tokens)

| Model Variant | Weight Memory (Dense + Quant) | Weight Ratio vs F16 | Peak Working Set | Non-Weight Overhead | Prefill (s / tok/s) | TTFT (s) | Decode (ms/tok / tok/s) | Overall Gen (s / tok/s) | KV Cache (Util / Alloc) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M **f16** | 256.63 MiB (256.63 + 0.00) | 1.00× | 270.61 MiB | +13.98 MiB | 1.1124 (6.29) | 1.1124 | 194.64 (5.14) | 4.0336 (3.97) | 0.97 / 0.97 MiB (22 tok) |
| SmolLM2-135M **Q8_0** | 136.40 MiB (0.13 + 136.27) | 0.53× | 150.00 MiB | +13.60 MiB | 0.3699 (18.92) | 0.3700 | 152.77 (6.55) | 2.6635 (6.01) | 0.97 / 0.97 MiB (22 tok) |
| SmolLM2-135M **Q6_K** | 130.27 MiB (0.13 + 130.14) | 0.51× | 143.94 MiB | +13.67 MiB | 0.4535 (15.44) | 0.4536 | 151.04 (6.62) | 2.7207 (5.88) | 0.97 / 0.97 MiB (22 tok) |
| SmolLM2-135M **Q5_K_M** | 105.21 MiB (0.13 + 105.07) | 0.41× | 118.60 MiB | +13.39 MiB | 0.5430 (12.89) | 0.5431 | 169.09 (5.91) | 3.0810 (5.19) | 0.97 / 0.97 MiB (22 tok) |
| SmolLM2-135M **Q4_K_M** | 98.87 MiB (0.13 + 98.73) | 0.39× | 112.21 MiB | +13.34 MiB | 0.4630 (15.12) | 0.4631 | 153.92 (6.50) | 2.7734 (5.77) | 0.97 / 0.97 MiB (22 tok) |

#### Workload B: ChatML `--chat` Greedy (`"Explain gravity in one sentence."`, 36 prompt → 20 generated tokens)

| Model Variant | Weight Memory | Peak Working Set | Peak RSS Reduction vs F16 | Non-Weight Overhead | Prefill (s / tok/s) | TTFT (s) | Decode (ms/tok / tok/s) | Overall Gen (s / tok/s) | KV Cache (Util / Alloc) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M **f16** | 256.63 MiB | 273.02 MiB | baseline | +16.39 MiB | 5.4672 (6.58) | 5.4673 | 202.49 (4.94) | 9.3164 (2.15) | 2.42 / 2.42 MiB (55 tok) |
| SmolLM2-135M **Q8_0** | 136.40 MiB | 152.52 MiB | **-44.1%** | +16.12 MiB | 1.7031 (21.14) | 1.7032 | 136.37 (7.33) | 4.2962 (4.66) | 2.42 / 2.42 MiB (55 tok) |
| SmolLM2-135M **Q6_K** | 130.27 MiB | 146.44 MiB | **-46.4%** | +16.17 MiB | 2.1103 (17.06) | 2.1104 | 151.31 (6.61) | 4.9870 (4.01) | 2.42 / 2.42 MiB (55 tok) |
| SmolLM2-135M **Q5_K_M** | 105.21 MiB | 121.32 MiB | **-55.6%** | +16.11 MiB | 2.3295 (15.45) | 2.3296 | 170.42 (5.87) | 5.5696 (3.59) | 2.42 / 2.42 MiB (55 tok) |
| SmolLM2-135M **Q4_K_M** | 98.87 MiB | 114.93 MiB | **-57.9%** | +16.06 MiB | 2.1790 (16.52) | 2.1791 | 160.33 (6.24) | 5.2275 (3.83) | 2.42 / 2.42 MiB (55 tok) |

#### Larger Model Qualification: SmolLM2-1.7B-Instruct `Q4_K_M` (`7 → 6`, Raw Greedy)

| Metric | Measured Value |
|---|---|
| Geometry | `24` layers, `hidden=2048`, `intermediate=8192`, `32Q / 32KV`, `head_dim=64`, `vocab=49,152`, tied embeddings |
| Encodings | `F32:49` (0.38 MiB), `Q4_K:144` + `Q6_K:25` (1,004.63 MiB) |
| Unique Weight Memory | **1,005.01 MiB** (1,053,827,072 B) — vs ~3.19 GiB F16 / ~6.38 GiB FP32 (**6.5× smaller than FP32**) |
| Peak Working Set | **1,023.46 MiB** (1,073,172,480 B) — only **+18.45 MiB** above raw packed weights |
| Prefill / TTFT | `10.6704 s` (`0.66 tok/s`) / `10.6705 s` |
| Incremental Decode | `2,265.77 ms/tok` (`0.44 tok/s`, 5 steps) |
| KV Cache Memory | `4.50 MiB` (`4,718,592 B`, 12 tokens) |

### Key Performance Observations

1. **Constant non-weight memory overhead proves zero FP32 weight expansion**: Across every SmolLM2-135M variant (from `f16` at 256.63 MiB down to `Q4_K_M` at 98.87 MiB), peak working set minus unique weight bytes stays tightly fixed at **13.3–14.0 MiB** (Workload A) and **16.1–16.4 MiB** (Workload B). On SmolLM2-1.7B `Q4_K_M`, non-weight overhead is only **18.45 MiB** (including 4.50 MiB KV cache and the 49k BPE tokenizer), enabling native 1.7B execution on an 8 GiB RAM laptop where dense F16 (3.19 GiB) would severely page.
2. **Quantized block decoding overhead vs dense reference**: Standalone block decoding accounts for **25.1%–42.9%** of scalar single-token `matvec` time (lowest on `Q4_K` at 25.1% and `Q8_0` at 27.7%, highest on bit-plane-heavy `Q3_K` at 42.9% and `Q5_0` at 42.4%). Despite that decode cost, end-to-end quantized incremental decode (`136–170 ms/tok`) outperformed dense `F16` (`195–202 ms/tok`) on SmolLM2-135M because scalar `F16` performs per-element software `f16_bits_to_f32` conversion while streaming 1.9×–2.6× more weight bytes from memory.
3. **Why quantized prefill was 2.3×–3.2× faster than dense prefill**: Quantized `matmul` decodes each packed weight block **once** into a `<= 1 KiB` L1-resident stack buffer and reuses it across all `m` prompt rows, whereas the preserved dense `matmul` loops token-major (`for t in 0..m`) and re-streams weights `m` times. Consequently, Workload B prefill rose from `6.58 tok/s` (`f16`) to `15.45–21.14 tok/s` (`Q5_K_M`–`Q8_0`).

## Cross-Platform Workspace Validation

| Check | Windows x64 MSVC (`rustc 1.100.1`) | Debian x64 WSL (`rustc 1.100.1`) |
|---|---|---|
| `cargo test --offline --locked --workspace --all-targets` | **115 passed**, 0 failed | **116 passed**, 0 failed (includes Unix symlink confinement test) |
| `cargo fmt --all -- --check` | Passed | Passed |
| `cargo clippy --offline --locked --workspace --all-targets -- -D warnings` | Passed (0 warnings) | Passed (0 warnings) |
