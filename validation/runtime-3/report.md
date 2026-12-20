# Runtime 3: Native KV Cache, Prompt Prefill & Incremental Decoding — Qualification & Benchmark Report

## Scope & Architecture

Runtime Milestone 3 eliminates repeated full-sequence prefix recomputation during autoregressive decoding by introducing a hardware-neutral per-sequence KV cache interface, a native CPU FP32 cache implementation, prompt prefill, incremental single-token decoding, and cached autoregressive generation while preserving the Milestone 2 uncached path as an independent regression reference.

| Crate | Responsibility | Safety |
|---|---|---|
| `engine-kvcache` (`kvcache/`) | Hardware-neutral `KvCacheSpec`, `KvCacheConfig`, `SequenceId`, `KvCacheMemoryStats`, `KvCacheError`, checked memory sizing & bounded growth planning, and the `KvCache` per-sequence state trait. Zero backend- or format-specific dependencies. | `#![forbid(unsafe_code)]` |
| `engine-backend` (`backend/`) | Extended `ExecutionCapabilities` (`max_kv_cache_bytes`), `BackendError::KvCache`, and `Backend` with associated `type KvCache: KvCache` plus `create_kv_cache`, `reserve_kv_cache`, `cached_causal_gqa`, `commit_kv_cache`, and `rollback_kv_cache`. | `#![forbid(unsafe_code)]` |
| `engine-backend-cpu` (`backend-cpu/`) | Native `CpuKvCache` owning independent per-layer FP32 key and value buffers sized strictly by `kv_heads` (not `query_heads`), using private token-major layout `[capacity_tokens, kv_heads, head_dim]`, bounded chunk/geometric growth via fallible `try_reserve_exact`, and atomic rollback/commit across layers. | `#![forbid(unsafe_code)]` |
| `engine-models` (`models/`) | Added `DecoderModel::{kv_cache_spec, create_kv_cache, prefill, decode_token, decode_token_at}`, preserving Dhir per-head Q/K RMSNorm before RoPE and applying split-half RoPE to keys before caching. Updated `generate` / `generate_streaming` to run one prefill followed by incremental decode by default (`GenerationExecutionMode::Cached`), exposed `GenerationExecutionMode::UncachedReference`, and added `generate_streaming_with_cache` for explicit cache reuse. | `#![forbid(unsafe_code)]` |
| `engine-cli` (`cli/`) | `engine generate` defaults to cached execution, adds `--uncached` and `--max-kv-cache-bytes <N>`, and emits mode, KV cache occupancy/budget, prefill latency/throughput, TTFT, and incremental decode latency/throughput diagnostics to stderr. | `#![forbid(unsafe_code)]` |
| `engine-conformance` (`conformance/`) | Milestone 3 conformance suite (`tests/runtime_kvcache.rs`) and real-model parity/context-scaling harness (`examples/bench_kvcache.rs`). | `#![forbid(unsafe_code)]` |

RIF 1.1 framing, dense CPU weight storage (no FP32 weight expansion, tied-weight sharing), tokenizer/chat template semantics, and sampling order remain unchanged. Quantized kernels, SIMD optimization, Vulkan kernels, and continuous request scheduling remain intentionally out of scope.

## Key Design Properties & Invariants

1. **Hardware-neutral separation**: Model execution (`engine-models`) never accesses CPU buffer layouts. Mutable per-sequence KV cache state (`&mut B::KvCache`) is completely separated from immutable model weights (`&DecoderModel<B>`), enabling independent sequence caches (`SequenceId`) and preparing the interface for future concurrent requests.
2. **GQA-aware sizing**: Cache storage is sized strictly from `kv_heads * head_dim` (not `query_heads`). For SmolLM2-135M (`30` layers, `9` query heads, `3` KV heads, `head_dim = 64`), FP32 KV storage is `30 * 2 * 3 * 64 * 4 = 46,080` bytes/token (3× smaller than sizing by query heads).
3. **Architecture & RoPE ordering**:
   - **Dhir (`org.rif.dhir` rev 1)**: Per-head `query_norm` and `key_norm` RMSNorm are applied *before* split-half RoPE, matching the uncached reference order.
   - **RoPE before caching**: Split-half RoPE is applied to both `Q` and `K` at the exact absolute position `start_pos` *before* `K` is stored in the layer cache.
4. **Memory budgeting, bounded growth & zero-copy decode steps**:
   - All byte counts, element counts, and buffer offsets use checked arithmetic (`KvCacheSpec::{kv_width, bytes_per_token, required_bytes, plan_growth_capacity}`).
   - Memory budgets (`min(config.max_memory_bytes, backend.max_kv_cache_bytes)`) and context limits (`min(max_position_embeddings, backend.max_context_len, user_max_context)`) are validated *before* allocation and *before* every growth/write.
   - Within allocated capacity, incremental decode appends directly into `[start_pos * kv_width .. (start_pos + 1) * kv_width]` with zero whole-cache copies. When dynamic growth is needed, capacity grows in bounded geometric/chunk increments clamped to `min(max_seq_len, budget_tokens)`.
   - `reset()` and `reset_for_sequence(SequenceId)` zero valid lengths across all layers while retaining allocated buffers for reuse.
5. **Transactional rollback on failure**:
   - Before any layer mutates cache state, `DecoderModel` validates token bounds, cache compatibility, position alignment, context limits, and memory budgets, and reserves backing storage uniformly across all layers.
   - If any layer or final projection fails mid-step, `rollback_kv_cache` restores every layer's length to the last committed `seq_len` so layer lengths can never diverge.

## Conformance Verification

### 1. Deterministic Fixture Conformance (`conformance/tests/runtime_kvcache.rs`)

- **Llama (`org.rif.llama` rev 1 & rev 2) and Dhir (`org.rif.dhir` rev 1)**: Verified step-by-step cached vs uncached logits (`max_abs_err <= 1e-6`, observed `0.0`) and exact greedy argmax parity across prefill + 12 incremental decode steps on 3-layer GQA (`6` query heads / `2` KV heads, mixed `F32`/`F16`/`BF16`, tied and untied).
- **RoPE-before-cache verification**: Confirmed cached layer-0 keys for repeated identical token IDs at distinct positions (`pos = 1` vs `pos = 3`) differ due to absolute RoPE rotation.
- **Long prompt & repeated incremental decoding**: 64-token prompt prefill + 48 incremental decode steps (112 total tokens) starting from 8-token initial capacity with 16-token growth chunks confirmed only 1 growth boundary crossing (`64 -> 128`) during all 48 decode steps with exact parity at every checkpoint.
- **Generation pipeline parity**: Verified identical prompt tokens, generated tokens, decoded text, streamed UTF-8 chunks, and stop reasons between `GenerationExecutionMode::Cached` and `GenerationExecutionMode::UncachedReference` across raw greedy, ChatML/Dhir chat templates, seeded sampling (`temperature`, `top_k`, `top_p`, `repetition_penalty`), EOS/multi-EOS, stop-sequence filtering, and context limits.
- **Independent sequence caches & reset isolation**: Interleaved `decode_token` calls across two independent `KvCache` instances (`SequenceId(10)` and `SequenceId(20)`) on one immutable `&DecoderModel`, then reset one cache (`SequenceId(30)`) while continuing to decode the other with exact parity and zero cross-sequence contamination.
- **Explicit rejections & atomic rollback**: Verified explicit rejection of context overflow, memory budget overflow, non-empty prefill, mismatched decode positions, out-of-bounds tokens, and model/cache geometry mismatches; verified with a fault-injecting `FailingLayerBackend` that a mid-step layer-2 failure rolls back all 3 layers atomically and allows clean retry with exact uncached parity.

### 2. Real-Model Step-by-Step Logit Parity (`bench_kvcache parity`)

Measured on Windows x64 MSVC release build (`target/rif-msvc/release/examples/bench_kvcache.exe`) comparing cached `prefill` + `decode_token` against uncached `forward_last_logits` on the identical growing prefix at every step:

| Model (RIF 1.1) | Profile | Prompt (tokens) | Steps Checked | Max Abs Logit Error (all steps) | Top-1 / Top-5 Match (all steps) | KV Utilized / Allocated | Generated Text |
|---|---|---|---:|---:|---|---:|---|
| SmolLM2-135M (`target/rif-2c6/smol.rif`, BF16) | `LlamaV1` (`30L, 9Q/3KV, d=64`) | `"Gravity is a fundamental force that"` (7) | 12 (1 prefill + 11 decode) | **`0.000000e0`** | **12/12 exact** | 829,440 B / 875,520 B (18 tok) | `" holds the universe together. It is the force that holds the"` |
| SmolLM2-135M-Instruct (`target/rif-gguf-measure/f16-smoke.rif`, F16 GGUF) | `LlamaV2` (`30L, 9Q/3KV, d=64`) | `"Explain gravity in one sentence."` (6) | 8 (1 prefill + 7 decode) | **`0.000000e0`** | **8/8 exact** | 599,040 B / 645,120 B (13 tok) | `"\nassistant\nThe gravitational"` |

Because `CpuReferenceBackend` executes the same scalar FP32 inner products, RMSNorm, split-half RoPE, and causal softmax in identical accumulation order for both paths, cached execution achieves **exact bit-for-bit (`0.0`) logit parity** with the uncached reference at every generation step.

## Performance Qualification (Cached vs Uncached)

All benchmarks were measured on the same machine, same models, same prompts, same generation lengths, and same Windows x64 MSVC `--release` binaries:
- **Hardware**: Intel Core i5-10300H (4 cores / 8 threads @ 2.50 GHz), 7.84 GiB physical RAM, Windows x64.
- **Peak working set**: Measured externally per isolated process via `validation/rif-conversion/measure_windows.py` (`GetProcessMemoryInfo::PeakWorkingSetSize`).

### 1. End-to-End CLI Generation (`engine.exe generate`)

| Workload (Model, Mode, Sampling, Prompt → Gen) | Exec Mode | Load (s) | Prepare (s) | Prefill (s / tok/s) | TTFT (s) | Decode (ms/tok / tok/s) | Generate (s) | Overall Gen (tok/s) | Speedup (Gen) | KV Utilized / Allocated | Peak Working Set |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M BF16, Raw Greedy (7 → 16) | **Cached** | 1.1200 | 0.2906 | 1.0859 (6.45) | 1.0860 | 176.56 (5.66) | **3.7373** | **4.28** | **8.76×** | 0.97 MiB / 0.97 MiB (22/22) | 270.83 MiB (283,983,872 B) |
| SmolLM2-135M BF16, Raw Greedy (7 → 16) | Uncached | 2.6540 | 0.3155 | — | 1.1476 | 2,105.63* (0.47*) | 32.7320 | 0.49 | 1.00× | 0 B | 270.82 MiB (283,971,584 B) |
| SmolLM2-135M BF16, Raw Seeded `T=0.7,k=40,p=0.9,rp=1.1,seed=42` (6 → 16) | **Cached** | 2.0746 | 0.4054 | 0.9685 (6.20) | 0.9722 | 178.62 (5.60) | **3.7084** | **4.31** | **8.21×** | 0.92 MiB / 0.92 MiB (21/21) | 272.09 MiB (285,306,880 B) |
| SmolLM2-135M BF16, Raw Seeded `seed=42` (6 → 16) | Uncached | 2.4149 | 0.3821 | — | 1.0260 | 1,960.53* (0.51*) | 30.4340 | 0.53 | 1.00× | 0 B | 272.27 MiB (285,499,392 B) |
| SmolLM2-135M-Instruct F16 GGUF, ChatML Greedy (36 → 20) | **Cached** | 2.8390 | 0.2566 | 7.5666 (4.76) | 7.5667 | 261.84 (3.82) | **12.5452** | **1.59** | **15.13×** | 2.42 MiB / 2.42 MiB (55/55) | 273.00 MiB (286,265,344 B) |
| SmolLM2-135M-Instruct F16 GGUF, ChatML Greedy (36 → 20) | Uncached | 2.3948 | 0.2292 | — | 7.8074 | 9,580.35* (0.10*) | 189.8341 | 0.11 | 1.00× | 0 B | 271.40 MiB (284,581,888 B) |

\* For uncached runs, effective per-decode-step latency is derived as `(generate_s - first_token_s) / (generated_tokens - 1)`. Cached and uncached produced **identical output text** on all three workloads.

### 2. Performance Across Context Lengths (`bench_kvcache context`, SmolLM2-135M BF16)

| Prompt → Gen Tokens | Mode | Load (s) | Prepare (s) | Prefill (s / tok/s) | TTFT (s) | Decode Latency (ms/tok) | Generate (s) | Overall Gen (tok/s) | Gen Speedup | Decode Step Speedup | KV Utilized / Allocated (seq/cap) | Peak Working Set |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 → 16 (15 decodes) | **Cached** | 3.0875 | 2.1986 | 1.5244 (5.25) | 1.5246 | **180.73** | **4.2375** | **3.78** | **8.17×** | **12.32×** | 1.01 / 1.01 MiB (23/23) | 270.83 MiB |
| 8 → 16 (15 decodes) | Uncached | 1.3765 | 1.4597 | — | 1.2355 | 2,227.04* | 34.6411 | 0.46 | 1.00× | 1.00× | 0 B | 270.82 MiB |
| 32 → 16 (15 decodes) | **Cached** | 1.0546 | 0.3590 | 4.4973 (7.12) | 4.4974 | **176.46** | **7.1462** | **2.24** | **12.15×** | **31.12×** | 2.07 / 2.07 MiB (47/47) | 272.40 MiB |
| 32 → 16 (15 decodes) | Uncached | 1.0347 | 0.2662 | — | 4.4581 | 5,491.07* | 86.8242 | 0.18 | 1.00× | 1.00× | 0 B | 271.34 MiB |
| 64 → 16 (15 decodes) | **Cached** | 1.0153 | 0.2672 | 8.8369 (7.24) | 8.8370 | **177.31** | **11.4985** | **1.39** | **13.57×** | **55.30×** | 3.47 / 3.47 MiB (79/79) | 275.60 MiB |
| 64 → 16 (15 decodes) | Uncached | 1.9068 | 0.4038 | — | 9.0224 | 9,804.38* | 156.0881 | 0.10 | 1.00× | 1.00× | 0 B | 273.38 MiB |
| 128 → 8 (7 decodes) | **Cached** | 2.7524 | 0.2486 | 16.5290 (7.74) | 16.5291 | **168.47** | **17.7092** | **0.45** | **7.91×** | **104.87×** | 5.93 / 5.93 MiB (135/135) | 280.68 MiB |
| 128 → 8 (7 decodes) | Uncached | 0.9324 | 0.9536 | — | 16.4854 | 17,668.23* | 140.1630 | 0.06 | 1.00× | 1.00× | 0 B | 274.99 MiB |
| 256 → 16 (15 decodes) | **Cached** | 2.6415 | 0.2699 | 35.9381 (7.12) | 35.9382 | **185.46** | **38.7222** | **0.41** | — | — | 11.91 / 22.50 MiB (271/512) | 292.14 MiB |
| 512 → 16 (15 decodes) | **Cached** | 3.0249 | 0.4133 | 72.4971 (7.06) | 72.4972 | **190.64** | **75.3587** | **0.21** | — | — | 23.16 / 45.00 MiB (527/1024) | 315.54 MiB |

Generated token IDs matched **100% identically** between cached and uncached runs at every comparable context length (`8`, `32`, `64`, `128`).

### Key Observations

- **Near-constant incremental decode latency across 64× context growth**: Cached single-token decode stays between **168–191 ms/token** from 8 prompt tokens all the way to 512 prompt tokens, because linear projections (`Q`, `K`, `V`, `O`, `gate`, `up`, `down`, `lm_head`) execute on a single `[1, hidden]` row while only the lightweight cached GQA dot products grow linearly with context length.
- **Quadratic elimination**: Uncached decode latency grows linearly with total sequence length (from `2,227 ms/tok` at `prompt_len=8` to `17,668 ms/tok` at `prompt_len=128`), making cached incremental decode **12.3× faster at 8 tokens**, **31.1× faster at 32 tokens**, **55.3× faster at 64 tokens**, and **104.9× faster at 128 tokens**.
- **Bounded memory overhead**: Peak working set increases strictly in line with allocated KV cache bytes (+0.01 MiB at 23 tokens, +5.69 MiB at 135 tokens, +44.7 MiB at 527 tokens with 1024-token chunk capacity), with zero FP32 weight expansion.

## Dhir-2B Resource Qualification

Inspected directly from `target/rif-2c6/dhir.rif` (`4,067,196,523` bytes, `org.rif.dhir` revision 1):
- **Geometry**: `28` layers, `hidden_size = 2048`, `intermediate_size = 8192`, `16` query heads, `8` KV heads (2:1 GQA), `head_dim = 128`, `vocab_size = 131,072`, `max_position_embeddings = 16,384`, `qk_norm = per_head_rms_before_rope`, `rope_theta = 1,000,000.0`, tied embeddings.
- **Unique weight payload**: `4,060,334,080` bytes (**3.78 GiB** raw BF16).
- **FP32 KV cache footprint** (using `kv_heads = 8`, 2× smaller than query heads):
  - `28 * 2 * 8 * 128 * 4 = 229,376` bytes/token (**224 KiB/token**).
  - `128` tokens → **28.00 MiB**; `2,048` tokens → **448.00 MiB**; full `16,384` context → **3.50 GiB**.
- **Host hardware limitation**: The test host has **7.84 GiB total physical RAM** with **0.75–2.0 GiB free physical RAM** during execution, which is insufficient to load Dhir-2B's 3.78 GiB BF16 weights alongside the OS, tokenizer, and KV cache without severe disk paging. Real Dhir-2B execution therefore requires a machine with **>= 8 GiB free RAM (16 GiB+ total RAM recommended)**. Dhir-2B architecture execution semantics (per-head Q/K RMSNorm before split-half RoPE, GQA, tied weights, multi-layer KV cache, and rollback) are fully verified on synthetic `org.rif.dhir` revision 1 fixtures in `conformance/tests/runtime_kvcache.rs`.

## Cross-Platform Workspace Validation

| Check | Windows x64 MSVC (`rustc 1.100.1`) | Debian x64 WSL (`rustc 1.100.1`) |
|---|---|---|
| `cargo test --offline --locked --workspace --all-targets` | **104 passed**, 0 failed | **105 passed**, 0 failed (includes Unix symlink confinement test) |
| `cargo fmt --all -- --check` | Passed | Passed |
| `cargo clippy --offline --locked --workspace --all-targets -- -D warnings` | Passed (0 warnings) | Passed (0 warnings) |
