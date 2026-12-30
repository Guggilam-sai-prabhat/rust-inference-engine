# Runtime Milestone 5D.4 — Cross-Architecture Discovery & Model Selection (Phase 5D.4.1)

**Date:** 2026-12-29  
**Objective:** Select at least one additional trained **dense** architecture family and at least one additional trained **sparse MoE** architecture family using real, publicly accessible, permissively licensed checkpoints that maximize architectural generalization per unit of bounded engineering scope and fit within host hardware constraints (7.84 GiB RAM, `C:` NVMe 6.6 GiB free, `D:` HDD 639 GiB free).

---

## 1. Candidate Evaluation Matrix

All candidates below were audited directly against their official Hugging Face `config.json`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, Safetensors headers/shard indices, official GGUF v3 headers (via range requests), Hugging Face `transformers` (`v4.47.1`) modeling code, and pinned `llama.cpp` (`e75ee11024befa163cbc0398f9e697e4b32c5f2c`) exporter and graph implementations.

| Candidate Checkpoint | Dense / MoE | Parameter Count (Total / Active) | License & Access | Source Artifact Sizes | Required New Features | Hardware Feasibility (7.84 GiB RAM Host) | Selected |
|---|---|---|---|---|---|---|---|
| **`Qwen/Qwen2.5-0.5B-Instruct`** (`7ae55760`) + official **`Qwen/Qwen2.5-0.5B-Instruct-GGUF`** (`9217f5db`) | **Dense** (`qwen2`, 24L, 14Q/2KV GQA, d=64, H=896, I=4864, V=151,936, ctx=32,768) | **0.49B / 0.49B** | Apache-2.0, ungated | BF16 ST: **988 MB**; Official Q8_0 GGUF: **676 MB**; Official Q4_K_M GGUF: **491 MB** | **Small reusable extensions**: Q/K/V projection biases (`o_proj` bias-free), pure-Rust Unicode NFC normalizer, padded vocab (`151,665 <= 151,936`), GGTK `pre="qwen2"`, superset `generation_config` EOS. Zero attention/RoPE redesign (`use_sliding_window=false`, split-half NEOX RoPE). | **Excellent**: Fits **100% resident** in BF16, Q8_0, and Q4_K_M! `24 KiB/tok` FP32 KV enables **8,192 & 16,384 token long-context** natively! | **YES (Selected Dense)** |
| `Qwen/Qwen2.5-1.5B-Instruct` (`989aa798`) | Dense (`qwen2`) | 1.54B / 1.54B | Apache-2.0, ungated | BF16 ST: 3.09 GB | Identical to Qwen2.5-0.5B | Tighter RAM (3.09 GB BF16 cannot run resident alongside OS); 0.5B validates identical `qwen2` architecture with full resident + 16k-context coverage | No (0.5B strictly superior for host feasibility) |
| `mistralai/Mistral-7B-Instruct-v0.3` (`c170c708`) | Dense (`mistral`, 32L, 32Q/8KV, H=4096) | 7.25B / 7.25B | Apache-2.0, ungated | BF16 ST: 14.5 GB (sharded) | **Material new subsystem**: SentencePiece `Metaspace` + `ByteFallback` + `Strip` tokenizer (new tokenizer family outside ByteLevel BPE); v0.3 has `sliding_window=null`, so architecture is nearly identical to Llama while requiring 14.5 GB storage and a new tokenizer engine | Poor on 7.84 GiB RAM host (streaming-only, slow HDD I/O, no dense architecture delta over Llama) | No (deferred: SentencePiece tokenizer milestone) |
| **`allenai/OLMoE-1B-7B-0125-Instruct`** (`b89a7c4b`) + official **`allenai/OLMoE-1B-7B-0125-Instruct-GGUF`** (`2ac1d273`) | **Sparse MoE** (`olmoe`, 16L, 16Q/16KV MHA, d=128, H=2048, **64 experts**, **top-8**, I_e=1024, `norm_topk_prob=false`, V=50,304, ctx=4,096) | **6.92B / 1.30B** | Apache-2.0, ungated | Official Q4_K_M GGUF: **4.21 GB**; Official Q8_0 GGUF: **7.36 GB**; BF16 ST: **13.84 GB** | **Small reusable extensions**: Full-projection Q/K RMSNorm (`[q_width]`/`[kv_width]` before reshape, distinct from Dhir per-head `[d]`), real-model qualification of `normalize_topk_weights=false` & 64E/top-8 topology, pure-Rust NFC normalizer + padded vocab (`50,281 <= 50,304`, shared with Qwen2.5!), GGTK `pre="olmo"` (GPT-2 regex). Zero new routing/attention/shared-expert subsystems! | **Good**: Official Q4_K_M (`4.21 GB`) converts cleanly into `3,219` canonical RIF owners and runs cleanly via bounded streaming & `ExpertAware` hybrid residency (`256 MiB–2 GiB`) on 7.84 GiB RAM host (same feasibility class as Dhir-5B Q4_K_M). | **YES (Selected Sparse MoE)** |
| `ibm-granite/granite-3.1-1b-a400m-instruct` (`0da7a48b`) | Sparse MoE (`granitemoe`, 24L, 32E, top-8) | 1.3B / 0.4B | Apache-2.0, ungated | BF16 ST: 2.67 GB; community Q4_K_M: 822 MB | **Material architecture-specific extensions**: 4 custom residual/embedding/attention/logit multipliers (`embedding_multiplier=12.0`, `residual_multiplier=0.22`, `attention_multiplier=0.015625`, `logits_scaling=6.0`), fused 3D `input_linear [32, 1024, 1024]` (`gate+up` interleaved/fused in Safetensors), top-k-before-softmax routing; no first-party GGUF | Good RAM size, but introduces 4 Granite-only scalar scaling multipliers and fused gate+up Safetensors tensors rather than validating standard MoE abstractions | No (deferred: custom scaling multipliers + fused 3D Safetensors) |
| `Qwen/Qwen1.5-MoE-A2.7B-Chat` (`ec052fda`) | Sparse MoE (`qwen2_moe`, 24L, 60E, top-4 + gated shared expert) | 14.3B / 2.7B | Qwen Research License (non-Apache) | BF16 ST: 28.6 GB (sharded) | Always-active shared expert + sigmoid shared-expert gate + Q/K/V biases + `norm_topk_prob=false` | Poor on 7.84 GiB host (28.6 GB BF16, ~9 GB Q4_K_M; HDD-bound, non-Apache license) | No (deferred to shared-expert MoE milestone) |
| `deepseek-ai/deepseek-moe-16b-chat` (`eefd8ac7`) | Sparse MoE (`deepseek`, 28L: 1 dense + 27 MoE, 64E, top-6 + 2 shared experts) | 16.4B / 2.8B | DeepSeek Model License | BF16 ST: 32.8 GB (sharded) | Mixed dense+MoE layer schedule (`first_k_dense_replace=1`) + 2 shared experts + custom `auto_map` | Poor on 7.84 GiB host (32.8 GB BF16, ~10 GB Q4_K_M; HDD-bound) | No (deferred to mixed-layer + shared-expert milestone) |
| `mistralai/Mixtral-8x7B-Instruct-v0.1` (`602298b3`) | Sparse MoE (`mixtral`, 32L, 8E, top-2) | 46.7B / 12.9B | Apache-2.0, ungated | BF16 ST: 93.4 GB | SentencePiece `Metaspace` tokenizer + massive checkpoint | Infeasible on 7.84 GiB host / 6.6 GiB NVMe | No (hardware-infeasible + SentencePiece) |

---

## 2. Feature Decomposition for Selected Profiles

### A. Already Supported Features Reused Directly
- RIF 1.1 container framing, exact CRC32C validation, canonical dense + 10 block encodings, alias resolution, staged readback, atomic no-clobber publication.
- Hardware-neutral `Backend` trait (`linear`, `linear_grouped` with optional dense `bias`, `rms_norm`, `rope_split_half`, `causal_gqa`, `cached_causal_gqa`, `swiglu`, `zeros`, `gather_rows`, `scatter_add_weighted_rows`).
- `CpuBackend` dense (`F32`/`F16`/`BF16`) and packed (`Q4_0`..`Q6_K`) scalar & AVX2/FMA/F16C kernels, persistent worker pool, head-major KV cache, tiled online softmax attention (`BC = 32`), and `CpuBufferPool`.
- `WeightResidencyManager` (`Resident`, `Streaming`, `Hybrid::StablePinned`, `Hybrid::Lru`, `Hybrid::ExpertAware`, range embedding lookup, 64-row-aligned tiled vocab projection, known-only prefetch, atomic KV rollback).
- `MoeConfig`, `RoutingConfig` (including `normalize_topk_weights: bool`, already supporting `false`!), `compute_routing_plan`, lossless rank-3 GGUF stacked expert slicing (`Transform::ExpertSlice` + `verify_stacked_coverage`).
- Native ByteLevel BPE engine (`SplitRegex`, `ByteLevel`, `AhoCorasick` added tokens, UTF-8 streaming decoder, MiniJinja chat template engine).

### B. Small Reusable Extensions Implemented in Runtime 5D.4
1. **Attention Q/K/V projection biases (`AttentionBiasMode::{None, QkvOnly}`)**:
   - Required by `org.rif.qwen2` rev 1 (`q_proj.bias`, `k_proj.bias`, `v_proj.bias`; `o_proj` bias-free).
   - Reuses existing `Backend::linear` / `Backend::linear_grouped` `Option<&Self::Weight>` dense bias path (`WeightOp::LinearBias`), keeping bias-free profiles (`Llama`, `Dhir`, `DhirMoe`, `Olmoe`) completely unaffected.
   - Validated identically in `DecoderConfig`, `DecoderPreflight`, `ExecutionPlan` (resident, streaming, operator-group fallback), Safetensors (`qwen2`), and GGUF (`qwen2`).
2. **Full-projection Q/K RMSNorm before head reshape (`QkNormKind::FullProjectionRmsBeforeRope`)**:
   - Required by `org.rif.olmoe` rev 1 (`q_norm` shape `[query_width]`, `k_norm` shape `[kv_width]`, applied to `[seq_len, query_width]` / `[seq_len, kv_width]` BEFORE reshaping into heads and applying split-half RoPE).
   - Reuses existing `Backend::rms_norm` (both scalar and AVX2) while staying strictly distinct from Dhir's `PerHeadRmsBeforeRope` (`[head_dim]`).
3. **Pure-Rust Unicode `NFC` normalizer & padded vocabulary support in `engine-tokenizer`**:
   - Required jointly by BOTH `Qwen2.5-0.5B-Instruct` and `OLMoE-1B-7B-0125-Instruct`.
   - Zero external crate dependencies (`#![forbid(unsafe_code)]`, `Cargo.lock` unchanged); validated against `tokenizers==0.21.4` across Unicode combining characters, Indic scripts, Hangul, Latin accents, emoji, and the full multilingual corpus.
   - Allows contiguous dense tokenizer vocabularies `0..tokenizer_vocab_size <= model_vocab_size` (rejecting holes and out-of-range IDs) and supports `GGTK` `pre = "qwen2"` and `"olmo"`.
4. **Explicit profile capability matrix (`ArchitectureCapabilities`)**:
   - Centralizes per-profile feature admission rules (dense vs MoE, Q/K norm kind, attention bias mode, routing modes, shared experts = unsupported, mixed layers = unsupported, sliding window = unsupported) so every unsupported feature fails closed with clear diagnostics.

### C. Material Features Explicitly Deferred (Not Required by Selected Checkpoints)
Per Sections 12, 13, and 43:
- **Shared experts & shared-expert gating** (e.g., Qwen1.5-MoE, DeepSeek-MoE): Not required by `OLMoE-1B-7B`; kept explicitly unsupported and rejected at conversion & preflight.
- **Mixed dense + MoE layer schedules** (e.g., DeepSeek `first_k_dense_replace`): Not required by `OLMoE-1B-7B`; kept explicitly unsupported and rejected at conversion & preflight.
- **Sliding-window attention** (`use_sliding_window = true`): `Qwen2.5-0.5B-Instruct` explicitly sets `use_sliding_window = false`; kept explicitly rejected if enabled.
- **SentencePiece / Metaspace tokenizers** (e.g., Mistral / Mixtral): Deferred to a dedicated tokenizer milestone.
- **Sigmoid / top-k-before-softmax / biased routers & Granite scaling multipliers**: Kept explicitly unsupported and rejected until a dedicated checkpoint requires them.

---

## 3. Pinned Revisions for Qualification

| Role | Checkpoint | Pinned Revision | Formats to Qualify |
|---|---|---|---|
| Selected Dense | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | Safetensors BF16 (`988.1 MB`) |
| Selected Dense (GGUF) | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` | `9217f5db79a29953eb74d5343926648285ec7e67` | Official GGUF `Q8_0` (`675.7 MB`) & `Q4_K_M` (`491.4 MB`) |
| Selected Sparse MoE (GGUF) | `allenai/OLMoE-1B-7B-0125-Instruct-GGUF` | `2ac1d27317927518c9ef7bd99f91f3f1e4ee288d` | Official GGUF `Q4_K_M` (`4,213.5 MB`) (and `Q8_0` if disk/time permits) |
| Selected Sparse MoE (HF) | `allenai/OLMoE-1B-7B-0125-Instruct` | `b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e` | Official HF config/tokenizer assets + Safetensors adapter qualified on exact OLMoE schema (and full BF16 checkpoint conversion if download/HDD budget permits) |
