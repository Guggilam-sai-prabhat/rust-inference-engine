# Model Architecture Compatibility Matrix

This engine is a general-purpose, hardware-neutral native Rust LLM inference engine built around **RIF 1.1** (`docs/RIF_FORMAT_SPEC_v1.1.md`). Every architecture profile is admitted fail-closed through `engine_format::Profile` and `ProfileCapabilities` (`engine-format/src/runtime.rs`) so unsupported configurations, tensor roles, encodings, or tokenizer behaviors are rejected explicitly rather than silently reinterpreted as Llama.

See [Adding and Qualifying a New Model Architecture](ADDING_MODEL_ARCHITECTURES.md) for the contributor workflow to add a new profile.

---

## 1. Supported Architecture Profiles & Capability Matrix

| Profile | RIF `(architecture, rev)` | FFN Topology | Attention Biases | Q/K RMSNorm | RoPE Layout & Scaling | Routing Semantics | Padded Vocab Allowed | Safetensors Import | GGUF v3 Import | Real-Model Qualification |
|---|---|---|---|---|---|---|---|---|---|---|
| **`LlamaV1`** | `("org.rif.llama", 1)` | Dense SwiGLU | Optional (`attention.bias`) | None | Split-half; default + preserved HF scaling metadata | N/A | No (exact coverage) | Yes | No (uses rev 2) | `SmolLM2-135M` F16 |
| **`LlamaV2`** | `("org.rif.llama", 2)` | Dense SwiGLU | None | None | Split-half; unscaled full-width (Q/K un-interleaved from GGUF) | N/A | No (exact coverage) | No (uses rev 1) | Yes | `SmolLM2-135M` Q8_0 / Q4_K_M / Q6_K; `SmolLM2-1.7B` Q4_K_M |
| **`DhirV1`** | `("org.rif.dhir", 1)` | Dense SwiGLU | None (ST optional rejected if mismatch) | Per-head `[head_dim]` before RoPE | Split-half; default unscaled | N/A | No (exact coverage) | Yes | Yes (`dhir`, split-half identity) | `Dhir-2B` BF16 / Q8_0 / Q4_K_M |
| **`Qwen2V1`** | `("org.rif.qwen2", 1)` | Dense SwiGLU | Required Q/K/V biases (`AttentionBiasMode::QkvOnly`), bias-free O & MLP | None | Split-half; default unscaled | N/A | Yes (`vocab_size >= active_tokens`) | Yes (`qwen2` / `Qwen2ForCausalLM`) | Yes (`qwen2`, split-half identity) | `Qwen2.5-0.5B-Instruct` BF16 / Q8_0 / Q4_K_M |
| **`DhirMoeV1`** | `("org.rif.dhir_moe", 1)` | Sparse MoE SwiGLU (`all_layers`) | None | Per-head `[head_dim]` before RoPE | Split-half; default unscaled | Softmax → Top-k (`normalize_topk_weights = true`, `bias = false`) | No (exact coverage) | Yes (`dhir_moe` / `DhirMoeForCausalLM`) | Yes (`dhirmoe`, stacked `[E, rows, cols]` lossless slice) | `Dhir-5B-A1.7B` BF16 / Q8_0 / Q4_K_M (`E=12, k=2`) |
| **`OlmoeV1`** | `("org.rif.olmoe", 1)` | Sparse MoE SwiGLU (`all_layers`) | None | Full-projection `[q_width]` / `[kv_width]` before head reshape & RoPE | Split-half; default unscaled | Softmax → Top-k (`normalize_topk_weights = false` or `true` per config, `bias = false`) | Yes (`vocab_size >= active_tokens`) | Yes (`olmoe` / `OlmoeForCausalLM`) | Yes (`olmoe`, stacked `[E, rows, cols]` lossless slice) | `OLMoE-1B-7B-0125-Instruct` Q4_K_M (`E=64, k=8`, unnormalized) |

> **Scope discipline:** Qualifying a single configuration revision (e.g., `org.rif.qwen2` rev 1 or `org.rif.olmoe` rev 1) does not imply support for every historical or future variant in that model family. Configurations that enable unsupported features fail closed at conversion and runtime preflight.

---

## 2. Canonical Tensor Roles

All profiles share canonical RIF 1.1 naming (`h = hidden_size`, `q = query_heads * head_dim`, `k = kv_heads * head_dim`, `i = intermediate_size`, `ie = expert_intermediate_size`, `v = vocab_size`):

| Role | Shape | WeightOp | Profiles |
|---|---|---|---|
| `token_embedding.weight` | `[v, h]` | `EmbeddingLookup` | All |
| `output_norm.weight` | `[h]` | `RmsNorm` (raw dense only) | All |
| `output.weight` | `[v, h]` (or alias of `token_embedding.weight`) | `LinearProjection` | All |
| `layers.L.attention_norm.weight` | `[h]` | `RmsNorm` | All |
| `layers.L.ffn_norm.weight` | `[h]` | `RmsNorm` | All |
| `layers.L.attention.{query,key,value}.weight` | `[q, h]`, `[k, h]`, `[k, h]` | `LinearProjection` | All |
| `layers.L.attention.{query,key,value}.bias` | `[q]`, `[k]`, `[k]` | `LinearBias` (raw dense only) | `Qwen2V1` (required); `LlamaV1`/`DhirV1` when configured |
| `layers.L.attention.output.weight` | `[h, q]` | `LinearProjection` | All |
| `layers.L.attention.{query,key}_norm.weight` | `[head_dim]` or `[q]`/`[k]` | `RmsNorm` | `DhirV1`, `DhirMoeV1` (`[head_dim]`); `OlmoeV1` (`[q]`/`[k]`) |
| `layers.L.ffn.{gate,up,down}.weight` | `[i, h]`, `[i, h]`, `[h, i]` | `LinearProjection` | Dense profiles (`LlamaV1/V2`, `DhirV1`, `Qwen2V1`) |
| `layers.L.moe.router.weight` | `[E, h]` | `LinearProjection` | MoE profiles (`DhirMoeV1`, `OlmoeV1`) |
| `layers.L.moe.experts.E.{gate,up,down}.weight` | `[ie, h]`, `[ie, h]`, `[h, ie]` | `LinearProjection` | MoE profiles (`DhirMoeV1`, `OlmoeV1`) |

---

## 3. Storage Encodings, Residency Modes & Tokenizer Compatibility

### 3.1 Dense and Packed Tensor Encodings

- **Dense raw encodings (`F32`, `F16`, `BF16`)**: Supported across norms, biases, embeddings, linear projections, routers, and experts.
- **Packed block encodings (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`)**: Supported natively in-place (`transformed_weight_bytes == 0`) for embeddings, dense projections, MoE routers, and MoE experts in both scalar reference and optimized CPU execution. Rejected explicitly for `RmsNorm` and `LinearBias` roles.
- **SIMD acceleration status (pre-Runtime 5E)**:
  - `ExactFp32Simd` AVX2+FMA(+F16C) kernels: `F32`, `F16`, `BF16`, `Q8_0`, `Q5_0`, `Q4_K`, `Q6_K`.
  - Exact `#![forbid(unsafe_code)]` scalar fallback (with conflict-free `A_pack` blocked `matmul`): `Q4_0`, `Q4_1`, `Q5_1`, `Q2_K`, `Q3_K`, `Q5_K`.

### 3.2 Tokenizer Compatibility (`engine-tokenizer`)

- **`HFAS` v1 (`tokenizer.json` + `tokenizer_config.json` + optional `chat_template.jinja` / `generation_config.json`)**:
  - ByteLevel BPE with `Sequence`/`Digits`/`ByteLevel`/`Split` pre-tokenizers (including `Qwen2` regex), pure-Rust `#![forbid(unsafe_code)]` Unicode 15.0 `NFC` normalizer (`tokenizer/src/nfc.rs`), `ByteLevel`/`TemplateProcessing` post-processors, `ByteLevel` decoder, UTF-8 streaming decoder, and fuel-bounded Jinja2 chat templates.
  - Profile-gated padded embedding vocabularies (`allows_padded_vocab = true` on `Qwen2V1` and `OlmoeV1`, strict exact coverage on `LlamaV1`/`LlamaV2`/`DhirV1`/`DhirMoeV1`).
- **`GGTK` v1 (GGUF `tokenizer.ggml.model = "gpt2"`)**:
  - Admitted `tokenizer.ggml.pre` profiles: `"smollm"`, `"gpt-2"`/`"gpt2"`/`"default"`, `"llama3"`/`"llama-bpe"`, `"dhir"`, `"qwen2"` (with NFC), and `"olmo"` (with NFC).
  - Unqualified tokenizer families (e.g., SentencePiece `"llama"` / Unigram / WordPiece) are rejected fail-closed at admission.

### 3.3 Weight Residency Modes

| Mode | Status | Notes |
|---|---|---|
| `resident` | **Supported (default)** | Zero-overhead immutable handles; requires model weights to fit within configured budget and host RAM. |
| `streaming` | **Supported** | Bounded `FullLayer` / `OperatorGroup` streaming, range embedding reads, 64-row tiled vocab projection, selective MoE expert acquisition, depth-1 prefetch. |
| `hybrid` | **Supported** | `pinned` (default for dense), `lru`, and `expert-aware` (pins shared norms/routers/attention while dedicating dynamic LRU headroom exclusively to routed experts). |
| `mapped` | **Experimental / CLI-gated (`BLOCKED` pending maintainer safety approval)** | Isolated behind explicit `--allow-experimental-mapped` opt-in in `engine generate` pending maintainer sign-off on `weights/src/snapshot.rs` (see `validation/runtime-5d4/mapped-storage-safety-review.md`). |

---

## 4. Explicitly Unsupported Architecture Features (Fail-Closed)

The following features are **not implemented** and are explicitly rejected at conversion and/or preflight admission:

- **Shared experts** (`shared_experts != null`, gated or ungated always-active shared experts such as DeepSeek / Qwen-MoE).
- **Mixed dense + MoE layer schedules** (`layer_placement != "all_layers"`, `decoder_sparse_step != 1`, non-empty `mlp_only_layers`).
- **Alternative MoE routing modes**: sigmoid scoring, pre-softmax top-k (`top_k_before_scoring`), router bias, group-limited routing, auxiliary selection bias.
- **Active sliding-window attention** (`use_sliding_window = true` with `sliding_window < max_position_embeddings`; note: Qwen2 checkpoints with `use_sliding_window = false` are admitted as standard full causal attention).
- **Attention Q/K/V/O clipping** (`clip_qkv != null`), attention logit soft-capping, MLA / Multi-Latent Attention, ALiBi, cross-attention, recurrent / state-space layers (Mamba/RWKV).
- **Post-norm or parallel attention/FFN** block ordering, LayerNorm (non-RMSNorm), non-SwiGLU activations at runtime (GELU/ReLU are rejected at runtime preflight).
- **Scaled or partial RoPE runtime execution** (Llama rev 1 preserves scaling metadata for inspection; runtime execution currently requires default full-width split-half RoPE).
- **SentencePiece / Unigram / WordPiece tokenizers**.

---

## 5. Hardware & Platform Requirements

- **Minimum**: Stable Rust (`1.85+`), any little-endian 64-bit CPU (`ScalarReference` and portable fallback execute on any platform with `#![forbid(unsafe_code)]`).
- **Accelerated CPU**: x86-64 with runtime-detected `AVX2 + FMA` (optional `F16C`) or AArch64 `NEON` (code compiles on AArch64; empirical runtime qualification is currently on x86-64 Windows MSVC + WSL x86-64 Linux test verification).
- **Native Vulkan 1.2 GPU (Runtime Milestone 6C)**:
  - **Admitted dense profiles**: `LlamaV1`, `LlamaV2`, `DhirV1` (per-head Q/K RMSNorm), and `Qwen2V1` (Q/K/V additive biases) with canonical dense `F32`/`F16`/`BF16` weights, `head_dim <= 256`, and `Resident` weight residency.
  - **Physically qualified on**: NVIDIA GeForce GTX 1650 Ti (Vulkan 1.2.133, 3.87 GiB VRAM) and Intel UHD Graphics (Vulkan 1.3.215, 3.92 GiB UMA) on real pinned `SmolLM2-135M-Instruct-f16.rif` (`LlamaV2`) and `Qwen2.5-0.5B-Instruct-BF16.rif` (`Qwen2V1`), plus synthetic `LlamaV2`/`DhirV1`/`Qwen2V1` models.
  - **Fail-closed on Vulkan in 6C (CPU backend remains full-featured)**: all 10 packed block encodings (`Q4_0`..`Q6_K`, Runtime 6D), GPU weight streaming/hybrid/mapped residency (Runtime 6F), and sparse GPU MoE (`DhirMoeV1`, `OlmoeV1`, Runtime 6G).
- **Memory & Storage**:
  - `Resident` mode requires free RAM exceeding unique model weight bytes + FP32 KV cache + ~64 MiB runtime overhead.
  - `Streaming` and `Hybrid` modes execute multi-GiB dense and MoE checkpoints inside explicit weight budgets (`128 MiB`–`2 GiB+`), requiring temporary disk space equal to the RIF artifact size inside `--snapshot-dir` for private snapshot isolation (NVMe SSD strongly recommended over SATA HDD for streaming workloads).
