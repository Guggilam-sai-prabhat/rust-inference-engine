# Runtime Milestone 5D.4 — Cross-Architecture Compatibility Audit

This document audits the architecture profile design, capability gating, source adapter coverage, and tokenizer semantics established in Runtime Milestone 5D.4.

## 1. Reusable vs Profile-Specific Configuration Separation

Architecture configuration is separated cleanly across `engine-format/src/runtime.rs` (`Profile`, `ProfileCapabilities`) and `models/src/config.rs` (`DecoderConfig`, `AttentionBiasMode`, `QkNormKind`, `FeedForwardConfig`, `MoeConfig`, `RoutingConfig`):

| Concern | Shared Reusable Mechanism | Profile-Specific Semantics |
|---|---|---|
| **Profile admission** | `Profile::from_rif(architecture, version)` & `Profile::capabilities()` | `LlamaV1`, `LlamaV2`, `DhirV1`, `Qwen2V1`, `DhirMoeV1`, `OlmoeV1`; unknown `(architecture, version)` rejected fail-closed |
| **Attention projections & biases** | `AttentionBiasMode::{None, QkvOnly}` via `Backend::linear_grouped` | `Qwen2V1` requires raw 1D `query`/`key`/`value` biases (`o_proj` bias-free); `LlamaV2`/`DhirV1`/`DhirMoeV1`/`OlmoeV1` reject biases |
| **Q/K normalization** | `QkNormKind::{None, PerHeadRmsBeforeRope, FullProjectionRmsBeforeRope}` | `Llama`/`Qwen2`: `None`; `Dhir`/`DhirMoe`: per-head `[head_dim]` after reshape; `Olmoe`: full-projection `[q_width]`/`[kv_width]` before reshape |
| **Feed-forward & MoE** | `FeedForwardConfig::{Dense, Moe(MoeConfig)}` | `Dense` (`Llama`, `Dhir`, `Qwen2`) vs `Moe` (`DhirMoe`, `Olmoe`); dense hot path carries zero MoE checks or tracker locks |
| **MoE routing** | `RoutingConfig { function, selection, normalize_topk_weights, scale, router_bias }` | `DhirMoeV1`: `normalize_topk_weights = true` (`E=12, k=2`); `OlmoeV1`: `normalize_topk_weights = false` default (`E=64, k=8`, or `true` if configured) |
| **Embedding ownership & vocab padding** | `tied_embeddings: bool`, `ProfileCapabilities::allows_padded_vocab` | Exact vocab coverage on `Llama`/`Dhir`/`DhirMoe`; padded embedding rows (`model_vocab_size >= active_tokenizer_vocab`) permitted only on `Qwen2V1` (`151,936 >= 151,665`) and `OlmoeV1` (`50,304 >= 50,281`) |
| **Tokenizer normalization & pre-tokenization** | `Normalizer::{None, Nfc}` (`tokenizer/src/nfc.rs`, `#![forbid(unsafe_code)]`), ByteLevel BPE | `Qwen2` HFAS & GGTK `pre="qwen2"` and `OLMoE` GGTK `pre="olmo"` apply Unicode 15.0 NFC + ByteLevel BPE; Llama/Dhir keep `Normalizer::None` |

## 2. Fail-Closed Rejection Coverage (`conformance/tests/architecture_compatibility.rs`)

Explicit negative tests verify clear, diagnostic error propagation for:
- Unknown architecture string or unsupported configuration revision (`("org.rif.qwen2", 2)`, `("org.rif.mistral", 1)`).
- Unsupported feature combinations: Qwen2 with `use_sliding_window = true`, Qwen2 missing Q/K/V bias or carrying `o_proj`/`mlp` bias, OLMoE with `clip_qkv != null`, MoE with `shared_experts != null`, mixed dense+MoE schedules (`decoder_sparse_step != 1` or non-empty `mlp_only_layers`), router bias (`router_bias = true`), sigmoid or pre-softmax routing, `experts_per_token > expert_count`, `expert_count == 0`.
- Invalid tensor roles, wrong Q/K norm shapes (`[head_dim]` supplied to `OlmoeV1` or `[q_width]` supplied to `DhirMoeV1`), quantized norm/bias encodings (`Q8_0` for `RmsNorm` or `LinearBias`), mismatched stacked GGUF expert strides, alias cycles/duplicate owners, and incomplete vocabularies on non-padded profiles.
- Untrusted parser robustness: malformed Safetensors headers, shard path traversal & symlink escape, malformed GGUF v3 headers/KV/tensors, corrupted RIF section directories/CRCs, arithmetic overflows, and 128 bounded deterministic byte-mutation fuzz cases (zero panics).

## 3. Source Adapter Verification (`results/tensor_verification.json`)

- **Qwen2.5-0.5B-Instruct (`BF16` Safetensors)**: `290` source tensors → `291` RIF tensors (synthesized tied `output.weight` alias), `988,065,536 B` unique payload, exact staged & standalone readback verified (`PASS`).
- **Qwen2.5-0.5B-Instruct (`Q8_0` & `Q4_K_M` GGUF v3)**: `291` source tensors → `291` RIF tensors (untied `output.weight` preserved verbatim), split-half Q/K identity layout verified directly against official BF16 Safetensors (accounting for SmoothQuant/AWQ channel rescaling on `input_layernorm` & Q/K/V weights: unscaled `q_proj cos = 0.999906`, `k_proj cos = 0.999945`, vs interleaved `-0.0368`/`+0.0467`; `q_proj.bias` & `k_proj.bias` `mae = 0.0`, `cos = 1.000000`). Note that `Q4_K_M` at `H = 896` (`896 % 256 != 0`) exercises `Q5_0`, `Q6_K`, and `Q8_0` on a real trained model.
- **OLMoE-1B-7B-0125-Instruct (`Q4_K_M` GGUF v3)**: `195` GGUF source tensors (including `48` rank-3 stacked `[64, rows, cols]` expert tensors) → `3,219` independently addressable canonical RIF 1.1 tensors (`3,072` independent expert owners, `4,211,730,432 B` unique payload), lossless disjoint+complete slicing verified via exact staged & standalone readback (`PASS`).

## 4. Explicitly Deferred Architecture Features

- **Shared experts** (e.g., DeepSeek-V2/V3, Qwen1.5/2-MoE) — kept fail-closed; planned for a dedicated follow-up milestone.
- **Mixed dense + MoE layer schedules** — kept fail-closed; per-layer `LayerFfnOwners` / `DecoderLayerFfn` enums are structurally ready when a trained checkpoint requires them.
- **Active sliding-window attention** (e.g., Mistral 7B v0.1) — deferred until KV-cache window eviction semantics are designed.
- **SentencePiece / Unigram tokenizers** — deferred to a dedicated tokenizer milestone with independent SentencePiece oracle verification.
- **Mapped residency mode** — retained behind explicit CLI opt-in `--allow-experimental-mapped` pending maintainer sign-off on [mapped-storage-safety-review.md](mapped-storage-safety-review.md).
