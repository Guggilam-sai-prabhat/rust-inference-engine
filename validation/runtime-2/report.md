# Runtime 2: Native Tokenization, Sampling & Autoregressive Generation — Qualification Report

## Scope & Architecture

Runtime 2 extends the independent Rust inference engine from token-ID forward execution (Runtime 1) to complete end-to-end natural-language generation from canonical **RIF 1.1** (`.rif`) artifacts using only native Rust with zero runtime dependency on Python or `llama.cpp`.

| Crate | Responsibility | Safety |
|---|---|---|
| `engine-tokenizer` (`tokenizer/`) | Native `HFAS` v1 and `GGTK` v1 binary section parsers, ByteLevel BPE engine (`aho-corasick` added tokens with `single_word`/`lstrip`/`rstrip`, `Digits`/`ByteLevel`/`Split` pre-tokenizers, `TemplateProcessing` post-processor, `ByteLevel` decoder), UTF-8-safe `StreamDecoder`, metadata cross-validation, and fuel-bounded MiniJinja chat template engine. | `#![forbid(unsafe_code)]` |
| `engine-sampler` (`sampler/`) | Deterministic seeded sampling (`Xoshiro256++` seeded via `SplitMix64`), greedy decoding, temperature scaling, top-k, top-p (nucleus), repetition penalty, EOS / multi-EOS, context-length enforcement, and streaming `StopSequenceFilter` with suffix holdback. | `#![forbid(unsafe_code)]` |
| `engine-backend` / `engine-backend-cpu` | Added hardware-neutral `Backend::slice_last_row` so autoregressive generation computes final-position vocabulary logits (`[1, vocab_size]`) without allocating or computing `[seq_len, vocab_size]` logits across earlier positions. | `#![forbid(unsafe_code)]` |
| `engine-models` (`models/`) | Added `DecoderModel::forward_last_logits` and the hardware-neutral uncached autoregressive generation pipeline (`generate`, `generate_streaming`, `PromptInput::{Raw, Chat, TokenIds}`, `GenerationConfig`, `GenerationResult`, `GenerationTimings`). | `#![forbid(unsafe_code)]` |
| `engine-cli` (`cli/`) | Unified `engine` binary providing `inspect`, `validate`, `convert`, and `generate` with incremental UTF-8-safe stdout streaming and separate load/prepare/tokenize/generate timing diagnostics on stderr. | `#![forbid(unsafe_code)]` |
| `engine-conformance` (`conformance/`) | Integration tests (`tests/runtime_generation.rs`), tokenizer conformance driver (`examples/tokenizer_conformance.rs`), and independent Python reference verification scripts (`validation/runtime-2/`). | `#![forbid(unsafe_code)]` |

KV caching (Runtime Milestone 3), optimized quantized kernels, Vulkan execution, and concurrent HTTP serving remain intentionally out of scope. RIF 1.1 container framing and conversion guarantees are preserved unchanged.

## Supported Tokenizer & Chat Profiles

| Section / Format | Qualified Profiles | Metadata & Structural Validation |
|---|---|---|
| `HFAS` v1 (sections `0x10`, `0x11`) + `0x12` | Hugging Face `tokenizer.json` with `model.type = "BPE"` (both `"a b"` and `["a", "b"]` merge encodings), `normalizer = null`, `pre_tokenizer` composed of `Sequence` / `Digits` / `ByteLevel` / `Split`, `post_processor` in `{null, ByteLevel, TemplateProcessing, Sequence}`, and `ByteLevel` decoder. | Exact dense vocabulary coverage (`0..vocab_size == configuration.vocab_size`), merge token existence, `added_tokens_decoder` content agreement, and cross-checks of `bos_token_id`, `eos_token_id` (single or array), `pad_token_id`, and `unk_token_id` across `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `generation_config.json`, and `hugging_face_config`. |
| `GGTK` v1 (section `0x10`) | GGUF `tokenizer.ggml.model = "gpt2"` (ByteLevel BPE) with qualified `tokenizer.ggml.pre` in `{"smollm", "gpt-2", "gpt2", "default", "llama3", "llama-bpe"}`, `tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, `tokenizer.ggml.token_type` (`CONTROL` / `USER_DEFINED`), and optional `tokenizer.chat_template`. | Exact token array length against `configuration.vocab_size`, bounded GGUF typed decoding, duplicate key rejection, finite/in-bounds special token IDs (`bos`, `eos`, `eot`, `unknown`, `padding`), and merge validity. |
| Chat templates | Fuel-bounded Jinja2 templates (`200,000` fuel cap) from section `0x11` (`chat_template.jinja`), `tokenizer_config.json`, or `GGTK` `tokenizer.chat_template`. Verified on SmolLM2-Instruct ChatML and Dhir v5 (`nothink`). | Preserves role/special-token strings; rendered chat prompts are tokenized with `add_special_tokens = false` to prevent duplicate `<bos>` insertion. Unknown roles raising `raise_exception`, missing templates, empty messages, malformed syntax, and non-string multi-template maps are rejected explicitly. |

## Sampling Operation Order & Numerical Behavior

Documented in [`engine-sampler`](../../sampler/src/lib.rs) and enforced identically across all platforms:

1. **Input validation**: Reject empty logits, `vocab_size > u32::MAX`, any `NaN` logit, or all-non-finite logits.
2. **Repetition penalty** (`repetition_penalty != 1.0`): Applied in `f64` to each distinct token ID present in `prompt + generated` history (`logit > 0 => logit / p`, `logit <= 0 => logit * p`).
3. **Greedy short-circuit** (`temperature == 0.0` or `top_k == Some(1)`): Deterministic `argmax` with lowest-token-ID tie-breaking; does not advance the PRNG.
4. **Temperature scaling**: `scaled_i = f64::from(adjusted_i) / f64::from(temperature)`.
5. **Top-k filtering** (`top_k = Some(k)` with `k < V`): Deterministic sort by `(scaled_logit DESC, token_id ASC)` and truncate to `k`.
6. **Numerically stable softmax**: Subtract `max_logit`, exponentiate in `f64`, and normalize by `sum_exp`.
7. **Top-p (nucleus) filtering** (`top_p < 1.0`): Keep minimal prefix reaching `cumulative_prob >= f64::from(top_p)` (always at least 1 token), then renormalize.
8. **Categorical draw**: Uniform `u in [0, 1)` from `Xoshiro256++` (seeded via `SplitMix64`) using top 53 bits `((next_u64() >> 11) as f64) * 2^-53`.

## Explicitly Unsupported Models & Features

| Category | Condition | Behavior |
|---|---|---|
| Missing tokenizer | RIF artifact without section `0x10` | Rejected (`TokenizerError::MissingTokenizerSection`) |
| GGUF SentencePiece / other models | `tokenizer.ggml.model` != `"gpt2"` (e.g. `"llama"`, `"t5"`, `"rwkv"`) | Rejected explicitly (`TokenizerError::Unsupported`) |
| Unqualified GGUF pre-tokenizer | `tokenizer.ggml.pre` outside allowlist | Rejected explicitly (`TokenizerError::Unsupported`) |
| HF non-BPE / legacy bundles | `WordLevel`, `WordPiece`, `Unigram`, missing `tokenizer.json`, non-null `normalizer`, non-`ByteLevel` decoder | Rejected explicitly (`TokenizerError::Unsupported`) |
| Metadata mismatch | Vocab size disagreement, out-of-bounds or conflicting BOS/EOS/PAD/UNK/added token IDs | Rejected explicitly (`TokenizerError::Validation`) |
| Chat template errors | `--chat` on model without template, unknown role (`raise_exception`), multi-template objects, fuel exhaustion | Rejected explicitly (`TokenizerError::ChatTemplate`) |
| Quantized RIF execution | Packed block encodings (`Q4_0`–`Q6_K`, e.g. `smol-q4-k-m.rif`) on dense CPU backend | Rejected at preflight (`AdmissionError::Tensor`) before weight allocation |
| Out-of-scope runtime features | KV caching, optimized quantized/SIMD/Rayon kernels, Vulkan backend, HTTP/SSE server | Deferred to Runtime Milestone 3+ |

## Independent Conformance Verification

### 1. Tokenizer & Chat Template Parity vs Pinned Upstream Reference

Verified with [`validation/runtime-2/verify_tokenizer.py`](verify_tokenizer.py) comparing native Rust `engine-tokenizer` loaded directly from `.rif` files against pinned upstream Hugging Face **`tokenizers==0.21.4`** and **`jinja2==3.1.4`** reading the original source checkpoints. Prompt set covers English, contractions, digits, leading/trailing whitespace, tabs/newlines/CRLF, code, French/German, Hindi (Devanagari), Tamil, Japanese, Chinese, Arabic, Russian, emojis, model-specific special tokens, and Dhir `single_word` math tokens.

| RIF 1.1 Artifact | Tokenizer Profile | Vocab | BOS / EOS | Prompts Checked | Chat Cases Checked | Mismatches (IDs / Decode / Stream / Chat) |
|---|---|---:|---|---:|---:|---:|
| `target/rif-2c6/smol.rif` (SmolLM2-135M HF) | `HuggingFaceBpe` (`HFAS` v1) | 49,152 | `0` / `[0]` | 16 | 0 (base model) | **0** |
| `target/rif-gguf-measure/f16-smoke.rif` (SmolLM2-135M-Instruct GGUF) | `GgtkGpt2Bpe { pre_type: "smollm" }` (`GGTK` v1) | 49,152 | `1` / `[2]` | 16 | 3 (ChatML) | **0** |
| `target/rif-2c6/dhir.rif` (Dhir-2B HF) | `HuggingFaceBpe` (`HFAS` v1) | 131,072 | `2` / `[1, 12]` | 17 | 3 (Dhir v5) | **0** |

### 2. Deterministic Greedy Generation Parity vs Independent NumPy Reference

Verified with [`validation/runtime-2/verify_greedy_generation.py`](verify_greedy_generation.py) on `SmolLM2-135M` (`target/rif-2c6/smol.rif` vs original Safetensors `target/m2b/smol` executed by independent Python/NumPy FP32 + `tokenizers==0.21.4`):

- **Prompt**: `"Gravity is a fundamental force that"` (`prompt_ids = [22007, 6463, 314, 253, 4959, 3075, 338]`)
- **Independent Python/NumPy greedy tokens (12 steps)**: `[6650, 260, 6128, 1592, 30, 657, 314, 260, 3075, 338, 6650, 260]`
- **Native Rust `engine generate` greedy tokens (12 steps)**: `[6650, 260, 6128, 1592, 30, 657, 314, 260, 3075, 338, 6650, 260]`
- **Decoded output (exact match)**: `" holds the universe together. It is the force that holds the"`

## Real-Model Text Generation Examples, Memory & Performance

Measured on Windows x64 MSVC (Intel Core i5-10300H, 7.84 GiB total RAM, 2.04 GiB free physical RAM, release build of `engine.exe`, timed and peak-working-set measured via `validation/rif-conversion/measure_windows.py`):

| Model (RIF 1.1) | Profile / Tokenizer | Mode & Sampling | Prompt → Gen tokens | RIF load (s) | Prepare (tok + weights, s) | First token (s) | Generate (s) | Throughput (tok/s) | Unique weight bytes | Peak working set |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M (`target/rif-2c6/smol.rif`, BF16) | `LlamaV1` / `HuggingFaceBpe` | Raw greedy (`T=0.0`) | 7 → 16 | 2.9264 | 0.2865 (0.0854 + 0.2010) | 1.0302 | 32.7822 | 0.49 | 256.57 MiB (269,030,016 B, tied) | 270.62 MiB (283,766,784 B) |
| SmolLM2-135M (`target/rif-2c6/smol.rif`, BF16) | `LlamaV1` / `HuggingFaceBpe` | Raw seeded (`T=0.7, k=40, p=0.9, rp=1.1, seed=42`, run 1) | 6 → 16 | 2.8708 | 0.3809 (0.1560 + 0.2249) | 1.0647 | 27.7301 | 0.58 | 256.57 MiB (269,030,016 B, tied) | 272.24 MiB (285,462,528 B) |
| SmolLM2-135M (`target/rif-2c6/smol.rif`, BF16) | `LlamaV1` / `HuggingFaceBpe` | Raw seeded (`seed=42`, run 2 — identical output) | 6 → 16 | 2.5781 | 0.3394 (0.1311 + 0.2083) | 0.7962 | 26.9941 | 0.59 | 256.57 MiB (269,030,016 B, tied) | 272.10 MiB (285,319,168 B) |
| SmolLM2-135M-Instruct (`target/rif-gguf-measure/f16-smoke.rif`, dense F16 GGUF) | `LlamaV2` / `GgtkGpt2Bpe(smollm)` | `--chat` ChatML greedy (`T=0.0`) | 36 → 20 | 6.0177 | 0.7195 (0.2041 + 0.5154) | 8.5324 | 197.8249 | 0.10 | 256.63 MiB (269,100,288 B, tied) | 271.71 MiB (284,909,568 B) |
| SmolLM2-135M-Instruct (`target/rif-gguf-measure/f16-smoke.rif`, dense F16 GGUF) | `LlamaV2` / `GgtkGpt2Bpe(smollm)` | `--chat` ChatML seeded (`T=0.7, k=40, p=0.9, rp=1.05, seed=7`) | 36 → 16 | 2.3827 | 0.3405 (0.0464 + 0.2941) | 7.5014 | 140.5355 | 0.11 | 256.63 MiB (269,100,288 B, tied) | 272.19 MiB (285,409,280 B) |

### Recorded Sample Outputs

1. **SmolLM2-135M (HF BF16, raw greedy)**:
   - Prompt: `"Gravity is a fundamental force that"`
   - Output: `" holds the universe together. It is the force that holds the planets in their orbits"`
2. **SmolLM2-135M (HF BF16, raw seeded `seed=42`, verified identical across two runs)**:
   - Prompt: `"Explain gravity in simple terms:"`
   - Output: `" The more matter that exists, the less it takes up space.\n\nSo"`
3. **SmolLM2-135M-Instruct (dense F16 GGUF, `GGTK` + ChatML `--chat`, greedy)**:
   - Prompt: `"Explain gravity in one sentence."`
   - Output: `"Gravity is a fundamental force of nature that attracts objects with mass towards each other, causing them to"`
4. **SmolLM2-135M-Instruct (dense F16 GGUF, `GGTK` + ChatML `--chat`, seeded `seed=7`)**:
   - Prompt: `"Explain gravity in one sentence."`
   - Output: `"Gravity is the force that keeps objects falling towards the ground, pulling them toward"`
5. **SmolLM2-135M-Q4_K_M (`target/rif-2c6-gguf/smol-q4-k-m.rif`, quantized GGUF)**:
   - Rejected cleanly at preflight (exit code 1): `backend rejected tensor role "layers.0.attention.key.weight" (Q5_0, F32): packed block encoding Q5_0 is not supported by this backend; dense FP32/FP16/BF16 weights are required`.

### Memory & Hardware Notes

- **Zero FP32 weight expansion and tied-weight sharing**: Across all SmolLM2-135M HF BF16 and dense F16 GGUF runs, peak process working set was **270.62–272.24 MiB** for **256.57–256.63 MiB** of raw model weights (272 unique owners with tied `output.weight`), representing only **~14–16 MiB** total overhead for the 49,152-entry BPE vocabulary, 48,900 merges, Aho-Corasick matcher, uncached activations, and Rust runtime.
- **Uncached decode scaling**: Throughput reflects scalar single-threaded FP32 reference computation re-evaluating the full prefix on every step (quadratic in sequence length, so 36-token ChatML prompts run at ~0.10–0.11 tok/s vs ~0.49–0.59 tok/s for 6–7 token raw prompts). `forward_last_logits` via `Backend::slice_last_row` avoids projecting the 49,152-entry vocabulary head on earlier prefix positions. KV caching is scheduled for Runtime Milestone 3.
- **Dhir-2B (`target/rif-2c6/dhir.rif`, 4.07 GB)**: The test host has 7.84 GiB total RAM (2.04 GiB free physical RAM), which is below the ~3.78 GiB BF16 weight footprint required to load Dhir-2B weights in RAM without heavy paging. Dhir-2B's real RIF 1.1 tokenizer (`131,072` vocab, `1,394` added tokens including 90 `single_word` math functions, `TemplateProcessing` BOS=2, multi-EOS `[1, 12]`, `chat_template.jinja`) was qualified directly from `target/rif-2c6/dhir.rif` with 0 mismatches against pinned upstream `tokenizers==0.21.4` and `jinja2==3.1.4`. Full end-to-end `org.rif.dhir` generation (Q/K per-head RMSNorm before split-half RoPE, tied embeddings, chat template, multi-EOS, stop sequences, context limits) is verified in `conformance/tests/runtime_generation.rs`.

## Cross-Platform Workspace Validation

| Check | Windows x64 MSVC (`rustc 1.100.1`) | Debian x64 WSL (`rustc 1.100.1`) |
|---|---|---|
| `cargo test --offline --locked --workspace --all-targets` | **94 passed**, 0 failed | **95 passed**, 0 failed (includes Unix symlink confinement test) |
| `cargo fmt --all -- --check` | Passed | Passed |
| `cargo clippy --offline --locked --workspace --all-targets -- -D warnings` | Passed (0 warnings) | Passed (0 warnings) |
