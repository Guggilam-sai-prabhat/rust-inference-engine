# RIF runtime integration contract

The runtime opens a `RifReader` for RIF 1.1 from a file snapshot, bounded stream capture, or immutable byte slice. A reader is available only after full container validation. Keep that reader alive for setup and subsequent reads. A file-backed load uses a private snapshot of the artifact. Slice-backed access borrows caller-provided immutable storage. [RIF 1.1](RIF_FORMAT_SPEC_v1.1.md)

## Preflight

Use `AdmittedModel::admit(reader, &backend)` in the future runtime loader before preparing executable state. The admission code resolves `(architecture, configuration_version)` from normalized model metadata. It recognizes Llama revision 1, Dhir revision 1 and Llama revision 2. Unknown pairs fail at profile resolution. Both raw and packed tensors use the same RIF 1.1 container. Architecture revisions independently describe model semantics, and provenance documents import history. [Rust capability interface](../engine-format/src/runtime.rs)

Implement `BackendCapabilities` using the execution settings and compatibility rules of the selected backend.

1. `check_model` validates the normalized fields and semantics for the resolved revision. Check dimensions, attention head grouping, context and resource budgets, RoPE type and parameters, norm placement and epsilon, Q/K normalization, gated activation and biases. Resolve the complete canonical role set and expected shapes, reject missing or extra roles, and verify that semantic ties match the validated owner descriptors. Use the normalized configuration as authoritative and apply the revision's rules to any preserved parameters.
2. `check_tensor` receives each logical role with its owner and storage encoding. Check the actual operation for that role and its shape, dtype, layout and block geometry, including embedding lookup and output projection using the same owner. Reject a mix of encodings unless each use has a supported path. Include role-specific requirements such as native consumption or an explicitly selected, budgeted reference decode. Report the reason on failure.
3. Only after all checks pass does admission return the same reader for backend setup. Model-level failures carry the profile and reason. Tensor failures identify the role, encoding, dtype and reason. Admission is scoped to the backend and planning inputs used for the checks. Rerun admission when those inputs change. Backend setup can still fail due to allocation, device or I/O errors.

The capability trait is hardware-neutral. Its implementations own the architecture checks and execution limits. It provides no execution kernels or universal support declaration. The initial gate covers execution from token IDs. A text entry point must separately admit its tokenizer implementation and assets against the model vocabulary, special tokens and tokenization behavior before accepting text.

## Runtime 2 tokenization, chat formatting & generation

End-to-end natural-language generation opens a single `RifReader`, loads and validates the native tokenizer from RIF auxiliary sections (`engine-tokenizer`), and then admits and uploads unique model weights from the same reader (`DecoderModel::load_from_reader`) without re-snapshotting the artifact:

1. **Tokenizer admission (`Tokenizer::from_rif`)**:
   - Reads optional sections `0x10` (`TOKENIZER`), `0x11` (`CHAT_TEMPLATES`), and `0x12` (`GENERATION_DEFAULTS`) through bounded `copy_section` (64 MiB cap per section).
   - Supports `HFAS` v1 bundles containing Hugging Face `tokenizer.json` (`BPE` with `Sequence`/`Digits`/`ByteLevel`/`Split` pre-tokenizers, `null`/`ByteLevel`/`TemplateProcessing` post-processors, and `ByteLevel` decoder) and `GGTK` v1 bundles with `tokenizer.ggml.model = "gpt2"` and qualified `tokenizer.ggml.pre` (`"smollm"`, `"gpt-2"`/`"gpt2"`/`"default"`, `"llama3"`/`"llama-bpe"`).
   - Validates dense vocabulary coverage (`0..vocab_size == configuration.vocab_size`), merge references, `added_tokens_decoder`, and special-token ID consistency (`bos_token_id`, single/array `eos_token_id`, `pad_token_id`, `unk_token_id`) against model metadata.
   - Rejects missing section `0x10`, unsupported GGUF families (e.g. SentencePiece `"llama"`), unsupported HF model types/normalizers/decoders, and metadata mismatches before weight preparation.
2. **Chat templates (`ChatTemplate`)**:
   - Compiles and renders templates from section `0x11` (`chat_template.jinja`), `tokenizer_config.json`, or `GGTK` `tokenizer.chat_template` using a fuel-bounded Jinja2 engine.
   - Tokenizes rendered chat prompts with `add_special_tokens = false` so template-emitted special tokens (including `<bos>`) are preserved without duplication.
3. **Autoregressive generation & sampling (`engine_models::generate`, `engine-sampler`)**:
   - Reuses immutable loaded weights and tied weight handles across all decode steps without whole-model FP32 expansion.
   - Uses `Backend::slice_last_row` via `DecoderModel::forward_last_logits` to project only the final sequence position through `output_norm` and `output.weight` on each uncached decode step, avoiding retention of `[seq_len, vocab_size]` logits.
   - Applies deterministic seeded sampling (`engine-sampler`) in documented order: validation → repetition penalty → greedy short-circuit (`temperature == 0` or `top_k == 1`) → temperature scaling → top-k → stable `f64` softmax → top-p → `Xoshiro256++` categorical draw.
   - Enforces `max_new_tokens`, EOS / multi-EOS, effective context length (`min(max_position_embeddings, backend.max_context_len, user_max_context)`), and streaming `StopSequenceFilter` + `Utf8StreamBuffer` so neither broken UTF-8 sequences nor matched stop sequences are emitted.

## Runtime 3 native KV cache, prompt prefill & incremental decoding

Mutable per-sequence KV cache state is separated from immutable loaded model weights (`&DecoderModel<B>` vs `&mut B::KvCache`) through hardware-neutral interfaces in `engine-kvcache` and `engine-backend`:

1. **Hardware-neutral KV cache specification & budgeting (`engine-kvcache`)**:
   - `KvCacheSpec` sizes cache storage strictly from the model's actual `kv_heads`, `head_dim`, `layer_count`, `max_seq_len`, and storage dtype (`DType::F32` in the Milestone 3 reference). All byte sizes, element counts, and buffer offsets use checked arithmetic.
   - `KvCacheConfig` binds an independent `SequenceId`, hard byte budget (`max_memory_bytes`, capped by `ExecutionCapabilities::max_kv_cache_bytes`), initial token capacity, and bounded growth chunk size (`growth_chunk_tokens`).
   - `KvCache` exposes occupancy, allocated vs utilized memory (`KvCacheMemoryStats`), and `reset` / `reset_for_sequence` without leaking backend-specific buffer layouts (allowing a future Vulkan backend or paged KV allocator to implement the same contract).
2. **Backend-owned cache execution (`engine-backend`, `engine-backend-cpu`)**:
   - `Backend::KvCache` owns per-layer key and value buffers. `Backend` provides `create_kv_cache`, `reserve_kv_cache`, `cached_causal_gqa`, `commit_kv_cache`, and `rollback_kv_cache`.
   - `DecoderModel::prefill` executes the initial prompt starting at position `0`, applies Dhir per-head Q/K RMSNorm before RoPE when required by the profile, applies split-half RoPE to keys at exact absolute positions before storing them in the cache, populates every layer's KV cache, and returns the final prompt-position logits.
   - `DecoderModel::decode_token` / `decode_token_at` compute only the new token's hidden states and Q/K/V projections, append rotated K and V to each layer without whole-cache copying, attend over the valid cached prefix `0..=pos`, and return next-token logits.
   - Any failure mid-step rolls back all layer lengths atomically via `rollback_kv_cache` so layer lengths cannot diverge. Invalid positions, incompatible cache geometries, context-limit overflows, and memory-budget overflows fail explicitly.
3. **Generation integration & regression reference (`engine-models`, `engine-cli`)**:
   - `generate` and `generate_streaming` default to `GenerationExecutionMode::Cached` (one prefill followed by incremental decode steps), while preserving `GenerationExecutionMode::UncachedReference` (exposed via `engine generate --uncached`) and `DecoderModel::forward` / `forward_last_logits` as independent regression references.
   - `generate_streaming_with_cache` allows callers to reuse reset per-sequence caches across requests and prepares the interface for future concurrent multi-request execution without implementing request scheduling in this milestone.

## Dense and encoded access

| Storage | Access contract |
|---|---|
| Raw | `TensorEncoding::Raw` describes little-endian, contiguous row-major values in the tensor's logical dtype. Consumers explicitly handle byte order, alignment and execution dtype. |
| Block | `TensorEncoding::Block` and its `BlockSpec` identify the canonical stored layout, block byte count and values per block. Logical dtype is F32. The final dimension is the row width and consists of whole blocks. A backend can consume packed rows or create its own derived buffers while retaining canonical storage. |
| Reference decode | `reference::decode_block` consumes one complete encoded block and an exactly sized caller-owned F32 slice. It supports bounded, explicitly budgeted decoding. It leaves the source bytes intact. |
| Alias | `shared_with` names the direct owner ID in the same index. The validated reader resolves byte access through the shared range. Allocate or cache canonical storage by owner ID and preserve each alias's independent logical operation. Borrowed bytes follow the slice lifetime. |

Use `tensor_bytes` with a slice-backed reader, `read_tensor` for an owned copy subject to the configured byte limit (64 MiB by default), or `copy_tensor` for bounded-memory transfer to a sink. Streaming write boundaries are byte boundaries. A block consumer should buffer a partial block until it has a complete one. `copy_section` transfers validated section bytes, including opaque tokenizer assets. Runtime assets require their own bounded parser and compatibility checks.
