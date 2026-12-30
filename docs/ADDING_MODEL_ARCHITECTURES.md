# Adding and Qualifying a New Model Architecture

This guide explains how contributors add and qualify a new causal Transformer architecture (dense or sparse Mixture of Experts) in this general-purpose native Rust inference engine without introducing external runtime dependencies, modifying RIF 1.1 binary framing, or relaxing numerical or safety guarantees.

---

## 1. Architecture Discovery and Scope Gate

Before writing any code, inspect the candidate architecture's official upstream specification, model implementation, and real trained checkpoints:

1. **Configuration & Modeling Semantics**: Record exact normalization type and placement, attention bias pattern (`Q/K/V` vs `O`), Q/K normalization geometry (`none`, `per_head_rms_before_rope`, `full_projection_rms_before_rope`), RoPE layout (`split_half`) and frequency scaling, causal or sliding-window masking, activation function, tied vs untied embedding ownership, and (for MoE) expert topology, routing score function, top-k order, weight normalization, shared experts, and per-layer placement.
2. **Tokenizer Semantics**: Audit `tokenizer.json` / `tokenizer_config.json` / GGUF `tokenizer.ggml.*` (`normalizer`, `pre_tokenizer`, `added_tokens`, special tokens, padded vocabulary size, chat template).
3. **GGUF Producer Conventions**: Inspect actual GGUF headers and upstream `llama.cpp` converter/graph code. Never assume an architecture shares Llama's interleaved Q/K permutation or Dhir's per-head Q/K norm layout; verify every identity and transformed payload independently against the official dense checkpoint.
4. **Scope Rule**: Prefer narrow, reusable building blocks (e.g., `AttentionBiasMode`, `QkNormKind`, `RoutingConfig`, `Normalizer`). If a candidate requires a fundamentally new subsystem (e.g., SentencePiece/Metaspace tokenizers, sliding-window KV eviction, shared experts, or mixed dense+MoE layer schedules), land it in a dedicated milestone rather than approximating it.

---

## 2. Profile Registration and Capability Matrix

1. **Register the Profile (`engine-format/src/runtime.rs`)**:
   - Add a `Profile` variant (e.g., `Profile::MyArchV1`) and resolve `(architecture, configuration_version)` in `Profile::resolve` without adding RIF 1.2 or breaking existing profiles.
   - Add the profile to `Profile::ALL` and populate `Profile::capabilities()` accurately (`is_moe`, `supports_safetensors_import`, `supports_gguf_import`, `qk_norm`, `supports_qkv_bias`, `supports_output_bias`, `supports_mlp_bias`, `supports_sliding_window`, `supports_shared_experts`, `supports_mixed_layer_schedules`, `supports_router_bias`, `supports_unnormalized_topk`, `allows_padded_vocab`).
2. **Keep Unsupported Features Fail-Closed (`models/src/config.rs`)**:
   - Validate every configuration field against `profile.capabilities()`.
   - Reject unknown keys, invalid tensor geometry, unsupported operators, and unsupported combinations explicitly. Never silently coerce an unrecognized architecture into `org.rif.llama`.
   - Map every new canonical tensor role in `DecoderConfig::role_op` and `DecoderConfig::expected_roles`.

---

## 3. Source Format Adapters (`engine-format`)

### Safetensors Adapter (`engine-format/src/checkpoint/architecture.rs`)
- Detect `model_type` and `architectures` explicitly.
- Validate all required config fields and reject unsupported upstream features (quantization configs, active sliding windows, custom `auto_map` outside allowlists, unsupported RoPE scaling, unsupported MoE routing/shared-expert fields).
- Map external tensor names to canonical RIF 1.1 role names (`token_embedding.weight`, `output.weight`, `output_norm.weight`, `layers.L.*`), preserving original bytes and exact tied/untied ownership.

### GGUF v3 Adapter (`engine-format/src/checkpoint/gguf/`)
- Add the `general.architecture` string to `gguf/parse.rs` and create a dedicated module (e.g., `gguf/myarch.rs`) dispatched from `gguf.rs`.
- Allowlist every architecture-specific metadata key and reject unknown semantic keys fail-closed.
- Verify Q/K layout (`Layout::Interleaved` vs `Layout::SplitHalf` / `Layout::SplitHalfMoe`), 1D raw storage requirements (norms and biases), and rank-3 stacked expert slicing (`Transform::ExpertSlice`) where applicable.
- Ensure exact staged readback verification (`checkpoint::verify`) passes with zero byte discrepancies.

---

## 4. Runtime, Residency, and Tokenizer Integration

1. **Execution Plan & Residency (`models/src/residency/plan.rs`, `models/src/decoder.rs`)**:
   - Register any new canonical role owners in `LayerRoleOwners`, `ExecutionPlan::from_index`, and operator-group budget calculations (`qkv_group_bytes`, `largest_single_bytes`, `stage_entry_owners`).
   - Implement the architecture's math purely through `B: Backend` across all three execution paths (`execute_layer_with_weights`, `execute_layer_operator_streaming`, and managed MoE `execute_managed_layers`), preserving zero overhead for profiles that do not use the new feature.
   - Maintain `#![forbid(unsafe_code)]` across `engine-format`, `engine-models`, `engine-tokenizer`, `engine-backend`, and `engine-backend-cpu`.
2. **Tokenizer (`tokenizer/src/`)**:
   - Reuse the native ByteLevel BPE engine, NFC normalizer, and MiniJinja chat template engine where compatible.
   - Add any new qualified GGUF `tokenizer.ggml.pre` profile explicitly in `tokenizer/src/ggtk.rs` and validate parity against an independent upstream reference (`tokenizers` + `jinja2`) on the multilingual corpus.

---

## 5. Required Conformance and Real-Model Qualification

Every new profile must pass both synthetic conformance suites and real-checkpoint qualification before claiming support:

1. **Synthetic Conformance Tests (`conformance/tests/`)**:
   - Positive & negative admission tests (capability matrix, missing roles, wrong geometry, quantized norms/biases, unsupported features).
   - Safetensors & GGUF conversion + `checkpoint::verify` round-trips.
   - Independent FP64 inline reference parity across dense (`F32`/`F16`/`BF16`) and packed encodings, scalar vs SIMD, 1T/2T/4T bit-exact determinism, grouped vs ungrouped projections, cached vs uncached parity, and all residency modes (`Resident`, `Streaming`, `Hybrid`).
   - Atomic KV rollback and deterministic fault injection.
2. **Real Trained Checkpoint Qualification**:
   - Pin exact repository revisions and record source & RIF SHA-256 hashes in `model-manifest.json`.
   - Build an independent pure-NumPy/PyTorch reference directly over source weights (never reusing native Rust runtime code).
   - Keep **original dense runtime correctness**, **packed runtime correctness**, and **quantization quality** strictly separated in reports.
   - Verify layerwise intermediates (first, middle, final layers), MoE routing agreement + top-k margins across all MoE layers, full multilingual tokenizer + chat-template parity, residency budgets, context scaling, sustained repeated-request stability, and end-to-end CLI generation.
3. **Workspace Quality Gates (Windows MSVC + Linux GNU)**:
   ```sh
   cargo fmt --all -- --check
   cargo clippy --offline --locked --workspace --all-targets -- -D warnings
   cargo test --offline --locked --workspace --all-targets
   git diff --check
   ```
   Ensure RIF 1.1 golden fixtures (`conformance/fixtures/`) and `Cargo.lock` remain unchanged, and never commit large model weights or `.rif` files.
