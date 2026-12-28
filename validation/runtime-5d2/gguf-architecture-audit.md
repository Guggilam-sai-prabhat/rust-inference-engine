# Dense Dhir GGUF Producer and Architecture Audit

This audit pins the binary framing, metadata schema, tensor inventory, quantization recipe, Q/K permutation convention, and tokenizer semantics of the official dense Dhir-2B GGUF checkpoints before and during native RIF 1.1 adapter implementation.

## 1. Pinned Artifact and Producer Provenance

| Property | Dhir-2B Q4_K_M | Dhir-2B Q8_0 |
|---|---|---|
| Publisher repository | `zenteiq-ai/Dhir-2B-GGUF` | `zenteiq-ai/Dhir-2B-GGUF` |
| Pinned repository revision | `66f5eeb5544cc4b08ade319b3b0f0878e1d88f00` | `66f5eeb5544cc4b08ade319b3b0f0878e1d88f00` |
| Filename | `Dhir-2B-Q4_K_M.gguf` | `Dhir-2B-Q8_0.gguf` |
| File size (bytes) | `1,286,077,216` | `2,163,767,872` |
| Source SHA-256 | `c3c36fe99e06fc768eac5a441359785188d6be621f5beb7b5b12a0b55a57dfeb` | `1576cf1d75a34af6c84349dd3fdbd9db1b7af313a19f323ab380b4233725c949` |
| Source base checkpoint | `zenteiq-ai/Dhir-2B` (exact source commit not recorded in GGUF metadata; compared against pinned BF16 revision `7cbe444cd1e45e25197cfa0f683b2cb575858169`) | Same |
| GGUF format version | Little-endian v3 (`GGUF\x03\x00\x00\x00`) | Little-endian v3 (`GGUF\x03\x00\x00\x00`) |
| `general.architecture` | `"dhir"` (`STRING`) | `"dhir"` (`STRING`) |
| `general.type` | `"model"` (`STRING`) | `"model"` (`STRING`) |
| `general.quantization_version` | `2` (`UINT32`) | `2` (`UINT32`) |
| `general.file_type` (quantization preset) | `15` (`UINT32`, `MOSTLY_Q4_K_M`) | `7` (`UINT32`, `MOSTLY_Q8_0`) |
| Imatrix metadata | `quantize.imatrix.file="imatrix.gguf"`, `dataset="imatrix_calib.txt"`, `entries_count=196` (`U32`), `chunks_count=134` (`U32`) | Absent |
| Metadata KV count | `46` | `42` |
| Tensor descriptor count | `310` (omits `output.weight`) | `310` (omits `output.weight`) |
| Tensor alignment | `32` bytes (default; `general.alignment` absent) | `32` bytes (default; `general.alignment` absent) |
| Tensor data section start offset | `6,351,648` bytes | `6,351,424` bytes |
| Unique weight payload bytes | `1,279,725,568` | `2,157,416,448` |
| Per-tensor encodings | `168` × `Q4_K` (GGML 12), `29` × `Q6_K` (GGML 14), `113` × `F32` (GGML 0) | `197` × `Q8_0` (GGML 8), `113` × `F32` (GGML 0) |
| Reviewed producer / reference implementation | [`zenteiq-research/llama.cpp@4e70a3aa6f6f3511aff4985b4e45c1f88929651c`](https://github.com/zenteiq-research/llama.cpp/blob/4e70a3aa6f6f3511aff4985b4e45c1f88929651c/conversion/dhir.py) (`conversion/dhir.py`, `conversion/base.py`, `src/models/dhir.cpp`, `src/llama-model.cpp`, `src/llama-vocab.cpp`) — exact exporter build commit is not embedded in GGUF metadata | Same |
| Independent binary parser & block decoder | [`ggml-org/llama.cpp@e75ee11024befa163cbc0398f9e697e4b32c5f2c`](https://github.com/ggml-org/llama.cpp/tree/e75ee11024befa163cbc0398f9e697e4b32c5f2c/gguf-py/gguf) (generic binary GGUF v3 reader & reference block dequantizer; does not execute `dhir` graph semantics) | Same |

The pinned sparse MoE checkpoint `zenteiq-ai/Dhir-5B-A1.7B-GGUF@e3c24a9354c07751693f57cadbc99037190804f6` uses `general.architecture = "dhirmoe"`. It is explicitly excluded and rejected before weight planning. Local `Dhir-2B-think` GGUF files belong to a distinct thinking checkpoint and are excluded from this qualification.

## 2. Q/K Projection Layout, Q/K RMSNorm, and RoPE Semantics

Code inspection of the reviewed publisher exporter and reference graph, independently confirmed empirically against the pinned BF16 Safetensors checkpoint (`zenteiq-ai/Dhir-2B@7cbe444cd1e45e25197cfa0f683b2cb575858169`), establishes the exact dense Dhir layout contract:

1. **No Llama-style Q/K row permutation in the Dhir exporter**: `conversion/dhir.py` inherits `conversion/base.py` tensor export without overriding `modify_tensors` to interleave Q or K rows. Unlike the standard Llama GGUF exporter (which reshapes `(heads, 2, head_dim/2, hidden)` → `(heads, head_dim/2, 2, hidden)`), Dhir Q and K projection rows remain in Hugging Face split-half channel order.
2. **NeoX (split-half) full-width RoPE in the reference graph**: `src/models/dhir.cpp` applies per-head learned RMSNorm (`blk.N.attn_q_norm.weight`, `blk.N.attn_k_norm.weight`, shape `[128]`) to Q and K projections, then invokes `ggml_rope_ext` with `LLAMA_ROPE_TYPE_NEOX` (split-half rotation across the full 128-element head dimension) and `freq_base = 1,000,000.0`.
3. **Empirical confirmation against BF16 weights (`results/tensor-verification-Q4_K_M.json`, `results/tensor-verification-Q8_0.json`)**:
   - Comparing dequantized `blk.{0,14,27}.attn_{q,k}.weight` channels `[1, 3, 63, 67, 126]` across heads `{first, middle, last}` against the pinned BF16 checkpoint yields `identity_rmse = 0.00166–0.00279` (`Q4_K_M`) and `0.000125–0.000205` (`Q8_0`), versus `llama_reorder_rmse = 0.03298–0.04737` (a 17×–260× degradation under Llama's interleaved permutation).
   - All 56 `blk.N.attn_{q,k}_norm.weight` tensors (`28 × 2`) are **bit-for-bit identical** in FP32 to the BF16 source norm weights cast to FP32.
4. **Ambiguity and producer-contract risk**: Like standard Llama GGUF, official Dhir GGUF files omit any explicit `dhir.tensor_data_layout` key. The untagged `dhir` adapter therefore codifies the reviewed publisher split-half convention (`source_profile = "gguf-v3-dhir-split-half"`, `source_qk_layout = "split_half"`). Any explicit `dhir.tensor_data_layout` tag is rejected, and a hypothetical third-party exporter writing interleaved rows under untagged `general.architecture = "dhir"` would violate this producer contract and require a separately audited profile.

## 3. Complete Component Mapping Audit

Let `v = 131,072` (vocab), `h = 2,048` (hidden), `i = 8,192` (intermediate), `d = 128` (head dim), `q = 16 × 128 = 2,048`, `k = 8 × 128 = 1,024`, and `N ∈ 0..27`. GGUF stores tensor descriptor dimensions fastest-axis-first `[cols, rows]`; reversing the descriptor list yields canonical row-major RIF shape `[rows, cols]` without transposing payload bytes.

| Component | GGUF representation | Safetensors representation | Canonical RIF representation | Required transformation |
|---|---|---|---|---|
| Architecture identity | `general.architecture = "dhir"` (`STRING`), `general.type = "model"` (`STRING`) | `model_type = "dhir"`, `architectures = ["DhirForCausalLM"]` | `architecture = "org.rif.dhir"`, `configuration_version = 1` | Validate exact tag and model type; reject `dhirmoe` and unknown tags |
| Layer count | `dhir.block_count = 28` (`UINT32`) | `num_hidden_layers = 28` | `configuration.layer_count = 28` | Require positive `u32` |
| Hidden dimension | `dhir.embedding_length = 2048` (`UINT32`) | `hidden_size = 2048` | `configuration.hidden_size = 2048` | Require positive `u32` |
| Feed-forward width | `dhir.feed_forward_length = 8192` (`UINT32`) | `intermediate_size = 8192` | `configuration.intermediate_size = 8192` | Require positive `u32` |
| Vocabulary size | Implicit from `token_embd.weight` outer dim `131072` (optional `dhir.vocab_size` `UINT32` cross-checked if present); cross-checked with `tokenizer.ggml.tokens` count `131072` | `vocab_size = 131072` | `configuration.vocab_size = 131072` | Derive from embedding rows; cross-check optional `dhir.vocab_size` and tokenizer vocab length |
| Context length | `dhir.context_length = 16384` (`UINT32`) | `max_position_embeddings = 16384` | `configuration.max_position_embeddings = 16384` | Require positive `u32` |
| Attention head geometry | `dhir.attention.head_count = 16` (`U32`), `head_count_kv = 8` (`U32`), `key_length = 128` (`U32`), `value_length = 128` (`U32`) | `num_attention_heads = 16`, `num_key_value_heads = 8`, `head_dim = 128` | `attention.{query_heads=16, kv_heads=8, head_dim=128, causal=true, bias=false, dropout=0.0}` | Require `key_length == value_length`, even `head_dim`, `query_heads % kv_heads == 0`, checked `q = query_heads * d`, `k = kv_heads * d` |
| Q/K normalization config | Implicit in `dhir` architecture + mandatory per-layer `attn_q_norm` and `attn_k_norm` tensors | Implicit in `DhirForCausalLM` (`q_norm`, `k_norm` with `rms_norm_eps`) | `attention.qk_norm = "per_head_rms_before_rope"` | Require both norm tensors in every layer; reject unrecognized `dhir.attention.qk_norm` overrides |
| RMSNorm epsilon & placement | `dhir.attention.layer_norm_rms_epsilon = 1e-6` (`FLOAT32`, exact `9.999999974752427e-7`) | `rms_norm_eps = 1e-6` | `normalization = {kind:"rms", epsilon:1e-6, placement:"pre_sublayer"}` | Require positive finite `f32`; no Llama default fallback |
| RoPE frequency & scaling | `dhir.rope.freq_base = 1000000.0` (`FLOAT32`); optional `dhir.rope.dimension_count` (`U32`) and `dhir.rope.scaling.type` (`STRING`) omitted | `rope_theta = 1000000.0`, plain split-half | `rope = {theta:1000000.0, layout:"split_half", type:"default", parameters:null}` | Require positive finite `f32`; reject partial RoPE (`dimension_count != head_dim`) and any scaling other than `"none"` |
| MLP & biases | Implicit bias-free gated SiLU (`dhir.cpp`) | `hidden_act = "silu"`, `attention_bias = false`, bias-free MLP | `mlp = {kind:"gated", activation:"silu", bias:false}` | Reject explicit bias keys, bias tensors, activation overrides, or MoE keys |
| Tied embeddings / output ownership | `output.weight` absent in official files (implicit tie to `token_embd.weight`); explicit `output.weight` admitted as independent owner | `tie_word_embeddings = true` (`lm_head.weight` absent) | `tied_embeddings = true`, `output.weight` aliases `token_embedding.weight` (`shared_with = owner_id`) | Synthesize alias when `output.weight` absent; preserve distinct owner when supplied |
| Token embedding | `token_embd.weight`, GGUF `[h, v]`, `Q6_K` (`Q4_K_M`) / `Q8_0` (`Q8_0`) | `model.embed_tokens.weight`, `[v, h]`, `BF16` | `token_embedding.weight`, `[v, h]`, preserved `Q6_K` / `Q8_0` | Reverse descriptor shape; identity byte copy; validate block geometry & finite scales |
| Output projection | Absent (`tied=true`) or `output.weight`, GGUF `[h, v]` | Tied alias to `embed_tokens` or `lm_head.weight` | `output.weight`, `[v, h]`, alias or independent owner | Alias `token_embedding.weight` when omitted; identity copy when present |
| Final RMSNorm | `output_norm.weight`, GGUF `[h]`, `F32` | `model.norm.weight`, `[h]`, `BF16` | `output_norm.weight`, `[h]`, raw `F32` | Identity copy; require raw `F32`/`F16`/`BF16` |
| Input / attention RMSNorm | `blk.N.attn_norm.weight`, GGUF `[h]`, `F32` | `model.layers.N.input_layernorm.weight`, `[h]`, `BF16` | `layers.N.attention_norm.weight`, `[h]`, raw `F32` | Identity copy; require raw float |
| Query projection | `blk.N.attn_q.weight`, GGUF `[h, q]`, `Q4_K` / `Q8_0` | `model.layers.N.self_attn.q_proj.weight`, `[q, h]`, `BF16` | `layers.N.attention.query.weight`, `[q, h]`, preserved packed | Reverse descriptor shape; identity copy (already split-half; no Llama permutation) |
| Key projection | `blk.N.attn_k.weight`, GGUF `[h, k]`, `Q4_K` / `Q8_0` | `model.layers.N.self_attn.k_proj.weight`, `[k, h]`, `BF16` | `layers.N.attention.key.weight`, `[k, h]`, preserved packed | Reverse descriptor shape; identity copy (already split-half; no Llama permutation) |
| Value projection | `blk.N.attn_v.weight`, GGUF `[h, k]`, `Q6_K` (14 layers) & `Q4_K` (14 layers) / `Q8_0` | `model.layers.N.self_attn.v_proj.weight`, `[k, h]`, `BF16` | `layers.N.attention.value.weight`, `[k, h]`, preserved packed | Reverse descriptor shape; identity copy |
| Query per-head RMSNorm | `blk.N.attn_q_norm.weight`, GGUF `[d]`, `F32` | `model.layers.N.self_attn.q_norm.weight`, `[d]`, `BF16` | `layers.N.attention.query_norm.weight`, `[d]`, raw `F32` | Identity copy (split-half channel order); require raw float |
| Key per-head RMSNorm | `blk.N.attn_k_norm.weight`, GGUF `[d]`, `F32` | `model.layers.N.self_attn.k_norm.weight`, `[d]`, `BF16` | `layers.N.attention.key_norm.weight`, `[d]`, raw `F32` | Identity copy (split-half channel order); require raw float |
| Attention output projection | `blk.N.attn_output.weight`, GGUF `[q, h]`, `Q4_K` / `Q8_0` | `model.layers.N.self_attn.o_proj.weight`, `[h, q]`, `BF16` | `layers.N.attention.output.weight`, `[h, q]`, preserved packed | Reverse descriptor shape; identity copy |
| Post-attention / FFN RMSNorm | `blk.N.ffn_norm.weight`, GGUF `[h]`, `F32` | `model.layers.N.post_attention_layernorm.weight`, `[h]`, `BF16` | `layers.N.ffn_norm.weight`, `[h]`, raw `F32` | Identity copy; require raw float |
| FFN Gate projection | `blk.N.ffn_gate.weight`, GGUF `[h, i]`, `Q4_K` / `Q8_0` | `model.layers.N.mlp.gate_proj.weight`, `[i, h]`, `BF16` | `layers.N.ffn.gate.weight`, `[i, h]`, preserved packed | Reverse descriptor shape; identity copy |
| FFN Up projection | `blk.N.ffn_up.weight`, GGUF `[h, i]`, `Q4_K` / `Q8_0` | `model.layers.N.mlp.up_proj.weight`, `[i, h]`, `BF16` | `layers.N.ffn.up.weight`, `[i, h]`, preserved packed | Reverse descriptor shape; identity copy |
| FFN Down projection | `blk.N.ffn_down.weight`, GGUF `[i, h]`, `Q6_K` (14 layers) & `Q4_K` (14 layers) / `Q8_0` | `model.layers.N.mlp.down_proj.weight`, `[h, i]`, `BF16` | `layers.N.ffn.down.weight`, `[h, i]`, preserved packed | Reverse descriptor shape; identity copy |
| Tokenizer vocabulary & merges | `tokenizer.ggml.model="gpt2"`, `pre="dhir"`, `tokens` (`STRING[131072]`), `token_type` (`INT32[131072]`: 129,678 normal / 1,080 control / 314 user-defined), `merges` (`STRING[129608]`), `single_word_token_ids` (`INT32[90]`); no scores, no UNK, no byte fallback | `tokenizer.json` (131,072 vocab, 129,608 merges, 1,394 added tokens, 90 `single_word=true`, ByteLevel `use_regex=false`, `unk_token=null`, `byte_fallback=false`) | RIF optional section `0x10` (`GGTK` v1 carrying all 15 typed `tokenizer.*` entries verbatim) | Preserve raw typed GGUF entries in `GGTK` v1; `engine-tokenizer` executes unsplit ByteLevel BPE, whole-word matching, and pre-merge missing-symbol skipping (dropping lone CR `'č'` while preserving CRLF added token) |
| Special tokens & auto-insertion | `bos=2`, `eos=1`, `eot=12`, `padding=0`, `mask=4` (`UINT32`); `add_bos_token=true`, `add_eos_token=false`, `clean_spaces=false` (`BOOL`) | `bos=2`, `eos=[1,12]`, `pad=0`, `TemplateProcessing` prepending BOS | Parsed from `GGTK` v1 into `SpecialTokens` (`eos_token_ids=[1,12]`, `bos=2`, `pad=0`, `unk=None`) and `PostProcessor::Template` | Validate bounds and flags; reject unsupported `add_space_prefix=true`, `clean_spaces=true`, `byte_fallback=true`, `unknown_token_id` |
| Chat template | `tokenizer.chat_template` (`STRING`, 2,655 bytes, SHA-256 `b11ae8ad2574c7749a1630fad607ece51c41691c44a169af6588fd5d73f6a556`) | `chat_template.jinja` (identical 2,655 bytes and SHA-256) | Embedded inside `GGTK` section `0x10`; compiled by `ChatTemplate` | Preserve byte-exact UTF-8 string; inert during conversion; fuel-bounded Jinja2 rendering at runtime |
| Descriptive & sampling metadata | `general.{name,organization,basename,size_label,license,url,tags,languages,file_type}`, `general.sampling.{temp=0.36,top_p=0.93,top_k=40,min_p=0.0,penalty_repeat=1.026}`, optional `quantize.imatrix.*` | `generation_config.json` (matching values) | Stored in `provenance.conversion.parameters.description` | Preserve as descriptive provenance; runtime CLI uses explicit user sampling options |

## 4. Per-Layer Mixed Encoding Distribution in Official Q4_K_M

In `Dhir-2B-Q4_K_M.gguf`, 14 of the 28 layers (`0, 1, 2, 5, 8, 11, 14, 17, 20, 23, 24, 25, 26, 27`) elevate `attn_v.weight` (`[1024, 2048]`) and `ffn_down.weight` (`[2048, 8192]`) to `Q6_K`, plus `token_embd.weight` (`[131072, 2048]`) is `Q6_K` (`1 + 2 × 14 = 29` `Q6_K` tensors total). All remaining 168 matrix weights (`attn_q`, `attn_k`, `attn_output`, `ffn_gate`, `ffn_up` across all 28 layers, plus `attn_v` and `ffn_down` in the other 14 layers) use `Q4_K`. All 113 normalization vectors (`output_norm` + 4 per layer × 28 layers) use raw `F32`.

In `Dhir-2B-Q8_0.gguf`, all 197 matrix tensors (`token_embd` + 7 projections × 28 layers) use `Q8_0`, and all 113 normalization vectors use raw `F32`.
