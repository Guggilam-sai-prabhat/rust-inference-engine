# Dense Dhir tensor mapping

GGUF dimensions are listed fastest-first. RIF dimensions use logical row-major order, so descriptor dimensions reverse and payload addresses stay in the same order. The publisher’s tensor data starts after the aligned directory. All tensors in the table use identity copies. `N` ranges from 0 through `dhir.block_count − 1`. Let `v` be vocabulary size, `h` hidden width, `i` feed-forward width, `d` head dimension, `q = query_heads × d` and `k = kv_heads × d`.

| GGUF tensor | Safetensors tensor | Canonical RIF tensor | RIF shape | Operation |
|---|---|---|---|---|
| `token_embd.weight` | `model.embed_tokens.weight` | `token_embedding.weight` | `[v,h]` | Copy, matrix encoding |
| `output.weight` (optional) | `lm_head.weight` | `output.weight` | `[v,h]` | Copy if present, otherwise alias token embedding |
| `output_norm.weight` | `model.norm.weight` | `output_norm.weight` | `[h]` | Copy, raw float |
| `blk.N.attn_norm.weight` | `model.layers.N.input_layernorm.weight` | `layers.N.attention_norm.weight` | `[h]` | Copy, raw float |
| `blk.N.attn_q.weight` | `model.layers.N.self_attn.q_proj.weight` | `layers.N.attention.query.weight` | `[q,h]` | Copy rows in split-half order |
| `blk.N.attn_k.weight` | `model.layers.N.self_attn.k_proj.weight` | `layers.N.attention.key.weight` | `[k,h]` | Copy rows in split-half order |
| `blk.N.attn_v.weight` | `model.layers.N.self_attn.v_proj.weight` | `layers.N.attention.value.weight` | `[k,h]` | Copy, matrix encoding |
| `blk.N.attn_q_norm.weight` | `model.layers.N.self_attn.q_norm.weight` | `layers.N.attention.query_norm.weight` | `[d]` | Copy channels in split-half order, raw float |
| `blk.N.attn_k_norm.weight` | `model.layers.N.self_attn.k_norm.weight` | `layers.N.attention.key_norm.weight` | `[d]` | Copy channels in split-half order, raw float |
| `blk.N.attn_output.weight` | `model.layers.N.self_attn.o_proj.weight` | `layers.N.attention.output.weight` | `[h,q]` | Copy, matrix encoding |
| `blk.N.ffn_norm.weight` | `model.layers.N.post_attention_layernorm.weight` | `layers.N.ffn_norm.weight` | `[h]` | Copy, raw float |
| `blk.N.ffn_gate.weight` | `model.layers.N.mlp.gate_proj.weight` | `layers.N.ffn.gate.weight` | `[i,h]` | Copy, matrix encoding |
| `blk.N.ffn_up.weight` | `model.layers.N.mlp.up_proj.weight` | `layers.N.ffn.up.weight` | `[i,h]` | Copy, matrix encoding |
| `blk.N.ffn_down.weight` | `model.layers.N.mlp.down_proj.weight` | `layers.N.ffn.down.weight` | `[h,i]` | Copy, matrix encoding |

Every norm requires raw F32, F16 or BF16. Matrices admit those raw types or one of the ten registered packed formats with whole blocks per row. The parser derives tensor byte counts from the descriptors and checks offsets, row geometry, alignment and exact EOF. Unknown tensor roles and indices are rejected, including fused QKV, extra scaling tensors and projection biases.

| GGUF representation | Safetensors representation | Canonical RIF representation | Required transformation |
|---|---|---|---|
| Required U32 `dhir.embedding_length`, `feed_forward_length`, `block_count`, `context_length` (each prefixed by `dhir.`) | HF config width, intermediate size, hidden layer count and maximum positions | Corresponding native dimensions | Positive exact integer values |
| Required U32 `dhir.attention.head_count`, `head_count_kv`, `key_length`, `value_length` | Attention and KV head counts and shared head dimension | `attention.query_heads`, `kv_heads`, `head_dim` | Equal K/V widths, even head width and integer GQA group size |
| Required F32 `dhir.attention.layer_norm_rms_epsilon`, `dhir.rope.freq_base` | `rms_norm_eps`, `rope_theta` | `normalization.epsilon`, `rope.theta` | Finite positive FP32 |
| Optional U32 `dhir.vocab_size`, `dhir.rope.dimension_count` and string `dhir.rope.scaling.type` | Vocabulary, full rotary width, default RoPE | Embedding-derived vocabulary and default split-half RoPE | Cross-check explicit vocabulary and rotary width, require scaling type `none` if supplied |
| Implicit architecture and required Q/K norm tensors | Dhir model class, per-head RMSNorm and `silu` | Causal bias-free attention, pre-Sublayer RMSNorm, gated SiLU | Apply learned Q/K RMSNorm before RoPE |
| Presence of `output.weight` | Config and optional LM head | `tied_embeddings` and RIF alias or owner | Source tensor inventory determines ownership |
| Typed `tokenizer.*` records and embedded chat template | HF JSON assets and Jinja | GGTK v1 in RIF section `0x10` | Preserve records and template bytes |
| Publisher `general.sampling.*` fields | HF generation config | Descriptive conversion provenance | Preserve numeric values. CLI uses its explicit sampling settings. |

The official files omit explicit rotary width, activation, bias, normalization mode and tie flags. These semantics follow the publisher reference graph and source inventory. The adapter rejects unrecognized behavioral metadata including alternative normalization modes, layout tags, and expert configuration. [Producer audit](gguf-architecture-audit.md)
