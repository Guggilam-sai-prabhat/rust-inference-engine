# Hugging Face safetensors import profiles for RIF 1.1

```sh
cargo run --locked --release -p engine-format --bin engine -- \
  convert --model ./model-directory --output model.rif
```

The local directory needs `config.json` and either a single safetensors file,
a complete `model-00001-of-NNNNN.safetensors` sequence, or
`model.safetensors.index.json` with its referenced files. With an index, exactly
its declared shard set is imported. Each tensor in each selected shard must
occur exactly once in the manifest and in its designated shard. An index
`metadata.total_size` value, if present, must equal the sum of tensor payload
lengths. Shard paths are slash-separated relative names. Each component is
nonempty, contains only ASCII letters, digits, dots, underscores, or hyphens,
and cannot end in a dot.
Capability-relative file opening prevents manifest and symlink paths from
accessing files outside the opened model directory.

`--source` and `--source-revision` record the publisher and revision in RIF
provenance. With no explicit source, the converter uses the configuration's
`_name_or_path` if available. `--max-file-bytes` limits total safetensors input
bytes and the RIF output size. Use `--snapshot-dir` to select a trusted
disk-backed location for safetensors snapshots. Publication uses a temporary
file in the same trusted output directory and refuses to replace an existing
file. The converter syncs the completed contents before publishing them.

## Configuration schemas

Configuration version 1 recognizes `org.rif.llama` for `LlamaForCausalLM`
(including SmolLM2), `org.rif.dhir` for `DhirForCausalLM`, `org.rif.qwen2` for
`Qwen2ForCausalLM`, `org.rif.dhir_moe` for `DhirMoeForCausalLM`, and
`org.rif.olmoe` for `OlmoeForCausalLM`. Dense profiles describe a causal decoder
with gated SwiGLU MLP, pre-sublayer RMSNorm, and grouped-query attention; sparse
MoE profiles replace the dense MLP with a learned softmax top-k router and
independently addressable canonical per-expert projections (`layers.N.moe.*`).
`org.rif.qwen2` requires Q/K/V projection biases (bias-free output and MLP) and
rejects active sliding-window attention (`use_sliding_window = true`).
`org.rif.dhir` and `org.rif.dhir_moe` require per-head `[head_dim]` Q/K RMSNorm
before split-half RoPE; `org.rif.olmoe` requires full-projection
`[query_heads * head_dim]` / `[kv_heads * head_dim]` Q/K RMSNorm before head
reshape and split-half RoPE, preserves `norm_topk_prob` (default `false`), and
rejects `clip_qkv`. See [Model Architecture Compatibility](MODEL_ARCHITECTURE_COMPATIBILITY.md)
for the complete feature matrix. The converter never loads or executes custom
model code.

Normalized configuration fields include `vocab_size`, `hidden_size`,
`intermediate_size`, `layer_count`, `max_position_embeddings`,
`tied_embeddings`, and these objects:

| Object | Fields |
|---|---|
| `attention` | `causal`, `query_heads`, `kv_heads`, `head_dim`, `bias`, `dropout`, `qk_norm` |
| `rope` | `theta`, `layout`, `type`, `parameters` |
| `normalization` | `kind`, `epsilon`, `placement` |
| `mlp` | `kind`, `activation`, `bias` |

`hugging_face_config` contains the original parsed configuration with its token
IDs, model settings, and publisher extensions. Standard Llama RoPE parameter
objects are carried through without changing their numeric values. Dhir's
default RoPE is represented separately from these scaling variants. Unsupported
architectures, unrecognized tensors, inconsistent dimensions or tensor roles,
and incompatible checkpoint features cause conversion to fail.

## Tensor names and shapes

Let `h` be the hidden width, `i` the intermediate width, `v` vocabulary size,
and `d` the per-head width. Let `q = query_heads × d` and
`k = kv_heads × d`. Layer numbers start at zero. Every weight is copied in its
original row-major element order and original F32, F16, or BF16 encoding.
The safetensors descriptor determines the stored precision for each tensor.
The preferred compute dtype in the checkpoint configuration remains metadata.

| Source name | RIF name | Logical shape |
|---|---|---|
| `model.embed_tokens.weight` | `token_embedding.weight` | `[v, h]` |
| `model.norm.weight` | `output_norm.weight` | `[h]` |
| `lm_head.weight` | `output.weight` | `[v, h]` |
| `model.layers.N.input_layernorm.weight` | `layers.N.attention_norm.weight` | `[h]` |
| `model.layers.N.post_attention_layernorm.weight` | `layers.N.ffn_norm.weight` | `[h]` |
| `model.layers.N.self_attn.q_proj.weight` | `layers.N.attention.query.weight` | `[q, h]` |
| `model.layers.N.self_attn.k_proj.weight` | `layers.N.attention.key.weight` | `[k, h]` |
| `model.layers.N.self_attn.v_proj.weight` | `layers.N.attention.value.weight` | `[k, h]` |
| `model.layers.N.self_attn.o_proj.weight` | `layers.N.attention.output.weight` | `[h, q]` |
| `model.layers.N.self_attn.q_norm.weight` | `layers.N.attention.query_norm.weight` | `[d]` (`dhir`/`dhir_moe`) or `[q]` (`olmoe`) |
| `model.layers.N.self_attn.k_norm.weight` | `layers.N.attention.key_norm.weight` | `[d]` (`dhir`/`dhir_moe`) or `[k]` (`olmoe`) |
| `model.layers.N.mlp.gate_proj.weight` | `layers.N.ffn.gate.weight` | `[i, h]` (dense profiles) |
| `model.layers.N.mlp.up_proj.weight` | `layers.N.ffn.up.weight` | `[i, h]` (dense profiles) |
| `model.layers.N.mlp.down_proj.weight` | `layers.N.ffn.down.weight` | `[h, i]` (dense profiles) |
| `model.layers.N.mlp.gate.weight` | `layers.N.moe.router.weight` | `[E, h]` (MoE profiles) |
| `model.layers.N.mlp.experts.E.{gate,up}_proj.weight` | `layers.N.moe.experts.E.{gate,up}.weight` | `[ie, h]` (MoE profiles) |
| `model.layers.N.mlp.experts.E.down_proj.weight` | `layers.N.moe.experts.E.down.weight` | `[h, ie]` (MoE profiles) |

Enabled projection biases use the matching `.bias` names and shape
`[output_width]`. With tied embeddings, `output.weight` aliases the token
embedding. If the checkpoint contains both, their dtypes, shapes, and bytes
must match. Untied weights have independent records and payloads.

RIF IDs start at one in UTF-8 byte order of the internal names. The converter
records each internal name's source tensor name and zero-based shard index in
`provenance.conversion.parameters.tensors`. The shard array contains relative
paths, file sizes, and safetensors header metadata. For a synthesized tied
head, the source name and shard refer to the embedding. Relative names and
caller-supplied provenance keep conversion deterministic across locations.

## Optional section payloads

These encodings belong to the import profiles. The RIF container continues to
treat optional sections as opaque.

- The tokenizer section (type `0x10`) contains existing standard tokenizer
  files. The recognized names are `added_tokens.json`, `merges.txt`,
  `sentencepiece.bpe.model`, `special_tokens_map.json`, `spiece.model`,
  `tokenizer.json`, `tokenizer.model`, `tokenizer_config.json`, `vocab.json`,
  and `vocab.txt`.
- The chat section (type `0x11`) carries `chat_template.jinja` and
  `chat_templates/*.jinja` when available. An embedded template in
  `tokenizer_config.json` stays in that file. Import copies template text
  without rendering it.
- The generation section (type `0x12`) contains the original
  `generation_config.json` bytes when present.

The tokenizer and chat sections use an `HFAS` bundle. The first four bytes are
ASCII `HFAS`, followed by a little-endian `u16` version (1) and a `u16` file
count. Each entry is a little-endian `u16` name length, a little-endian `u64`
payload length, the exact UTF-8 relative name bytes, and the exact file bytes.
Entries are in name order. There is no record padding or trailing content.
Absent sections are omitted. The combined imported assets have a 64 MiB limit.

## Validation and storage

Conversion validates all shard headers with the native safetensors importer.
It keeps private on-disk snapshots and streams tensor bytes through bounded
buffers. The loader admits up to 1,024 shards and allocates at most 8 MiB of
combined shard read buffers. The converter syncs and rewinds its private
staged file. In one sequential readback it validates the RIF metadata and
tensor descriptors, checks all section CRCs, and compares tensor payloads
and auxiliary sections against the source. A synthesized tied tensor inherits
its verified owner's payload. An explicitly stored tied source tensor is
compared to the same owner bytes. The converter publishes the staged file
after validation succeeds. Peak extra disk usage
during conversion is approximately the total safetensors input bytes plus
the final RIF size. The snapshots are released after conversion. The standalone
verification tool also snapshots the published RIF and accepts any section
order supported by RIF 1.1.
