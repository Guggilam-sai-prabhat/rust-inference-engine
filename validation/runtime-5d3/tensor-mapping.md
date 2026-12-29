# Sparse MoE Canonical Tensor Mapping (`org.rif.dhir_moe`, Revision 1)

This document specifies the exact bidirectional tensor and metadata mapping between Hugging Face Safetensors (`dhir_moe`), GGUF v3 (`dhirmoe`), and native RIF 1.1 (`org.rif.dhir_moe`, configuration version 1).

Let `v = vocab_size`, `h = hidden_size`, `d = head_dim`, `q = query_heads × d`, `k = kv_heads × d`, `E = expert_count`, `i_e = expert_intermediate_size`, and layer index `L ∈ 0..layer_count - 1`, expert index `e ∈ 0..E - 1`.

## 1. Canonical Tensor Roles

### Shared Model & Attention Tensors

| GGUF tensor (`dhirmoe`, fastest-first dims) | Safetensors tensor (`dhir_moe`) | Canonical RIF 1.1 tensor (`org.rif.dhir_moe`) | RIF shape | Operation |
|---|---|---|---|---|
| `token_embd.weight` `[h, v]` | `model.embed_tokens.weight` `[v, h]` | `token_embedding.weight` | `[v, h]` | Identity copy |
| `output.weight` `[h, v]` (optional) | `lm_head.weight` `[v, h]` | `output.weight` | `[v, h]` | Independent owner if present/untied; alias to `token_embedding.weight` if omitted/tied |
| `output_norm.weight` `[h]` | `model.norm.weight` `[h]` | `output_norm.weight` | `[h]` | Identity copy (raw float required) |
| `blk.L.attn_norm.weight` `[h]` | `model.layers.L.input_layernorm.weight` `[h]` | `layers.L.attention_norm.weight` | `[h]` | Identity copy (raw float required) |
| `blk.L.attn_q.weight` `[h, q]` | `model.layers.L.self_attn.q_proj.weight` `[q, h]` | `layers.L.attention.query.weight` | `[q, h]` | Identity copy (split-half order) |
| `blk.L.attn_k.weight` `[h, k]` | `model.layers.L.self_attn.k_proj.weight` `[k, h]` | `layers.L.attention.key.weight` | `[k, h]` | Identity copy (split-half order) |
| `blk.L.attn_v.weight` `[h, k]` | `model.layers.L.self_attn.v_proj.weight` `[k, h]` | `layers.L.attention.value.weight` | `[k, h]` | Identity copy |
| `blk.L.attn_q_norm.weight` `[d]` | `model.layers.L.self_attn.q_norm.weight` `[d]` | `layers.L.attention.query_norm.weight` | `[d]` | Identity copy (split-half, raw float required) |
| `blk.L.attn_k_norm.weight` `[d]` | `model.layers.L.self_attn.k_norm.weight` `[d]` | `layers.L.attention.key_norm.weight` | `[d]` | Identity copy (split-half, raw float required) |
| `blk.L.attn_output.weight` `[q, h]` | `model.layers.L.self_attn.o_proj.weight` `[h, q]` | `layers.L.attention.output.weight` | `[h, q]` | Identity copy |
| `blk.L.ffn_norm.weight` `[h]` | `model.layers.L.post_attention_layernorm.weight` `[h]` | `layers.L.ffn_norm.weight` | `[h]` | Identity copy (raw float required) |

### Router & Per-Expert Tensors

| GGUF tensor (`dhirmoe`, fastest-first dims) | Safetensors tensor (`dhir_moe`) | Canonical RIF 1.1 tensor (`org.rif.dhir_moe`) | RIF shape | Operation |
|---|---|---|---|---|
| `blk.L.ffn_gate_inp.weight` `[h, E]` | `model.layers.L.mlp.gate.weight` `[E, h]` | `layers.L.moe.router.weight` | `[E, h]` | Identity copy (raw float or block matrix) |
| `blk.L.ffn_gate_exps.weight` `[h, i_e, E]` | `model.layers.L.mlp.experts.e.gate_proj.weight` `[i_e, h]` | `layers.L.moe.experts.e.gate.weight` | `[i_e, h]` | Safetensors: identity; GGUF: lossless contiguous slice `e` along outermost dim 0 |
| `blk.L.ffn_up_exps.weight` `[h, i_e, E]` | `model.layers.L.mlp.experts.e.up_proj.weight` `[i_e, h]` | `layers.L.moe.experts.e.up.weight` | `[i_e, h]` | Safetensors: identity; GGUF: lossless contiguous slice `e` along outermost dim 0 |
| `blk.L.ffn_down_exps.weight` `[i_e, h, E]` | `model.layers.L.mlp.experts.e.down_proj.weight` `[h, i_e]` | `layers.L.moe.experts.e.down.weight` | `[h, i_e]` | Safetensors: identity; GGUF: lossless contiguous slice `e` along outermost dim 0 |

## 2. Stacked Expert Slicing & Independent Addressability

In `zenteiq-ai/Dhir-5B-A1.7B-GGUF`, each layer stores its 12 experts in three rank-3 stacked tensors (`blk.L.ffn_{gate,up,down}_exps.weight`) produced by `torch.stack(experts, dim=0)`. Because GGUF reverses descriptor dimensions fastest-first (`ne[0] = cols`, `ne[1] = rows`, `ne[2] = E`), reversing the descriptor list yields row-major `[E, rows, cols]` where expert index `e` is the **outermost physical storage dimension**:

- Every row has exact encoded byte length `row_bytes = encoding.payload_len(dtype, &[cols])` with `cols % block_elements == 0`.
- Every expert slice occupies exact contiguous bytes `slice_bytes = rows * row_bytes` at source byte offset `tensor.offset + e * slice_bytes`.
- Splitting each rank-3 stacked tensor into `E` canonical RIF 1.1 per-expert owners (`339` GGUF tensors -> `1,263` canonical RIF owners on Dhir-5B) preserves **100% of packed block bytes verbatim** with **zero dequantization, zero requantization, and zero payload duplication**, while making every single expert independently addressable by `WeightResidencyManager` for selective streaming, caching, and eviction.
- The independent staged readback and `validate --against` verifier derives the expected stacked source tensor name, expert index `e`, and checked byte range `[e * slice_bytes .. (e + 1) * slice_bytes]` independently from the canonical RIF tensor name and parsed GGUF descriptor, and verifies complete, non-overlapping coverage of every stacked source tensor's payload.

## 3. Official Dhir-5B-A1.7B Per-Role Encoding Inventory

| Role | `BF16` Safetensors (1,263 tensors) | `Q8_0` GGUF -> RIF (339 -> 1,263) | `Q4_K_M` GGUF -> RIF (339 -> 1,263) |
|---|---|---|---|
| `token_embedding.weight` `[131072, 2560]` | `BF16` (`640.00 MiB`) | `Q8_0` (`340.00 MiB`) | `Q4_K` (`180.00 MiB`) |
| `output.weight` `[131072, 2560]` (untied) | `BF16` (`640.00 MiB`) | `Q8_0` (`340.00 MiB`) | `Q6_K` (`262.50 MiB`) |
| All 113 RMSNorm vectors | `BF16` (`297.2 KiB`) | `F32` (`594.4 KiB`) | `F32` (`594.4 KiB`) |
| `layers.L.attention.{q,k,v,o}.weight` (112) | `BF16` (`875.00 MiB`) | `Q8_0` (`464.84 MiB`) | `Q8_0` (`464.84 MiB`) |
| `layers.L.moe.router.weight` (28, `[12, 2560]`) | `BF16` (`1.64 MiB`) | `F32` (`3.28 MiB`) | `F32` (`3.28 MiB`) |
| `layers.L.moe.experts.e.{gate,up}.weight` (672) | `BF16` (`5,040.00 MiB`) | `Q8_0` (`2,677.50 MiB`) | `Q4_K` (`1,417.50 MiB`) |
| `layers.L.moe.experts.e.down.weight` (336) | `BF16` (`2,520.00 MiB`) | `Q8_0` (`1,338.75 MiB`) | 14 layers `Q6_K` (`516.80 MiB`) + 14 layers `Q4_K` (`354.38 MiB`) |
| **Total unique weight payload** | **`10,188,942,336 B` (`9.49 GiB`)** | **`5,415,852,032 B` (`5.04 GiB`)** | **`3,355,318,272 B` (`3.12 GiB`)** |
