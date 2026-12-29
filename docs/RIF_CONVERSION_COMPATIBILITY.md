# Native conversion compatibility and CLI

All adapters emit RIF 1.1. Dense weights retain their original precision. Reconvert the original checkpoint if an existing artifact reports RIF 1.0.

| Input | Architecture and features | Tensor storage | Output |
|---|---|---|---|
| Local Hugging Face Safetensors directory with `config.json` | Llama causal LM, including SmolLM2. Gated SiLU, GELU, GELU New or ReLU, configured projection biases, and split-half RoPE. Admitted RoPE types are default, linear, dynamic, YaRN, LongRoPE and Llama 3. Scaling parameters are preserved for runtime interpretation. | Raw F32, F16, BF16 | RIF 1.1, `org.rif.llama` configuration revision 1 |
| Local Hugging Face Safetensors directory with `config.json` | Dhir causal LM. Gated MLP, per-head Q/K RMSNorm, default split-half RoPE, optional attention biases and bias-free MLP. | Raw F32, F16, BF16 | RIF 1.1, `org.rif.dhir` configuration revision 1 |
| Local Hugging Face Safetensors directory with `config.json` | Dhir MoE causal LM (`dhir_moe` / `DhirMoeForCausalLM`). Sparse softmax top-k routed SwiGLU experts (no shared experts, no router bias), per-head Q/K RMSNorm, default split-half RoPE, bias-free attention and experts. | Raw F32, F16, BF16 | RIF 1.1, `org.rif.dhir_moe` configuration revision 1 |
| Single canonical little-endian GGUF v3 file | Standard bias-free Llama, causal grouped attention with equal K/V head widths, raw RMSNorm, gated SiLU, full-width unscaled RoPE. | Raw F32, F16, BF16 or Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K per matrix descriptor | RIF 1.1, `org.rif.llama` configuration revision 2 |
| Single canonical little-endian GGUF v3 file | Dense Dhir, bias-free causal GQA, per-head Q/K RMSNorm, gated SiLU and full-width split-half RoPE. | Raw F32, F16, BF16 norms. Matrix encodings use the same registry as Llama GGUF. | RIF 1.1, `org.rif.dhir` configuration revision 1 |
| Single canonical little-endian GGUF v3 file | Sparse Dhir MoE (`dhirmoe`), bias-free causal GQA, per-head Q/K RMSNorm, split-half RoPE, softmax top-k router, stacked `[E, rows, cols]` gated SiLU experts sliced losslessly into independent canonical per-expert owners. | Raw F32, F16, BF16 norms. Router and per-expert matrices use the same encoding registry as Llama/Dhir GGUF. | RIF 1.1, `org.rif.dhir_moe` configuration revision 1 |

Safetensors requires one weight file, a complete numbered shard set, or an index with exactly its declared shards and tensors. The converter rejects unsupported tensor roles, quantized checkpoint configurations, sliding-window attention, interleaved RoPE, and tensor parallelism other than 1. Declared tied outputs alias the embedding and any supplied tied head must match its bytes, shape and dtype. Custom model code is never executed. See the full role, shape and asset mappings. [Safetensors import profile](HF_RIF_IMPORT_v1.md)

GGUF requires canonical tensor placement, zero alignment gaps and exact EOF. Packed tensors require whole blocks per row, finite block parameters and `general.quantization_version` as u32 value 2. The per-tensor type is authoritative even when the publisher labels the file Q4_K_M. A missing output aliases the embedding. A supplied output always owns its storage. GGUF v1/v2, big-endian v3, split files, scaled or partial RoPE, fused QKV, projection biases, unknown behavior-bearing metadata, and encodings outside the table are unsupported. Per-head Q/K norms are required for dense Dhir and unsupported for Llama. Raw I32 is available in the RIF container. The GGUF adapter accepts the three raw floating-point types in the table. [GGUF profile, type IDs and parser caps](../validation/gguf-conversion/report.md)

The pinned Dhir-2B Safetensors and GGUF checkpoints pass exact payload verification through `org.rif.dhir` revision 1. As of Runtime 5D.3, the official Dhir-5B-A1.7B `dhir_moe` Safetensors checkpoint and `dhirmoe` GGUF checkpoints pass exact payload verification through `org.rif.dhir_moe` revision 1 (slicing stacked GGUF `[E, rows, cols]` expert tensors losslessly into independently addressable canonical per-expert owners without dequantizing or duplicating payload bytes). Unsupported MoE variants (shared experts, router biases, non-softmax routers, partial dense/MoE schedules) remain rejected explicitly. [Dhir architecture and artifact audit](../validation/runtime-5d1/architecture-audit.md) · [MoE architecture audit](../validation/runtime-5d3/moe-architecture-audit.md) · [MoE tensor mapping](../validation/runtime-5d3/tensor-mapping.md)

### GGUF Q/K producer convention

For Llama, use a producer known to store Q/K output rows interleaved within each head. With head width 8, RIF destination rows 0–7 receive source rows `0,2,4,6,1,3,5,7` within that head. Q and K use their respective head counts. The converter moves whole encoded rows, preserving all code and scale bits, and records the assumed source layout in provenance. Explicit `llama.tensor_data_layout` tags are rejected. Untagged files from producers using another row order can pass structural and byte comparison checks and yield incorrect model behavior. Confirm the producer before converting. [Producer convention and mapping](GGUF_RIF_COMPATIBILITY_AUDIT.md) · [Qualified publisher fixtures](../validation/gguf-conversion/qualification.md)

The publisher's dense Dhir exporter writes Q/K projection rows and Q/K RMSNorm channels in split-half order. The adapter imports each payload verbatim and requires both raw per-head norm tensors in every layer. Dense producer metadata supplies dimensions, RMSNorm epsilon and RoPE base. The architecture contract establishes causal unscaled full-width RoPE, no projection biases, and SwiGLU. An explicit alternative layout, incompatible scaling or unrecognized architecture metadata is rejected. See the required keys and every role. [Dense Dhir audit](../validation/runtime-5d2/gguf-architecture-audit.md) · [Tensor mapping](../validation/runtime-5d2/tensor-mapping.md)

For GGUF conversion reserve the source size plus the staged RIF size as temporary disk space beyond the original checkpoint. Dhir reuses the snapshot and exact staged readback pipeline. The `gpt2` / `dhir` GGTK profile uses unsplit ByteLevel BPE, GGUF whole-word added token IDs, and pre-merge skipping for bytes absent from its vocabulary. The embedded chat template and automatic special-token flags come from the source.

### Commands

Build with `cargo build --locked --release -p engine-format --bin engine`. Run the resulting `engine` binary from `target/release` or use `cargo run --locked --release -p engine-format --bin engine --` before the arguments.

```sh
engine convert --model ./hf-checkpoint --output hf.rif
engine convert --model model.gguf --output gguf.rif --snapshot-dir ./scratch
engine inspect --model gguf.rif
engine validate --model gguf.rif
engine validate --model gguf.rif --against model.gguf
engine validate --model hf.rif --against ./hf-checkpoint
```

- `convert` captures private snapshots, writes and syncs a private stage in the destination directory, checks the staged container and compares bytes exactly against the conversion plan and snapshots, then publishes to a new path. Use an existing trusted destination directory. An existing output is refused. Optional `--source` and `--source-revision` add provenance labels.
- `inspect` validates the entire container first. It prints the format version, architecture and configuration revision, metadata, sections, tensor IDs and names, shapes, logical dtypes, storage encodings and layouts, payload ranges and direct shared-owner IDs. Tokenizer availability reports presence of section `0x10`.
- `validate` validates container structure, geometry, aliases, section checksums, padding and packed block parameters. With `--against`, it also compares normalized profile metadata, descriptors, transformed payloads and imported auxiliary bytes with the local source. Provenance and publisher identity are outside the source comparison. Verify publisher identity separately against a trusted source digest when needed.
- All commands accept `--snapshot-dir DIR` and `--max-file-bytes N`. The default file limit is 1 TiB. For Safetensors it applies to the total weight files as well as the output. Structural and asset caps also apply. Quote paths with spaces and use a relative prefix such as `./` for names starting with `--`.
- Exit status 0 indicates success or help, 2 indicates invalid arguments, and 1 indicates an operation failure. Diagnostics name the rejected option, source version, architecture, feature, type, tensor or failing validation where available.

HF tokenizer files use HFAS v1 and GGUF typed tokenizer records use GGTK v1. Exact byte comparison covers their stored content. Running tokenization, verifying token IDs, selecting chat templates and establishing parity require a separately qualified tokenizer. [Runtime integration](RIF_RUNTIME_INTEGRATION.md) · [Current conformance](../validation/rif-consolidation/report.md) · [Historical performance measurements](../validation/gguf-conversion/handoff.md)
