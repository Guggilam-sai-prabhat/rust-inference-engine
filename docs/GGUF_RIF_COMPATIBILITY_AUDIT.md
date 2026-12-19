# Milestone 2C.0 — GGUF-to-RIF compatibility audit

**RIF 1.0 can preserve every tensor payload byte for a restricted GGUF subset. It cannot do so for GGUF in general.** A file qualifies only if every tensor has a supported scalar dtype, little-endian bytes, and element order that already matches its destination architecture profile. Common GGUF block quantizations have no canonical RIF 1.0 representation. Even an all-float Llama GGUF can fail the exact-copy requirement if its exporter reordered Q/K rows for RoPE. [RIF 1.0 specification](/D:/rust-inference/rust-inference-engine/docs/RIF_FORMAT_SPEC_v1.md:118) · [Upstream Llama exporter](https://github.com/ggml-org/llama.cpp/blob/master/conversion/llama.py)

This was a read-only audit of the independent Rust inference engine. I inspected the format and importer code and checked upstream GGUF sources. I made no code or specification changes, ran no conversions, and verified no GGUF fixtures.

## 1. GGUF versions and tensor payloads

The current engine accepts **no GGUF versions as input** because it has no GGUF parser. The source version does not need to match the RIF output version.

| GGUF input | Compatibility with RIF 1.0 |
|---|---|
| **v3 little-endian** | Best first target. Eligible tensors can be copied directly after descriptor and profile validation. |
| **v2 little-endian** | Same canonical payload compatibility for eligible tensors. Confirm the parser against a pinned v2 fixture before admitting this version. |
| **v3 big-endian** | A parser can recognize it, but supported multibyte tensor elements need byte swapping for RIF. Reject it in exact-copy mode. |
| **v1** | Historical wire layout. Upstream’s current reader rejects it. Any future support needs the historical grammar, type IDs, and fixtures. |

GGUF v2 widened counts and lengths, and v3 added big-endian support. Neither change defines the tensor’s architecture-specific element order. [GGUF version history](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md#version-history) · [Upstream GGUF reader](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/gguf_reader.py)

| GGUF tensor dtype | RIF 1.0 representation | Exact payload preservation |
|---|---|---|
| `F32` | Raw `F32` | Yes for little-endian, layout-compatible tensors. Big-endian elements require 4-byte swaps. |
| `F16` | Raw `F16` | Yes under the same conditions. Big-endian elements require 2-byte swaps. |
| `BF16` | Raw `BF16` | Yes under the same conditions. Big-endian elements require 2-byte swaps. |
| `I32` | Raw `I32` | Same wire-level compatibility as `F32`. The current Llama/Dhir import path admits only the three float types. |
| `I8`, `I16`, `I64`, `F64` | No matching canonical dtype | A cast changes the representation. Relabeling `I8` as RIF `U8` preserves octets but changes signedness and tensor meaning. GGUF’s `UINT8` metadata type does not define a standard `U8` tensor type. |
| Block-quantized types | No canonical encoding | No. RIF calculates storage as the scalar element width times the logical shape and accepts only raw, dense row-major encoding. |

For eligible tensors, copy raw bytes so float bit patterns, including NaN payloads and signed zero, survive. Reverse the GGUF dimension list to describe the same contiguous payload in RIF’s outermost-first convention. For example, GGUF `[hidden, vocab]` becomes RIF `[vocab, hidden]` without transposing the data. Rebuilding offsets, padding, and checksums changes the container while preserving each copied payload. [RIF wire dtype and size checks](/D:/rust-inference/rust-inference-engine/engine-format/src/wire.rs:29) · [GGUF type IDs](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h) · [GGUF shape interpretation](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/gguf_reader.py)

**Unsupported common quantizations** include `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K` through `Q6_K`, `Q8_K`, and the `IQ*` and `TQ*` families. Newer formats such as `MXFP4` and `NVFP4` have the same RIF limitation. Inspect the type on **every tensor descriptor**. `Q4_K_M` is a mixed file preset, so a file-level label cannot determine each tensor’s encoding. Dequantization would produce different payload bytes. [Upstream tensor types, file presets, and block sizes](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/constants.py)

## 2. Metadata and tokenizer compatibility

| GGUF data | RIF 1.0 destination |
|---|---|
| General identity and source fields | Verified source identifiers and revisions can populate `provenance.source` and `source_revision`. Put descriptive fields such as title, author, license, and tags under `provenance.conversion.parameters`. Record a source SHA-256 when it is computed or verified against the captured artifact. |
| Source format and storage descriptors | Record GGUF version, byte order, alignment, file type, quantization version, and original tensor names/types in conversion parameters as needed. Source alignment and file type describe the input. The RIF writer computes its own offsets and padding. |
| Architecture metadata | Normalize understood execution settings into `configuration`. Preserve additional source fields in conversion parameters or an opaque section. Retaining a field there does not implement its execution semantics. |
| Tokenizer | Section `0x10` can carry a GGUF import-profile payload for model and pre-tokenizer identifiers, token strings, scores, token types, merges, added tokens, special-token IDs, and flags. If `tokenizer.huggingface.json` exists, its embedded JSON bytes can be bundled as `tokenizer.json` using the existing HFAS format. Vocabulary and merges alone do not establish equivalence to the original HF tokenizer. |
| Chat and generation | A GGUF chat template can be stored as text in `0x11`. `general.sampling.*` can be retained in `0x12` under a defined payload contract. Any mapping to HF generation configuration needs field-by-field semantic checks. |

The core metadata schema has fixed top-level, provenance, and conversion keys. The configuration and conversion-parameter objects can hold JSON-compatible GGUF values, subject to the default 1 MiB metadata limit. Exact typed metadata needs an explicit encoding for integer widths, array element types, and floating-point bit patterns. Use decimal strings for wide integers when exact cross-reader interchange matters, or preserve the original typed records in a bounded opaque section. The current importer writes HF tokenizer/chat bundles and original HF generation JSON. A native GGUF tokenizer payload would need its own import-profile contract. [RIF metadata implementation](/D:/rust-inference/rust-inference-engine/engine-format/src/metadata.rs:7) · [HF auxiliary payload definitions](/D:/rust-inference/rust-inference-engine/docs/HF_RIF_IMPORT_v1.md:97) · [GGUF metadata keys](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/constants.py)

## 3. Architecture and tensor mapping

For a verified dense Llama variant, map `general.architecture=llama` to `org.rif.llama` configuration version 1. Within the `llama.*` namespace, map `embedding_length`, `feed_forward_length`, `block_count`, and `context_length` to hidden size, intermediate size, layer count, and maximum positions. Map `attention.head_count` and `attention.head_count_kv` to query/KV heads and `attention.layer_norm_rms_epsilon` to the normalization epsilon. Cross-check vocabulary size against embedding rows and, where present, the tokenizer count. Resolve head width from validated tensor shapes and attention metadata, then check RoPE dimensions, base, scaling, and pairing against the profile. The architecture tag alone does not establish that the model is dense or profile-compatible. [GGUF architecture metadata](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md#architecture-specific-metadata) · [Current profile validation](/D:/rust-inference/rust-inference-engine/engine-format/src/checkpoint/architecture.rs:82)

| GGUF tensor | Current RIF tensor |
|---|---|
| `token_embd.weight` | `token_embedding.weight` |
| `output_norm.weight`, `output.weight` | Same names |
| `blk.N.attn_norm.weight`, `blk.N.ffn_norm.weight` | `layers.N.attention_norm.weight`, `layers.N.ffn_norm.weight` |
| `blk.N.attn_{q,k,v,output}.weight` | `layers.N.attention.{query,key,value,output}.weight` |
| `blk.N.ffn_{gate,up,down}.weight` | `layers.N.ffn.{gate,up,down}.weight` |

Apply the same projection mapping to `.bias` only where the profile supports the complete bias set. For the verified Llama convention where an absent `output.weight` means tied embeddings, synthesize a RIF alias to `token_embedding.weight`. Preserve a present output as an owner unless tying is established. If both source tensors are explicitly present and declared tied, verify both against the owner bytes before publication. Reject unmapped tensors such as extra RoPE factors, fused QKV, or expert weights for this initial profile. [GGUF tensor names](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md#standardized-tensor-names) · [Upstream Llama tensor loader](https://github.com/ggml-org/llama.cpp/blob/master/src/models/llama.cpp) · [RIF names, shapes, and ties](/D:/rust-inference/rust-inference-engine/docs/HF_RIF_IMPORT_v1.md:59)

**Q/K is the principal dense-layout gate.** The current RIF importer copies HF Q/K bytes unchanged and declares `split_half` RoPE. The upstream Llama GGUF exporter permutes Q/K projection rows and corresponding biases. For those files, mapping to the existing RIF profile requires the inverse permutation, which preserves element bits but changes their order in the payload. An exact adapter must establish the source convention from a pinned producer or a validated fixture. Matching names and shapes cannot distinguish the two orders. [RIF RoPE configuration](/D:/rust-inference/rust-inference-engine/engine-format/src/checkpoint/architecture.rs:329) · [Upstream Llama exporter](https://github.com/ggml-org/llama.cpp/blob/master/conversion/llama.py)

The Dhir profile also requires learned per-head query/key RMSNorm weights of shape `[head_dim]` and pre-RoPE semantics. The repo has a Safetensors reference for Dhir, but this audit did not establish a GGUF producer contract for it. Before mapping any GGUF to `org.rif.dhir`, confirm the architecture identifier, Q/K norm names and coordinate order, normalization placement and epsilon, RoPE convention, and tied-output behavior against a known Dhir checkpoint. Other GGUF architectures may fit the generic RIF container as inspectable artifacts, but need an architecture profile to establish tensor roles. Model execution is still scaffolded in this checkout. [Dhir profile](/D:/rust-inference/rust-inference-engine/docs/HF_RIF_IMPORT_v1.md:28) · [Engine scope](/D:/rust-inference/rust-inference-engine/README.md:1)

## 4. Smallest implementation plan

1. **Start with single-file, little-endian v3 and one verified dense profile.** Snapshot the regular input file once under the existing `SnapshotExact` policy. Parse the captured bytes with explicit bounds for metadata, strings, arrays, and descriptors. Validate alignment, checked payload ranges, uniqueness, and coverage. Verify alignment and trailing-padding rules against the pinned upstream reader and fixtures before finalizing admission. Reject split files, unsupported tensor types, unmapped roles, and unknown row conventions before staging.
2. **Share the existing conversion path at the tensor-source boundary.** Supply normalized descriptors, bounded readers that can be reopened for comparison, metadata, and optional sections. Reuse the current profile shape and tie checks after separating them from HF config parsing. Feed the existing `TensorInput` and `SectionInput` APIs and preserve Safetensors output ordering. `SnapshotSafetensors` is format-specific. Reuse its private-snapshot policy and bounded I/O pattern.
3. **Reuse fused readback and publication.** The checkout already streams into private staging on the output filesystem, syncs the file, and checks descriptors, metadata, padding, CRCs, auxiliary sections, and literal source bytes in one readback before `persist_noclobber`. Parameterize the existing verifier over the source readers so GGUF goes through that same path. [Conversion staging and publication](/D:/rust-inference/rust-inference-engine/engine-format/src/checkpoint/mod.rs:80) · [Fused readback](/D:/rust-inference/rust-inference-engine/engine-format/src/checkpoint/readback.rs:10)
4. **Gate admission with pinned fixtures.** Compare descriptors and payload ranges with an independent GGUF reader. Include an identity-layout mixed-float file, a Q/K-permuted Llama file, a mixed-quantized file, big-endian data, and tied and untied outputs. Confirm tokenizer equivalence against the source tokenizer if the adapter claims reconstruction. Check failed verification and concurrent publication through the shared path.

## 5. Format decision

**Keep RIF 1.0 unchanged for the strict dense subset.** A documented optional payload can carry GGUF metadata and tokenizer data within the existing format. If dense tensors need to retain GGUF-specific Q/K ordering, a separately defined architecture profile or configuration revision could express that ordering without changing the container, provided consumers implement those semantics.

**Canonical block-quantized tensors require a future RIF specification version.** An additive minor revision is a candidate if it keeps the current wire structures and defines encoding IDs, block layouts, byte order, row/block constraints, size calculation, and alias validation. The current reader would explicitly reject that revision. Opaque sections can archive source bytes, but cannot make them canonical model tensors. The conversion architecture’s proposed decode path therefore falls outside the exact-copy scope. The first adapter should reject any file for which it cannot preserve every tensor payload and its declared meaning. [RIF compatibility rules](/D:/rust-inference/rust-inference-engine/docs/RIF_FORMAT_SPEC_v1.md:189) · [Proposed M2C decode path](/D:/rust-inference/rust-inference-engine/RIF_CONVERSION_ARCHITECTURE_v2.md:179)