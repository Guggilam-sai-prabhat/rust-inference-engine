# Rust Inference Format (RIF) 1.1

RIF 1.1 is the engine's native binary model format with the `.rif` extension.
It stores dense and block-quantized tensors in a hardware-neutral container.
Architecture profiles define how configuration and tensor roles describe a
model and use revisions independent of the container version.

Sections 1 through 4 and the container requirements in section 7 define the wire
format. Sections 5 and 6 describe the GGUF import profile and conversion
pipeline. The [conversion compatibility matrix](RIF_CONVERSION_COMPATIBILITY.md)
covers the current source adapters. The [superseded RIF 1.0 specification](RIF_FORMAT_SPEC_v1.md)
is retained for historical reference.

## 1. Container framing

Writers always emit major 1, minor 1. Readers reject other versions before
interpreting the rest of the header. For RIF 1.0, reconvert the original model
with `engine convert`. Published 1.1 dense and block-quantized artifacts remain
valid. Source adapters use the same writer and choose storage per tensor.

### Wire conventions

All integers, checksums, and multibyte raw tensor elements are little-endian.
`u8`, `u16`, `u32`, and `u64` are unsigned integers of the indicated bit
width. Offsets and lengths count bytes. Ranges are half-open. Fields are packed
in the order shown. Reserved fields must be zero. All offset, length, product,
and alignment calculations must fit in an unsigned 64-bit integer.

`align64(x)` is the smallest multiple of 64 greater than or equal to `x`.
Every alignment gap consists entirely of zero bytes. A file ends immediately
after the last section's checksum. Readers must reject truncated files, trailing
bytes, unindexed gaps, and ranges that overlap or extend outside their container.

### File header

The header occupies 32 bytes at offset zero.

| Offset | Type | Field | RIF 1.1 value |
|---:|---|---|---|
| 0 | 8 bytes | Magic | Hex `52 49 46 00 0D 0A 1A 0A` |
| 8 | u16 | Major version | 1 |
| 10 | u16 | Minor version | 1 |
| 12 | u32 | Section count | Number of directory entries |
| 16 | u64 | File length | Complete file size, including checksums |
| 24 | u32 | Header flags | Reserved |
| 28 | u32 | Directory checksum | CRC-32 over bytes 0 through 27 followed by the entire section directory |

The eight-byte signature and two version fields form a stable version prefix.

### Section directory

The section directory starts at byte 32 and has exactly `section_count` entries
of 24 bytes each. Entries appear in increasing physical offset order.

| Entry offset | Type | Field |
|---:|---|---|
| 0 | u32 | Section type |
| 4 | u32 | Flags. Bit 0 is **required**. Bits 1 through 31 are reserved. |
| 8 | u64 | Absolute section content offset |
| 16 | u64 | Content length, excluding its checksum |

Type zero is reserved. A type occurs at most once. The first content offset is
`align64(end_of_directory)`. Each subsequent content offset is
`align64(previous_offset + previous_length + 4)`. The four bytes immediately
after each section's content hold its CRC-32, even for a zero-length section.
Every file contains each core section with its required bit set. Core sections
can appear in any order.

| Type (hex) | Name | Requirement |
|---|---|---|
| 01 | Model metadata | Required |
| 02 | Tensor directory | Required |
| 03 | Canonical weight data | Required |
| 10 | Tokenizer vocabulary and configuration | Optional, payload reserved |
| 11 | Chat templates | Optional, payload reserved |
| 12 | Generation defaults | Optional, payload reserved |
| 13 | Quantization metadata | Optional, payload reserved |
| 14 | Backend-specific weight packing | Optional, payload reserved |

RIF treats optional contents as opaque bytes. All optional sections,
including unknown ones, obey the same range, alignment, and checksum rules.
Optional sections cannot change how the core sections are interpreted.
Application profiles can define payloads for these sections, as in the
[Hugging Face import profiles](HF_RIF_IMPORT_v1.md).
A future weight packing profile can provide acceleration data alongside
canonical weights and must specify how to bind and validate the packed bytes
against those weights. The canonical layout has no backend or vendor fields.

### Model metadata

Content is one UTF-8 JSON object with no BOM. JSON whitespace is allowed before
and after the object. Duplicate decoded keys are invalid at any depth. Numbers
must be finite. Profiles should use strings for integers outside the
interoperable JSON exact integer range when exact values must survive exchange
between representations.

| Key | JSON type | Required | Meaning |
|---|---|---|---|
| `architecture` | string | Yes | Case-sensitive architecture identifier |
| `configuration_version` | integer | Yes | Architecture profile configuration revision from 1 through 2³²−1 |
| `configuration` | object | Yes | Profile-defined model parameters |
| `provenance` | object | Yes | Source and conversion metadata, possibly empty |

An architecture identifier is at most 128 ASCII bytes and contains at least
two dot-separated segments. Each segment starts with `a` through `z` and
continues with lowercase ASCII letters, decimal digits, underscores, or
hyphens. Publishers use a namespace they control, such as a reversed domain.
The `org.rif` namespace is reserved for RIF-defined profiles.
`org.rif.fixture` identifies synthetic conformance data with unconstrained
configuration and tensor roles. Readers may inspect unknown architectures and
configuration revisions. Execution consumers must resolve both the architecture
identifier and configuration revision before interpreting tensor roles.

The provenance object admits the following optional members, each of which may
also be JSON null to indicate absence.

| Key | JSON type when present | Meaning |
|---|---|---|
| `source` | string | Source model identifier or URI |
| `source_revision` | string | Source revision such as a commit or release |
| `source_sha256` | string | 64 lowercase hex digits for the source artifact's SHA-256 |
| `conversion` | object | Converter details |

A conversion object contains required nonempty strings `tool` and `version`,
plus a required `parameters` object for converter-defined settings. The top-level
metadata, provenance, and conversion objects admit only the keys listed here.
Configuration and converter parameters admit profile-defined JSON keys and values.
Provenance is descriptive and does not authenticate the file.

### Checksums and reserved IDs

Use CRC-32/ISO-HDLC with reflected polynomial `0xEDB88320`, initial state
`0xFFFFFFFF`, and final XOR `0xFFFFFFFF`. For ASCII `123456789` the result
is `0xCBF43926`. The empty checksum is zero. Section CRCs cover exactly the
content bytes, including any internal tensor alignment padding. Inter-section
padding is checked for zero separately. Validate the directory CRC, every
section CRC, and all structural invariants before offering payload access.
CRC-32 detects accidental corruption. It provides no authenticity guarantee.

Unknown required sections are rejected. Readers may skip interpreting or
preserve unknown optional content, which remains subject to range, alignment,
and checksum validation.

Section IDs `0x00000001` through `0x7FFFFFFF` are allocated by this
specification and its registered extensions. IDs `0x80000000` through
`0xFFFFFFFF` are for publisher-private optional sections, whose payloads should
include a publisher identifier to identify the namespace. Tensor dtype,
encoding, layout, storage kind and flag values outside the definitions above
are reserved for future specifications. Within a published version, registered
IDs keep their assigned meaning.

## 2. Canonical tensor descriptors

The tensor directory starts with a little-endian `u32` record count followed by
that many consecutive records. Zero records are valid. IDs and names are
unique within the artifact. Names are nonempty UTF-8, contain no U+0000, and
compare by exact bytes. IDs are file-local and need not follow record order.
Dimensions are outermost to innermost.

| Record byte offset | Field | 1.1 interpretation |
|---:|---|---|
| 0 | `u32 id` | Unique nonzero ID |
| 4 | `u16 name_length` | Exact UTF-8 byte count |
| 6 | `u8 rank` | 0–32, subject to the storage constraints below |
| 7 | `u8 storage_kind` | 0 owner, 1 alias |
| 8 | `u16 dtype` | Logical scalar representation |
| 10 | `u16 encoding` | Raw or one fixed block encoding |
| 12 | `u16 layout` | 1 dense row-major, 2 row-major blocks |
| 14 | `u16 reserved` | Zero |
| 16 | `u32 shared_target` | Zero for owner, direct owner ID for alias |
| 20 | `u32 reserved` | Zero |
| 24 | `u64 payload_offset` | Relative to section `0x03` content |
| 32 | `u64 payload_length` | Encoded byte count excluding alignment gaps |
| 40 | `rank × u64`, then name bytes | Logical dimensions and exact name, no record padding |

| Dtype ID | Name | Logical representation | Raw bytes per element |
|---:|---|---|---:|
| 1 | F32 | IEEE 754 binary32 | 4 |
| 2 | F16 | IEEE 754 binary16 | 2 |
| 3 | BF16 | IEEE-style 1 sign bit, 8 exponent bits with bias 127, 7 fraction bits | 2 |
| 4 | U8 | Unsigned integer | 1 |
| 5 | I32 | Two's-complement signed integer | 4 |

- **Raw** uses encoding 1 and layout 1. The last axis varies fastest, with no per-row or per-element padding. A rank-zero tensor has one element. Multiply the element byte width by all nonzero dimensions with checked `u64` arithmetic. If any dimension is zero, the expected payload length is zero. An owner must record exactly the expected length. Preserve all float bit patterns, including NaNs and signed zero.
- **Block quantized** uses layout 2, one encoding from section 3, and logical dtype F32 (1). F32 defines the reference decoded scalar representation. On-disk scalar fields have the types specified by the encoding. A model may mix any legal descriptor combinations across tensors.
- Block tensors have rank 1–32 and all dimensions positive. The last dimension `C` is a whole multiple of `B`, the encoding's logical elements per block. Rank 1 is one row. Rank-zero and empty tensors use raw storage. There are no partial blocks, implicit tails, row padding, tiling, or cross-row blocks.
- Compute `R = product(shape[0..rank-1])` with empty product 1. In checked `u64`, validate `R*C`, then calculate `row_bytes = (C/B)*S` and `payload_length = R*row_bytes`, with `S` the encoded bytes per block. Check every multiply, add, align and any narrowing conversion before use. For flattened outer-row index `r` and inner column `c`, the containing block starts at `payload_offset + r*row_bytes + (c/B)*S` relative to the weight section. Within that block the element index is `c%B`.
- Traverse owners in tensor-directory order with a cursor starting at zero. Each offset equals `align64(cursor)`, then the cursor becomes `offset + payload_length`. Gaps are zero and covered by the weight section CRC. Empty owners follow the same alignment rule and may share an offset. The final cursor equals the weight section content length. Individual rows, blocks and fields may start at unaligned positions. Parse bytes explicitly and never rely on a host C/Rust ABI.
- An alias encodes offset and length zero. Shape, dtype, encoding and layout must match its direct owner, including full row and block geometry. Owner order is unrestricted relative to aliases. Alias resolution returns the same encoded bytes, including scales. Chains, cycles, self-references, missing targets, partial views and layout reinterpretation are invalid. An architecture profile assigns semantic ties independently of byte equality.

Backends may build transient execution layouts from the validated payload. Host-native structs, warp interleaving, vector tile padding, device alignment and backend IDs are outside the canonical tensor record. The Rust encoded-payload interface should return a descriptor plus bytes or a bounded stream. Only a raw F32 descriptor can support an F32 view under the API's alignment and byte-order rules.

## 3. Encoding registry and block bytes

The registry fixes block size, field offsets, bit packing and reconstruction for each RIF ID. The GGML type column records a proposed external mapping for section 5. The scalar reference decoder reconstructs individual blocks, with execution load and kernel support gated separately. [Pinned block definitions][blocks] · [Pinned GGML type IDs][type-ids]

| Encoding | RIF ID | GGML type | B | S (bytes) | Bits/value | Scale or affine parameter bytes/block | RIF 1.1 | GGUF import target |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Raw F32 / F16 / BF16 | 1 | 0 / 1 / 30 | 1 | 4 / 2 / 2 | 32 / 16 / 16 | 0 | Yes | 2C.3 |
| Raw U8 / I32 | 1 | — / 26 | 1 | 1 / 4 | 8 / 32 | 0 | Yes | Outside initial Llama weight profile |
| Q4_0 | `0x0100` | 2 | 32 | 18 | 4.5 | 2 | Yes | 2C.3 |
| Q4_1 | `0x0101` | 3 | 32 | 20 | 5 | 4 | Yes | 2C.3 |
| Q5_0 | `0x0102` | 6 | 32 | 22 | 5.5 | 2 | Yes | 2C.3 |
| Q5_1 | `0x0103` | 7 | 32 | 24 | 6 | 4 | Yes | 2C.3 |
| Q8_0 | `0x0104` | 8 | 32 | 34 | 8.5 | 2 | Yes | 2C.3 |
| Q2_K | `0x0110` | 10 | 256 | 84 | 2.625 | 20 | Yes | 2C.3 |
| Q3_K | `0x0111` | 11 | 256 | 110 | 3.4375 | 14 | Yes | 2C.3 |
| Q4_K | `0x0112` | 12 | 256 | 144 | 4.5 | 16 | Yes | 2C.3 |
| Q5_K | `0x0113` | 13 | 256 | 176 | 5.5 | 16 | Yes | 2C.3 |
| Q6_K | `0x0114` | 14 | 256 | 210 | 6.5625 | 18 | Yes | 2C.3 |
| Q8_K | Unassigned | 15 | 256 | 292 | 9.125 | 4 plus 32 bytes of sums | Deferred | Reject |

The selected K family is the modern 256-element form. Q8_K holds a float scale, signed byte quants and cached signed 16-bit group sums. The pinned implementation uses it for intermediate dot products and exposes no general `to_float` type trait for it. Keep it outside the canonical weight registry pending a persistent-weight use case and sum-validation rules. Reject Q8_1, obsolete codes, IQ/TQ/MX schemes, and backend-repacked variants under this registry. Names such as `Q4_K_M` label whole-model recipes. The per-tensor type controls every payload, including dense tensors in a model marketed as quantized. [K-quant introduction][k-pr] · [Pinned type traits][type-traits] · [Pinned recipes][recipes]

### 3.1 Field order

Each sequence begins at block byte 0 and is packed without padding. `f16` is IEEE 754 binary16 in little-endian order. `u32le` is a little-endian bit mask. `u8` and two's-complement `i8` arrays are in the listed byte order.

| Encoding | Fields in byte order, with byte offsets |
|---|---|
| Q4_0 | `0:d:f16, 2:qs:u8[16]` |
| Q4_1 | `0:d:f16, 2:m:f16, 4:qs:u8[16]` |
| Q5_0 | `0:d:f16, 2:qh:u32le, 6:qs:u8[16]` |
| Q5_1 | `0:d:f16, 2:m:f16, 4:qh:u32le, 8:qs:u8[16]` |
| Q8_0 | `0:d:f16, 2:qs:i8[32]` |
| Q2_K | `0:sc:u8[16], 16:qs:u8[64], 80:d:f16, 82:dmin:f16` |
| Q3_K | `0:hm:u8[32], 32:qs:u8[64], 96:sc:u8[12], 108:d:f16` |
| Q4_K | `0:d:f16, 2:dmin:f16, 4:sc:u8[12], 16:qs:u8[128]` |
| Q5_K | `0:d:f16, 2:dmin:f16, 4:sc:u8[12], 16:qh:u8[32], 48:qs:u8[128]` |
| Q6_K | `0:ql:u8[128], 128:qh:u8[64], 192:sc:i8[16], 208:d:f16` |

Every quantized `d`, `m` and `dmin` must be finite. Both signs of zero, negative scales, finite subnormals and all packed integer patterns are valid. Preserve the actual sign, scale and integer field bits during verification. Dense float bit-pattern rules are defined in section 2.

### 3.2 Reference reconstruction

The following formulas use zero-based indices and floor division for integers. `bit(b,n) = (b >> n) & 1`. Expand each binary16 field exactly to binary32. Perform each shown floating-point multiplication and addition/subtraction in order with binary32 round-to-nearest, ties-to-even and gradual underflow, with no fused operations, for reference decoding. An execution kernel may use its own arithmetic under its numerical conformance contract. The field order and formulas were checked against the pinned scalar implementation. [Pinned scalar decoder][scalar] · [Pinned Python decoder][python-quants]

**Legacy blocks, element `j = 0..31`.** For Q4 and Q5 use `n = (qs[j%16] >> (4*(j/16))) & 15`. Q5 extends `n` to `q = n + 16*bit(qh,j)`. Use the reconstruction formula for each encoding.

| Encoding | Value |
|---|---|
| Q4_0 | `d*(n-8)` |
| Q4_1 | `d*n + m` |
| Q5_0 | `d*(q-16)` |
| Q5_1 | `d*q + m` |
| Q8_0 | `d*qs[j]` |

**Q2_K and Q3_K, element `j = 0..255`.** Let `g=j/16`, `h=j/128`, `p=(j%128)/32`, `l=j%32`, and `lo=(qs[32*h+l] >> (2*p)) & 3`.

- Q2_K uses `s=sc[g]&15`, `m=sc[g]>>4`, and returns `(d*s)*lo - dmin*m`.
- Q3_K uses `s=((sc[g%8] >> (4*(g/8))) & 15) + 16*((sc[8+g%4] >> (2*(g/4))) & 3) - 32`. Use `q=lo - 4*(1-bit(hm[l],4*h+p))` and return `(d*s)*q`.

**Q4_K and Q5_K.** Let `g=j/32`, `l=j%32`, and `lo=(qs[32*(g/2)+l] >> (4*(g%2))) & 15`. Extract the six-bit scale `s` and minimum code `m` according to the group index.

| Group | `s` | `m` |
|---|---|---|
| `g < 4` | `sc[g]&63` | `sc[g+4]&63` |
| `g >= 4` | `(sc[g+4]&15) + 16*(sc[g-4]>>6)` | `(sc[g+4]>>4) + 16*(sc[g]>>6)` |

Use `q=lo` for Q4_K or `q=lo+16*bit(qh[l],g)` for Q5_K. Return `(d*s)*q - dmin*m`.

**Q6_K.** Let `h=j/128`, `p=(j%128)/32`, and `l=j%32`. Use `lo=(ql[64*h+32*(p%2)+l] >> (4*(p/2))) & 15`, `hi=(qh[32*h+l] >> (2*p)) & 3`, and `q=lo+16*hi-32`. Return `(d*sc[j/16])*q`.

## 4. Directory and weight example

For a synthetic `org.rif.fixture` artifact with all three records in the order below, the directory starts with little-endian count `03 00 00 00`.

| ID/name | Shape | Kind | Dtype | Encoding | Layout | Target | Offset | Bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 / `emb` | [2, 32] | 0 | 1 | `0x0100` | 2 | 0 | 0 | 36 |
| 2 / `gain` | [2] | 0 | 1 | 1 | 1 | 0 | 64 | 8 |
| 3 / `head` | [2, 32] | 1 | 1 | `0x0100` | 2 | 1 | 0 | 0 |

Each row below starts with a hexadecimal offset relative to record 1.

```text
00  01 00 00 00  03 00 02 00  01 00 00 01  02 00 00 00
10  00 00 00 00  00 00 00 00  00 00 00 00  00 00 00 00
20  24 00 00 00  00 00 00 00  02 00 00 00  00 00 00 00
30  20 00 00 00  00 00 00 00  65 6d 62
```

Section `0x02` content occupies `4 + 59 + 52 + 60 = 175` bytes. Section `0x03` starts at a 64-byte file boundary. Relative offsets 0–17 and 18–35 hold the Q4_0 blocks, 36–63 are zero, 64–71 hold two raw F32 values, and 72–75 hold the section CRC trailer. For example, a block beginning `00 3c 90` with its remaining 15 code bytes all `88` has `d=1`, `value[0]=-8`, `value[16]=1` and all other values zero. For a K-block example, Q4_K at `C=512` uses two 144-byte blocks per row. The second row begins 288 bytes into the payload without additional alignment.

For a complete file example, use this exact metadata without a terminal newline, both blocks equal to the example block above, and the dense values `1.0` and `2.0` (`00 00 80 3f 00 00 00 40`). Set required flags on all three entries. Zero-fill each inter-section gap.

```json
{"architecture":"org.rif.fixture","configuration_version":1,"configuration":{},"provenance":{}}
```

| Section | Absolute content offset | Content bytes | CRC-32 value |
|---|---:|---:|---|
| `0x01` | 128 | 95 | `0xc080c5ac` |
| `0x02` | 256 | 175 | `0x7b84196a` |
| `0x03` | 448 | 72 | `0x96ce11a9` |

The complete file is 524 bytes. The header's directory checksum is `0xd69cfbaa`. Write each checksum in little-endian order.

## 5. GGUF import profile (informative)

### 5.1 Admit the source before planning output

The initial converter accepts single-file little-endian GGUF v3. Read the literal `GGUF` magic and version bytes `03 00 00 00`. Report a recognized big-endian v3 prefix separately and reject it before reading typed payloads. Reject other versions and split-file inputs with an explicit diagnostic. The pinned endian utility handles only a subset of encodings and fields. Future big-endian support needs producer-specific fixtures for scale fields, Q5 legacy masks and byte-array bit planes. RIF itself always uses little-endian bytes, regardless of host. [Official GGUF specification][gguf] · [Pinned endian utility][endian]

Bound input file size, metadata, key/value and tensor counts, names, array lengths, nesting and alignment gaps before allocating. Reject duplicate keys or tensor names, invalid UTF-8 in typed strings, unrecognized metadata value tags, truncated records, and arithmetic overflow. For the initial profile require a regular file and canonical pinned-writer data placement. Use `general.alignment` as a positive power-of-two `u32` (default 32), apply an admission cap, and compute `data_start = align_up(end_of_tensor_infos, general.alignment)`. Resolve every offset relative to `data_start`. Require descriptor-order offsets to follow the aligned end of each preceding range, starting at zero. Check zero padding through the final aligned range and exact EOF for the admitted writer layout. Record any broader acceptance decision in the import profile. Reject overlaps and out-of-file ranges. A length comes from its tensor's checked shape and type, independent of the next offset. No weight data is read beyond that tensor's computed range. [Pinned GGUF I/O][gguf-io]

Read GGUF dimensions in fastest-to-slowest order and reverse their *descriptor list*. For example, `[h,q]` becomes `[q,h]`. This operation never transposes bytes. In the admitted subset `ne[0]` is the logical innermost extent and must be divisible by the source block size. Look up each `ggml_type` in the import table and require an exact mapping to the registered RIF block geometry or raw dtype. Check `general.quantization_version` against the admitted quantized encoding version. Require value 2 (typed `u32`) for the initial quantized subset. Missing or other quantization versions are unsupported for block tensors. Treat `general.file_type` as descriptive. [Official GGUF specification][gguf] · [Pinned GGML row sizing][type-traits]

### 5.2 Normalize architecture and roles

Start with the dense causal decoder subset of `general.architecture = "llama"` and the pinned standard Llama producer/loader convention. The normalized profile is `org.rif.llama`, configuration version **2**. Reuse the version 1 normalized fields and canonical names from the HF profile. Omit the source-specific `hugging_face_config` in version 2. This profile revision is independent of the RIF container minor version. Keep the HF importer on configuration version 1. A runtime that only recognizes version 1 must report unsupported profile revision for version 2.

Map required `llama.embedding_length`, `feed_forward_length`, `block_count`, `context_length`, `attention.head_count`, and `attention.layer_norm_rms_epsilon` (all under the `llama.` namespace) to the corresponding normalized fields. Resolve `vocab_size` from the embedding row count and cross-check declared vocab size and the token array length when present. Set `kv_heads` from `llama.attention.head_count_kv` or default it to `query_heads`. Resolve equal K/V head widths from `llama.attention.key_length` and `value_length` if present, each defaulting to `hidden_size/query_heads` with exact division when needed. Require positive sizes, even head width, `query_heads % kv_heads == 0`, and exact Q/K/V/O shapes. Read `llama.rope.dimension_count` or default it to head width and require the full width. Read `llama.rope.freq_base` or use 10,000. Require positive finite `theta` and RMS epsilon. Canonical `rope` is `{"theta": <number>, "layout": "split_half", "type": "default", "parameters": null}`. Accept absent or `none` scaling with no conflicting scaling parameters. Set causal attention, zero dropout, no learned Q/K norms, pre-sublayer RMSNorm, and gated SiLU MLP.

Require the expected tensor set for each layer and dimensions consistent with the normalized profile. The first mapping is bias-free, with raw normalization weights and raw or registered block encodings for matrices. Reject bias tensors, Q/K normalization, fused QKV, experts, adapters, multimodal tensors, partial RoPE, frequency factor tensors, unsupported scaling and unrecognized behavior-bearing architecture metadata. Keep an explicit allowlist for architecture metadata (including any accepted no-op defaults). Preserve recognized descriptive data without using it to infer tensor meaning. Dhir remains supported through the existing HF path. A GGUF Dhir adapter requires its own Q/K norm and RoPE mapping.

Use `h=hidden_size`, `i=intermediate_size`, `v=vocab_size`, `q=query_heads*head_dim`, and `k=kv_heads*head_dim`. For layer records the RIF prefix is `layers.N.`. Names and roles are drawn from the pinned upstream registry and the repository HF profile. [Pinned upstream names][names] · [Pinned Llama loader][loader] · [HF import profile](HF_RIF_IMPORT_v1.md)

| GGUF name | RIF name | RIF shape | Payload operation |
|---|---|---|---|
| `token_embd.weight` | `token_embedding.weight` | [v,h] | Identity |
| `output_norm.weight` | `output_norm.weight` | [h] | Identity |
| `output.weight` | `output.weight` | [v,h] | Independent owner if supplied, otherwise embedding alias |
| `blk.N.attn_norm.weight` | `layers.N.attention_norm.weight` | [h] | Identity |
| `blk.N.attn_q.weight` | `layers.N.attention.query.weight` | [q,h] | Normalize Q rows |
| `blk.N.attn_k.weight` | `layers.N.attention.key.weight` | [k,h] | Normalize K rows |
| `blk.N.attn_v.weight` | `layers.N.attention.value.weight` | [k,h] | Identity |
| `blk.N.attn_output.weight` | `layers.N.attention.output.weight` | [h,q] | Identity |
| `blk.N.ffn_norm.weight` | `layers.N.ffn_norm.weight` | [h] | Identity |
| `blk.N.ffn_gate.weight` | `layers.N.ffn.gate.weight` | [i,h] | Identity |
| `blk.N.ffn_up.weight` | `layers.N.ffn.up.weight` | [i,h] | Identity |
| `blk.N.ffn_down.weight` | `layers.N.ffn.down.weight` | [h,i] | Identity |

The pinned Llama loader uses the token embedding when the output tensor is absent. Synthesize a direct alias and set `tied_embeddings=true` in that case, inheriting the complete storage descriptor. If both tensors are present, keep independent owners and set `tied_embeddings=false`. The two records may have different encodings. A future source profile with an explicit tie and two source payloads must check matching descriptors and byte-identical canonical payloads. Reject mismatches, including numerically similar payloads with different encodings.

If tokenizer metadata is supplied, retain all typed `tokenizer.*` entries (including chat templates within that namespace) in profile-defined optional section `0x10`. The bundle starts with ASCII `GGTK`, `u16le` version 1, `u16le` reserved zero, then `u64le` count followed by exactly that many original little-endian GGUF v3 key/value entries in source order, without padding or trailing bytes. The entry grammar is the official GGUF metadata grammar. Apply the same bounded parse and duplicate-key rules as the source. Omit the bundle when no such entries exist. An execution frontend resolves tokenizer capabilities and validates tokenization parity separately. Templates remain inert during conversion. The HF asset format stays available to the HF profile. [GGUF tokenizer metadata and entry types][gguf]

### 5.3 Q/K projection order and RoPE

The pinned HF exporter maps split-half Q/K rows to interleaved pairs with a reshape and swap per head. Its Llama runtime rotates consecutive coordinates. A RIF Llama tensor uses split-half coordinates. Choose the interpretation through the admitted source profile. With absent `llama.tensor_data_layout` the initial profile uses the pinned standard Llama interleaved convention. That default is a profile contract for admitted producers. An explicit layout value is accepted only if a reviewed entry maps it unambiguously. The initial production importer rejects explicit unverified tags, including tags whose provenance is ambiguous. A documented source adapter with already split-half rows uses identity. Reject evidence that conflicts with the selected convention. Shape or encoding IDs alone cannot identify the row order, and an untagged nonconforming producer can be indistinguishable by inspection. Record the selected convention and source profile in provenance. [Pinned exporter][exporter] · [Pinned Llama RoPE dispatch][loader] · [Official layout metadata][gguf]

Let `D=head_dim`, `M=D/2`. With head index `a`, pair index `j∈[0,M)` and component `b∈{0,1}`, define `source_row=a*D+2*j+b`, `dest_row=a*D+b*M+j`. Read the source row at that index for the destination row, preserving the entire encoded row. Use query head count for Q and KV head count for K. For `D=8`, destination rows 0–7 come from source rows `0,2,4,6,1,3,5,7` within each head. A later bias-enabled profile must apply the same axis permutation to matching Q/K bias entries. Other tensors are identity for this profile. A future transform that permutes columns within a quantization group or changes group membership needs a separately specified lossless mapping or an explicitly authorized precision-changing conversion. The initial importer rejects such transforms.

With `P` the coordinate permutation above, verify `P·RoPE_interleaved(x,p) = RoPE_split_half(P·x,p)` for position `p` and the same frequency schedule. This preserves Q/K dot products because `P` is an orthogonal permutation applied within corresponding heads. The weight transform reorders rows while preserving every code and scale bit. RoPE theta, contexts and frequency schedule are validated independently from physical storage. [RoFormer][rope] · [Llama 2][llama-paper]

## 6. GGUF converter and fused readback (informative)

The RIF registry provides checked descriptor geometry and streaming block validation. The shared checkpoint plan accepts GGUF and Safetensors sources. The staged verifier reads each artifact once in physical order and compares it with private source snapshots. The general reader supports other section orders and snapshots external files. [Encoding registry](../engine-format/src/encoding.rs) · [Reader](../engine-format/src/reader.rs) · [Writer](../engine-format/src/writer.rs) · [GGUF source](../engine-format/src/checkpoint/gguf.rs) · [Conversion and publication](../engine-format/src/checkpoint/mod.rs) · [Fused readback](../engine-format/src/checkpoint/readback.rs)

1. **Capture.** Open the regular GGUF once and make a size-capped private disk snapshot. Parse and plan from that snapshot and retain its handle through verification. A source modified during capture can yield a different valid file. Use a trusted digest of the entire snapshot if publisher identity is required. Reuse the architecture's SnapshotExact policy. StableExact and DigestVerified require their separately stated guarantees.
2. **Plan.** Resolve source identity, validated ranges, per-tensor encoding/layout, row stride, explicit transform, expected names/shapes, alias targets, auxiliary sections, and final RIF offsets before output. Sort RIF names by UTF-8 bytes for deterministic IDs and owner order, matching HF practice. Record source tensor mapping, raw GGML IDs, operations, import profile and converter version in bounded provenance. Use standard RIF metadata and directory size caps before allocating.
3. **Write.** Use the canonical converter section order metadata, directory, weights, then optional sections in ID order. Transfer identity bytes by bounded range reads. Use complete blocks for scale validation and check exact source consumption. A legacy 64 KiB transfer buffer need not be a multiple of the encoded block length. Process `floor(capacity/S)*S` bytes per chunk or retain at most `S-1` carry bytes when scanning a stream. For Q/K, issue bounded positional or seek-based reads and emit destination rows in order. For rows smaller than the buffer, batch same-parity source rows per head using a bounded gather window. For larger rows, use slices of each row. This can increase source seeks and bytes physically read. Store no full tensor or decoded F32 array. Bound metadata, staging buffers and I/O read-ahead separately. Compute section CRCs as bytes are emitted.
4. **Verify.** Flush and sync the staged file, rewind its protected handle, check version and section framing, and compare configuration, provenance, names, shapes, encodings, layout, offsets and aliases with the plan. In one sequential scan of the staged output, check zero padding, block fields, CRCs, expected auxiliary bytes and EOF. Compare identity payloads exactly against the source snapshot. For Q/K, independently enumerate destination rows and remap them to checked source row segments. Compare every encoded byte to fresh reads from the snapshot. Give the verifier its own destination-to-source mapping derived from the profile formula. Where an adapter supports explicitly present tied-source bytes, compare them against the one owner stream. Verify synthesized aliases through the owner and its target relationship. A separate decoded differential test qualifies each transform and decoder.
5. **Publish.** Reuse same-volume private staging with trusted directory access and atomic no-clobber publication of the same verified file. Failures in reads, writes, flush, sync, verification or a racing publication must not replace an existing artifact. Release snapshots and staging on every failure path. Record logical process reads/writes, seeks, verification counts and peak memory separately from wall clock. File sync and atomic visibility have platform-specific durability semantics. Test the existing guarantees on Windows and Linux.

For snapshot mode, the idealized full-file traffic for GGUF size `S` and RIF size `O` is approximately `4S+2O` if each source byte is consumed once during each payload pass. The snapshot costs `S` extra disk bytes and private staging costs `O`. In the actual payload passes, metadata, gaps, read-ahead, duplicated source ties if supported and strided gathers change these counts. The staged RIF final verification pass reads exactly `O` logical bytes through the verifier. This design requires no whole-output snapshot on the staged path. [Conversion architecture](RIF_CONVERSION_ARCHITECTURE_v2.md) · [Measured HF fused pipeline](../validation/rif-conversion/io-optimization.md)

## 7. Rejection and capability boundaries

| Layer | Reject or report |
|---|---|
| Container | Reject unsupported versions or required sections, invalid descriptor IDs or combinations, wrong length, bad alignment, overflow, alias mismatch, invalid block scale, CRC failure, truncation and extra data. Check tensor IDs even when an alias owns no bytes. Assigned 1.1 encodings are part of full 1.1 validation. |
| GGUF adapter | Unsupported source version/endian/sharding/type/quantization version, architecture/layout/feature, or tensor role. Report the source name, type ID and relevant metadata or affected range. Distinguish an unsupported feature from malformed offsets, shapes or values and from limits or I/O errors. Preflight type and architecture failures before payload output. |
| Runtime loader | An unknown profile or revision fails before role resolution. A known profile still requires a backend implementation for each used role, encoding and operation (including embedding lookup and output projection for tied weights). Report the first unsupported role and encoding before execution. A reference F32 decode can be opt-in and budgeted while preserving canonical stored bytes. |

Readers must fail before granting payload access when any required validation fails. A reader may pre-parse a checksummed tensor directory before scanning weights, including for artifacts that put weight data first. The wire format does not prescribe which error to report when multiple checks fail. Unknown core encodings cannot be passed through as opaque weights. Unknown architectures can still be inspected when the whole container validates.

The Rust `write` entry point emits RIF 1.1 and accepts an explicit storage encoding in every `TensorInput`. The Safetensors and GGUF importers use this same writer. `TensorInfo::storage_encoding` resolves its packing and layout. `tensor_bytes`, `read_tensor`, and `copy_tensor` give the encoded byte representation, resolving aliases to their owner. `reference::decode_block` accepts exactly one block and one caller-owned output slice. Format validation checks the finite half fields in the encoded scan without invoking the decoder.

## 8. Conformance and validation

The design checks covered all ten reconstruction formulas and six Q/K permutation cases. The implementation compares Rust decoding against the pinned Python decoder on checked-in vectors and checks the worked file example byte-for-byte. The remaining real-model, GGUF parser and architecture-differential gates apply to later conversion milestones.

- **Wire regression.** Check the independent 1.1 golden artifacts byte-for-byte, including dense and mixed raw/block storage, forward aliases, empty/raw scalar cases and reordered core sections. Reject 1.0 with a reconversion diagnostic. Exercise slice, file and stream readers, the writer and inspector.
- **Block differential.** Generate pinned llama.cpp scalar-quantizer fixtures for every admitted encoding. Compare native Rust decoding with the pinned scalar decoder and an independently written reference or hand-computed vectors. Include nonuniform lanes and scale groups, high bits across byte boundaries, negative values, signed zero, f16 subnormals, and finite extremes. Observe the reference F32 operation order. Use a separately documented ULP policy if the upstream build contracts multiply/add. Preserve stored bytes exactly. Test identical inputs across host architectures and use explicit little-endian fixtures.
- **Architecture differential.** Use uniquely tagged rows and different Q and KV head counts, multiple blocks per row and odd chunk boundaries. Test identity, inverse-permutation/round-trip and swapped-direction rejection. Inject a deliberately wrong plan/row direction with valid CRCs. Test independent source versus staged bytes, then compare decoded per-role matrices and Q/K RoPE outputs at several positions and attention scores for a tiny GQA fixture. Test against the pinned reference on a deterministic real-model token sequence where supported. Record tolerances and tokenizer/profile prerequisites separately from byte equality.
- **Malformed and limits.** Test unknown/reserved IDs, impossible combinations, partial blocks even when the flat count is divisible, size/alignment overflow, malformed scales, nonzero padding, alias target/shape/encoding mismatches, truncated block and directory, invalid GGUF alignment/types/layout, duplicate keys and tensors, split/BE headers, bad EOF and corrupted CRC. Test maliciously inconsistent metadata with recomputed CRCs. Fuzz both descriptor and GGUF parsers under admission caps and assert bounded failure without panics.
- **I/O and publication.** Test short and late source reads, changed original after snapshot, output corruption, compare failure, no-clobber races and staging cleanup. Assert one physical-order traversal at the output reader interface, bounded resident payload buffering across tensor sizes, reproducible bytes, alias comparison counts and no decode or quantizer calls during conversion. Benchmark identity, permuted and mixed models and report seek/read amplification, RSS and time. Pin actual GGUF fixture revisions, hashes, exporter commands, build flags and per-tensor type/operation coverage. Include at least one real mixed K model within the admitted architecture subset.

## 9. Storage overhead

`8S/B` in the encoding matrix is the true payload cost per scalar, including in-block parameters. Q4_0's 2 scale bytes are 11.11% of each 18-byte block. Q4_K's 16 parameter bytes are 11.11% of its 144-byte block. Q2_K's 20 parameter bytes are 23.81% of its 84-byte block. A compatible GGUF tensor pays the same in-block cost in RIF, including after row reordering.

For `N` owner records with lengths `L_i`, the weight section content is `sum(L_i) + sum(alignment_gaps)`, with gap 0 before the first and at most 63 bytes before each later owner. Above the payload there are `32 + 24*T + 4*T` bytes for the file header, `T` section entries and their CRC trailers, plus section content and up to 63 bytes of zero padding before each section. The tensor directory content is `4 + sum(40 + 8*rank + name_length)` over all records. An alias costs just its descriptor and avoids duplicating the full tensor payload. Optional metadata and auxiliary assets contribute their actual lengths.

For a `[4096,4096]` Q4_K matrix, 65,536 blocks occupy 9,437,184 bytes (9 MiB), including 1 MiB of scale/minimum data. Raw F16 would occupy 32 MiB. The payload uses 28.125% of the F16 byte count before per-file overhead. For an illustrative 320-owner model with 320 rank-two records of 40-byte names, the directory is 30,724 bytes and tensor alignment adds at most 20,097 bytes. Source padding is discarded and the RIF gaps are rebuilt. A comparison with whole GGUF size also depends on each container's metadata, source alignment, and ties. These are calculated sizes.

## 10. Implementation milestones

| Milestone | Implementation | Exit evidence |
|---|---|---|
| 2C.2 | Native version dispatch, encoding registry, reader, writer, CLI and reference decoder. | See the [2C.2 validation report](../validation/rif-1.1/report.md). |
| 2C.3 | Add the bounded GGUF v3 parser and Llama adapter. Use a common source-range plan and existing publication/readback path. Implement identity streaming and packed-row Q/K reorder. Preserve typed tokenizer metadata under the reviewed profile. | Cover the full type table and tied-output handling. Verify every admitted payload byte and demonstrate rejection before publication. |
| 2C.4 | Qualify conformance on the pinned reference implementation and real dense/mixed K fixtures. Extend independent verification to published artifacts. Exercise platform publication and I/O/resource bounds, measure identity and Q/K paths. | Differential, negative and regression suites pass. Record fixture hashes and commands. Measure output-verification reads and memory on selected hosts. |
| 2C.5 | Harden the import CLI, document supported profiles and publish the compatibility report, fixtures and performance findings. Specify the runtime capability interface and validate its failure paths as part of the handoff. | User-facing diagnostics and capability matrix verified. Reference and optimized execution remain on the separate runtime track (M4 in the [conversion architecture](RIF_CONVERSION_ARCHITECTURE_v2.md)). |

## 11. Decisions for later milestones

1. Limit producer coverage claims to the fixtures and interleaved Q/K convention documented in the [2C.4 qualification report](../validation/gguf-conversion/qualification.md). Review any proposed expansion of the Llama configuration revision or behavior-bearing metadata allowlist separately.
2. Confirm whether initial scope should expand beyond the proposed single-file LE version-3 subset, plain full-head RoPE and bias-free Llama. Prioritize additional RoPE variants, explicit layout tags, tokenizer equivalence or Dhir conversion based on audited models.
3. Confirm the `GGTK` tokenizer payload and caps, including how runtime consumers discover tokenizer capabilities.
4. Decide how to expose optional scalar fallback and native kernels on the independent execution track.

## 12. Native reader safety and resource policy

The Rust API rejects malformed inputs without constructing typed views of
untrusted bytes. The borrowed-slice API validates a slice whose lifetime and
immutability are enforced by Rust. File and stream inputs are copied to a private
temporary file, then validated from that file. The reader keeps its handle
private. Read-only payload access uses bounded ordinary IO into caller-owned
outputs or returned buffers. The implementation never maps an externally
mutable file and contains no unsafe code. Replacing, editing, or truncating a
source after the snapshot completes cannot invalidate payload access.

The snapshot costs one artifact's worth of temporary storage. Choose a trusted
local snapshot directory with sufficient capacity. A source edited during the
copy can still yield a valid snapshot if its bytes happen to satisfy all
checks. For reproducibility use an already published stable artifact with a
trusted external digest. Streams must end at the declared byte length.
The OS and local access controls govern isolation of temporary handles.

These are implementation admission limits. The wire format imposes no defaults
for file sizes or object counts beyond the field widths and invariants above.

| Default native limit | Value |
|---|---:|
| File bytes | 1 TiB |
| Sections | 256 |
| Model metadata bytes | 1 MiB |
| Tensor directory bytes | 32 MiB |
| Tensor count | 100,000 |
| Tensor name bytes | 4,096 |
| Bytes in one owned payload read | 64 MiB |

Callers may adjust these limits. The parser also uses serde_json's recursion
limit. Streaming payload access bypasses the owned-read cap while retaining the
file cap and uses a fixed 64 KiB transfer buffer. Admission limits bound one
artifact. Callers handling concurrent untrusted inputs can set their own
aggregate disk, memory, and time budgets.

## References and design use

- The official GGUF specification defines typed metadata, fastest-axis-first descriptors, relative tensor offsets and alignment. These determine the bounded import parser and descriptor normalization. [GGUF specification][gguf]
- The pin for upstream implementation evidence is llama.cpp commit `e75ee11024befa163cbc0398f9e697e4b32c5f2c` (release b7642). Its block definitions, GGML type traits and two reference decoders fix field sizes, row geometry and reconstruction. Its endian utility and GGUF parser establish practical bounds for the initial importer. [Release][upstream] · [Block definitions][blocks] · [Type IDs][type-ids] · [Type traits][type-traits] · [Scalar decoder][scalar] · [Python decoder][python-quants] · [Endian utility][endian] · [GGUF I/O][gguf-io]
- The original K-quant pull request motivates the super-block and mixed-recipe design. Use the pinned implementation for the exact current byte layouts and per-tensor type IDs. [Original K-quant proposal and implementation][k-pr] · [Pinned model recipes][recipes]
- The pinned model registry, exporter and loader establish tensor roles, Q/K row direction and Llama's absent-output embedding reuse. [Model registry][names] · [HF exporter][exporter] · [Model loader and RoPE dispatch][loader]
- Rouhani et al., *Microscaling Data Formats for Deep Learning*, supports describing logical scalars separately from block sizes and shared scale fields. Heo et al., *Rethinking Channel Dimensions to Isolate Outliers*, motivates treating grouping axis as semantic and preserving it through conversion. RIF's selected bit encodings come from the upstream code. [Microscaling paper][mx] · [Channel grouping paper][adadim]
- Su et al., *RoFormer*, defines the rotation on paired coordinates and its use in attention. Touvron et al., *Llama 2*, describes grouped-query attention and why Q and KV head counts can differ. These inform the RoPE conjugacy and GQA conformance checks. [RoFormer][rope] · [Llama 2][llama-paper]

[gguf]: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
[upstream]: https://github.com/ggml-org/llama.cpp/releases/tag/b7642
[blocks]: https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/ggml/src/ggml-common.h
[type-ids]: https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/ggml/include/ggml.h
[type-traits]: https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/ggml/src/ggml.c
[scalar]: https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/ggml/src/ggml-quants.c
[python-quants]: https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/gguf-py/gguf/quants.py
[endian]: https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/gguf-py/gguf/scripts/gguf_convert_endian.py
[gguf-io]: https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/ggml/src/gguf.cpp
[recipes]: https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/src/llama-quant.cpp
[k-pr]: https://github.com/ggml-org/llama.cpp/pull/1684
[names]: https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/src/llama-arch.cpp
[loader]: https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/src/llama-model.cpp
[exporter]: https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/convert_hf_to_gguf.py
[mx]: https://arxiv.org/abs/2310.10537v3
[adadim]: https://arxiv.org/abs/2309.15531v4
[rope]: https://arxiv.org/abs/2104.09864v5
[llama-paper]: https://arxiv.org/abs/2307.09288
