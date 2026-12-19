# Rust Inference Format (RIF) 1.0

**Superseded by [RIF 1.1](RIF_FORMAT_SPEC_v1.1.md).** This specification is retained for historical artifacts and validation reports. Current tools require RIF 1.1. Reconvert the original checkpoint with `engine convert` to replace a 1.0 artifact.

RIF is a binary model container with the `.rif` extension. It identifies the
architecture and its configuration independently of tensor storage, and supports
multiple architectures and execution backends through the same container. This
specification defines the container and its canonical tensor bytes. Architecture
profiles define how names and configuration keys describe a specific model.

## 1. Wire conventions

All integers, checksums, and multibyte raw tensor elements are little-endian.
`u8`, `u16`, `u32`, and `u64` are unsigned integers of the indicated bit
width. Offsets and lengths count bytes. Ranges are half-open. Fields are packed
in the order shown. Reserved fields must be zero. All offset, length, product,
and alignment calculations must fit in an unsigned 64-bit integer.

`align64(x)` is the smallest multiple of 64 greater than or equal to `x`.
Every alignment gap consists entirely of zero bytes. A file ends immediately
after the last section's checksum. Readers must reject truncated files, trailing
bytes, unindexed gaps, and ranges that overlap or extend outside their container.

## 2. File header

The header occupies 32 bytes at offset zero.

| Offset | Type | Field | RIF 1.0 value |
|---:|---|---|---|
| 0 | 8 bytes | Magic | Hex `52 49 46 00 0D 0A 1A 0A` |
| 8 | u16 | Major version | 1 |
| 10 | u16 | Minor version | 0 |
| 12 | u32 | Section count | Number of directory entries |
| 16 | u64 | File length | Complete file size, including checksums |
| 24 | u32 | Header flags | Reserved |
| 28 | u32 | Directory checksum | CRC-32 over bytes 0 through 27 followed by the entire section directory |

The eight-byte signature and two version fields form a stable version prefix.

## 3. Section directory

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

RIF 1.0 treats optional contents as opaque bytes. All optional sections,
including unknown ones, obey the same range, alignment, and checksum rules.
Optional sections cannot change how the core sections are interpreted.
Application profiles can define payloads for these sections, as in the
[Hugging Face import profiles](HF_RIF_IMPORT_v1.md).
A future weight packing profile can provide acceleration data alongside
canonical weights and must specify how to bind and validate the packed bytes
against those weights. The canonical layout has no backend or vendor fields.

## 4. Model metadata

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

## 5. Tensor directory

The content begins with a `u32` record count followed by that many consecutive
records. There is no record padding or trailing data. Count zero is valid.
Each record has a 40-byte prefix followed by `rank` dimensions of type `u64`
and exactly `name_length` bytes of UTF-8 name.

| Record offset | Type | Field |
|---:|---|---|
| 0 | u32 | Nonzero tensor identifier |
| 4 | u16 | Name length in bytes |
| 6 | u8 | Rank, 0 through 32 |
| 7 | u8 | Storage kind. 0 owns bytes, 1 shares another tensor. |
| 8 | u16 | Logical dtype |
| 10 | u16 | Storage encoding |
| 12 | u16 | Physical layout |
| 14 | u16 | Reserved |
| 16 | u32 | Shared target ID, or zero for an owner |
| 20 | u32 | Reserved |
| 24 | u64 | Payload offset relative to canonical weight content |
| 32 | u64 | Payload length in bytes |
| 40 | `rank × u64` | Logical dimensions from outermost to innermost |
| `40 + 8 × rank` | bytes | Tensor name |

IDs and names are each unique within the artifact. Names are nonempty, contain
no U+0000, and compare by exact UTF-8 bytes with no normalization or case folding.
IDs are file-local and need not follow record order.

Rank zero is a scalar with one element. Any zero dimension makes a tensor
empty. The dimension list and logical dtype independently determine the
logical shape and precision.

| Dtype code | Name | Logical element representation | Raw bytes per element |
|---:|---|---|---:|
| 1 | F32 | IEEE 754 binary32 | 4 |
| 2 | F16 | IEEE 754 binary16 | 2 |
| 3 | BF16 | 1 sign bit, 8 exponent bits with bias 127, 7 fraction bits | 2 |
| 4 | U8 | Unsigned integer | 1 |
| 5 | I32 | Two's-complement signed integer | 4 |

BF16 uses the IEEE-style encodings for signed zero, subnormal values,
infinities, and NaNs. Floating-point bit patterns, including NaN payloads and
signed zero, are preserved in raw storage.

Encoding code 1 is **raw**. Each logical element is encoded directly in the
representation above. Layout code 1 is **dense row-major**. The last axis
varies fastest, with no per-row or per-element padding, strides, or tiling.
These are separate ID spaces. The only RIF 1.0 canonical combination is
encoding 1 and layout 1. Readers must reject unknown dtype, encoding, layout,
or storage kind values in core tensor records, even for empty tensors.

Compute the element width in bytes multiplied by all nonzero dimensions with
checked `u64` arithmetic, even for empty tensors. If any dimension is zero,
the final expected byte length is zero. Otherwise use the product. An owner
must record exactly that final length.

Traverse the owner records in directory order, skipping aliases. Start the
canonical weight cursor at zero. An owner's offset must equal
`align64(cursor)`, and the cursor advances to `offset + length`. Empty owners
follow the same alignment rule and occupy no bytes. Multiple empty owners may
share an offset. The final cursor equals the canonical weight content length.
The 64-byte boundaries locate byte payloads and impose no host pointer
alignment requirement on an API that reads an arbitrary byte slice.

Shared records store zero offset and zero length. The target ID must name an
owner, which may appear before or after its aliases. The shared record must
match its target's shape, dtype, encoding, and layout. Multiple aliases may
reference one owner. Self-references, chains, cycles, missing targets, and
shape reinterpretation are invalid. A tied weight is represented by such an
alias, with the architecture profile supplying any semantic meaning.

## 6. Integrity and compatibility

Use CRC-32/ISO-HDLC with reflected polynomial `0xEDB88320`, initial state
`0xFFFFFFFF`, and final XOR `0xFFFFFFFF`. For ASCII `123456789` the result
is `0xCBF43926`. The empty checksum is zero. Section CRCs cover exactly the
content bytes, including any internal tensor alignment padding. Inter-section
padding is checked for zero separately. Validate the directory CRC, every
section CRC, and all structural invariants before offering payload access.
CRC-32 detects accidental corruption. It provides no authenticity guarantee.

A RIF 1.0 reader rejects other major or minor versions with an explicit
unsupported-version error. A major increment may change incompatible wire
structures. A minor increment may introduce additive capabilities while
retaining the major version's structures. Later readers should continue
supporting 1.0. A publisher may emit additive optional sections in a 1.0
container when every 1.0 core interpretation remains valid. An unsupported
required section is an error. A reader may skip interpreting or preserve
optional content it does not recognize.

Section IDs `0x00000001` through `0x7FFFFFFF` are allocated by this
specification and its registered extensions. IDs `0x80000000` through
`0xFFFFFFFF` are for publisher-private optional sections, whose payloads should
include a publisher identifier to identify the namespace. Tensor dtype,
encoding, layout, storage kind and flag values outside the definitions above
are reserved for future specifications. Within a published version, registered
IDs keep their assigned meaning.

## 7. Native reader safety and resource policy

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
