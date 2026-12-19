# Milestone 2B conversion conformance

The validation inputs were the deterministic tiny Llama fixture,
SmolLM2-135M at `93efa2f`, and the official Dhir-2B at `7cbe444`.
[SmolLM2-135M checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)
[Dhir-2B checkpoint](https://huggingface.co/zenteiq-ai/Dhir-2B/tree/7cbe444cd1e45e25197cfa0f683b2cb575858169)

All three downloaded safetensors files matched their recorded SHA-256
digests. [Reproduction instructions](reproduce.md)

## Method

Conversion time includes opening and snapshotting the inputs, writing and
syncing the RIF, reopening it, validating its checksums, comparing logical
tensors and auxiliary sections, and publishing it. Downloading, hashing,
building, and standalone verification are separate. Peak process memory
is the highest observed Windows peak working-set counter for the converter
process. It measures resident process memory and excludes the filesystem
cache. Disk requirements describe additional logical file contents during
conversion (safetensors snapshots plus the final-sized temporary RIF),
exclusive of existing inputs and filesystem overhead.

Measurements use optimized Rust 1.100.1 MSVC builds on Windows 10 x64 with
an Intel Core i5-10300H. Input and scratch files share the local volume.
Cache state and background I/O were uncontrolled.

The follow-up Dhir-2B run measures wall time, CPU time, and I/O at each
conversion phase. [Dhir-2B baseline profile](profile.md)

## Results

Source size counts the safetensors files, configuration, manifest when
present, and the imported auxiliary files.

| Checkpoint | Source bytes | RIF bytes | Conversion time | Peak working set | Extra conversion disk |
|---|---:|---:|---:|---:|---:|
| Tiny Llama | 1,933 | 4,374 | 0.136 s | 5,988,352 bytes | 5,878 bytes |
| SmolLM2-135M | 272,437,465 | 272,451,379 | 39.628 s | 12,640,256 bytes | 541,511,931 bytes |
| Dhir-2B | 4,067,206,462 | 4,067,196,523 | 853.130 s | 19,943,424 bytes | 8,127,566,131 bytes |

| Checkpoint | Shards | Source tensors | Logical RIF tensors | Source payload bytes matched exactly |
|---|---:|---:|---:|---:|
| Tiny Llama | 1 | 11 | 12 | 448 |
| SmolLM2-135M | 1 | 272 | 273 | 269,030,016 |
| Dhir-2B | 2 | 310 | 311 | 4,060,334,080 |

All conversions reopened and validated their RIF before publication. The
additional logical tensor in each artifact is the tied output projection.
The tiny fixture validates mixed F32, F16, and BF16 weights. SmolLM2-135M and
Dhir-2B validate the publishers' BF16 weights, tokenizer assets, and generation
configuration. The Dhir run also validates the standalone chat template bytes.

The standalone verifier reopened all three published artifacts and repeated
the exact comparisons. The Dhir check against both source shards took
608.654 s.

## Dhir-2B tensor coverage

| Source shard | Safetensors file bytes | Payload bytes | BF16 tensors |
|---|---:|---:|---:|
| `model-00001-of-00002.safetensors` | 3,213,050,712 | 3,213,023,744 | 234 |
| `model-00002-of-00002.safetensors` | 847,318,896 | 847,310,336 | 76 |
| Total | 4,060,369,608 | 4,060,334,080 | 310 |

The Dhir profile preserves each of the 28 layers' separate query and key
normalization weights and their per-head RMSNorm-before-RoPE semantics.
The published directory contains 56 BF16 Q/K norm tensors of shape `[128]`
and declares 16 query heads and 8 KV heads.
Source weights retain their BF16 element bits, shape, and semantic tensor
role. The tied output projection resolves to the original token embedding.
Exact comparisons cover the owned tensor payloads and the resolved alias.
No model code is executed during these checks.

The source configuration and manifest also matched Git blob IDs
`f62196d1964d8aff3e7cdff67bba135a5006e56e` and
`c4a44b9cc4fac7834a7eb8a226f6d365b739f78b`, respectively.

## Regression checks

The Windows x64 workspace passed 38 tests, including seven conversion
conformance tests. These cover mixed-precision preservation, deterministic
conversion, missing and duplicate manifest entries, mismatched shard
assignments and sizes, unsupported architectures and dtypes, shape mismatch,
tied-weight mismatch, and concurrent publication. A separate Windows junction
check confirmed that a manifest path through a reparse point outside the model
directory was rejected. Workspace formatting and Clippy with warnings denied
also passed.
