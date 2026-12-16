# Milestone 1 — Dhir-2B real checkpoint validation

**PASS** — Run on December 16, 2026 using the existing Rust loader on the
public official model at https://huggingface.co/zenteiq-ai/Dhir-2B.
Pinned publisher revision: `7cbe444cd1e45e25197cfa0f683b2cb575858169`.
Neither the model nor its custom remote Python modeling code was executed.

## Full model comparison

| Shard | File bytes | Payload bytes | Tensors | Dtype | Published SHA-256 | Reference comparison |
|---|---:|---:|---:|---|---|---|
| model-00001-of-00002 | 3,213,050,712 | 3,213,023,744 | 234 | BF16 | PASS | PASS |
| model-00002-of-00002 | 847,318,896 | 847,310,336 | 76 | BF16 | PASS | PASS |
| **Total** | **4,060,369,608** | **4,060,334,080** | **310** | BF16 | PASS | PASS |

Both shards were retrieved in full, assembled, and checked against the model
publisher's SHA-256 hashes, not synthetic fixtures. Both were independently
read by official safetensors v0.8.0 and compared to native mmap tensor views.
All names, shapes, element encodings, byte offsets, lengths, metadata and
**4,060,334,080 payload bytes** matched exactly. The publisher's manifest and
config were checked against their API-reported Git blob IDs:
c4a44b9cc4fac7834a7eb8a226f6d365b739f78b (index) and
f62196d1964d8aff3e7cdff67bba135a5006e56e (config).

A separate Rust test-only example holds the two shard mappings alive in one
process, rejects duplicate tensor names, validates the actual tensor-to-shard
map and aggregate payload against the unchanged official index, and touches
each weight byte. All three runs passed. Stored element count: 2,030,167,040;
all 310 tensors are BF16. Combined deterministic byte sum across runs:
494806292371 (additional read-pass check; exact comparison is a separate test).

## Combined performance

Host: x86_64 Linux, Intel Xeon Platinum 8573C, 9 available logical CPUs,
~9.73 GiB host-visible RAM, Rust 1.100.1 optimized release build.
Three separate native-only processes; snapshot directory on workspace ext4,
not the default tmpfs /tmp. Cache state uncontrolled (previously read files).

| Metric | Measured result |
|---|---:|
| Median complete checkpoint open + manifest comparison | 4.131 seconds |
| Median full sequential payload scan after open | 2.490 seconds |
| Maximum process peak RSS after open | 1.523 MiB |
| Maximum process peak RSS after scan | 3.783 GiB |

Open time includes two private snapshot copies, validation and mmap, but
excludes download, build, full scan, and durable storage fsync. Low RSS after
open excludes kernel page cache; all model bytes are file-backed and demand-paged.
Full scan is not inference. Official reference comparison runs are separate,
not included in native RAM/timing. Snapshot storage requires approximately
another 4.06 GB of disk. Multi-shard benchmark is a conformance harness only,
not a production aggregate checkpoint loader or inference server.

## Negative tests and regression checks

- Real Dhir-2B first-shard 1 MiB prefix rejected as truncated.
- Additional publisher-index example rejected bad total size, duplicate tensor
  keys, and traversal shard names on a fixture derived from the previously
  tested SmolLM2 checkpoint.
- All 17 original tests pass; formatting and Clippy with -D warnings passed.
- Original engine runtime files are byte-identical to milestone 1.

The harness adds serde and serde_json as **test-only direct dependencies** of
engine-conformance (already in the lockfile) and a new example. No model or
backend code changed. Model files are not included in this archive.

## Milestone 2 implications

Dhir uses custom `DhirForCausalLM` architecture, tied embeddings, grouped-query
attention and per-head Q/K RMSNorm before RoPE according to the pinned model
configuration and source. These operations must be represented correctly in
any future Dhir decoder, beyond the first standard Llama-style conformance
target. We did not run logits, generation, GPU operations or KV-cache tests.
