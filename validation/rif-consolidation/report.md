# Milestone 2C.6 RIF 1.1 consolidation

RIF 1.1 is the only native container emitted or accepted by the engine. Single-file Safetensors, sharded Safetensors and GGUF conversion use the same writer. The Llama and Dhir profile revisions, canonical tensor mappings, stored encodings, ties and auxiliary sections retain their existing semantics. Dense weights retain their source dtype and bit patterns. [RIF 1.1 specification](../../docs/RIF_FORMAT_SPEC_v1.1.md) · [Conversion compatibility](../../docs/RIF_CONVERSION_COMPATIBILITY.md) · [Runtime integration](../../docs/RIF_RUNTIME_INTEGRATION.md)

## Removed compatibility paths

- Removed the selectable container version, the dense-only 1.0 writer and the `write_with_version` entry point. The unified `write` takes one `TensorInput` per tensor with an explicit `TensorEncoding`.
- Removed version fields and branches from the validated index, tensor descriptor parsing, source adapters and staged readback. The common header parser recognizes the 1.1 prefix and returns a dedicated reconversion diagnostic for 1.0 before reading the section directory.
- Kept the shared snapshot, staged verification, CRC validation and atomic no-clobber publication paths. The common staged reader still compares source and output in one physical traversal of the stage. Runtime admission still resolves architecture ID and configuration revision separately from storage.
- Made the 1.1 specification self-contained. The 1.0 specification, original golden files and earlier validation reports remain historical records. The old dense fixture also exercises explicit legacy rejection.

## Golden and regression coverage

The Python standard-library generator emits `v11-dense.rif` and `v11-dense-reordered.rif` for raw storage and reordered sections. The native writer matches the dense golden byte-for-byte. The original 1.1 mixed fixture still matches the writer byte-for-byte and the prior worked and reordered 1.1 fixtures remain readable. Together the suite covers raw F32, F16, BF16, U8 and I32, all ten block encodings, scalar and empty tensors, forward aliases, opaque sections and structural rejections. Source-conversion tests assert RIF 1.1 framing for single and sharded imports, including deterministic repeated output. [Fixture generator](../../conformance/fixtures/rif/generate.py) · [Dense tests](../../conformance/tests/rif_dense.rs) · [Packed tests](../../conformance/tests/rif_v11.rs)

Existing conversion tests continue to exercise changed-source snapshots, exact staged verification with valid CRCs on intentionally incorrect output, one staged scan, the GGUF Q/K row transformation and no-clobber publication races. CLI tests reject a published 1.0 fixture and report how to reconvert it. [CLI tests](../../engine-format/tests/cli.rs) · [GGUF conformance tests](../../engine-format/src/checkpoint/gguf/tests.rs)

## Safetensors reconversion

The release converter used the locally retained Safetensors sources and provenance labels from the historical baselines. The SmolLM2 weight file and both Dhir-2B shards matched the recorded source SHA-256 digests. [Pinned source revisions and digests](../rif-conversion/reproduce.md)

| Source | Source tensors | Logical RIF tensors | Bytes compared through logical roles | Artifact bytes |
|---|---:|---:|---:|---:|
| Synthetic Tiny Llama | 11 | 12 | 512 | 4,374 |
| SmolLM2-135M | 272 | 273 | 325,653,120 | 272,451,379 |
| Dhir-2B, two shards | 310 | 311 | 4,597,204,992 | 4,067,196,523 |

In all three artifacts the only changed bytes were in the header version and directory checksum fields. A standard-library verifier independently matched all logical payloads to the corresponding Safetensors ranges. [Independent dense verifier](compare_dense.py) · [Historical Safetensors validation](../rif-conversion/report.md)

| Published file | SHA-256 |
|---|---|
| `target/rif-2c6/tiny.rif` | `adb4d656ca12287368895f067a1c8e547f6086ea3b017b05354688e4db4003ca` |
| `target/rif-2c6/smol.rif` | `2ec934ff7a146da56861e25f7f13c69aaf09826a30e5f65e98c51d933e3c8d89` |
| `target/rif-2c6/dhir.rif` | `0feb5af5be8796d6e89999afacbc14d687e1ddb07985f5f4fc76e422d5a497e5` |

## GGUF reconversion

The pinned SmolLM2-135M-Instruct Q4_K_M source matched the qualification manifest digest. The reconverted 105,481,298-byte artifact matched the previous qualification SHA-256, `1f5973b83738789f7a37ba2deedc1b8a25e80a775e9fa6b19e3f6ce64b4fd483`. With the original llama.cpp reader and decoder pin, independent comparison verified all source payloads, 23,040 reordered Q/K rows, 40,416 decoded binary32 values, the embedding alias and 12 tokenizer entries. The current CLI also reopened and validated the retained 2C.4 dense and mixed GGUF fixture artifacts. [Qualification manifest](../gguf-conversion/qualification-models.json) · [Independent GGUF verifier](../gguf-conversion/compare.py) · [Previous qualification](../gguf-conversion/qualification.md)

## Reproducing artifact checks

Reconvert the same local Safetensors checkpoints with the provenance labels and pinned sources recorded in the [Milestone 2B reproduction notes](../rif-conversion/reproduce.md). Use a new output path. For comparisons against the historical baselines, keep their original provenance labels so the section bytes can be compared directly. Run the standalone Python checker after conversion.

```sh
python -B validation/rif-consolidation/compare_dense.py \
  ./checkpoint ./historical.rif ./reconverted.rif
```

The checker parses the published artifact and source Safetensors files independently of Rust. It verifies the new directory CRC and every section CRC, compares the full directory and section bytes with the verified historical artifact, then compares every logical payload directly against its source shard. The logical byte totals include resolved output aliases. The legacy artifact is used as a qualification oracle by this script.

## Workspace validation

| Check | Windows x64 MSVC | Debian x64 under WSL |
|---|---|---|
| `cargo test --offline --locked --workspace --all-targets` | 70 passed | 71 passed |
| `cargo fmt --all -- --check` | Passed | Passed |
| `cargo clippy --offline --locked --workspace --all-targets -- -D warnings` | Passed | Passed |
