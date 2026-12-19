# Milestone 2C.3 native GGUF conversion

`engine convert --model model.gguf --output model.rif` converts the admitted
GGUF profile to RIF 1.1. The Rust converter has no llama.cpp runtime dependency.
The same command accepts a Hugging Face checkpoint directory and emits RIF 1.0
for that source. The 1.0 golden artifact and the Safetensors conversion suite
passed on both tested platforms.

## Scope and audit reconciliation

The standalone 2C.0 audit was unavailable in the checkout, Git history and
nearby workspace search. The implementation reconciles the type IDs, geometry,
scales, aliases and version gate in the checked-in RIF 1.1 specification with the
2C.2 wire implementation and report. The initial producer contract is the
standard pinned Llama convention. The checks below establish compatibility for
the named fixtures. Broader producer and model coverage remains pending the
audit and Milestone 2C.4. [RIF 1.1 specification](../../docs/RIF_FORMAT_SPEC_v1.1.md) · [2C.2 validation](../rif-1.1/report.md) · [Pinned Llama exporter](https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/convert_hf_to_gguf.py)

The [2C.4 qualification report](qualification.md) records the later reconciliation with the original audit and the expanded real-model checks.

| GGUF input | GGML type ID | RIF storage |
|---|---:|---|
| F32 | 0 | Raw F32 |
| F16 | 1 | Raw F16 |
| BF16 | 30 | Raw BF16 |
| Q4_0 | 2 | `0x0100` |
| Q4_1 | 3 | `0x0101` |
| Q5_0 | 6 | `0x0102` |
| Q5_1 | 7 | `0x0103` |
| Q8_0 | 8 | `0x0104` |
| Q2_K | 10 | `0x0110` |
| Q3_K | 11 | `0x0111` |
| Q4_K | 12 | `0x0112` |
| Q5_K | 13 | `0x0113` |
| Q6_K | 14 | `0x0114` |

| Feature | Initial compatibility |
|---|---|
| File framing | One regular little-endian GGUF v3 file. Descriptors follow canonical writer order with zero alignment gaps and exact aligned EOF. |
| Tensor storage | Each descriptor supplies its own type. Block rows require whole blocks, finite binary16 parameters and typed `general.quantization_version = 2`. Q8_K, Q8_1, integer weights, IQ/TQ/MX, obsolete types and backend-repacked types are rejected. |
| Architecture | Bias-free causal Llama decoder with grouped-query attention, gated SiLU, raw RMSNorm weights and full-width plain RoPE. Dhir GGUF, experts, adapters, fused QKV, Q/K norms, bias, multimodal roles, partial RoPE, scaling and unknown behavior-bearing metadata are rejected. Dhir Safetensors uses the existing profile. |
| Q/K source layout | Interleaved rows for untagged files under the standard producer contract. Explicit layout tags are rejected. The importer cannot infer row ordering from an untagged file's shapes or types. |
| Output weights | Missing output projection becomes an embedding alias. A supplied projection remains an independent owner with its own descriptor. |
| Metadata | RIF `org.rif.llama` configuration version 2. Recognized descriptive fields go into provenance. All admitted typed `tokenizer.*` entries are copied into `GGTK` v1 in optional section `0x10`, in their original order. Templates are inert. |

The [parser](../../engine-format/src/checkpoint/gguf/parse.rs) caps the GGUF
metadata header at 64 MiB, with at most 65,536 entries, 4 MiB per string,
4,000,000 elements per array, four levels of arrays and 4,096 elements in
retained descriptive lists. GGUF tensor descriptors have rank 1–4, names
up to 64 bytes and a default 32 MiB directory limit. Alignment defaults
to 32 and admits powers of two through 1 MiB. The existing limits default
to 1 TiB per input or RIF artifact, 100,000 tensors, and 1 MiB of serialized
RIF model metadata. The tokenizer bundle is bounded by the source metadata
cap. The CLI exposes the file size limit and snapshot directory.

## Conversion and verification

The [Llama adapter](../../engine-format/src/checkpoint/gguf/llama.rs) normalizes
shapes and tensor roles before the writer emits bytes. A private disk snapshot
supplies both payload passes. Identity tensors stream unchanged. For Q and K,
the writer gathers bounded windows of source rows and copies complete encoded
rows into split-half order. Rows wider than half the 64 KiB gather buffer stream
in slices. The writer and verifier share RIF's block and descriptor validators.
During the single forward staged read, verification independently selects Q/K
roles and calculates the source row from the destination coordinate. The
verifier compares every encoded byte, checks auxiliary content, CRCs, padding
and EOF, and permits publication only after that comparison succeeds. The
destination uses the existing atomic no-clobber path. [Conversion architecture](../../docs/RIF_CONVERSION_ARCHITECTURE_v2.md)

Source capture retains the bytes observed during the copy. GGUF provides no
per-payload integrity check here, so arbitrary changes to valid code bits need
an authenticated external source digest to detect. A finite-scale payload with
valid framing is faithfully imported. Tokenizer behavior and quantized
inference are separate runtime work.

## Conformance

The checked-in GGUF fixtures use the pinned llama.cpp Python writer with Python 3.12.1 and NumPy 1.26.4. The mixed
fixture includes all 13 encodings, two layers with different Q/K
storage types, four query heads, two KV heads, two or more packed blocks per
projection row, a forward embedding alias and typed tokenizer metadata.
The dense fixture covers an explicitly supplied BF16 output and a distinct F16
embedding, optional metadata defaults, and dense packed-row conversion.
The Rust tests compare quantized Q/K decoding bit-for-bit with the pinned
upstream vectors, then compare grouped attention scores after RoPE at three
position pairs. They also exercise wide rows and detect an incorrect writer
transform even when its output has valid CRCs. Malformed variants cover framing,
duplicates, counts, alignment, ranges, overflow, array types and lengths,
invalid UTF-8, nonfinite block parameters, profile exclusions, snapshot
stability and no-clobber publication races. [Fixture generator](../../conformance/fixtures/gguf/generate.py) · [Pinned GGUF writer](https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/gguf-py/gguf/gguf_writer.py)

| Fixture | Bytes | SHA-256 |
|---|---:|---|
| `llama-mixed.gguf` | 613,568 | `95c047c3af0185d6f77360468023a1034f969265c25eed46415cbfac646133e3` |
| `llama-dense.gguf` | 2,656 | `fd6af537b2aee2f70ad0305402b3eb404e17646d783679197badb83ccf3813ff` |

| Validation | Windows 10 x64 MSVC | Debian x64 GNU under WSL |
|---|---|---|
| `cargo test --locked --workspace --all-targets` | 65 passed | 66 passed |
| `cargo fmt --all -- --check` | Passed | Passed |
| `cargo clippy --locked --workspace --all-targets -- -D warnings` | Passed | Passed |

Using the pinned Python reader and an independent NumPy reshape-and-swap
comparison, both real-model smoke conversions matched all 272 payloads, their
embedding alias and all 12 tokenizer entries. Each model had 60 permuted
projections. The F16 model had 211 F16 and 61 F32 tensors. The mixed model had
166 Q5_0, 61 F32, 16 Q4_K, 15 Q8_0 and 14 Q6_K tensors. Its Q and K projections
used Q5_0. These are conversion and storage checks. Real-model token-sequence
comparisons, tokenizer parity and broader platform performance qualification
remain in 2C.4. [Independent comparison](compare.py) · [Pinned GGUF reader](https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/gguf-py/gguf/gguf_reader.py)

## Reproduce

Use llama.cpp checkout `e75ee11024befa163cbc0398f9e697e4b32c5f2c` (b7642),
Python with NumPy for fixture generation and the independent comparison, and
Rust for conversion and workspace checks. The Rust tests use the checked-in
fixtures directly.

```sh
python -B conformance/fixtures/gguf/generate.py /path/to/llama.cpp/gguf-py/gguf
cargo build --locked --release -p engine-format --bin engine
target/release/engine convert --model model.gguf --output model.rif
target/release/engine validate --model model.rif
python -B validation/gguf-conversion/compare.py /path/to/llama.cpp/gguf-py/gguf model.gguf model.rif
cargo test --locked --workspace --all-targets
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
```

The model inputs were SmolLM2-135M-Instruct from publisher revision
`09816acd5d99df7be770d85ea30822623dab342c`. The downloaded hashes matched the
publisher's file records. [Pinned model files](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c)

| Input variant | Bytes | SHA-256 |
|---|---:|---|
| `f16` | 270,885,952 | `f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57` |
| `Q4_K_M` | 105,454,432 | `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d` |

## Windows measurements

Windows 10 build 19045, Intel Core i5-10300H, Rust 1.100.1 MSVC release, with
source, snapshot and staging on the same NTFS volume. Three interleaved
trials per variant used the [Windows process-counter harness](../rif-conversion/measure_windows.py).
Conversion time includes snapshot capture, parsing and planning, artifact
writing and sync, staged readback and publication. Throughput divides
input MiB by median conversion time. Peak working set is the highest observed
process peak for that variant. Cache state and background I/O were uncontrolled.

| Input | RIF bytes | Conversion seconds, median (range) | Input throughput | Peak working set |
|---|---:|---:|---:|---:|
| F16 | 270,912,850 | 10.293 (5.973–10.798) | 25.1 MiB/s | 7,749,632 bytes |
| Q4_K_M | 105,481,234 | 3.797 (3.231–5.299) | 26.5 MiB/s | 7,741,440 bytes |

| Input | Snapshot planning reads / seeks | Snapshot payload reads / seeks per pass | Staged RIF write and read, each | Total logical I/O |
|---|---:|---:|---:|---:|
| F16 | 1,835,008 B / 0 | 293,983,488 B / 1,142 | 270,912,850 B | 1,673,399,588 B |
| Q4_K_M | 1,835,016 B / 1 | 112,507,200 B / 422 | 105,481,234 B | 648,720,748 B |

Capture reads and writes the full GGUF once each. The table counts those two
operations in total logical I/O. The two snapshot payload passes have the same
read and seek counts on these models and include the extra rows fetched in a
strided gather. Output verification reads the staged file once. These are
application-level counters. Disk traffic depends on the operating system and
storage cache.

Each variant produced identical RIF bytes across all three runs. The output
SHA-256 values were `a7429fbf80bc1e75e83d466fef842a2e916a3c3e98edfaab533eaed8b22fe4eb`
for F16 and `ad2a28c472cb34b20f3f9b22c0ec93edd4ce58d318ad19cad26fdf79b7aab9dc`
for Q4_K_M.

```powershell
New-Item -ItemType Directory -Force target/gguf-measure | Out-Null
foreach ($trial in 1..3) {
    foreach ($variant in @('Q4_K_M', 'f16')) {
        python -B validation/rif-conversion/measure_windows.py target/release/engine.exe convert `
            --model "SmolLM2-135M-Instruct-$variant.gguf" `
            --output "target/gguf-measure/$variant-$trial.rif" --snapshot-dir target/gguf-measure
    }
}
```
