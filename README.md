# Rust inference engine

An independent, general-purpose, open-source native Rust LLM inference engine.
This repository implements native Safetensors and GGUF v3 conversion, **Rust
Inference Format (RIF) 1.1**, a hardware-neutral causal decoder runtime
supporting dense (`Llama`, `Dhir`, `Qwen2`) and sparse Mixture of Experts
(`DhirMoE`, `OLMoE`) architectures, FP32 head-major KV caching, bounded-memory
weight residency (`resident`, `streaming`, `hybrid`), native scalar and
runtime-dispatched SIMD (`AVX2 + FMA + F16C`, `NEON`) multithreaded CPU
execution across dense (`F32`/`F16`/`BF16`) and 10 packed block encodings
(`Q4_0`–`Q6_K`), native `HFAS`/`GGTK` ByteLevel BPE tokenization with pure-Rust
Unicode NFC normalization and chat templates, deterministic seeded sampling, and
end-to-end CLI text generation (`engine generate`).

See [Model Architecture Compatibility](docs/MODEL_ARCHITECTURE_COMPATIBILITY.md)
for the full profile capability matrix and
[Adding Model Architectures](docs/ADDING_MODEL_ARCHITECTURES.md) for the
contributor onboarding guide. Vulkan GPU execution, continuous batching, and
HTTP serving belong to later milestones. The repository name and `engine-*`
package prefixes are provisional.

## Run

Install a stable Rust toolchain (tested on Rust/Cargo 1.100.1, x86_64 Linux).
The upstream safetensors crate is a reference-only dev dependency of
`engine-conformance`, not a runtime parser dependency.

```sh
cargo test --locked --workspace --all-targets
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
```

## Rust Inference Format

[RIF 1.1](docs/RIF_FORMAT_SPEC_v1.1.md) is the engine's only native model format.
It stores architecture metadata and hardware-neutral tensor bytes, including
dense row-major weights and ten block encodings. Reconvert the original
checkpoint with `engine convert` if you have a RIF 1.0 artifact.

```sh
cargo run --locked --bin engine -- inspect --model model.rif
cargo run --locked --bin engine -- validate --model model.rif
cargo run --locked --release --bin engine -- \
  generate --model model.rif --prompt "Explain gravity." --max-new-tokens 64 --temperature 0.7
```

Use `--chat` (and optional `--system "..."`) with `engine generate` on models
carrying a qualified chat template (`chat_template.jinja`, `tokenizer_config.json`,
or GGUF `GGTK` `tokenizer.chat_template`). Additional flags include `--top-k`,
`--top-p`, `--repetition-penalty`, `--seed`, `--stop`, `--max-context`,
`--add-bos` / `--no-bos`, `--ignore-eos`, `--show-special-tokens`, and
`--no-stream`. See the [Runtime 1 report](validation/runtime-1/report.md) and
[Runtime 2 report](validation/runtime-2/report.md) for qualification evidence,
supported profiles, sampling behavior, and benchmarks.

Both commands validate every section and report the format version. Inspect also
reports architecture, shapes, storage encodings, ties and tokenizer section
availability. Use `validate --model model.rif --against ./source` for exact
checkpoint comparison. Use
`--snapshot-dir DIR` to place the private snapshot on a disk with sufficient
space, and `--max-file-bytes N` to set the maximum accepted artifact size.
The library provides sequential RIF 1.1 writing through `engine_format::write`.
Each tensor declares its raw or block storage encoding. `RifReader::from_stream` and `RifReader::from_bytes`
provide encoded payload access. See the [1.1 validation report](validation/rif-1.1/report.md)
for golden fixture regeneration and storage measurements.

## Convert a Hugging Face checkpoint

```sh
cargo run --locked --release --bin engine -- \
  convert --model ./model-directory --output model.rif
```

The converter imports single-file and sharded Llama-style and Dhir Safetensors
checkpoints as dense RIF 1.1.
It preserves FP32, FP16, and BF16 weights, available tokenizer assets, and
generation configuration. Before publication it validates the staged RIF and
compares every logical tensor against its source. See the
[Hugging Face import profiles](docs/HF_RIF_IMPORT_v1.md) for the mapping and
[conversion conformance](validation/rif-conversion/reproduce.md) for reproduction.

## Convert a GGUF model

```sh
cargo run --locked --release --bin engine -- \
  convert --model model.gguf --output model.rif
```

The native converter accepts single-file little-endian GGUF v3 models from the
standard bias-free Llama producer profile. It emits RIF 1.1 with F32, F16, BF16,
and supported packed blocks in the same artifact. It preserves packed rows and
reorders the Q/K projections for split-half RoPE. It also preserves typed GGUF
tokenizer metadata and aliases the embeddings when the source omits its output
projection. It verifies the staged result against a private source snapshot
before publishing to a new destination.

See the [GGUF conversion report](validation/gguf-conversion/report.md) for source
requirements and the [real-model qualification](validation/gguf-conversion/qualification.md)
for pinned fixtures, independent conformance checks, and repeated conversion benchmarks.

The [conversion compatibility matrix and CLI guide](docs/RIF_CONVERSION_COMPATIBILITY.md)
lists admitted profiles and producer constraints. The
[runtime integration contract](docs/RIF_RUNTIME_INTEGRATION.md) describes
backend admission and tensor access. The
[RIF 1.1 consolidation report](validation/rif-consolidation/report.md)
covers the format migration and regression checks. The
[conversion handoff report](validation/gguf-conversion/handoff.md) consolidates
historical performance and correctness measurements.

## Safetensors

Inspect your model's safetensors file (one shard per invocation):

```sh
cargo run --locked --release -p engine-weights --bin inspect-safetensors -- /path/to/model.safetensors
```

To use a trusted directory on a disk with enough capacity, and bound the
maximum accepted source size:

```sh
cargo run --locked --release -p engine-weights --bin inspect-safetensors -- \
  /models/model.safetensors --snapshot-dir /models/snapshots --max-file-bytes 17179869184
```

The snapshot directory must exist. The example cap is 16 GiB. The disk needs
space for one additional copy of the model shard for as long as it is mapped.

Generate a tiny reference-written file without downloading any model:

```sh
cargo run --locked -p engine-conformance --example make_fixture -- fixture.safetensors
cargo run --locked -p engine-weights --bin inspect-safetensors -- fixture.safetensors
```

Actual smoke-test output (tab-separated):

```text
tensors: 3 | data bytes: 10 | data start: 232
NAME          DTYPE  SHAPE   DATA_OFFSETS  BYTES
"empty"       U8     [0]     10..10       0
"model.bias"  BF16   [1]     8..10        2
"model.weight" F32   [1, 2]  0..8         8
```

Tensor names are debug-escaped to prevent terminal control-sequence injection.
Offsets are relative to the data buffer, not the file. The CLI exits nonzero on
validation errors. No tensor float conversions happen during listing.

## Workspace

| Directory | Milestone and ownership |
|---|---|
| weights/ | M1 native safetensors importer, checked metadata, audited private-snapshot boundary |
| engine-format/ | Native RIF 1.1 reader, writer, Safetensors & GGUF converters, `ProfileCapabilities`, `WeightSource` |
| cli/ | Unified `engine` CLI (`inspect`, `validate`, `convert`, `generate`) |
| tensor/ | DType & 10-encoding block quantization registry, checked sizing, IEEE 754 F16/BF16 & scalar block decoders |
| backend/ | Hardware-neutral typed `Backend` trait, `ExecutionCapabilities`, grouped linear & MoE row ops |
| cpu-kernels/ | Isolated zero-dependency leaf SIMD kernels (`AVX2+FMA+F16C`, `NEON`) behind capability proof tokens |
| backend-cpu/ | Native scalar reference & multithreaded SIMD CPU backend, head-major KV cache, tiled attention, buffer pool |
| backend-vk/ | Planned Vulkan compute backend |
| models/ | Hardware-neutral dense & MoE causal decoders (`Llama`, `Dhir`, `Qwen2`, `DhirMoE`, `OLMoE`), residency manager, generation |
| tokenizer/ | Native `HFAS`/`GGTK` ByteLevel BPE tokenizer, pure-Rust Unicode 15.0 NFC, UTF-8 streaming, chat templates |
| sampler/ | Deterministic seeded sampling (greedy, temperature, top-k, top-p, repetition penalty, stop sequences) |
| kvcache/ | Hardware-neutral FP32 KV cache specification, budgeting, checked sizing, and `SequenceId` isolation |
| scheduler/ | Planned continuous batching scheduler |
| server/ | Planned HTTP/SSE serving layer |
| conformance/ | Format, cross-architecture, MoE, residency, long-context, fault-recovery, and tokenizer conformance tests |

The placeholder crates intentionally have no speculative operator API or
unused dependencies. The dependency direction planned for M2 is
`models -> backend -> tensor`; implementations of the Backend trait depend on
the trait, not the other way around. Model code calls only Backend for compute,
never CPU/Vulkan-specific operators. CPU comes before Vulkan; no graph interpreter.
The async server will communicate with an engine-owned compute thread using
channels. It will not run the compute loop on Tokio.

## Loader API

```rust
use engine_weights::MappedSafetensors;

fn inspect(path: &std::path::Path) -> Result<(), engine_weights::Error> {
    let model = MappedSafetensors::open(path)?;
    for (name, info) in model.index().tensors() {
        println!("{name:?}: {} {:?}", info.dtype(), info.shape());
        if let Some(view) = model.tensor(name) {
            println!("{} bytes", view.bytes.len());
        }
    }
    Ok(())
}
```

`validate_bytes(bytes, limits)` validates an in-memory byte buffer using the
same parser, without mapping. It is the intended future fuzz target.
`MappedSafetensors::open_with_limits` takes configurable file and header
bounds and an optional private snapshot directory. Returned payloads borrow the
mapping and cannot outlive it. `TensorInfo` stores read-only shape, dtype and
ranges; no typed pointer casts, alignment assumptions, quantization decoding,
or runtime layout commitments are made here.

## Untrusted input and safety invariants

1. Require regular files; use nonblocking open on Unix to avoid a FIFO swap
   blocking the open. Check the opened descriptor and file size.
2. Read the eight-byte little-endian prefix. Check it against file bounds,
   configured limits and addressable size **before** reserving header storage.
3. Require UTF-8, a leading object brace, valid JSON, and ASCII-space-only
   trailing padding. Reject duplicate decoded keys at all accepted object levels.
4. Accept only known dtype encodings and exact descriptor fields. Require
   two nonnegative integer offsets and an array of nonnegative integer dimensions.
   Validate rank, entry counts and string lengths with bounded serde visitors.
5. Check integer conversions and dimension/bit multiplication, including
   nonzero dimensions of empty tensors. Scalar shape is valid. Packed
   sub-byte imports must occupy whole bytes. No offset subtraction before range
   order is checked.
6. Check tensor byte count against shape and dtype and end offset against the
   data buffer; sort ranges by both endpoints to reject holes, overlaps and
   unindexed trailing bytes. Empty tensors at boundaries are supported.
7. Copy exactly the validated byte count to a newly created private unnamed
   temporary file, using bounded streaming IO. Reject short/extra source data.
   Map the private snapshot read-only; the source path can now change without
   invalidating borrowed tensor slices.
8. All own-code unsafe is isolated to one private loader function, with a
   documented safety argument. Other active crates forbid unsafe. The API
   does not expose a mutable map or backing file descriptor.

### Resource policy (stricter than the file format)

| Limit | Value |
|---|---:|
| Header maximum | 100,000,000 bytes (upstream limit; caller may lower) |
| File maximum | 1 TiB by default (caller may lower or raise within address space) |
| Tensors | 100,000 |
| Tensor rank | 32 |
| Name / metadata key | 4,096 decoded UTF-8 bytes |
| Metadata entries | 16,384 |
| Metadata value | 65,536 decoded UTF-8 bytes |
| Dtype tag | 32 decoded UTF-8 bytes |

These are local admission-policy defaults, not safetensors universal limits.
String scratch space for JSON escapes is bounded by the capped header. Header
data structures are bounded but standard allocator failures other than the
explicit header reservation are not recoverable by this implementation.
Use tighter limits, disk quotas, a trusted snapshot directory, and concurrency
budgets for a network-facing ingestion service.

### Why snapshot before mapping?

A read-only mapping of an arbitrary source file is not sufficient for sound safe
Rust: another process could change or truncate the file during a borrow.
The private snapshot gives us ownership of the backing bytes. It incurs one
full sequential copy and extra storage (potentially RAM on a tmpfs); it is not
direct zero-copy mapping of the original file. After load, tensor access itself
is zero-copy. The trust boundary includes the OS, local filesystem, privileged
processes, and processes that can access our private descriptors. Concurrent
same-length writes during the copy can change weight values; byte layout safety
is not cryptographic integrity. Use immutable published inputs and verified
digests for reproducibility.

A future trusted immutable engine-owned artifact format can eliminate the
snapshot copy. Do not introduce a safe direct-map API around an arbitrary
external file, advisory lock, or read-only file descriptor.

## Validation

Verified on x86_64 Linux using Rust 1.100.1:

- 17 tests pass: 1 tensor unit test, 13 native loader/CLI integration tests,
  3 independent upstream reference tests.
- All 22 dtype tags/widths are cross-checked against upstream safetensors 0.8.0.
- Official writer -> native and official readers agree on names, shapes, dtype,
  metadata, and exact tensor payload bytes for representative tensors.
- Both readers reject tested truncated and trailing-byte corruption.
- Tests include rank/entry/string resource limits, duplicate/escaped duplicate
  keys, malformed JSON, metadata constraints, dtype/size arithmetic, empty
  tensors, bounds, overlap/gap, packed misalignment, source truncation after
  mapping, CLI failure, and deterministic mutations of valid and random inputs.
- `cargo fmt --all -- --check` and workspace Clippy with `-D warnings` pass.
- No actual large checkpoint, other OS, or minimum declared Rust version (1.85)
  has been tested. The mutation smoke test is not coverage-guided fuzzing.

## Reference sources

Format and layout behavior were checked before implementation against:

- https://github.com/safetensors/safetensors/tree/main#format
- https://github.com/safetensors/safetensors/blob/main/safetensors/src/tensor.rs
  (header size, Dtype widths, checked layout validation)
- https://docs.rs/safetensors/0.8.0/safetensors/
  (pinned independent conformance implementation)
- https://docs.rs/memmap2/latest/memmap2/struct.MmapOptions.html#safety
  (file-backed mapping soundness)
- https://docs.rs/tempfile/latest/tempfile/fn.tempfile.html

The runtime importer implements the spec in original Rust and does not call
upstream safetensors. Packed safetensors dtypes are not GGUF block encodings.
No GGUF or quantized block layout was assumed or implemented in M1.

## Planned model execution

M2 starts with a fixed tiny Llama-style reference checkpoint and reference
fp32 logits (fixed model config, token IDs, weights, and reference version).
Define absolute/relative tolerances only after measuring reference behavior,
then design the typed Backend op API and implement CPU fp32 forward.
Report maximum absolute error, relative error with appropriate near-zero
handling, and the worst offending vocabulary index. Model execution will stay
backend-agnostic; later runtime formats and packing are independent of the
importer and RIF container.
