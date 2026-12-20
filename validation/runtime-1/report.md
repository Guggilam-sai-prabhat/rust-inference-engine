# Runtime 1: CPU Reference Forward Execution — Qualification Report

## Scope & Architecture

Runtime 1 implements a scalar CPU reference backend and hardware-neutral causal decoder forward pass (`token_ids -> vocabulary logits`) for canonical **RIF 1.1** (`.rif`) artifacts.

| Crate | Responsibility | Safety |
|---|---|---|
| `engine-tensor` (`tensor/`) | Device-independent `DType` vocabulary, checked storage sizing, and IEEE 754 `F16`/`BF16` → `F32` bit-conversion helpers. | `#![forbid(unsafe_code)]` |
| `engine-backend` (`backend/`) | Hardware-neutral `Backend` trait, `ExecutionCapabilities`, and `BackendError`. No format or device-specific dependencies. | `#![forbid(unsafe_code)]` |
| `engine-backend-cpu` (`backend-cpu/`) | `CpuReferenceBackend` implementing scalar `FP32` reference kernels over immutable `F32`/`F16`/`BF16` weights (`Arc`-shared `CpuWeight`, no whole-model FP32 expansion). | `#![forbid(unsafe_code)]` |
| `engine-models` (`models/`) | Normalized `DecoderConfig`, `DecoderPreflight` (`impl BackendCapabilities`), tied-weight-aware `DecoderModel<B>` RIF 1.1 loader, and uncached forward pass driven solely through `B: Backend`. | `#![forbid(unsafe_code)]` |
| `engine-conformance` (`conformance/`) | Deterministic operator/model/rejection integration tests (`tests/runtime_cpu_forward.rs`) and `run_forward` benchmark/dump example (`examples/run_forward.rs`). | `#![forbid(unsafe_code)]` |

Dependency direction strictly follows `engine-models -> engine-backend -> engine-tensor` and `engine-backend-cpu -> engine-backend -> engine-tensor`. Model execution never calls CPU- or GPU-specific APIs directly.

## Supported Profiles, Storage & Operators

- **Admitted architecture revisions** (resolved independently from the RIF 1.1 container version via `engine_format::runtime::Profile`):
  - `org.rif.llama` configuration revision `1` (`Profile::LlamaV1`, HF dense)
  - `org.rif.llama` configuration revision `2` (`Profile::LlamaV2`, GGUF dense)
  - `org.rif.dhir` configuration revision `1` (`Profile::DhirV1`, HF dense with per-head Q/K RMSNorm before RoPE)
- **Weight storage**: Canonical raw little-endian `F32`, `F16`, and `BF16` (`TensorEncoding::Raw`) kept in original storage precision inside `Arc`-shared `CpuWeight` handles. Elements are decoded to `FP32` on the fly during compute; no whole-model FP32 expansion occurs.
- **Tied tensor ownership**: Both `token_embedding.weight` and `output.weight` are validated as independent logical roles during `AdmittedModel::admit`, while unique owner IDs are streamed once via bounded `RifReader::copy_tensor` and shared via `B::Weight::clone` (`Arc::clone` on CPU) without duplicating weight bytes.
- **Operators**: Token embedding lookup, `RMSNorm` (layer, final, and Dhir per-head Q/K before RoPE), dense `matvec` (`seq_len == 1`) and `matmul` (`seq_len > 1`), split-half `RoPE`, causal grouped-query attention (`GQA`) with numerically stable `FP32` softmax, residual addition, `SwiGLU` (`silu(gate) * up`), and vocabulary output projection.

## Explicitly Unsupported Cases (Rejected at Preflight or Input Validation)

Wire-format storage support in RIF 1.1 is **not** equated with Runtime 1 execution support. The following cases fail explicitly before execution:

| Category | Rejected condition | Error surface |
|---|---|---|
| Container / profile | Unknown architecture ID or configuration revision (e.g. `org.rif.llama` rev `99`) | `AdmissionError::Profile` |
| Storage encoding | Any packed block encoding (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`–`Q6_K`) | `AdmissionError::Tensor` |
| Dense dtype | Non-floating raw dtypes (`U8`, `I32`, etc.) | `AdmissionError::Tensor` |
| Attention | `causal != true`, `dropout != 0.0`, `bias == true`, `query_heads % kv_heads != 0`, odd/zero `head_dim`, mismatched `qk_norm` for resolved profile | `AdmissionError::Model` |
| RoPE | `layout != "split_half"`, `type != "default"` (e.g. `linear`, `dynamic`, `yarn`, `longrope`, `llama3`), non-null scaling `parameters`, non-positive/non-finite `theta` | `AdmissionError::Model` |
| Normalization | `kind != "rms"`, `placement != "pre_sublayer"`, non-positive/non-finite `epsilon` | `AdmissionError::Model` |
| MLP | `kind != "gated"`, `activation != "silu"` (e.g. `gelu`, `relu`), `bias == true` | `AdmissionError::Model` |
| Role / tie integrity | Missing or unexpected tensor roles, role shape mismatch, or `tied_embeddings` disagreeing with `output.weight.shared_with` | `AdmissionError::Model` |
| Resource budgets | Unique owner weight bytes exceeding `CpuReferenceConfig::max_weight_bytes` | `AdmissionError::Model` |
| Execution inputs | Empty `token_ids`, sequence length exceeding `min(max_position_embeddings, max_context_len)`, or `token_id >= vocab_size` | `ModelError::InvalidInput` / `BackendError::TokenOutOfBounds` |

## Numerical Tolerance Policy

Bit-for-bit equality is **not** expected between scalar `FP32` accumulation and BLAS/NumPy `SGEMM` or `FP64` reference implementations due to floating-point associativity differences across large inner products (e.g. `K = 576` to `1536` over 30 layers) and transcendental implementations (`exp`, `cos`, `sin`, `sqrt`).

- **Synthetic small fixtures (vs inline `FP64` reference)**: `max_abs_err < 1e-5` across all sequence positions and vocabulary entries; causal prefix invariance `< 1e-6`.
- **Real 30-layer BF16 model (`SmolLM2-135M`, vs independent Python/NumPy `FP32` reference)**: observed `max_abs_err <= 2.5e-4`, exact `top-1` match at every position, and exact `top-5` match at the final position.

## Independent Reference Verification & Performance Measurements

Measured on Windows x64 MSVC (release build of `conformance/examples/run_forward.rs`, timed with `validation/rif-conversion/measure_windows.py` and verified against `validation/runtime-1/reference_forward.py` reading the original Hugging Face Safetensors checkpoints independently of Rust and RIF):

| Model (RIF 1.1 artifact) | Profile | Seq len | Unique owners / weight bytes | RIF open (s) | Prepare (s) | Forward (s) | Peak working set | Max abs err vs NumPy | Top-1 / Last Top-5 match |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| Synthetic Tiny Llama (`target/rif-2c6/tiny.rif`) | `LlamaV1` | 4 | 11 / 448 B | 0.0388 | 0.0011 | 0.0002 | 5.58 MiB (5,853,184 B) | `0.000e+00` | True / Exact |
| SmolLM2-135M (`target/rif-2c6/smol.rif`) | `LlamaV1` | 1 (`[1]`) | 272 / 256.57 MiB (269,030,016 B) | 2.9391 | 0.2400 | 0.2325 | 262.68 MiB (275,443,712 B) | `1.793e-04` (vocab 1491: `15.145025` vs `15.144846`) | True / `[28, 30, 284, 281, 282]` exact |
| SmolLM2-135M (`target/rif-2c6/smol.rif`) | `LlamaV1` | 4 (`[1,42,100,256]`) | 272 / 256.57 MiB (269,030,016 B) | 6.5234 | 0.2694 | 0.8552 | 263.09 MiB (275,869,696 B) | `2.403e-04` (pos 0, vocab 7133: `12.135961` vs `12.136201`) | True / `[198, 33, 34, 32, 35]` exact |

Key observations:
- **Memory efficiency**: On SmolLM2-135M (256.57 MiB raw BF16 weights, 272 unique owners with tied `output.weight`), peak process working set was **262.68–263.09 MiB** (~6.1–6.5 MiB total overhead above canonical weight bytes), confirming zero FP32 weight expansion and zero tied-embedding duplication.
- **Dhir-2B (`target/rif-2c6/dhir.rif`, 4.07 GB)**: The test host has 7.84 GiB total RAM (2.14 GiB free physical RAM), which is below the memory budget required to run both the 3.78 GiB BF16 model and an FP32 NumPy reference side-by-side without heavy paging. Dhir architecture semantics (per-head Q/K RMSNorm before split-half RoPE, GQA, tied embeddings, mixed F32/F16/BF16 weights) are verified against an independent `FP64` reference in `conformance/tests/runtime_cpu_forward.rs::dhir_v1_qk_norm_forward_matches_reference_and_shares_tied_weights`.

## Workspace Validation

| Check | Windows x64 MSVC | Debian x64 under WSL |
|---|---|---|
| `cargo test --offline --locked --workspace --all-targets` | 81 passed | 82 passed |
| `cargo fmt --all -- --check` | Passed | Passed |
| `cargo clippy --offline --locked --workspace --all-targets -- -D warnings` | Passed | Passed |
