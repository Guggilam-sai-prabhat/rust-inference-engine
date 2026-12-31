# Runtime Milestone 5E — Reproduction Guide

All Runtime 5E results under `validation/runtime-5e/results/` were produced natively on the qualification host without synthetic extrapolation.

## 1. Host & Toolchain Environment

| Component | Exact Value |
|---|---|
| **CPU** | Intel Core i5-10300H (Comet Lake-H, x86_64, 4 physical cores / 8 logical threads, 2.50 GHz base) |
| **Hardware ISA** | `AVX2`, `FMA`, `F16C`, `SSE4.2`, `BMI2` (no AVX-512, no VNNI, no AMX) |
| **Host RAM** | 7.84 GiB usable single-channel DDR4-2933 (~13.90 GB/s sustained read roof) |
| **Windows Toolchain** | `rustc 1.100.1` (`stable-x86_64-pc-windows-msvc`), release profile (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, portable baseline target — no `-C target-cpu=native`) |
| **Linux WSL Toolchain** | Debian WSL2 (`x86_64-unknown-linux-gnu`), offline locked workspace |
| **Python Harness** | `target/runtime2-ref-venv/Scripts/python.exe` (Python 3.12 + NumPy) |
| **External Reference Oracle** | Pinned CPU-only `llama.cpp` `version: 1.1.1-dev (build 13171, commit 88405c1af)`, Clang 22.1.8 Windows x86_64 (`D:\llama.cpp\bin\llama-bench.exe`, `-t 4 -ngl 0 -dev none -ctk f32 -ctv f32 -r 3 -o json`) |

## 2. Pinned Qualified RIF 1.1 Artifacts & SHA-256 Digests

| Artifact Key | Repository-Relative Path | Size (Bytes) | SHA-256 |
|---|---|---:|---|
| `smollm2_135m_f16` | `target/runtime4-models/SmolLM2-135M-Instruct-f16.rif` | 270,912,850 | `a7429fbf80bc1e75e83d466fef842a2e916a3c3e98edfaab533eaed8b22fe4eb` |
| `smollm2_135m_q8_0` | `target/runtime4-models/SmolLM2-135M-Instruct-Q8_0.rif` | 144,838,162 | `b84b0c9cf81995fc737b3eff7ff4d5fd1311b407a47cada575fdbb78751d46cf` |
| `smollm2_135m_q6_k` | `target/runtime4-models/SmolLM2-135M-Instruct-Q6_K.rif` | 138,410,002 | `284c7a6f2b24d8d917c6858c985cb03ac80e5c720e6a23d2b138586d7ae3d586` |
| `smollm2_135m_q5_k_m` | `target/runtime4-models/SmolLM2-135M-Instruct-Q5_K_M.rif` | 112,130,578 | `e53e18844fead033d10bbfd68f4aa502b91cb0456bf8bd57f60706e5666d0bd2` |
| `smollm2_135m_q4_k_m` | `target/runtime4-models/SmolLM2-135M-Instruct-Q4_K_M.rif` | 105,481,234 | `ad2a28c472cb34b20f3f9b22c0ec93edd4ce58d318ad19cad26fdf79b7aab9dc` |
| `qwen25_05b_bf16` | `target/runtime-5d4/rif/Qwen2.5-0.5B-Instruct-BF16.rif` | 999,600,886 | `f6369e18968d3deaf49f10d49afd2bbc6c2c9872777abd89725e71aeb7fdcf08` |
| `qwen25_05b_q8_0` | `target/runtime-5d4/rif/Qwen2.5-0.5B-Instruct-Q8_0.rif` | 675,738,638 | `1ae894786017ac2b51478163946a55518af36cb84a65875b6ec9ab3cbe8d24f2` |
| `qwen25_05b_q4_k_m` | `target/runtime-5d4/rif/Qwen2.5-0.5B-Instruct-Q4_K_M.rif` | 491,427,854 | `085baca8318084bbd829a0e0ddba818dda4e169d30b9c1e0694bd6502103ac4b` |
| `smollm2_17b_q4_k_m` | `target/runtime4-models/SmolLM2-1.7B-Instruct-Q4_K_M.rif` | 1,055,631,506 | `40b576eeeff37cd30247124b28c686117d19c277299ebe9feb4049b7f68b6a99` |
| `dhir_2b_q8_0` | `target/runtime-5d2/Dhir-2B-Q8_0.rif` | 2,163,798,085 | `1850e92cec90c11dd5194c2bbc5c843abf1f22d4ac2727245f6953e83e9469be` |
| `dhir_2b_q4_k_m` | `target/runtime-5d2/Dhir-2B-Q4_K_M.rif` | 1,286,107,589 | `7d1d0ca75b05f456a1d2b647fefcb37125e2d1dec5b3245948176c4f515e491d` |
| `dhir_5b_moe_q4_k_m` | `target/runtime-5d3/rif/Dhir-5B-A1.7B-Q4_K_M.rif` | 3,361,872,389 | `9d8403f672343858be881bfd25c9b0413ebae6834ee3c9f140a060ddd72b4be1` |
| `olmoe_1b7b_q4_k_m` | `target/runtime-5d4/rif/OLMoE-1B-7B-0125-Instruct-Q4_K_M.rif` | 4,214,075,947 | `d170cb6e00f8ffbd78b12bee606a7b550918286493c9269ff229a458c3a7be54` |

## 3. Exact Build & Verification Commands

### Windows x64 MSVC
```powershell
$env:CARGO_HOME='d:\rust-inference\rust-inference-engine\target\rif-cargo'
$env:RUSTUP_HOME='d:\rust-inference\rust-inference-engine\target\rif-rustup'
$env:CARGO_TARGET_DIR='d:\rust-inference\rust-inference-engine\target\rif-msvc'
$env:PATH="$env:CARGO_HOME\bin;$env:PATH"

cargo +stable-x86_64-pc-windows-msvc fmt --all -- --check
cargo +stable-x86_64-pc-windows-msvc clippy --offline --locked --workspace --all-targets -- -D warnings
cargo +stable-x86_64-pc-windows-msvc test --offline --locked --workspace --all-targets
cargo +stable-x86_64-pc-windows-msvc build --offline --locked --release --workspace
cargo +stable-x86_64-pc-windows-msvc build --offline --locked --release -p engine-conformance --example bench_cpu_profile
```

### Debian x64 WSL
```bash
base=/tmp/rif-2c2-linux.4xBDfdh9
export CARGO_HOME="$base/cargo" RUSTUP_HOME="$base/rustup" CARGO_TARGET_DIR="$base/build" PATH="$CARGO_HOME/bin:$PATH"
cargo fmt --all -- --check
cargo clippy --offline --locked --workspace --all-targets -- -D warnings
cargo test --offline --locked --workspace --all-targets
cargo build --offline --locked --release --workspace
```

## 4. Reproducing Qualification & Benchmarks

```powershell
# Phase 5E.0 fresh pre-5E baseline (requires preserved 5D.4 binary at target/bench-5d4/bench_cpu_profile_5d4.exe)
target\runtime2-ref-venv\Scripts\python.exe validation\runtime-5e\run_baseline_5e0.py

# Phase 5E.0 independent pure-NumPy 4-step OLMoE greedy parity
target\runtime2-ref-venv\Scripts\python.exe validation\runtime-5e\reference\olmoe_multistep_ref.py

# Phase 5E.4 staged qualification (run stages sequentially with zero background CPU contention)
target\runtime2-ref-venv\Scripts\python.exe validation\runtime-5e\run_qualification_5e.py micro
target\runtime2-ref-venv\Scripts\python.exe validation\runtime-5e\run_qualification_5e.py scheduling
target\runtime2-ref-venv\Scripts\python.exe validation\runtime-5e\run_qualification_5e.py dense
target\runtime2-ref-venv\Scripts\python.exe validation\runtime-5e\run_qualification_5e.py moe
target\runtime2-ref-venv\Scripts\python.exe validation\runtime-5e\run_qualification_5e.py long_context
target\runtime2-ref-venv\Scripts\python.exe validation\runtime-5e\run_qualification_5e.py memory
target\runtime2-ref-venv\Scripts\python.exe validation\runtime-5e\run_qualification_5e.py llama
```

### CLI Execution Mode Smoke & Diagnostics Check
```powershell
target\rif-msvc\release\engine.exe generate --model target\runtime4-models\SmolLM2-135M-Instruct-Q4_K_M.rif --prompt "Explain how neural networks work." --max-new-tokens 32 --temperature 0 --cpu-mode scalar --diagnostics
target\rif-msvc\release\engine.exe generate --model target\runtime4-models\SmolLM2-135M-Instruct-Q4_K_M.rif --prompt "Explain how neural networks work." --max-new-tokens 32 --temperature 0 --cpu-mode simd --diagnostics
target\rif-msvc\release\engine.exe generate --model target\runtime4-models\SmolLM2-135M-Instruct-Q4_K_M.rif --prompt "Explain how neural networks work." --max-new-tokens 32 --temperature 0 --cpu-mode int-dot --diagnostics
```
