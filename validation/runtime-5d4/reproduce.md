# Reproducing Runtime Milestone 5D.4 Qualification

All qualification artifacts under `validation/runtime-5d4/results/` and `validation/runtime-5d4/model-manifest.json` are reproducibly generated from pinned open-weight checkpoints without external runtime dependencies.

## 1. Prerequisites & Environment

- **Rust toolchain**: Stable Rust (`1.100.1` tested on Windows x64 MSVC and Debian WSL x64 GNU), offline locked workspace (`Cargo.lock` unchanged).
- **Python reference environment** (verification only; never used by production Rust binaries): Python 3.12 with `numpy`, `tokenizers==0.21.4`, `jinja2==3.1.4`.
- **Storage**: At least `15 GiB` free space in `--snapshot-dir` for temporary private snapshots of `OLMoE-1B-7B` (`4.21 GB`) and `Dhir-5B BF16` (`10.20 GB`).

### Windows MSVC Toolchain Setup (PowerShell)

```powershell
$env:CARGO_HOME = "d:\rust-inference\rust-inference-engine\target\rif-cargo"
$env:RUSTUP_HOME = "d:\rust-inference\rust-inference-engine\target\rif-rustup"
$env:RUSTUP_TOOLCHAIN = "stable-x86_64-pc-windows-msvc"
$env:CARGO_TARGET_DIR = "d:\rust-inference\rust-inference-engine\target\rif-msvc"
$env:PATH = "$env:CARGO_HOME\bin;$env:PATH"
```

## 2. Build Release Binaries

```powershell
cargo build --release --offline --locked -p engine-cli --bin engine `
  -p engine-conformance --example run_forward --example bench_cpu_profile --example tokenizer_conformance
```

## 3. Pinned Reference Checkpoints

Download the exact pinned revisions listed in [model-manifest.json](model-manifest.json) into `target/runtime-5d4/models/`:

| Local Path | Hugging Face Repo & Pinned Revision | Weight SHA-256 |
|---|---|---|
| `target/runtime-5d4/models/qwen2.5-0.5b-instruct-bf16/` | `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae557604adf67be50417f59c2c2f167def9a775` | `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` (`model.safetensors`) |
| `target/runtime-5d4/models/qwen2.5-0.5b-instruct-q8_0.gguf` | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` @ `9217f5db79a29953eb74d5343926648285ec7e67` | `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e` |
| `target/runtime-5d4/models/qwen2.5-0.5b-instruct-q4_k_m.gguf` | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` @ `9217f5db79a29953eb74d5343926648285ec7e67` | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| `target/runtime-5d4/models/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` | `allenai/OLMoE-1B-7B-0125-Instruct-GGUF` @ `2ac1d27317927518c9ef7bd99f91f3f1e4ee288d` | `4ddc0e53159ed512b8dd67914a66e27bc618f694672ba43a9a0454eabd9c684f` |
| `target/runtime-5d4/models/olmoe-1b-7b-0125-instruct-meta/` | `allenai/OLMoE-1B-7B-0125-Instruct` @ `b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e` | Official `config.json`, `tokenizer.json`, `tokenizer_config.json` |

## 4. Run Modular Qualification Harness

Run stages sequentially (never overlap benchmark stages with builds or conversions to prevent disk/CPU contention):

```powershell
# 1. Hardware telemetry, RIF 1.1 conversion, exact verification, Q/K audit, tokenizer parity
target\runtime2-ref-venv\Scripts\python.exe validation\runtime-5d4\run_qualification.py --stages hardware,convert,tokenizer

# 2. Independent pure-NumPy FP32 references, scalar/SIMD/1T-vs-4T/cached/layerwise/routing parity
target\runtime2-ref-venv\Scripts\python.exe validation\runtime-5d4\run_qualification.py --stages correctness

# 3. Thread scaling, residency budget scaling, diverse expert-cache robustness (5 policies x 8 prompts)
target\runtime2-ref-venv\Scripts\python.exe validation\runtime-5d4\run_qualification.py --stages scaling

# 4. Long-context scaling (32..16,384), CLI generation, 8-category quality corpus, 10..100-req stability
target\runtime2-ref-venv\Scripts\python.exe validation\runtime-5d4\run_qualification.py --stages context

# 5. Final CPU baselines (20 workloads), all 11 prior regressions, Runtime 5E bottleneck profiling
target\runtime2-ref-venv\Scripts\python.exe validation\runtime-5d4\run_qualification.py --stages baselines
```

## 5. Run Cross-Platform Workspace Quality Gates

```powershell
cargo fmt --all -- --check
cargo clippy --offline --locked --workspace --all-targets -- -D warnings
cargo test --offline --locked --workspace --all-targets
git diff --check
```

Run the same four commands on Debian WSL Linux x64 GNU using the Linux Cargo/Rustup environment (`CARGO_HOME`/`RUSTUP_HOME`/`CARGO_TARGET_DIR`).
