# Runtime Milestone 6B — Reproduction Guide

All commands below were executed offline against the pinned workspace `Cargo.lock` without modifying RIF 1.1 golden fixtures or downloading external models.

---

## 1. Rebuild & Validate All 25 SPIR-V Shaders (Optional; Pre-Compiled Artifacts Checked In)

Requires Vulkan SDK (`glslc`, `spirv-val`, tested with SDK `1.4.363.0`):

```powershell
powershell -ExecutionPolicy Bypass -File backend-vk\shaders\build_shaders.ps1
```

Verifies all 25 shaders (`3` foundation + `19` dense baseline + `3` optional subgroup) compile to Vulkan 1.2 / SPIR-V 1.5, pass `spirv-val --target-env vulkan1.2`, and regenerate `backend-vk/shaders/manifest.json`.

---

## 2. Windows x86_64 MSVC Workspace & Physical GPU Qualification

```powershell
$env:CARGO_HOME='d:\rust-inference\rust-inference-engine\target\rif-cargo'
$env:RUSTUP_HOME='d:\rust-inference\rust-inference-engine\target\rif-rustup'
$env:CARGO_TARGET_DIR='d:\rust-inference\rust-inference-engine\target\rif-msvc'
$env:PATH="$env:CARGO_HOME\bin;$env:PATH"

# Formatting, lints, CPU-only feature gate, ordinary workspace tests, release build
cargo +stable-x86_64-pc-windows-msvc fmt --all -- --check
cargo +stable-x86_64-pc-windows-msvc clippy --offline --locked --workspace --all-targets -- -D warnings
cargo +stable-x86_64-pc-windows-msvc check --offline --locked -p engine-cli --no-default-features
cargo +stable-x86_64-pc-windows-msvc test --offline --locked --workspace --all-targets
cargo +stable-x86_64-pc-windows-msvc build --offline --locked --release --workspace

# Physical GPU qualification suites (26 tests across NVIDIA GTX 1650 Ti + Intel UHD Graphics with Validation + Sync Validation)
cargo +stable-x86_64-pc-windows-msvc test --offline --locked -p engine-conformance --test 'vulkan_*' -- --ignored --test-threads=1 --nocapture

# Reproducible qualification & benchmark harness (generates 18 raw JSON files under validation/runtime-6b/results/)
cargo +stable-x86_64-pc-windows-msvc run --offline --locked --release -p engine-conformance --example bench_vulkan_dense -- validation/runtime-6b/results
```

---

## 3. CLI Diagnostics, Benchmarks & Fail-Closed Full-Model Gate

```powershell
$exe = 'target\rif-msvc\release\engine.exe'

# Dense GPU self-tests with Khronos Validation + Synchronization Validation on both physical GPUs
& $exe gpu self-test --device 0 --suite dense-ops --validation
& $exe gpu self-test --device 1 --suite dense-ops --validation
& $exe gpu self-test --device 0 --suite dense-ops --subgroup --validation

# Dense operator benchmarks
& $exe gpu benchmark --device 0 --operator matvec --dtype f16
& $exe gpu benchmark --device 1 --operator matmul --dtype bf16

# Verify full LLM generation on Vulkan remains fail-closed (exit code 1, zero silent CPU fallback)
& $exe generate --model target\runtime4-models\SmolLM2-135M-Instruct-f16.rif --prompt "The capital of France is" --max-new-tokens 4 --backend vulkan

# Verify pinned CPU regression checks (dense F16 scalar == simd, quantized Q4_K_M simd & int-dot)
& $exe generate --model target\runtime4-models\SmolLM2-135M-Instruct-f16.rif --prompt "The capital of France is" --max-new-tokens 8 --cpu-mode scalar --threads 1
& $exe generate --model target\runtime4-models\SmolLM2-135M-Instruct-f16.rif --prompt "The capital of France is" --max-new-tokens 8 --cpu-mode simd --threads 4
& $exe generate --model target\runtime4-models\SmolLM2-135M-Instruct-Q4_K_M.rif --prompt "The capital of France is" --max-new-tokens 8 --cpu-mode simd --threads 4
& $exe generate --model target\runtime4-models\SmolLM2-135M-Instruct-Q4_K_M.rif --prompt "The capital of France is" --max-new-tokens 8 --cpu-mode int-dot --threads 4
```

---

## 4. Debian x86_64 WSL Workspace Validation & Fail-Closed GPU Check

```bash
cd /mnt/d/rust-inference/rust-inference-engine
export CARGO_HOME=/tmp/rif-2c2-linux.4xBDfdh9/cargo
export RUSTUP_HOME=/tmp/rif-2c2-linux.4xBDfdh9/rustup
export CARGO_TARGET_DIR=/tmp/rif-2c2-linux.4xBDfdh9/build
export PATH="$CARGO_HOME/bin:/usr/local/bin:/usr/bin:/bin"

cargo fmt --all -- --check
cargo clippy --offline --locked --workspace --all-targets -- -D warnings
cargo check --offline --locked -p engine-cli --no-default-features
cargo test --offline --locked --workspace --all-targets
cargo build --offline --locked --release --workspace
"$CARGO_TARGET_DIR/release/engine" devices --json
"$CARGO_TARGET_DIR/release/engine" gpu inspect   # expected exit 1 (llvmpipe 1.0.2 rejected fail-closed)
```
