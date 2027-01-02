# Runtime Milestone 6C — Reproduction Guide

All commands below were executed offline against the pinned workspace `Cargo.lock` without modifying RIF 1.1 golden fixtures or downloading external models.

---

## 1. Rebuild & Validate All 29 SPIR-V Shaders (Optional; Pre-Compiled Artifacts Checked In)

Requires Vulkan SDK (`glslc`, `spirv-val`, tested with SDK `1.4.363.0` / `shaderc v2026.4` / `SPIRV-Tools v2026.4`):

```powershell
powershell -ExecutionPolicy Bypass -File backend-vk\shaders\build_shaders.ps1
```

Compiles and validates all **29** shaders (`3` foundation + `19` dense baseline + `3` optional subgroup + `4` attention baseline) for `--target-env=vulkan1.2 --target-spv=spv1.5`, runs `spirv-val --target-env vulkan1.2`, and verifies `backend-vk/shaders/manifest.json` (all 25 Runtime 6A/6B digests preserved identically).

---

## 2. Windows x86_64 MSVC Workspace & Physical GPU Qualification

```powershell
$env:CARGO_HOME='d:\rust-inference\rust-inference-engine\target\rif-cargo'
$env:RUSTUP_HOME='d:\rust-inference\rust-inference-engine\target\rif-rustup'
$env:CARGO_TARGET_DIR='d:\rust-inference\rust-inference-engine\target\rif-msvc'
$env:PATH="$env:CARGO_HOME\bin;$env:PATH"

# Formatting, strict Clippy, CPU-only feature gate, ordinary workspace tests, release build
cargo +stable-x86_64-pc-windows-msvc fmt --all -- --check
cargo +stable-x86_64-pc-windows-msvc clippy --offline --locked --workspace --all-targets -- -D warnings
cargo +stable-x86_64-pc-windows-msvc check --offline --locked -p engine-cli --no-default-features
cargo +stable-x86_64-pc-windows-msvc test --offline --locked --workspace --all-targets
cargo +stable-x86_64-pc-windows-msvc build --offline --locked --release --workspace

# All 39 physical GPU qualification tests across NVIDIA GTX 1650 Ti + Intel UHD Graphics
# (Khronos Core + Synchronization Validation enabled automatically when layer is installed)
cargo +stable-x86_64-pc-windows-msvc test --offline --locked -p engine-conformance --test 'vulkan_*' -- --ignored --test-threads=1 --nocapture

# Reproducible Runtime 6C qualification & benchmark harness (generates 22 raw JSON files under validation/runtime-6c/results/)
cargo +stable-x86_64-pc-windows-msvc run --offline --locked --release -p engine-conformance --example bench_vulkan_inference -- validation/runtime-6c/results
```

---

## 3. Native Vulkan & CPU CLI Verification

```powershell
$exe = 'target\rif-msvc\release\engine.exe'

# Native Vulkan dense LLM generation on Device 0 (NVIDIA GTX 1650 Ti) and Device 1 (Intel UHD Graphics) with Validation
& $exe generate --model target\runtime4-models\SmolLM2-135M-Instruct-f16.rif --backend vulkan --device 0 --prompt "The capital of France is" --max-tokens 8 --vulkan-validation
& $exe generate --model target\runtime4-models\SmolLM2-135M-Instruct-f16.rif --backend vulkan --device 1 --prompt "The capital of France is" --max-tokens 8 --vulkan-validation

# Qwen2.5-0.5B-Instruct BF16 (QKV bias) on Vulkan with explicit prompt & chat template
& $exe generate --model target\runtime5a-models\Qwen2.5-0.5B-Instruct-BF16.rif --backend vulkan --device 0 --prompt "Explain how neural networks work." --max-tokens 32
& $exe generate --model target\runtime5a-models\Qwen2.5-0.5B-Instruct-BF16.rif --backend vulkan --device 1 --prompt "Explain how neural networks work." --max-tokens 32

# Verify fail-closed rejection of packed quantized models on Vulkan (exit 1, zero silent CPU fallback)
& $exe generate --model target\runtime4-models\SmolLM2-135M-Instruct-Q4_K_M.rif --backend vulkan --device 0 --prompt "The capital of France is" --max-tokens 4

# Verify pinned CPU regression checks (dense F16 scalar == simd == Vulkan; quantized Q4_K_M simd & int-dot)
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
"$CARGO_TARGET_DIR/release/engine" generate --model target/runtime4-models/SmolLM2-135M-Instruct-f16.rif --backend vulkan --prompt "The capital of France is" --max-new-tokens 4  # expected exit 1
```
