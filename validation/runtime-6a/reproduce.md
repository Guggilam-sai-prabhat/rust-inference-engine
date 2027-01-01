# Runtime Milestone 6A — Reproduction Guide

All Runtime Milestone 6A results under `validation/runtime-6a/results/` were produced natively on the qualification host without fabrication or software-as-hardware substitution.

---

## 1. Host & Toolchain Environment

| Component | Exact Value |
|---|---|
| **OS (Windows)** | Microsoft Windows 10 Home Single Language (`10.0.19045`, x86_64) |
| **CPU / Host RAM** | Intel Core i5-10300H (4C/8T, AVX2+FMA+F16C), 7.84 GiB DDR4-2933 |
| **GPU0 (Primary Discrete)** | NVIDIA GeForce GTX 1650 Ti (`0x10de:0x1f95`, Driver `451.67`, Vulkan `1.2.133`, 3.87 GiB VRAM) |
| **GPU1 (Secondary Integrated)** | Intel(R) UHD Graphics (`0x8086:0x9bc4`, Driver `101.2145`, Vulkan `1.3.215`, 3.92 GiB UMA) |
| **Vulkan Loader & SDK (Win)** | Loader `1.4.363`, Vulkan SDK `1.4.363.0` (`VK_LAYER_KHRONOS_validation`, `glslc` shaderc v2026.4, `spirv-val` SPIRV-Tools v2026.4) |
| **Rust Toolchain (Win & WSL)** | `rustc 1.100.1 (20ddd0171 2026-11-25)` / `cargo 1.100.1 (3acc79c0c 2026-11-05)` |
| **OS (WSL)** | Debian GNU/Linux 11 (`bullseye`) on `4.4.0-19041-Microsoft` (WSL1), `libvulkan.so.1.2.162`, no `/dev/dri` (`llvmpipe` API `1.0.2` only) |
| **Added Crates (Pinned)** | `ash 0.38.0+1.3.281` (`MIT OR Apache-2.0`, `features = ["loaded", "debug"]`), `libloading 0.8.9` (`ISC`) |

---

## 2. Reproducing Offline SPIR-V Shader Compilation (Optional; Checked-In Binaries Used by Default)

```powershell
powershell -ExecutionPolicy Bypass -File backend-vk\shaders\build_shaders.ps1
```

Verifies exact compilation flags (`--target-env=vulkan1.2 --target-spv=spv1.5 -O -fentry-point=main`), `spirv-val --target-env vulkan1.2`, and updates `backend-vk/shaders/manifest.json`.

---

## 3. Windows x64 MSVC Workspace & Physical GPU Verification

```powershell
$env:CARGO_HOME='d:\rust-inference\rust-inference-engine\target\rif-cargo'
$env:RUSTUP_HOME='d:\rust-inference\rust-inference-engine\target\rif-rustup'
$env:CARGO_TARGET_DIR='d:\rust-inference\rust-inference-engine\target\rif-msvc'
$env:PATH="$env:CARGO_HOME\bin;$env:PATH"

# Formatting, strict Clippy, CPU-only build, workspace unit/CPU tests, release build
cargo +stable-x86_64-pc-windows-msvc fmt --all -- --check
cargo +stable-x86_64-pc-windows-msvc clippy --offline --locked --workspace --all-targets -- -D warnings
cargo +stable-x86_64-pc-windows-msvc check --offline --locked -p engine-cli --no-default-features
cargo +stable-x86_64-pc-windows-msvc test --offline --locked --workspace --all-targets
cargo +stable-x86_64-pc-windows-msvc build --offline --locked --release --workspace

# Explicit physical Vulkan GPU conformance suites (11 tests across 6 suites)
cargo +stable-x86_64-pc-windows-msvc test --offline --locked -p engine-conformance `
  --test vulkan_device --test vulkan_memory --test vulkan_transfer `
  --test vulkan_compute --test vulkan_synchronization --test vulkan_resource_lifetime `
  -- --ignored --test-threads=1 --nocapture

# Hardware qualification & benchmark harness -> validation/runtime-6a/results/*.json
cargo +stable-x86_64-pc-windows-msvc build --offline --locked --release -p engine-conformance --example bench_vulkan_foundation
target\rif-msvc\release\examples\bench_vulkan_foundation.exe validation\runtime-6a\results
```

### CLI Inspection, Self-Test & Fail-Closed Generation Commands

```powershell
target\rif-msvc\release\engine.exe devices --json
target\rif-msvc\release\engine.exe gpu inspect --device 0 --json
target\rif-msvc\release\engine.exe gpu self-test --device 0 --elements 1048576 --validation
target\rif-msvc\release\engine.exe gpu self-test --device 1 --elements 65536 --validation
# Expect explicit fail-closed diagnostic (non-zero exit, zero CPU fallback):
target\rif-msvc\release\engine.exe generate --model target\runtime4-models\SmolLM2-135M-Instruct-Q4_K_M.rif --prompt "Explain neural networks." --backend vulkan
```

---

## 4. Debian x64 WSL Verification

```bash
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
"$CARGO_TARGET_DIR/release/engine" gpu self-test   # Fails closed: llvmpipe software / API 1.0.2
```
