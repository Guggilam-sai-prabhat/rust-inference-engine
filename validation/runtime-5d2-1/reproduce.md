# Reproduce Runtime 5D.2.1 Qualification

Run all commands from the workspace root (`d:\rust-inference\rust-inference-engine`). Keep model artifacts and temporary snapshots outside git (`target/` and `%TEMP%\rif-5d21-snap`). Exact pinned checkpoint revisions and SHA-256 digests are listed in [model-manifest.json](model-manifest.json).

## 1. Prerequisites & Verified Artifact Digests

- Original **Dhir-2B BF16** RIF 1.1 artifact (`target/rif-2c6/dhir.rif`, `4,067,196,523` bytes, SHA-256 `0feb5af5be8796d6e89999afacbc14d687e1ddb07985f5f4fc76e422d5a497e5`) and 54 pinned independent NumPy FP32 reference arrays (`target/runtime-5d1/reference/*.npy` + `validation/runtime-5d1/results/reference.json`).
- Quantized **Dhir-2B** RIF 1.1 artifacts (`target/runtime-5d2/Dhir-2B-Q4_K_M.rif`, `target/runtime-5d2/Dhir-2B-Q8_0.rif`) from Runtime 5D.2.
- **SmolLM2** regression cohort (`target/runtime4-models/SmolLM2-135M-Instruct-{f16,Q8_0,Q4_K_M,Q6_K}.rif`, `SmolLM2-1.7B-Instruct-Q4_K_M.rif`).
- Python reference environment (`target/runtime2-ref-venv/Scripts/python.exe` with `numpy==1.26.4`).
- Recommended snapshot directory on an NVMe SSD (`$env:TEMP\rif-5d21-snap`, requiring >= 4 GiB free space for the Dhir-2B BF16 private snapshot).

## 2. Windows x64 MSVC Verification & Release Build

```powershell
$env:RUSTUP_HOME = "$PWD\target\rif-rustup"
$env:CARGO_HOME = "$PWD\target\rif-cargo"
$env:CARGO_TARGET_DIR = "$PWD\target\rif-msvc"
$env:PATH = "$env:CARGO_HOME\bin;$env:PATH"

cargo +stable-x86_64-pc-windows-msvc fmt --all -- --check
cargo +stable-x86_64-pc-windows-msvc clippy --offline --locked --workspace --all-targets -- -D warnings
cargo +stable-x86_64-pc-windows-msvc test --offline --locked --workspace --all-targets
cargo +stable-x86_64-pc-windows-msvc build --offline --locked --release `
  -p engine-cli --bin engine `
  -p engine-conformance --example run_forward --example bench_cpu_profile
git diff --check
```

## 3. Linux x64 GNU (Debian WSL) Cross-Platform Verification

```sh
base=/tmp/rif-2c2-linux.4xBDfdh9
export CARGO_HOME="$base/cargo" RUSTUP_HOME="$base/rustup" CARGO_TARGET_DIR="$base/build"
export PATH="$CARGO_HOME/bin:$PATH"
cd /mnt/d/rust-inference/rust-inference-engine

cargo fmt --all -- --check
cargo clippy --offline --locked --workspace --all-targets -- -D warnings
cargo test --offline --locked --workspace --all-targets
git diff --check
```

## 4. Full Qualification Runner

Run all qualification stages (or run individual stages sequentially via `--stage`):

```powershell
$py = 'target/runtime2-ref-venv/Scripts/python.exe'
$runner = 'validation/runtime-5d2-1/run_qualification.py'

& $py -B $runner --stage synthetic
& $py -B $runner --stage dhir_bf16
& $py -B $runner --stage resident_regression
& $py -B $runner --stage residency_correctness
& $py -B $runner --stage generation
& $py -B $runner --stage budget_and_policies
& $py -B $runner --stage storage_and_context
```

## 5. Direct CLI Examples (Original Dhir-2B BF16 Beyond Budget)

```powershell
$bin = 'target/rif-msvc/release/engine.exe'
$snap = Join-Path $env:TEMP 'rif-5d21-snap'
New-Item -ItemType Directory -Force $snap | Out-Null

# 1. Hybrid StablePinned under 1 GiB budget (3.78 GiB BF16 model, 100% prefetch hit rate)
& $bin generate --model target/rif-2c6/dhir.rif --snapshot-dir $snap `
  --weight-residency hybrid --weight-memory-budget 1073741824 --weight-prefetch-depth 1 `
  --cpu-mode optimized --threads 4 --chat `
  --prompt "Explain photosynthesis in one clear sentence." `
  --temperature 0 --max-new-tokens 16 --max-context 256

# 2. Pure streaming under 256 MiB budget (~280 MiB peak OS working set for 3.78 GiB BF16 model)
& $bin generate --model target/rif-2c6/dhir.rif --snapshot-dir $snap `
  --weight-residency streaming --weight-memory-budget 268435456 --weight-prefetch-depth 1 `
  --cpu-mode optimized --threads 4 --chat `
  --prompt "Explain photosynthesis in one clear sentence." `
  --temperature 0 --max-new-tokens 4 --max-context 128

# 3. Validated read-only private-snapshot memory mapping (0 B explicit heap weights)
& $bin generate --model target/rif-2c6/dhir.rif --snapshot-dir $snap `
  --weight-residency mapped --cpu-mode optimized --threads 4 --chat `
  --prompt "Explain photosynthesis in one clear sentence." `
  --temperature 0 --max-new-tokens 16 --max-context 256

# 4. Verify explicit fail-closed budget enforcement (must exit non-zero before weight loading)
& $bin generate --model target/rif-2c6/dhir.rif --snapshot-dir $snap `
  --weight-residency streaming --weight-memory-budget 1048576 --prompt "Hello" --max-new-tokens 1
```
