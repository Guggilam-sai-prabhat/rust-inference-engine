# Reproduce Runtime 5D.3 Qualification

Run all commands from the repository root (`d:\rust-inference\rust-inference-engine`). Keep downloaded model checkpoints, converted `.rif` artifacts, and private snapshots outside git (under `target/runtime-5d3/` and `%TEMP%\rif-5d3-snap`). Exact pinned revisions, file sizes, and SHA-256 digests are recorded in [model-manifest.json](model-manifest.json).

## 1. Prerequisites & Storage Sizing

- **Pinned real MoE source checkpoints** (Apache-2.0, downloaded into `target/runtime-5d3/models/`):
  - `zenteiq-ai/Dhir-5B-A1.7B@b2e70cd2c335dd9758983992fcc734574dba866e` (`dhir-5b-bf16/`, 4 Safetensors shards + metadata, `10,196,018,331` bytes total).
  - `zenteiq-ai/Dhir-5B-A1.7B-GGUF@e3c24a9354c07751693f57cadbc99037190804f6`:
    - `Dhir-5B-A1.7B-Q4_K_M.gguf` (`3,361,673,024` bytes, SHA-256 `6e137eb3d1713419c73c9a4cad1ea6e851f6f9aa9c361c4715492c62cda5e1c9`).
    - `Dhir-5B-A1.7B-Q8_0.gguf` (`5,422,206,560` bytes, SHA-256 `864d24e8572c5d781272d740ca9f6b4e56343f496dc59442a44508ebcb8d1945`).
- **Dense regression cohort** (`target/runtime4-models/`, `target/runtime-5d2/`, `target/rif-2c6/dhir.rif`) and optional pre-5D.3 baseline binary (`target/bench-5d21/bench_cpu_profile_5d21.exe`) for same-session A/B regression comparison.
- **Python qualification environment**: `target/runtime2-ref-venv/Scripts/python.exe` with `numpy==1.26.4`, `tokenizers==0.21.4`, `jinja2==3.1.4` (no PyTorch or Transformers runtime required).
- **Snapshot directory sizing**:
  - `Q4_K_M` (`3.36 GB`): NVMe SSD snapshot dir (`%TEMP%\rif-5d3-snap`, needs `>= 4 GiB` free).
  - `Q8_0` (`5.42 GB`) and `BF16` (`10.20 GB`): when `C:` has `< 12 GiB` free, pass `--snapshot-dir target/runtime-5d3/hdd-snap` on a drive with `>= 15 GiB` free.

## 2. Cross-Platform Verification & Release Build

### Windows x64 MSVC

Use `-j 2` on 8 GiB hosts to avoid parallel `link.exe` memory contention:

```powershell
$env:RUSTUP_HOME = "$PWD\target\rif-rustup"
$env:CARGO_HOME = "$PWD\target\rif-cargo"
$env:CARGO_TARGET_DIR = "$PWD\target\rif-msvc"
$env:PATH = "$env:CARGO_HOME\bin;$env:PATH"

cargo +stable-x86_64-pc-windows-msvc fmt --all -- --check
cargo +stable-x86_64-pc-windows-msvc clippy -j 2 --offline --locked --workspace --all-targets -- -D warnings
cargo +stable-x86_64-pc-windows-msvc test -j 2 --offline --locked --workspace --all-targets
cargo +stable-x86_64-pc-windows-msvc build -j 2 --offline --locked --release `
  -p engine-cli --bin engine `
  -p engine-conformance --example run_forward --example bench_cpu_profile --example tokenizer_conformance
git diff --check
```

### Linux x64 GNU (Debian WSL)

```sh
base=/tmp/rif-2c2-linux.4xBDfdh9
export CARGO_HOME="$base/cargo" RUSTUP_HOME="$base/rustup" CARGO_TARGET_DIR="$base/build"
export PATH="$CARGO_HOME/bin:$PATH"
cd /mnt/d/rust-inference/rust-inference-engine

cargo fmt --all -- --check
cargo clippy -j 2 --offline --locked --workspace --all-targets -- -D warnings
cargo test -j 2 --offline --locked --workspace --all-targets
git diff --check
```

## 3. Generic CLI Workflow (Convert, Verify, Inspect, Generate)

```powershell
$bin = 'target/rif-msvc/release/engine.exe'
$snap = Join-Path $env:TEMP 'rif-5d3-snap'
New-Item -ItemType Directory -Force $snap | Out-Null

# 1. Convert GGUF (stacked experts -> 1,008 independently addressable RIF 1.1 expert tensors)
& $bin convert --model target/runtime-5d3/models/Dhir-5B-A1.7B-Q4_K_M.gguf `
  --output target/runtime-5d3/rif/Dhir-5B-A1.7B-Q4_K_M.rif

# 2. Convert sharded BF16 Safetensors
& $bin convert --model target/runtime-5d3/models/dhir-5b-bf16 `
  --output target/runtime-5d3/rif/Dhir-5B-A1.7B-BF16.rif

# 3. Validate and inspect MoE metadata, expert weight breakdown, and minimum feasible budget
& $bin validate --model target/runtime-5d3/rif/Dhir-5B-A1.7B-Q4_K_M.rif
& $bin inspect --model target/runtime-5d3/rif/Dhir-5B-A1.7B-Q4_K_M.rif

# 4. Independent streaming byte-for-byte payload verification (< 4 MiB RAM)
& target/runtime2-ref-venv/Scripts/python.exe -B validation/runtime-5d3/reference/verify_moe_rif.py `
  --source target/runtime-5d3/models/Dhir-5B-A1.7B-Q4_K_M.gguf `
  --rif target/runtime-5d3/rif/Dhir-5B-A1.7B-Q4_K_M.rif `
  --upstream target/gguf-upstream

# 5. Low-memory hybrid expert-aware generation (3.36 GB Q4_K_M inside 1.5 GiB weight budget)
& $bin generate --model target/runtime-5d3/rif/Dhir-5B-A1.7B-Q4_K_M.rif `
  --snapshot-dir $snap `
  --weight-residency hybrid --hybrid-cache-policy expert-aware `
  --weight-memory-budget 1610612736 --weight-prefetch-depth 1 `
  --cpu-mode optimized --threads 4 --chat `
  --prompt "Explain photosynthesis in one clear sentence." `
  --temperature 0 --max-new-tokens 32 --max-context 256

# 6. Ultra-low-memory selective streaming (only 2/12 active experts loaded per layer, ~316 MiB WS)
& $bin generate --model target/runtime-5d3/rif/Dhir-5B-A1.7B-Q4_K_M.rif `
  --snapshot-dir $snap `
  --weight-residency streaming --weight-memory-budget 536870912 --weight-prefetch-depth 1 `
  --cpu-mode optimized --threads 4 --chat `
  --prompt "Explain photosynthesis in one clear sentence." `
  --temperature 0 --max-new-tokens 8 --max-context 256

# 7. Original 10.19 GB BF16 MoE checkpoint inside a 1.5 GiB budget (on HDD snapshot dir)
& $bin generate --model target/runtime-5d3/rif/Dhir-5B-A1.7B-BF16.rif `
  --snapshot-dir target/runtime-5d3/hdd-snap `
  --weight-residency hybrid --hybrid-cache-policy expert-aware `
  --weight-memory-budget 1610612736 --weight-prefetch-depth 1 `
  --cpu-mode optimized --threads 4 --chat `
  --prompt "Explain photosynthesis in one clear sentence." `
  --temperature 0 --max-new-tokens 8 --max-context 256
```

## 4. Full Automated Qualification Runner

Run each stage sequentially (avoid overlapping heavy workloads on memory-constrained hosts):

```powershell
$py = 'target/runtime2-ref-venv/Scripts/python.exe'
$runner = 'validation/runtime-5d3/run_qualification.py'

& $py -B $runner --stage hardware_and_synthetic
& $py -B $runner --stage convert --variants Q4_K_M,Q8_0,BF16
& $py -B $runner --stage tokenizer
& $py -B $runner --stage reference_and_parity --variants Q4_K_M,Q8_0,BF16
& $py -B $runner --stage generation
& $py -B $runner --stage dense_regressions
& $py -B $runner --stage benchmarks
```

All structured results are written to `validation/runtime-5d3/results/*.json`.
