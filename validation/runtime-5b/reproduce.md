# Runtime 5B — Reproducible Qualification & Verification Instructions

All Runtime 5B measurements and numerical parity checks can be reproduced directly on the same qualified RIF 1.1 fixtures established in Runtime 5A.

## 1. Build Release Harness & CLI (Portable Baseline, Thin LTO)

```powershell
$env:RUSTUP_HOME = "d:\rust-inference\rust-inference-engine\target\rif-rustup"
$env:CARGO_HOME = "d:\rust-inference\rust-inference-engine\target\rif-cargo"
$env:CARGO_TARGET_DIR = "d:\rust-inference\rust-inference-engine\target\rif-msvc"
$env:PATH = "$env:CARGO_HOME\bin;$env:PATH"

cargo +stable-x86_64-pc-windows-msvc build --offline --locked --release `
    -p engine-conformance --example bench_cpu_profile `
    -p engine-cli --bin engine
```

## 2. Run Automated 5B Qualification Suite

```powershell
python validation/runtime-5b/run_benchmarks.py --stage all
```

Generates raw JSON artifacts in `validation/runtime-5b/results/`:
- `micro.json` — 3-rep scalar vs optimized operator microbenchmarks + kernel selection report
- `verify.json` — real-model prefill & decode logit parity (`max_abs_err`, `cosine_sim`, `16/16` greedy token match) across all 5 qualified models
- `e2e.json` — repeated unprofiled & operator-profiled scalar vs optimized end-to-end metrics, Windows `PeakWorkingSetSize`, `GetProcessTimes`, effective weight bandwidth, `transformed_weight_bytes`, and `peak_temp_buffer_bytes`

## 3. CLI Mode Comparison (`--cpu-mode scalar` vs `--cpu-mode optimized`)

```powershell
$ENG = "target\rif-msvc\release\engine.exe"
$MODEL = "target\runtime4-models\SmolLM2-135M-Instruct-Q4_K_M.rif"
$PROMPT = "Gravity is a fundamental force of nature that governs the motion of planets, stars, and galaxies across the universe. It attracts every mass toward every other mass in space."

& $ENG generate --model $MODEL --snapshot-dir target\runtime4-snap --prompt $PROMPT --max-new-tokens 16 --max-context 512 --ignore-eos --no-stream --cpu-mode optimized
& $ENG generate --model $MODEL --snapshot-dir target\runtime4-snap --prompt $PROMPT --max-new-tokens 16 --max-context 512 --ignore-eos --no-stream --cpu-mode scalar
```

## 4. Workspace Formatting, Strict Clippy & Full Conformance Tests

```powershell
cargo +stable-x86_64-pc-windows-msvc fmt --all -- --check
cargo +stable-x86_64-pc-windows-msvc clippy --offline --locked --workspace --all-targets -- -D warnings
cargo +stable-x86_64-pc-windows-msvc test --offline --locked --workspace --all-targets
```
