# Runtime 5C — Reproducible Multithreaded Qualification & Verification Instructions

All Runtime 5C benchmarks, numerical bit-exactness checks, and pinned `llama.cpp` thread-scaling comparisons can be reproduced directly on the five qualified SmolLM2 RIF 1.1 / GGUF fixtures from Runtime 5A and 5B.

## 1. Build Portable Release Harness & CLI

```powershell
$env:RUSTUP_HOME = "d:\rust-inference\rust-inference-engine\target\rif-rustup"
$env:CARGO_HOME = "d:\rust-inference\rust-inference-engine\target\rif-cargo"
$env:CARGO_TARGET_DIR = "d:\rust-inference\rust-inference-engine\target\rif-msvc"
$env:PATH = "$env:CARGO_HOME\bin;$env:PATH"

cargo +stable-x86_64-pc-windows-msvc build --offline --locked --release `
    -p engine-conformance --example bench_cpu_profile `
    -p engine-cli --bin engine
```

## 2. Run Automated Runtime 5C Qualification Suite

```powershell
python validation/runtime-5c/run_benchmarks.py --stage all
```

Generates raw JSON artifacts under `validation/runtime-5c/results/`:
- `threading.json` — 3-rep bare thread-pool dispatch/barrier overhead (`1T`/`2T`/`4T`/`8T`), parallel dense/quantized/vocab micro-scaling, and updated `O(V)` stochastic sampler microbenchmark (`1T`/`4T`)
- `verify.json` — bit-exactness (`0.0` diff, `16/16` greedy match) of `2T`/`4T`/`8T` vs `1T` optimized AND parity vs `ScalarReference` across all five qualified models
- `scaling.json` — repeated steady-state (`--warmup 1 --reps 5` for 135M, `--reps 3` for 1.7B) thread scaling across `1, 2, 4, 8` threads with OS `GetProcessTimes` inference-only CPU utilization, `PeakWorkingSetSize`, `peak_worker_scratch_bytes`, `buffer_pool_peak_bytes`, operator profiles (`thread_pool_sync`), and `ctx = 128` / stochastic / hybrid / `auto` sensitivity runs
- `llama_reference.json` — pinned upstream `llama.cpp` (`llama-bench` & `llama-completion`, matched CPU-only F32 KV / FA off) across `1, 2, 4, 8` threads on all five original `.gguf` files

Individual stages can be run via `--stage threading`, `--stage verify`, `--stage scaling`, or `--stage llama`.

## 3. CLI Thread-Count & Reference Mode Verification

```powershell
$ENG = "target\rif-msvc\release\engine.exe"
$MODEL = "target\runtime4-models\SmolLM2-135M-Instruct-Q4_K_M.rif"
$PROMPT = "Explain gravity."

# Physical-core default (--threads auto -> 4 on 4C/8T)
& $ENG generate --model $MODEL --snapshot-dir target\runtime4-snap --cpu-mode optimized --threads auto --prompt $PROMPT --max-new-tokens 16 --max-context 512 --ignore-eos --no-stream

# Explicit 4-thread optimized mode
& $ENG generate --model $MODEL --snapshot-dir target\runtime4-snap --cpu-mode optimized --threads 4 --prompt $PROMPT --max-new-tokens 16 --max-context 512 --ignore-eos --no-stream

# Explicit single-threaded optimized reference (Runtime 5B baseline, 0 background OS threads)
& $ENG generate --model $MODEL --snapshot-dir target\runtime4-snap --cpu-mode optimized --threads 1 --prompt $PROMPT --max-new-tokens 16 --max-context 512 --ignore-eos --no-stream

# Permanent scalar reference mode (always 1T scalar, 0 background OS threads)
& $ENG generate --model $MODEL --snapshot-dir target\runtime4-snap --cpu-mode scalar --prompt $PROMPT --max-new-tokens 16 --max-context 512 --ignore-eos --no-stream
```

## 4. Cross-Platform Formatting, Strict Clippy & Full Workspace Tests

### Windows x64 MSVC
```powershell
cargo +stable-x86_64-pc-windows-msvc fmt --all -- --check
cargo +stable-x86_64-pc-windows-msvc clippy --offline --locked --workspace --all-targets -- -D warnings
cargo +stable-x86_64-pc-windows-msvc test --offline --locked --workspace --all-targets
```

### Linux x64 GNU (WSL)
```sh
base=/tmp/rif-2c2-linux.4xBDfdh9
export CARGO_HOME="$base/cargo" RUSTUP_HOME="$base/rustup" CARGO_TARGET_DIR="$base/build"
export PATH="$CARGO_HOME/bin:$PATH"
cd /mnt/d/rust-inference/rust-inference-engine

cargo fmt --all -- --check
cargo clippy --offline --locked --workspace --all-targets -- -D warnings
cargo test --offline --locked --workspace --all-targets
```
