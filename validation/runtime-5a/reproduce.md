# Runtime 5A — Reproducible Benchmark Instructions

All Runtime 5A measurements can be reproduced end-to-end from a clean release build using the workspace benchmark harness (`conformance/examples/bench_cpu_profile.rs`) and orchestrator (`validation/runtime-5a/run_benchmarks.py`).

## 1. Prerequisites

- Qualified RIF 1.1 artifacts in `target/runtime4-models/`:
  - `SmolLM2-135M-Instruct-f16.rif`
  - `SmolLM2-135M-Instruct-Q8_0.rif`
  - `SmolLM2-135M-Instruct-Q4_K_M.rif`
  - `SmolLM2-135M-Instruct-Q6_K.rif`
  - `SmolLM2-1.7B-Instruct-Q4_K_M.rif`
- Original GGUF checkpoints in `target/gguf-qualification/` (for upstream `llama.cpp` reference comparison).
- Upstream `llama.cpp` binaries (`llama-bench.exe`, `llama-completion.exe`) in `D:\llama.cpp\bin\`.

## 2. Build Release Profiling Harness

```powershell
$env:RUSTUP_HOME = "d:\rust-inference\rust-inference-engine\target\rif-rustup"
$env:CARGO_HOME = "d:\rust-inference\rust-inference-engine\target\rif-cargo"
$env:CARGO_TARGET_DIR = "d:\rust-inference\rust-inference-engine\target\rif-msvc"
$env:PATH = "$env:CARGO_HOME\bin;$env:PATH"

cargo +stable-x86_64-pc-windows-msvc build --offline --locked --release -p engine-conformance --example bench_cpu_profile
```

## 3. Run Individual Harness Subcommands

```powershell
$BENCH = "target\rif-msvc\release\examples\bench_cpu_profile.exe"

# 1. Hardware capabilities, timer calibration & empirical cache/DRAM bandwidth
& $BENCH hardware

# 2. Pure block decode & operator microbenchmarks
& $BENCH micro

# 3. Profiling instrumentation overhead (off vs operator vs block-decode)
& $BENCH overhead --model target\runtime4-models\SmolLM2-135M-Instruct-Q4_K_M.rif --snapshot-dir target\runtime4-snap --prompt-len 32 --gen-tokens 16 --iters 3

# 4. Single-model end-to-end profiling (prefill & incremental decode separated)
& $BENCH e2e --model target\runtime4-models\SmolLM2-135M-Instruct-Q4_K_M.rif --snapshot-dir target\runtime4-snap --prompt "Gravity is a fundamental force of nature that governs the motion of planets, stars, and galaxies across the universe. It attracts every mass toward every other mass in space." --gen-tokens 16 --max-context 512 --profile operator --sampling greedy
```

## 4. Run Complete Automated Suite (Including `PeakWorkingSetSize`, CPU Utilization & `llama.cpp`)

```powershell
python validation/runtime-5a/run_benchmarks.py --stage all
```

Results are written to `validation/runtime-5a/results/`:
- `hardware.json`
- `micro.json`
- `overhead.json`
- `e2e.json`
- `llama_reference.json`

## 5. Workspace Correctness & Lint Verification

```powershell
cargo +stable-x86_64-pc-windows-msvc fmt --all -- --check
cargo +stable-x86_64-pc-windows-msvc clippy --offline --locked --workspace --all-targets -- -D warnings
cargo +stable-x86_64-pc-windows-msvc test --offline --locked --workspace --all-targets
```
