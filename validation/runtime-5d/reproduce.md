# Runtime 5D — Reproducible Qualification & Verification Instructions

All Runtime 5D microbenchmarks, A/B attention and grouped-projection studies, context-scaling sweeps, thread-scaling sweeps, real-model numerical verification, interleaved clean 5C vs 5D end-to-end benchmarks, and pinned `llama.cpp` reference runs can be reproduced directly on the five pinned SmolLM2 RIF 1.1 / GGUF artifacts from Runtime 5A–5C.

## 1. Prerequisites & Pinned Artifacts

- **Qualified RIF 1.1 artifacts** (located in `target/runtime4-models/`, unchanged from Runtime 5A–5C):
  - `SmolLM2-135M-Instruct-f16.rif`
  - `SmolLM2-135M-Instruct-Q8_0.rif`
  - `SmolLM2-135M-Instruct-Q4_K_M.rif`
  - `SmolLM2-135M-Instruct-Q6_K.rif`
  - `SmolLM2-1.7B-Instruct-Q4_K_M.rif`
- **Matched source GGUF artifacts** (located in `target/gguf-qualification/`):
  - `SmolLM2-135M-Instruct-f16.gguf`, `Q8_0.gguf`, `Q4_K_M.gguf`, `Q6_K.gguf`, and `SmolLM2-1.7B-Instruct-Q4_K_M.gguf`
- **Pinned `llama.cpp` CPU reference**: `D:\llama.cpp\bin\llama-bench.exe` and `D:\llama.cpp\bin\llama-completion.exe` (CPU-only `-ngl 0 -dev none -ctk f32 -ctv f32`).
- **Clean Runtime 5C comparison binary** (optional for head-to-head interleaved comparison): built from unmodified commit `8b6bd68` via `cargo build --release --offline --locked -p engine-conformance --example bench_cpu_profile` and copied to `target/bench-5c/bench_cpu_profile_5c.exe`.

## 2. Build Portable Release Harness & CLI

```powershell
$env:RUSTUP_HOME = "d:\rust-inference\rust-inference-engine\target\rif-rustup"
$env:CARGO_HOME = "d:\rust-inference\rust-inference-engine\target\rif-cargo"
$env:CARGO_TARGET_DIR = "d:\rust-inference\rust-inference-engine\target\rif-msvc"
$env:PATH = "$env:CARGO_HOME\bin;$env:PATH"

cargo +stable-x86_64-pc-windows-msvc build --offline --locked --release `
    -p engine-conformance --example bench_cpu_profile `
    -p engine-cli --bin engine
```

Note: Do **not** pass `-C target-cpu=native`; the portable release binary uses runtime CPU feature detection (`CpuCapabilities::detect()`).

## 3. Run Automated Runtime 5D Qualification Suite

```powershell
# Capture clean Runtime 5C baseline first (requires target/bench-5c/bench_cpu_profile_5c.exe)
python validation/runtime-5d/run_benchmarks.py --stage baseline

# Run all Runtime 5D stages (generates the remaining 9 JSON artifacts)
python validation/runtime-5d/run_benchmarks.py --stage all_5d
```

Individual stages can be invoked independently:

```powershell
python validation/runtime-5d/run_benchmarks.py --stage micro
python validation/runtime-5d/run_benchmarks.py --stage correctness
python validation/runtime-5d/run_benchmarks.py --stage e2e
python validation/runtime-5d/run_benchmarks.py --stage context_scaling
python validation/runtime-5d/run_benchmarks.py --stage thread_scaling
python validation/runtime-5d/run_benchmarks.py --stage llama
```

Generated raw JSON artifacts under `validation/runtime-5d/results/`:
- `baseline.json` — Clean Runtime 5C (`8b6bd68`) audit (1T/4T/8T, 4T operator profiles, context scaling 32–1024)
- `elementwise.json` — Scalar vs 1T SIMD vs 4T SIMD RMSNorm (F32/F16/BF16, 2D & 3D Dhir Q/K), SwiGLU, split-half RoPE, residual add, and 200,001-point SiLU/`exp_f32x8` numerical error & ULP audit
- `attention.json` — Isolated GQA/MHA prefill & decode attention microbenchmarks (`ctx = 32..4096`) across `5c_scalar`, `token_simd`, `head_simd`, and `head_tiled` (`BC = 16, 32, 64, 128`) plus real-model Attention A/B on `SmolLM2-135M Q4_K_M` at `ctx = 34` and `ctx = 512`
- `kv_cache.json` — `TokenMajor` vs `HeadMajor` incremental append and geometric capacity-growth latency/bytes/padding across `4,096` tokens (135M) and `2,048` tokens (1.7B)
- `grouped_projections.json` — Independent vs grouped Q/K/V and Gate/Up microbenchmarks (`M = 1, 34`; `F16`, `Q8_0`, `Q4_K`, `Q6_K`; `1T`/`4T`) plus real-model Grouped vs Independent A/B across all 5 qualified models
- `context_scaling.json` — Workload B & C context scaling (`ctx = 32, 128, 256, 512, 1024, 2048, 4096` on 135M; `32, 128, 256, 512` on 1.7B), head-to-head 5C vs 5D, with per-token attention latency and total latency
- `thread_scaling.json` — Workload D (`1, 2, 4, 8, auto`, plus split `prefill=4/decode=8` and `prefill=8/decode=4`) and bare pool dispatch overhead
- `correctness.json` — Real-model `verify` across all 5 models (`2T/4T/8T` vs `1T` bit-exactness and `ScalarReference` logit/greedy parity) plus `ctx = 128` verification of `auto`, `simd`, and `tiled` (`BC = 32`)
- `e2e.json` — Interleaved same-session 5C vs 5D Workload A (34 prompt + 16 generated, greedy, 5 reps on 135M / 3 reps on 1.7B) at 4T & 8T, plus 5D 1T, 4T operator profiles, and profiling instrumentation overhead check
- `llama_reference.json` — Pinned CPU-only `llama-bench` and `llama-completion` at 4T & 8T (matched `-fa 0 -ctk f32 -ctv f32`) plus `llama-bench` context scaling (`p = 32..2048`, `fa = 0,1`) on `SmolLM2-135M Q4_K_M`

## 4. Direct A/B Harness Commands (`bench_cpu_profile`)

Internal Runtime 5D A/B toggles are exposed strictly in `bench_cpu_profile` (not as permanent tuning flags on the user-facing `engine` CLI):

```powershell
$BENCH = "target\rif-msvc\release\examples\bench_cpu_profile.exe"
$MODEL = "target\runtime4-models\SmolLM2-135M-Instruct-Q4_K_M.rif"

# Isolated Workload G microbenchmarks
& $BENCH bench-elementwise
& $BENCH bench-attention
& $BENCH bench-kvcache
& $BENCH bench-grouped

# Attention A/B at ctx = 512 (token-major scalar vs head-major tiled BC=32)
& $BENCH e2e --model $MODEL --snapshot-dir target\runtime4-snap --prompt-len 512 --gen-tokens 16 --max-context 576 --threads 4 --kv-layout token-major --attn-algo scalar --profile operator --warmup 1 --reps 3
& $BENCH e2e --model $MODEL --snapshot-dir target\runtime4-snap --prompt-len 512 --gen-tokens 16 --max-context 576 --threads 4 --kv-layout head-major --attn-algo tiled --attn-tile 32 --profile operator --warmup 1 --reps 3

# Grouped projection A/B (independent vs grouped)
& $BENCH e2e --model $MODEL --snapshot-dir target\runtime4-snap --prompt-len 34 --gen-tokens 16 --max-context 512 --threads 4 --grouped-proj off --profile operator --warmup 1 --reps 5
& $BENCH e2e --model $MODEL --snapshot-dir target\runtime4-snap --prompt-len 34 --gen-tokens 16 --max-context 512 --threads 4 --grouped-proj on  --profile operator --warmup 1 --reps 5

# Real-model tiled online softmax verification vs 1T & ScalarReference
& $BENCH verify --model $MODEL --snapshot-dir target\runtime4-snap --prompt-len 128 --gen-tokens 16 --max-context 256 --threads 4 --attn-algo tiled --attn-tile 32
```

## 5. CLI Diagnostics Smoke Check

```powershell
$ENG = "target\rif-msvc\release\engine.exe"
& $ENG generate --model target\runtime4-models\SmolLM2-135M-Instruct-Q4_K_M.rif --snapshot-dir target\runtime4-snap --cpu-mode auto --threads auto --prompt "Explain gravity." --max-new-tokens 16 --max-context 512 --ignore-eos --no-stream
```

Stderr diagnostics confirm `kv_layout=head-major`, `attn=auto(tile=32)`, `grouped_proj=on`, `rope_cache=...`, `attn_scratch=...`, and `transformed_wt=0 B`.

## 6. Cross-Platform Quality Gates

### Windows x64 MSVC
```powershell
$env:RUSTUP_HOME = "d:\rust-inference\rust-inference-engine\target\rif-rustup"
$env:CARGO_HOME = "d:\rust-inference\rust-inference-engine\target\rif-cargo"
$env:CARGO_TARGET_DIR = "d:\rust-inference\rust-inference-engine\target\rif-msvc"
$env:PATH = "$env:CARGO_HOME\bin;$env:PATH"

cargo +stable-x86_64-pc-windows-msvc fmt --all -- --check
cargo +stable-x86_64-pc-windows-msvc clippy --offline --locked --workspace --all-targets -- -D warnings
cargo +stable-x86_64-pc-windows-msvc test --offline --locked --workspace --all-targets
git diff --check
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
