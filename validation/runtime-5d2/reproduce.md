# Reproduce Runtime 5D.2

Run from the workspace root. Use the [artifact manifest](model-manifest.json) for exact publisher filenames, revisions, and SHA-256 digests. Keep model files and raw activation `.npy`/`.f32` dumps under `target/` or a scratch volume. Original BF16 Dhir-2B and SmolLM2 artifacts follow [5D.1](../runtime-5d1/reproduce.md). Python reference stages use `numpy==1.26.4`, `tokenizers==0.21.4`, `jinja2==3.1.4`, and the archived upstream `gguf-py/gguf` directory pinned at `ggml-org/llama.cpp@e75ee11024befa163cbc0398f9e697e4b32c5f2c`.

## 1. Windows Release Build and Official Model Conversion

```powershell
$env:RUSTUP_HOME = "$PWD\target\rif-rustup"
$env:CARGO_HOME = "$PWD\target\rif-cargo"
$env:CARGO_TARGET_DIR = "$PWD\target\rif-msvc"
$env:PATH = "$env:CARGO_HOME\bin;$env:PATH"
cargo +stable-x86_64-pc-windows-msvc build --offline --locked --release `
  -p engine-cli --bin engine `
  -p engine-conformance --example tokenizer_conformance --example run_forward `
  --example bench_cpu_profile --example decode_rif_blocks

$work = 'target/runtime-5d2'
$bin = 'target/rif-msvc/release'
$check = 'validation/runtime-5d2'
$py = 'target/runtime2-ref-venv/Scripts/python.exe'
$upstream = 'target/rif-2c2-upstream/gguf'
$snap = Join-Path $env:TEMP 'rif-5d2-snap'
$measure = 'validation/rif-conversion/measure_windows.py'
$m = (Get-Content -Raw "$check/model-manifest.json" | ConvertFrom-Json).source
New-Item -ItemType Directory -Force $work, $snap | Out-Null

foreach ($file in $m.files.PSObject.Properties) {
    $source = Join-Path $work $file.Name
    $rif = [IO.Path]::ChangeExtension($source, 'rif')
    $uri = "https://huggingface.co/$($m.repository)/resolve/$($m.revision)/$($file.Name)"
    if (-not (Test-Path $source)) { curl.exe --fail --location "$uri" --output $source }
    if ((Get-FileHash $source).Hash.ToLower() -ne $file.Value.sha256) { throw $source }
    & $py $measure "$bin/engine.exe" convert --model $source --output $rif `
        --source $m.repository --source-revision $m.revision --snapshot-dir $snap
    & "$bin/engine.exe" inspect --model $rif --snapshot-dir $snap
    & "$bin/engine.exe" validate --model $rif --snapshot-dir $snap
    & "$bin/engine.exe" validate --model $rif --against $source --snapshot-dir $snap
    & $py -B "$check/compare_dhir_gguf.py" $upstream $source --rif $rif `
        --rust-decoder "$bin/examples/decode_rif_blocks.exe" --bf16-layout target/m2b/dhir `
        --output "$rif.verification.json"
}
```

Repeat `engine convert` to a fresh temporary path with identical `--source` and `--source-revision` flags and compare SHA-256 digests (`7d1d0ca75b05f456a1d2b647fefcb37125e2d1dec5b3245948176c4f515e491d` for `Q4_K_M`, `1850e92cec90c11dd5194c2bbc5c843abf1f22d4ac2727245f6953e83e9469be` for `Q8_0`). Reuse an existing `--output` path to confirm no-clobber rejection (`exit 1`), and pass `--max-weight-bytes 1` to `engine generate` to verify memory-budget rejection before weight preparation.

## 2. Independent Reference, Tokenizer, and Correctness Qualification

Run one resident model per process to remain within physical RAM limits (~1.27 GiB peak working set for `Q4_K_M`, ~2.11 GiB for `Q8_0`).

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$ids32 = ((Get-Content -Raw 'validation/runtime-5d1/results/reference.json' | ConvertFrom-Json).input_ids | Select-Object -First 32) -join ','
$ids128 = ((Get-Content -Raw 'validation/runtime-5d1/results/reference.json' | ConvertFrom-Json).input_ids | Select-Object -First 128) -join ','

foreach ($variant in 'Q4_K_M','Q8_0') {
    # Independent FP32 source-weight reference + source quantization quality vs BF16
    & $py -B "$check/compare_dhir_gguf.py" $upstream "$work/Dhir-2B-$variant.gguf" `
        --reference-dir "$work/reference-$variant" --tokens $ids32 --output "$work/reference-$variant.json"
    & $py -B "$check/run_qualification.py" quality --variant $variant --output "$work/quality-$variant.json"

    # Full tokenizer & chat template parity (1,130 prompts, 131,077 decode sequences, 10 chat cases)
    & $py -B "$check/run_qualification.py" tokenizer --variant $variant --snapshot-dir $snap `
        --output "$work/tokenizer-$variant.json"

    # ScalarReference & ExactFp32Simd 4T layerwise capture, cached parity, 16-step greedy & KV invariants
    & "$bin/examples/run_forward.exe" "$work/Dhir-2B-$variant.rif" $ids32 --snapshot-dir $snap `
        --trace-dir "$work/$variant-scalar" --dump-logits "$work/$variant-scalar/logits.f32" `
        --dump-cached-logits "$work/$variant-scalar/cached.f32" --greedy-steps 16 `
        --dump-report "$work/$variant-scalar/report.json"
    & "$bin/examples/run_forward.exe" "$work/Dhir-2B-$variant.rif" $ids32 --snapshot-dir $snap `
        --optimized-threads 4 --trace-dir "$work/$variant-optimized" `
        --dump-logits "$work/$variant-optimized/logits.f32" `
        --dump-cached-logits "$work/$variant-optimized/cached.f32" --greedy-steps 16 `
        --verify-kv-invariants --dump-report "$work/$variant-optimized/report.json"

    # Thread-count invariance (1T/2T/4T/8T/split) & grouped projection invariance (on/off)
    foreach ($t in 1,2,4,8) {
        & "$bin/examples/run_forward.exe" "$work/Dhir-2B-$variant.rif" $ids32 --snapshot-dir $snap `
            --optimized-threads $t --skip-uncached --greedy-steps 16 `
            --dump-prefill-logits "$work/$variant-t$t.f32" --dump-report "$work/$variant-t$t.json"
    }
    & "$bin/examples/run_forward.exe" "$work/Dhir-2B-$variant.rif" $ids32 --snapshot-dir $snap `
        --optimized-threads 4 --grouped-proj off --skip-uncached --greedy-steps 16 `
        --dump-prefill-logits "$work/$variant-ungrouped.f32" --dump-report "$work/$variant-ungrouped.json"

    # 128-token attention & KV layout parity (TokenMajor/HeadMajor x Scalar/SIMD/Tiled/Auto)
    & "$bin/examples/run_forward.exe" "$work/Dhir-2B-$variant.rif" $ids128 --snapshot-dir $snap `
        --optimized-threads 4 --kv-layout head-major --attn-algo tiled --attn-tile 32 `
        --skip-uncached --greedy-steps 16 --dump-prefill-logits "$work/$variant-tiled128.f32" `
        --dump-report "$work/$variant-tiled128.json"
}
```

## 3. Generation, Performance, Scaling, Stability, and Regression Qualification

```powershell
$ids34 = ((Get-Content -Raw 'validation/runtime-5d1/results/reference.json' | ConvertFrom-Json).input_ids | Select-Object -First 34) -join ','
foreach ($variant in 'Q4_K_M','Q8_0') {
    $rif = "$work/Dhir-2B-$variant.rif"
    # Workload A (34->16, fixed IDs, 4T, 5 reps), B (128->64), C (512->128), E (34->256), Stability (6 requests)
    & "$bin/examples/bench_cpu_profile.exe" e2e --model $rif --snapshot-dir $snap `
        --prompt-ids $ids34 --gen-tokens 16 --max-context 128 --cpu-mode optimized --threads 4 `
        --profile off --warmup 1 --reps 5 --json
    & "$bin/examples/bench_cpu_profile.exe" e2e --model $rif --snapshot-dir $snap `
        --prompt-len 128 --gen-tokens 64 --max-context 256 --cpu-mode optimized --threads 4 `
        --profile off --warmup 1 --reps 3 --json
    & "$bin/examples/bench_cpu_profile.exe" stability --model $rif --snapshot-dir $snap `
        --requests 6 --prompt-len 34 --gen-tokens 16 --threads 4 --json

    # Seeded deterministic CLI generation + streaming vs --no-stream parity
    & "$bin/engine.exe" generate --model $rif --snapshot-dir $snap --chat `
        --prompt "Write a two-sentence poem about the monsoon in India." `
        --cpu-mode optimized --threads 4 --temperature 0.7 --top-k 40 --top-p 0.9 `
        --repetition-penalty 1.05 --seed 123 --max-new-tokens 48 --max-context 256
    & "$bin/engine.exe" generate --model $rif --snapshot-dir $snap --chat `
        --prompt "Write a two-sentence poem about the monsoon in India." `
        --cpu-mode optimized --threads 4 --temperature 0.7 --top-k 40 --top-p 0.9 `
        --repetition-penalty 1.05 --seed 123 --max-new-tokens 48 --max-context 256 --no-stream
}

# Regressions: 5-model SmolLM2 cohort, Llama GGUF conversion hash, BF16 Dhir-2B RIF revalidation
& $py -B validation/runtime-5d1/run_qualification.py smollm-regression `
    --driver "$bin/examples/bench_cpu_profile.exe" --scratch $snap --output "$work/smollm-regress.json"
& "$bin/engine.exe" validate --model target/rif-2c6/dhir.rif --snapshot-dir $snap
```

## 4. Cross-Platform Workspace Verification

Run on both **Windows x64 MSVC** (`+stable-x86_64-pc-windows-msvc`) and **Linux x64 GNU (Debian WSL)**:

```sh
cargo fmt --all -- --check
cargo clippy --offline --locked --workspace --all-targets -- -D warnings
cargo test --offline --locked --workspace --all-targets
git diff --check
```
