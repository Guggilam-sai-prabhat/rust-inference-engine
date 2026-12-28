# Reproduce Runtime 5D.1

Run from the workspace root. The release build uses the default portable CPU target. On this Windows host, the existing toolchain directories are `target/rif-rustup`, `target/rif-cargo`, and `target/rif-msvc`. The [5D setup](../runtime-5d/reproduce.md) shows the Windows and WSL environments. Hardware sampling and the SmolLM2 process monitor below use Windows APIs. For other stages on Unix, omit the `.exe` extension and use the appropriate build directory.

```powershell
cargo build --offline --locked --release -p engine-cli --bin engine `
  -p engine-conformance --example tokenizer_conformance --example bench_cpu_profile
$bin = 'target/rif-msvc/release'
$work = 'target/runtime-5d1'
$report = 'validation/runtime-5d1'
$source = 'target/m2b/dhir'
$retained = 'target/rif-2c6/dhir.rif'
New-Item -ItemType Directory -Force "$work/snapshots" | Out-Null
python "$report/run_qualification.py" hardware --output "$work/hardware.json"
& "$bin/examples/bench_cpu_profile.exe" hardware --cpu-mode optimized --json
python "$report/run_qualification.py" inventory --output "$work/inventory.json"
```

## Artifact and conversion checks

Get the original 2B Safetensors from the [pinned checkpoint](https://huggingface.co/zenteiq-ai/Dhir-2B/tree/7cbe444cd1e45e25197cfa0f683b2cb575858169) using the [historical download and digest instructions](../rif-conversion/reproduce.md). Keep source files read-only. On Windows the process wrapper samples peak working set, including file-backed activity. On Linux use `/usr/bin/time -v` for peak RSS. Permit approximately 16.3 GB total for source, output, and all snapshots when verifying, and approximately 4.07 GB more for each retained repeated conversion output.

```powershell
$engine = "$bin/engine.exe"
$measure = 'validation/rif-conversion/measure_windows.py'
$rev = '7cbe444cd1e45e25197cfa0f683b2cb575858169'
python $measure $engine inspect --model $retained --snapshot-dir "$work/snapshots"
python $measure $engine validate --model $retained --against $source --snapshot-dir "$work/snapshots"
python $measure $engine convert --model $source --output "$work/dhir.rif" `
  --snapshot-dir "$work/snapshots" --source zenteiq-ai/Dhir-2B --source-revision $rev
python $measure $engine validate --model "$work/dhir.rif" --against $source --snapshot-dir "$work/snapshots"
Get-FileHash -Algorithm SHA256 $retained,"$work/dhir.rif"
```

Repeat `convert` with the same arguments and destination to verify existing-output rejection, or with a new destination to verify determinism by SHA-256. Keep the provenance label and revision identical. Compare the artifact digest with the [independently verified consolidation baseline](../rif-consolidation/report.md). The 5B audit needs `config.json`, the shard index, tokenizer files and the Python sources from the [pinned revision](https://huggingface.co/zenteiq-ai/Dhir-5B-A1.7B/tree/b2e70cd2c335dd9758983992fcc734574dba866e). `engine convert --model <metadata-dir> --output <new-path>` rejects the untouched pinned config before reading any weight shard. Registry manifests come from `https://huggingface.co/api/models/<repository>/revision/<revision>?blobs=true`. A 4,096-byte HTTP range from each pinned Q4_K_M artifact contains the `general.architecture` key and its string value. The [manifest](model-manifest.json) links artifact metadata to its repository and revision.

## Tokenizer and independent FP32 reference

Use the pinned reference packages `tokenizers==0.21.4`, `jinja2==3.1.4` and `numpy==1.26.4` in a separate Python environment. The tokenizer conformance driver reads the official tokenizer bundle from the retained RIF. The FP32 reference reads actual BF16 Safetensors and decodes only the tensors and embedding rows needed for computation. It emits one 128-position causal forward, including checkpoints from layers 0, 14 and 27 and the logits for all positions. The report derives prefix logits from that forward. Independent runs at other batch shapes may use slightly different BLAS reductions.

```powershell
$refPython = 'target/runtime2-ref-venv/Scripts/python.exe'
& $refPython "$report/run_qualification.py" tokenizer --output "$work/tokenizer.json"
$env:OPENBLAS_NUM_THREADS = '1'
& $refPython "$report/run_qualification.py" reference --scratch "$work/reference" `
  --output "$work/reference.json"
```

For a tokenizer-only diagnostic, `python "$report/run_qualification.py" tokenizer-fixture --output "$work/tokenizer-fixture.rif"` checks and copies the retained artifact's model metadata, tokenizer, chat and generation sections into a small RIF with a dummy weight. Pass this file as `--rif` to the tokenizer stage. To separate the Rust and Python environments, generate the driver stdin using the `tokenizer-input` stage, run `tokenizer_conformance` with that JSON on stdin, then give its JSON stdout to the `tokenizer --native-json` stage in the Python reference environment.

The reference `.npy` data belongs under `target/`. The JSON index stores shapes and hashes. A future official-reference comparison should use a separately reviewed and pinned model implementation, Transformers and PyTorch on a larger host. Select CPU FP32 and eager attention, use evaluation mode, record the versions and thread count, and capture matching tensor names and token IDs before unloading the reference. The existing token-ID-only [`run_forward`](../../conformance/examples/run_forward.rs) example can emit native scalar logits for comparison. Intermediate native capture requires conformance instrumentation at the corresponding decoder boundaries.

## Native verification and timing

Start with native scalar `run_forward` on fixed prefixes. Compare logits to the reference in FP64 for error statistics while preserving FP32 inputs and outputs. Report max/mean absolute error, RMSE, relative error with a documented denominator floor, cosine similarity, nonfinite counts and top-1/top-5 parity. Then run `bench_cpu_profile verify` with the same prompt, using `1, 2, 4, 8, auto` threads, both KV layouts, scalar/standard/tiled attention, and grouped projections enabled and disabled. Record thread bit equality only within one selected algorithm. Use `bench_kvcache` for cached-versus-uncached parity, and the KV conformance tests for failure injection. The existing benchmark verifies prefill and decode logits and produces greedy traces. Its full-model `verify` path loads multiple backend model instances, so budget those copies or run separate processes for memory-limited comparisons.

Use `bench_cpu_profile e2e` in release mode with warmup, exact prompt IDs and repeated runs. Use 34→16, 128→64, 512→128, then 1,024/2,048/4,096/8,192 prompt tokens and ≥256 generated tokens where the admitted context and available RAM permit. Capture one profiling-off measurement series and separate operator profiles for barrier investigation. Compare independent sequential requests on a single loaded model for allocator retention and cache/worker reuse. For quantized correctness, qualify the exact packed payload with an independent FP32 decode before comparing behavior to original dense weights for quality. The official Dhir GGUF files require native importer support before this comparison can run.

```powershell
& "$bin/examples/bench_cpu_profile.exe" bench-dhir-attention --json > "$work/attention.json"
python "$report/run_qualification.py" smollm-regression `
  --driver "$bin/examples/bench_cpu_profile.exe" --scratch "$work/snapshots" `
  --output "$work/smollm-regression.json"
cargo fmt --all -- --check
cargo clippy --offline --locked --workspace --all-targets -- -D warnings
cargo test --offline --locked --workspace --all-targets
git diff --check
```

The isolated attention workload uses generated Q/K/V data at each checkpoint’s actual head geometry. The SmolLM2 workload uses the historical 34-token prompt, 16 greedy tokens, a single warmup, 4 threads, and five samples for the 135M variants or three for the 1.7B variant. It checks current available memory before each model. To reproduce end-to-end Dhir generation after admission, also test EOS, context limits, greedy 16/32/64/128-token runs, seeded sampling, streamed UTF-8, and result parity with batching disabled. Save prompt IDs, output IDs, rendered text and stop reasons with each result. Score teacher-forced accuracy, negative log-likelihood and perplexity using the same tokenization and masking on both runtimes.
