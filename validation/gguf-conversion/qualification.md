# Milestone 2C.4 GGUF conversion qualification

All ten pinned GGUF variants passed independent verification of their published RIF artifacts. Across the ten variants, the verifier compared 838,656 reordered Q/K rows and matched 722,112 sampled decoded values bit-for-bit with the upstream reference. Three Windows release conversions per variant produced identical SHA-256 hashes. The 135M Q4_K_M fixture also passed three Debian WSL trials with the same artifact hash. The 7B Emma-500 conversion took a median 62.61 seconds at 65.2 MB/s on the Windows SSD and peaked at 6.03 MiB of working set.

## Scope and audit reconciliation

The 2C.0 audit evaluated RIF 1.0 before a GGUF parser existed. Its distinction between direct byte copying and bit-preserving Q/K reordering still holds. The 1.1 specification formalized the packed container extension, 2C.2 implemented its wire rules, and 2C.3 implemented the GGUF source adapter. The audit became available during qualification. Its model and producer constraints were checked against the selected fixtures and converter without restarting completed runs. [2C.0 audit](../../docs/GGUF_RIF_COMPATIBILITY_AUDIT.md) · [RIF 1.1](../../docs/RIF_FORMAT_SPEC_v1.1.md) · [Conversion architecture](../../docs/RIF_CONVERSION_ARCHITECTURE_v2.md) · [2C.2 report](../rif-1.1/report.md) · [2C.3 report](report.md)

| Audit topic | RIF 1.1 and 2C.3 implementation decision |
|---|---|
| Source framing | Adopted the audit's first target, canonical single-file little-endian GGUF v3. The parser checks alignment, zero padding and exact EOF. Potential wire compatibility of v2 for selected tensors does not confer admission. Big-endian v3, v1 and sharded inputs are rejected. |
| Container and storage | The audit proposed an additive revision for block weights. RIF 1.1 retains RIF 1.0 framing and assigns ten packed encodings. The GGUF converter always writes 1.1, including dense GGUF. The HF writer still defaults to 1.0. Raw I32 exists on the wire and remains outside this Llama adapter. Q8_1, Q8_K, IQ/TQ/MX/NVFP and other unassigned block types remain unsupported. Inspect each tensor's descriptor even when a model is labeled Q4_K_M. |
| Architecture and ties | The audit considered `org.rif.llama` configuration version 1 for dense imports. The implemented GGUF profile uses revision 2 with standard Llama roles, raw RMSNorm, full-width unscaled RoPE, equal K/V head dimensions and a bias-free gated SiLU MLP. A missing output becomes an embedding alias and every supplied output remains an owner. Explicitly present tied bytes and a Dhir GGUF adapter remain outside this profile. |
| Producer layout | The audited inverse Q/K permutation is implemented on complete packed rows. The importer requires the interleaved producer contract for untagged inputs and rejects explicit layout tags. An untagged nonconforming producer can pass metadata and shape checks. The admitted Llama profile has no projection biases. |
| Metadata | The implemented profile stores typed `tokenizer.*` records, including embedded tokenizer JSON or chat-template values when present, in `GGTK` section `0x10`. The audit's possible HFAS remapping and separate GGUF chat/generation sections are deferred. The adapter preserves allowlisted descriptions and original tensor types and names in provenance. The qualification records publisher-checked source hashes outside the artifact. |
| Publication | Adopted SnapshotExact, bounded source reads, private staging, sync, fused byte comparison and atomic no-clobber publication. The qualification also reopens the published artifact using an independent parser. |
| Evidence | The mixed fixture exercises all 13 admitted source types, including Q/K row reordering, while the dense fixture covers a supplied output owner. Negative fixtures cover incompatible profile features, framing and types. Dense identity comparisons cover ordinary tensor roles inside those fixtures. The Llama adapter has no mode to reinterpret already-split-half Q/K as compliant source rows. |
| Selection | Use SmolLM2-Instruct at 135M and 1.7B, an OpenLLaMA v2 derivative at 3B, and the Llama 2 derivative Emma-500 at 7B. Llama 3.2's scaled RoPE lies outside the initial profile. [Llama 3.2 3B configuration mirror](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct/blob/37107b20e598aa024ef99a16e83b39aca1eef916/config.json) |

The [model manifest](qualification-models.json) lists pinned repository revisions, filenames, exact source lengths and publisher SHA-256 values. The benchmark hashes each input before conversion and compares it with the manifest. The primary fixture set covers five recipes at 135M, three K recipes at 1.7B, and Q4_K_M at the two larger sizes to compare scaling with a common publisher label. [SmolLM2 135M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c) · [SmolLM2 1.7B](https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/tree/1f03464768bfcc0319fc50da8ff5fb20b6417ba2) · [OpenLLaMA 3B](https://huggingface.co/TheBloke/open-llama-3b-v2-wizard-evol-instuct-v2-196k-GGUF/tree/5cbc01e1bca00ade69e2f7bd1dfd44c1f1d99a8d) · [Emma-500 7B](https://huggingface.co/bartowski/emma-500-llama2-7b-GGUF/tree/9566c81ad3efee991b84deb2e4df0056c8a0c502)

The first 7B candidate, `llama-2-7b-chat.Q4_K_M.gguf`, failed with `unsupported GGUF feature: GGUF version 2 (expected little-endian v3)` before publication. Its source was 4,081,004,224 bytes with SHA-256 `08a5566d61d7cb6b420c3e4387a39e0078e1f2fe5f055f3a03887385304d4bfa`. The Emma-500 replacement advertises the required v3 framing and the standard unscaled Llama metadata. [Rejected Llama 2 Chat file](https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGUF/blob/191239b3e26b2882fb562ffccdd1cf0f65402adb/llama-2-7b-chat.Q4_K_M.gguf)

## Independent conformance

The verifier opens the published artifact and independently parses RIF framing with Python `struct` and `zlib`. It uses llama.cpp's pinned GGUF reader and checks the source magic, layout, alignment, padding and EOF. It checks RIF header and section CRCs, directory ordering, tensor descriptor fields and padding, finite block parameters, complete role and shape coverage, output alias semantics, normalized model configuration, source tensor mapping, and typed tokenizer bytes in `GGTK`. It compares every identity payload and every destination Q/K row using a NumPy reshape and axis swap. Python and NumPy never use the Rust RIF reader for these checks. [Independent verifier](compare.py) · [Pinned GGUF reader](https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/gguf-py/gguf/gguf_reader.py)

For each quantized tensor, the verifier selects its first, middle and last packed blocks, deduplicating indices for tiny fixtures. It decodes the source blocks with pinned llama.cpp Python and the corresponding published blocks with the native Rust scalar reference decoder, comparing binary32 bits exactly. The exhaustive artifact check is on the packed bytes. The deterministic GQA fixture uses upstream decoded vectors for Q4_K and Q6_K and compares interleaved and split-half attention scores at position pairs `(0,0)`, `(3,1)` and `(127,45)`, with `1e-12 × max(1, |reference|)` tolerance. [Rust block decoder driver](../../conformance/examples/decode_rif_blocks.rs) · [Pinned decoder](https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/gguf-py/gguf/quants.py) · [GQA and rejection fixtures](../../engine-format/src/checkpoint/gguf/tests.rs)

<!-- qualification conformance results -->

| Variant | Stored scalars | Identity tensors | Q/K tensors | Q/K rows | Embedding alias | Tokenizer entries | Decoded block values |
|---|---:|---|---|---:|---|---:|---:|
| 135m-f16 | 134,515,008 | F16 × 151, F32 × 61 | F16 × 60 | 23,040 | Yes | 12 | 0 |
| 135m-Q8_0 | 134,515,008 | F32 × 61, Q8_0 × 151 | Q8_0 × 60 | 23,040 | Yes | 12 | 20,256 |
| 135m-Q4_K_M | 134,515,008 | F32 × 61, Q4_K × 16, Q5_0 × 106, Q6_K × 14, Q8_0 × 15 | Q5_0 × 60 | 23,040 | Yes | 12 | 40,416 |
| 135m-Q5_K_M | 134,515,008 | F32 × 61, Q5_1 × 106, Q5_K × 16, Q6_K × 14, Q8_0 × 15 | Q5_1 × 60 | 23,040 | Yes | 12 | 40,416 |
| 135m-Q6_K | 134,515,008 | F32 × 61, Q6_K × 30, Q8_0 × 121 | Q8_0 × 60 | 23,040 | Yes | 12 | 40,416 |
| 1.7b-Q4_K_M | 1,711,376,384 | F32 × 49, Q4_K × 96, Q6_K × 25 | Q4_K × 48 | 98,304 | Yes | 12 | 129,792 |
| 1.7b-Q5_K_M | 1,711,376,384 | F32 × 49, Q5_K × 96, Q6_K × 25 | Q5_K × 48 | 98,304 | Yes | 12 | 129,792 |
| 1.7b-Q6_K | 1,711,376,384 | F32 × 49, Q6_K × 121 | Q6_K × 48 | 98,304 | Yes | 12 | 129,792 |
| 3b-Q4_K_M | 3,426,473,600 | F32 × 53, Q5_0 × 105, Q8_0 × 27 | Q5_0 × 52 | 166,400 | Independent output | 9 | 17,664 |
| 7b-Q4_K_M | 6,738,415,616 | F32 × 65, Q4_K × 129, Q6_K × 33 | Q4_K × 64 | 262,144 | Independent output | 10 | 173,568 |

All matrix rows use source architecture `llama`. Stored scalar counts exclude an omitted output projection. Each artifact comparison used the publisher-pinned source.

<!-- end qualification conformance results -->

## Performance methodology

Benchmarks use optimized MSVC and GNU builds, Rust 1.100.1, an Intel Core i5-10300H on Windows 10 build 19045 and Debian under WSL on the same host. The HDD is a Seagate ST1000LM049 on `D:`. The SSD is a WDC PC SN530 on `C:`. Both NTFS volumes are exposed to WSL through DrvFs. Inputs, snapshots, staging and each sequential I/O baseline share their designated volume. Process RSS is the Windows peak working set or Linux `wait4` maximum RSS. CPU percentage is process user plus kernel time divided by wall time, expressed as a percentage of one core. Timing excludes input SHA-256, output SHA-256 and independent verification. Files are hashed before the first trial and each output is hashed after publication. These are cache-uncontrolled, buffered trials. Some trials overlap other qualification work, and both source and output may benefit from the OS cache. The baseline writes and syncs 256 MiB and then reads the same file immediately. Its read speed includes cache hits. No controlled cold-cache readings were taken.

Logical read traffic is input capture plus snapshot planning, snapshot writing and verification reads, plus one staged RIF traversal. Logical write traffic is the snapshot plus staged RIF. Amplification divides total logical traffic by source file bytes. Temporary file bytes are snapshot plus staging lengths at their peak and exclude filesystem metadata and cache. Phase timers measure capture, parse and planning, write and flush, sync, fused verify, and publish. The row timers are subsets of write and verify, including packed-row source reads and compaction. Seek time is application time in `seek`, including offset changes satisfied by the cache. These counters do not measure physical disk I/O or head motion. [Benchmark harness](benchmark.py)

<!-- qualification performance results -->

Raw trial counters, medians, variability, artifact hashes and full encoding histograms are in the [Windows HDD](qualification-windows.jsonl), [Windows SSD](qualification-windows-ssd.jsonl), [Windows SSD supplemental](qualification-windows-ssd-variants.jsonl), [Windows SSD 7B](qualification-windows-ssd-7b.jsonl), [WSL HDD](qualification-linux.jsonl), and [WSL SSD](qualification-linux-ssd.jsonl) logs.

| Platform | Variant | Source → RIF (B) | Wall median (min–max), s | Input MB/s | CPU % | Peak RSS (MiB) | Read / write (GB) | Amplification | Temp (GB) |
|---|---|---|---|---:|---:|---:|---|---:|---:|
| Windows HDD | 135m-f16 | 270,885,952 → 270,912,914 | 20.53 (20.09–56.97) | 13.2 | 10.7 | 7.39 | 1.13 / 0.54 | 6.178× | 0.54 |
| Windows HDD | 135m-Q8_0 | 144,811,360 → 144,838,226 | 4.94 (4.79–5.92) | 29.3 | 19.9 | 7.40 | 0.60 / 0.29 | 6.177× | 0.29 |
| Windows HDD | 135m-Q4_K_M | 105,454,432 → 105,481,298 | 3.33 (3.01–5.24) | 31.7 | 21.6 | 7.40 | 0.44 / 0.21 | 6.152× | 0.21 |
| Windows HDD | 135m-Q5_K_M | 112,103,776 → 112,130,642 | 5.22 (4.86–6.03) | 21.5 | 17.0 | 7.39 | 0.47 / 0.22 | 6.157× | 0.22 |
| Windows HDD | 135m-Q6_K | 138,383,200 → 138,410,066 | 5.91 (3.90–7.83) | 23.4 | 15.9 | 7.37 | 0.58 / 0.28 | 6.185× | 0.28 |
| Windows HDD | 1.7b-Q4_K_M | 1,055,609,824 → 1,055,631,634 | 700.29 (609.41–737.59) | 1.5 | 1.8 | 7.35 | 4.43 / 2.11 | 6.200× | 2.11 |
| Windows SSD | 135m-Q4_K_M | 105,454,432 → 105,481,298 | 5.07 (3.56–9.04) | 20.8 | 20.0 | 7.70 | 0.44 / 0.21 | 6.152× | 0.21 |
| Windows SSD | 1.7b-Q4_K_M | 1,055,609,824 → 1,055,631,634 | 38.42 (27.24–63.24) | 27.5 | 24.6 | 7.65 | 4.43 / 2.11 | 6.200× | 2.11 |
| Windows SSD | 3b-Q4_K_M | 2,580,116,224 → 2,580,139,882 | 70.47 (54.38–168.23) | 36.6 | 29.2 | 6.20 | 10.99 / 5.16 | 6.261× | 5.16 |
| Windows SSD supplemental | 1.7b-Q5_K_M | 1,225,479,136 → 1,225,500,946 | 42.72 (35.59–94.29) | 28.7 | 27.1 | 7.70 | 5.16 / 2.45 | 6.210× | 2.45 |
| Windows SSD supplemental | 1.7b-Q6_K | 1,405,965,280 → 1,405,987,090 | 53.34 (52.61–126.14) | 26.4 | 22.4 | 7.65 | 5.93 / 2.81 | 6.219× | 2.81 |
| Windows SSD 7B | 7b-Q4_K_M | 4,081,005,216 → 4,081,033,975 | 62.61 (61.46–64.16) | 65.2 | 42.2 | 6.03 | 17.44 / 8.16 | 6.273× | 8.16 |
| Debian WSL SSD | 135m-Q4_K_M | 105,454,432 → 105,481,298 | 5.07 (3.77–8.28) | 20.8 | 16.9 | 18.65 | 0.44 / 0.21 | 6.152× | 0.21 |

Phase and seek times are medians in milliseconds. Independently calculated medians need not add to the median wall time.

| Platform | Variant | Capture | Plan | Write | Sync | Verify | Publish | Q/K write / verify | Source seeks write / verify | Seek API write / verify |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| Windows HDD | 135m-f16 | 11308.7 | 1179.9 | 8038.5 | 3702.6 | 930.1 | 0.4 | 15.8 / 13.5 | 1,142 / 1,142 | 0.58 / 0.54 |
| Windows HDD | 135m-Q8_0 | 81.6 | 13.9 | 430.3 | 3971.9 | 409.1 | 0.3 | 6.9 / 6.8 | 422 / 422 | 0.18 / 0.17 |
| Windows HDD | 135m-Q4_K_M | 64.1 | 14.4 | 312.8 | 2581.7 | 373.4 | 0.5 | 5.4 / 9.5 | 422 / 422 | 0.16 / 0.21 |
| Windows HDD | 135m-Q5_K_M | 66.9 | 15.0 | 1747.6 | 2473.5 | 340.0 | 0.3 | 7.2 / 5.5 | 422 / 422 | 0.24 / 0.20 |
| Windows HDD | 135m-Q6_K | 77.2 | 14.4 | 3413.5 | 1953.4 | 421.4 | 0.6 | 8.7 / 9.7 | 422 / 422 | 0.23 / 0.23 |
| Windows HDD | 1.7b-Q4_K_M | 89421.9 | 928.5 | 317044.4 | 600.1 | 205363.5 | 1.0 | 61705.1 / 39234.2 | 4,658 / 4,658 | 10.62 / 12.85 |
| Windows SSD | 135m-Q4_K_M | 1756.8 | 16.8 | 1991.6 | 532.6 | 340.8 | 0.8 | 7.3 / 6.3 | 422 / 422 | 0.25 / 0.17 |
| Windows SSD | 1.7b-Q4_K_M | 10060.1 | 51.9 | 11273.4 | 662.3 | 12085.4 | 0.7 | 3188.0 / 1927.9 | 4,658 / 4,658 | 6.29 / 5.63 |
| Windows SSD | 3b-Q4_K_M | 24851.2 | 18.1 | 29981.4 | 705.8 | 12824.4 | 0.7 | 5945.0 / 1587.1 | 11,703 / 11,703 | 16.03 / 8.45 |
| Windows SSD supplemental | 1.7b-Q5_K_M | 10123.1 | 53.3 | 15779.0 | 657.2 | 18733.2 | 0.8 | 3173.1 / 4204.2 | 4,658 / 4,658 | 7.24 / 7.33 |
| Windows SSD supplemental | 1.7b-Q6_K | 16764.5 | 152.8 | 28583.8 | 631.6 | 13577.8 | 0.7 | 4552.3 / 2641.3 | 4,658 / 4,658 | 8.15 / 6.13 |
| Windows SSD 7B | 7b-Q4_K_M | 19381.2 | 17.1 | 29728.4 | 223.2 | 13631.1 | 0.6 | 6097.7 / 1449.2 | 18,497 / 18,497 | 20.32 / 9.11 |
| Debian WSL SSD | 135m-Q4_K_M | 1410.7 | 13.0 | 1191.1 | 1845.9 | 325.7 | 0.7 | 8.7 / 8.6 | 422 / 422 | 0.48 / 0.46 |

- Windows HDD sequential baseline, median (range) in MB/s. Write plus sync 118.0 (69.8–138.8), read after write 4643 (4319–4965).
- Debian WSL HDD sequential baseline, median (range) in MB/s. Write plus sync 23.0 (20.2–24.7), read after write 3776 (3336–4153).
- Windows SSD sequential baseline, median (range) in MB/s. Write plus sync 55.6 (43.6–85.7), read after write 4062 (3670–4663).
- Windows SSD supplemental sequential baseline, median (range) in MB/s. Write plus sync 30.0 (28.0–38.5), read after write 3738 (3255–4575).
- Windows SSD 7B sequential baseline, median (range) in MB/s. Write plus sync 722.5 (609.7–742.7), read after write 4424 (4149–5270).
- Debian WSL SSD sequential baseline, median (range) in MB/s. Write plus sync 28.9 (27.0–36.4), read after write 872 (739–1277).

The exploratory 3B WSL HDD run took 1,434.48 seconds at 1.80 MB/s and produced the same SHA-256 as the independently verified Windows output. Its repeat series did not complete, so it contributes a single raw observation. The repeated 135M result provides the cross-platform timing comparison.

<!-- end qualification performance results -->

## Remaining limitations and optimization priorities

- Published tokenizer bytes are checked for exact preservation. Tokenizer execution parity, token sequence comparison, quantized inference and CPU/GPU kernel performance belong to runtime qualification.
- Supported source tags and canonical placement remain intentionally narrow. Other architectures, RoPE scaling or partial RoPE, unknown behavior-bearing tags, split files, big-endian files, Q8_K, IQ/TQ/MX and backend-repacked encodings require separate profiles or wire work. Untagged Q/K order still relies on the producer convention.
- Maintain exact staged verification and no-clobber publication. To reduce I/O within SnapshotExact, benchmark source-ordered layout or bounded positional reads for Q/K. Source-ordered layouts would require revisiting deterministic writer ordering. Rotating bounded gather windows across a head could reuse more of the intervening rows but would require measuring memory, seeks and read amplification together.
- Measure phase-specific OS I/O and device busy time on an otherwise idle host, with a controlled cold run and a separately labeled warm series. Separate snapshot volume placement and sync latency experiments can determine how much room remains after the CPU work. Keep StableExact behind its separate protected-input guarantees.

## I/O bottlenecks

SnapshotExact has a floor of approximately `4S + 2O` logical bytes, where `S` is the source and `O` is the published RIF. Both source payload passes fetch intervening rows for the same-parity Q/K gathers. Compare each pass's snapshot-read counter with the source tensor payload size to isolate repeated window traffic. The planning read includes metadata and alignment coverage. The staged read is one traversal of `O` bytes and creates no second output snapshot.

For the 135M F16 model, each snapshot payload pass reads 293,983,488 bytes and issues 1,142 seeks. The Q4_K_M model's smaller rows reduce that to 112,507,200 bytes and 422 seeks. Their total logical amplification is close, at 6.178× and 6.152× respectively. The seek API timings are small relative to wall time, while the captured write and sync phases vary across trials. The latency of later reads following a seek is included in the phase and row timers. Filesystem cache, concurrent work and writeback prevent attribution of wall-time differences to encoding alone.

The 7B SSD run moved 25.60 GB of logical I/O for a 4.08 GB source. Capture, writing and fused readback accounted for nearly all of the measured conversion time. Each source payload pass issued 18,497 seeks, while the seek calls themselves took a median 20.32 ms during writing and 9.11 ms during verification. The 1.7B Q4_K_M runs produced identical bytes on both devices, with the HDD series taking a median 700.29 seconds and the SSD series taking 38.42 seconds under their respective workloads. This spread and the variation in same-device sequential baselines make storage and cache conditions central to interpreting the results.

The 3B OpenLLaMA file labeled Q4_K_M contains 157 Q5_0 tensors, 27 Q8_0 tensors and 53 raw F32 tensors. The label describes the publisher's recipe. The 1.7B SmolLM2 Q4_K_M file has Q4_K and Q6_K blocks alongside raw F32 and provides the real mixed K case. These two inputs exercise different block geometry despite sharing a label.

## Reproduce

From the repository root, use Python 3.11 or later with NumPy 1.26.4 (the runs used Python 3.12), Rust, and a checkout of llama.cpp at `e75ee11024befa163cbc0398f9e697e4b32c5f2c` (b7642). Use `.exe` for the two Rust executable paths on Windows. Run the benchmark with sources, snapshots and output on the device under test. Model and build data are intentionally excluded from the deliverables.

```sh
cargo build --locked --release -p engine-format -p engine-conformance --bin engine --example decode_rif_blocks
mkdir -p target/qualification-models target/qualification-runs
python - <<'PY'
from pathlib import Path
import json
import subprocess

models = json.loads(Path('validation/gguf-conversion/qualification-models.json').read_text())
for model in models:
    file = model['filename']
    url = f"https://huggingface.co/{model['repository']}/resolve/{model['revision']}/{file}?download=true"
    subprocess.run(['curl', '--fail', '--location', '--retry', '2', url,
                    '--output', f'target/qualification-models/{file}'], check=True)
PY
python -B validation/gguf-conversion/benchmark.py target/release/engine \
    validation/gguf-conversion/qualification-models.json target/qualification-models target/qualification-runs \
    --upstream /path/to/llama.cpp/gguf-py/gguf --rust-decoder target/release/examples/decode_rif_blocks

cargo test --locked --workspace --all-targets
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
git diff --check
```

Use repeated `--model <id>` to select rows from the manifest. The default is three trials per selected model. To inspect a separately published file, run `compare.py <pinned-gguf-package-dir> <source.gguf> <published.rif> --rust-decoder <decode_rif_blocks>`.

<!-- qualification checks -->

| Workspace check | Windows | Debian WSL |
|---|---|---|
| Locked tests, workspace and all targets | 65 passed | 66 passed |
| Formatting | Passed | Passed |
| Locked Clippy, all targets, warnings denied | Passed | Passed |

RIF 1.0 golden bytes, existing HF/Safetensors conversion, one-pass staged readback, changed-source snapshot behavior, and no-clobber publication tests passed. Negative tests cover unsupported architecture and encoding, malformed or truncated headers and ranges, invalid scales and incorrect transformations. The independent verifier also rejected a corrupted fixture with its original CRC and rejected the same payload after its new CRC was written. `git diff --check` passed.

<!-- end qualification checks -->
