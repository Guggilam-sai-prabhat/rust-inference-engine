# Milestone 1 — Real checkpoint validation

Executed December 16, 2026, in the x86_64 Linux workspace. Original runtime
loader files were compared byte-for-byte to the previous milestone archive:
**no original source files changed**. Only a Rust conformance example was added.

**Result: PASS.** Three publisher-distributed pretrained checkpoint files were
downloaded and matched the independently published SHA-256 digests. 638
tensors containing exactly 1,020,807,680 payload bytes matched official
safetensors 0.8.0 in names, shape, dtype, data-relative offsets, byte counts,
file metadata, and **every payload byte**. Pythia is GPT-NeoX-style; the two
SmolLM2 checkpoints are Llama-style. This tests import only, not model execution.

| Checkpoint | File bytes | Dtype | Tensors | Verified payload bytes | Median native open (ms) | Median native full scan (ms) | Max open RSS (MiB) | Max full scan RSS (MiB) | Result |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| [EleutherAI/pythia-14m](https://huggingface.co/EleutherAI/pythia-14m/blob/main/model.safetensors) | 28,143,920 | F16 | 76 | 28,135,424 | 22.1 | 14.2 | 1.38 | 28.23 | PASS |
| [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/model.safetensors) | 269,060,552 | BF16 | 272 | 269,030,016 | 185.0 | 128.2 | 1.47 | 258.07 | PASS |
| [HuggingFaceTB/SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/blob/main/model.safetensors) | 723,674,912 | BF16 | 290 | 723,642,240 | 386.9 | 248.4 | 1.49 | 691.64 | PASS |

## Method

- CPU reported by OS: Intel Xeon Platinum 8573C; 9 available logical CPUs;
  approximately 9.73 GiB host-visible RAM; Rust 1.100.1, release optimized.
- Snapshot path set using TMPDIR to a disk-backed ext4 directory on the workspace.
  Default /tmp is tmpfs in this environment.
- Native open timing includes parser, full snapshot file copy and mmap; excludes
  download, compilation, full scan, and durable-storage fsync.
- Three fresh processes per checkpoint; report median native open/scan and max
  process peak RSS (VmHWM) across the three runs. Cache state uncontrolled; files
  were previously read. These are local indicative timings, not cold-cache or
  production throughput benchmarks.
- Full-scan RSS includes mapped weight pages touched by the byte sum. Open RSS
  does not represent total system memory; page cache/storage use is additional.
- Differential comparison is a separate process; the reference reads the file
  into heap memory, which is intentionally excluded from native RSS benchmarks.
- Real checkpoint negative tests (SmolLM2-135M): one-byte truncation, one appended
  unindexed byte, and 1 MiB admission limit were all rejected.
- Original 17 workspace tests, formatting and strict Clippy passed again.

## Scope and limitations

The largest verified single checkpoint is 723,674,912 bytes (~724 MB, 690 MiB).
No multi-GB, sharded-model index, GGUF, token generation, inference throughput,
or logits testing was performed. The loader still copies each file into a
private snapshot, requiring an additional file-sized disk allocation.
The low open RSS is an effect of demand paging, not proof that all inference
could run on that RSS. No original architecture was changed. The additional
harness and raw outputs are included here; model weights are not bundled.

See reproduce.md and SHA256SUMS to rerun and independently verify the tests.
