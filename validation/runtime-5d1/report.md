# Runtime 5D.1 real-model qualification

**Partial qualification.** Dhir-2B’s original BF16 source is compatible with `org.rif.dhir` revision 1. The publisher’s Dhir-5B-A1.7B is a sparse MoE decoder, and the native converter rejected its pinned `dhir_moe` configuration. Available physical RAM precluded resident Dhir-2B inference. Both official GGUF families use architecture tags outside the current importer. The [qualification matrix](qualification-matrix.md) records the disposition of each requested real-model test.

## Architecture and provenance

The pinned 2B checkpoint is `zenteiq-ai/Dhir-2B@7cbe444cd1e45e25197cfa0f683b2cb575858169`, a tied 28-layer dense instruct model with hidden width 2,048 and 16Q/8KV attention. The public, ungated 5B checkpoint is `zenteiq-ai/Dhir-5B-A1.7B@b2e70cd2c335dd9758983992fcc734574dba866e`, an untied 28-layer instruct model with width 2,560 and 20Q/5KV attention. The 5B shard index contains 1,263 tensors. The publisher records 5,094,471,168 BF16 parameters. Dhir-2B has 2,030,167,040 BF16 elements across 310 unique source tensors. Both publishers’ configs specify a 16,384-token context and both model implementations apply per-head Q/K RMSNorm before split-half RoPE. Dhir-5B changes the RoPE base from `1e6` to `1e7` and uses top-2 routing among 12 SwiGLU experts in each layer. The [architecture audit](architecture-audit.md) covers tensor and config semantics. The [model manifest](model-manifest.json) records source and artifact identity, licensing, and verification scope.

The 5B config, tokenizer, index and implementation files were downloaded at the exact revision. Its four weight digests and byte counts came from the publisher’s registry. The 5B weight shards were left remote because the exact config failed native admission. The 2B and 5B tokenizer JSON, tokenizer config and chat template files have identical SHA-256 digests across the pinned snapshots.

## Conversion and exact storage

| Model | Source bytes | RIF bytes | Conversion wall time | Peak working set | Exact tensor match |
|---|---:|---:|---:|---:|---|
| Dhir-2B BF16, current release and SSD staging | 4,067,206,462 | 4,067,196,523 | 196.015 s converter / 198.327 s process | 20,090,880 B | PASS, all 310 unique BF16 payloads and one output alias |
| Dhir-5B BF16 | 10,196,018,331 | — | — | — | Blocked by the `dhir_moe` profile |

The current 2B conversion checked every stored BF16 payload and auxiliary section during staged readback. Effective output throughput was 20.75 MB/s. The SHA-256 of the fresh artifact exactly matched the retained RIF 1.1. A separate `validate --against` on the fresh artifact passed in 306.973 s with 19,542,016 B peak working set. The retained RIF passed the same check in 845.735 s with 20,185,088 B peak working set. Its `inspect` took 480.716 s with 5,931,008 B peak working set. The retained-artifact checks include HDD snapshot I/O. The existing-output test rejected the retained destination with exit code 1. The workspace tests cover single-file and sharded input, checksum rejection, deterministic conversion and atomic no-clobber publication. The actual 2B source has two shards. [Conversion measurements](results/conversion.json) · [Local input inventory](results/dhir-2b-inventory.json)

The conversion used approximately 8,127,566,131 B of temporary storage for source snapshots and the staged output in addition to the local source. A prior process-counter profile of the same artifact measured 16.43 GB logical reads and 8.13 GB writes, about 6.04× the source size in aggregate. The old HDD conversion took 853.130 s, with 19,943,424 B peak working set. The consolidation verifier compared 4,597,204,992 logical bytes including the alias. The fresh output inherits this evidence through its exact artifact digest. A supplemental Python comparison was stopped when available physical RAM fell to about 324 MiB and the process working set reached 3.32 GiB. Differences in disk placement and concurrent load prevent a converter speedup conclusion from these timings. [Conversion I/O profile](../rif-conversion/io-optimization.md) · [Historical conversion](../rif-conversion/report.md) · [Independent consolidation check](../rif-consolidation/report.md)

## Tokenization and reference activations

The [tokenizer corpus](prompts/tokenizer-seeds.json) covers 12 language labels, including the requested Indic scripts, English, mixed-language prompts, combining characters, emoji, mathematics, scientific prose, code, data formats, URLs, special-token-like strings and whitespace/control cases. The complete Dhir-2B RIF passed on Windows and Debian after the tokenizer fix. The corpus tested encoding for 1,130 inputs, decoding and streaming reconstruction for all 131,072 vocabulary IDs and five additional sequences, and exact rendering and IDs for 10 chat cases. Both comparisons had zero mismatches. Structured tool declarations and assistant tool calls are outside the native role/content API. [Windows parity](results/tokenizer.json) · [Debian parity](results/tokenizer-full-linux.json) · [Tokenizer-only diagnostic](results/tokenizer-fixture-linux.json)

The original full-RIF run exposed a lone-carriage-return failure. ByteLevel maps CR to `č` (`U+010D`), which is absent from the official BPE vocabulary. Upstream emits `[]` for `"\r"` without special tokens, while the original native encoder returned an error. Upstream encodes `"A\rB"` as `[5050]` and preserves `"\r\n"` using its added token `[1379]`. The Rust HF loader now selects upstream missing-symbol behavior when neither UNK nor byte fallback provides an ID. GGUF keeps its existing policy. The isolated regression reproduces the pre-fix error and covers a lone CR and CR between known symbols. [HF loader](../../tokenizer/src/hf.rs) · [BPE engine](../../tokenizer/src/bpe.rs) · [Regression test](../../conformance/tests/runtime_generation.rs)

The independent NumPy 1.26.4 CPU FP32 reference generated a 128-token causal forward on the original 2B BF16 weights. It captured embedding, first/middle/final layers, final normalization and full vocabulary logits, with zero NaNs and infinities. The reusable [reference index](results/reference.json) contains fixed input IDs, top-five IDs for the requested prefix positions and checksums for all 54 activation arrays. The run took 152.471 s and used explicit causal GQA with one OpenBLAS thread. The bounded vocabulary projection produced bit-identical logits to the original NumPy implementation in a four-position SmolLM2-135M regression. Native-versus-reference logit errors, top-1/greedy parity and per-operator error measurements remain pending for trained Dhir. The next comparison starts with `ScalarReference` and then `ExactFp32Simd`. Official Transformers/PyTorch output remains a separate unexecuted reference.

## CPU performance and long context

| Model and encoding | Threads | Prefill tok/s | Decode tok/s | TTFT | Peak RSS |
|---|---|---|---|---|---|
| Dhir-2B BF16 | — | — | — | — | Blocked by available physical RAM |
| Dhir-2B Q8_0 / Q4_K_M | — | — | — | — | Blocked by GGUF admission |
| Dhir-5B BF16 / packed | — | — | — | — | Blocked by MoE admission |

The measured regression cohort reran all five SmolLM2 models in release mode at 4T with the historical prompt, 16 greedy output tokens, and one warmup. The 135M cases ran five repetitions. The 1.7B case initially lacked headroom and finished three repetitions after a recheck showed 3,410,624,512 B available. All five reproduced the 5D prompt and generated token IDs. Conversion, reference or workspace jobs shared the host during measurements. The rates below document execution under that load. TTFT is the warm prefill-to-first-token measurement, covering input forward, the output projection and first sample. Model load, preparation and tokenization have separate timings. [SmolLM2 regression samples](results/smollm-regression.json)

| SmolLM2 | Prefill tok/s, median (range) | Decode tok/s, median (range) | Warm TTFT (ms) | Peak working set (MiB) |
|---|---:|---:|---:|---:|
| 135M F16 | 458.64 (284.4–517.1) | 36.08 (29.5–43.1) | 102.9 | 274.1 |
| 135M Q8_0 | 421.02 (318.4–449.6) | 77.27 (60.1–88.0) | 80.9 | 153.6 |
| 135M Q4_K_M | 354.08 (326.2–464.4) | 75.01 (64.2–82.8) | 96.2 | 116.0 |
| 135M Q6_K | 407.47 (372.1–466.9) | 78.07 (68.4–85.9) | 83.6 | 147.3 |
| 1.7B Q4_K_M | 28.80 (26.9–33.3) | 6.71 (6.5–7.1) | 1,180.6 | 1,048.4 |

The isolated attention sweep ran 108 configurations on synthetic Q/K/V inputs at the exact Dhir head geometries. It covered 128/512-token prefill and 128/512/1,024/2,048-token populated decode, with token- and head-major KV, scalar and SIMD standard attention, and tiled attention with tile sizes 16/32/64/128. The largest absolute output difference from the scalar attention path was `5.36e-7`. The table reports median per-call latency at 4T for one layer. The tiled kernel reported zero dynamic attention scratch, a metric that excludes worker scratch. [Isolated attention measurements](results/attention.json)

| Geometry | Workload | Scalar baseline (ms) | Head-major SIMD standard (ms) | Head-major SIMD tiled, 64 (ms) |
|---|---|---:|---:|---:|
| 2B | 512-token prefill | 119.15 | 23.21 | 15.22 |
| 5B | 512-token prefill | 143.06 | 35.55 | 24.19 |
| 2B | 2,048-token populated decode | 8.38 | 2.21 | 1.15 |
| 5B | 2,048-token populated decode | 4.41 | 2.16 | 1.95 |

## Memory feasibility

Intel Core i5-10300H, 4 physical cores / 8 logical processors, AVX2/FMA/F16C, Windows 10 x64, Acer power plan. Installed RAM exposed to Windows was 8,412,778,496 B (7.84 GiB) and available physical RAM was 1,132,679,168 B (1.05 GiB) at the qualification sample. A recheck after releasing the supplemental verifier showed 3,497,213,952 B (3.26 GiB) available, below the 2B weight payload alone. Initial commit headroom was 8,249,708,544 B. Windows reported system pagefiles on both the SSD (`C:`, 8,023 MiB allocated) and HDD (`D:`, 4,096 MiB allocated). The workspace HDD had 730,843,377,664 B free. A 256 MiB unbuffered sequential read measured 44.31 MB/s during concurrent disk activity. [Raw hardware sample](results/hardware.json) · [Sequential read sample](results/storage-read.json)

| Weight and execution budget | Dhir-2B | Dhir-5B |
|---|---:|---:|
| BF16 payload, scalar or same-weight SIMD lower bound | 4,060,334,080 B (3.78 GiB) | 10,188,942,336 B (9.49 GiB) |
| Unpacked FP32 payload lower bound | 8,120,668,160 B (7.56 GiB) | 20,377,884,672 B (18.98 GiB) |
| Official Q8_0 file size | 2,163,767,872 B | 5,422,206,560 B |
| Official Q4_K_M file size | 1,286,077,216 B | 3,361,673,024 B |
| Logical FP32 KV bytes/token | 229,376 B | 143,360 B |

Weight figures use tensor sizes from the 2B Safetensors headers and the 5B publisher shard index. The GGUF values are artifact sizes, including metadata. Actual admission and resident memory remain unmeasured. The in-memory native lower bound uses unique stored weights. Scalar and SIMD have the same weight floor, and the native SIMD path decodes weights into bounded working scratch. Add KV allocation, tokenizer/model metadata, activation buffers, RoPE tables, thread stacks, and worker scratch. The workspace caps retained activation pool size at 16 MiB and representative retained per-worker buffers at approximately 1.13 MiB. Actual temporary and allocated memory can exceed retained buffer limits during operations. The native verification harness can hold multiple model copies. Run separate native and reference processes for memory-sensitive comparisons.

| Populated context | 2B logical KV (MiB) | 5B logical KV (MiB) | Dhir full-model execution |
|---:|---:|---:|---|
| 128 | 28 | 17.5 | Blocked |
| 512 | 112 | 70 | Blocked |
| 1,024 | 224 | 140 | Blocked |
| 2,048 | 448 | 280 | Blocked |
| 4,096 | 896 | 560 | Blocked |
| 8,192 | 1,792 | 1,120 | Blocked |
| 16,384 | 3,584 | 2,240 | Blocked |

The KV figures use `layers × 2 × kv_heads × head_dim × 4 × tokens`. Capacity growth, allocator retention and head-major layout padding affect allocated bytes. A 32 GiB or larger host is appropriate for staged dense qualification and official FP32 reference work. Recheck the live physical and commit headroom and reference peak before running maximum context. Available temperatures and ambient conditions were insufficient to characterize thermal behavior on this host.

The native CLI rejected a one-byte weight budget for the real Dhir-2B RIF before weight preparation. The diagnostic reported the expected 4,060,334,080 unique bytes. The CLI also rejected a zero context request during argument validation. These runs exercise failure handling without exhausting host memory. KV rollback, allocation budgets and context-capacity semantics remain covered by synthetic workspace tests. [Resource rejection evidence](results/resource-rejections.json)

## Quantization, correctness gaps and next milestone

The official Q8_0 and Q4_K_M variants exist. Q6_K and Q5_K_M are absent from the audited publisher manifests. The pinned Q4_K_M header ranges report `dhir` and `dhirmoe` respectively. Q4_K_M is a model-level recipe. Both file families require architecture-specific admission rules in addition to the block-encoding registry. The local Dhir-2B-think Q8_0 and Q4_K_M files derive from a separate thinking checkpoint. Packed-execution numerical error and quantization quality measurements remain blocked. Once compatible artifacts are admitted, compare packed execution first against the same packed weights independently decoded to FP32, and compare quality separately against the original BF16 checkpoint. [Admission evidence](results/admission.json)

The architecture rejection is an expected support boundary. Qualification tooling adds shape-specific attention benchmarks and independent reference capture. The existing native decoder, engine dependencies, golden RIF fixtures and specification were preserved. On Rust 1.100.1, Windows MSVC passed 146 tests and Debian WSL passed 147, with zero failures and zero ignored tests. Formatting, Clippy with warnings denied, and `git diff --check` passed. [Workspace verification](results/workspace.json) · [Reproduction instructions](reproduce.md)

The next qualification run needs a memory-capable host to complete native Dhir-2B scalar and optimized forward parity, then KV invariants, grouping and thread scaling, and generation and quality checks. The [prepared prompts](prompts/generation.json) cover conversation, multilingual generation, reasoning, JSON, multi-turn instruction-following, tool calls and deterministic retrieval. Dhir-5B needs a separately scoped MoE profile. Both official quantized families need a Dhir-aware GGUF adapter. **Runtime 5E readiness remains open** pending a trained-Dhir scalar/SIMD parity baseline.
