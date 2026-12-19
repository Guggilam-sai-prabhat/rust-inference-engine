# Milestone 2C.5 conversion handoff

Safetensors produces dense RIF 1.0. The GGUF Llama profile produces RIF 1.1, including for dense sources. The conversion paths use private source snapshots, bounded transfer buffers, one fused staged verification traversal and atomic no-clobber publication. The standalone CLI can validate a container or compare its logical content against a local source. Backend preflight checks the profile and each logical use before runtime setup, including independently checking both uses of tied storage. [Compatibility matrix and CLI](../../docs/RIF_CONVERSION_COMPATIBILITY.md) · [Runtime contract](../../docs/RIF_RUNTIME_INTEGRATION.md)

## Correctness evidence

- The RIF 1.0 and 1.1 independent golden artifacts match native writer output byte-for-byte. The reference decoder matched 23,040 decoded binary32 values from 160 pinned upstream blocks for the 1.1 qualification. [2C.2 report](../rif-1.1/report.md)
- The GGUF mixed fixture covers all thirteen admitted source tensor types. The dense fixture covers an independent output owner. The grouped-attention fixture compares results after the interleaved-to-split-half transform. [2C.3 report](report.md)
- All ten pinned real GGUF variants passed exhaustive packed payload and tokenizer byte comparison on the published artifacts. The independent verifier checked 838,656 Q/K rows and 722,112 sampled decoded values, with exact binary32 matches. Three Windows conversions per variant yielded identical artifact hashes. The 135M Q4_K_M artifact hash also matched across three Debian WSL trials. [2C.4 report, model pins and raw results](qualification.md)
- The measured Dhir-2B Safetensors rerun compared 4,060,334,080 payload bytes from 310 source tensors across two shards. The 311 logical RIF tensors include the tied output. [Safetensors conversion I/O](../rif-conversion/io-optimization.md)

## Measured conversion resources

These are earlier qualification measurements on the same Intel Core i5-10300H host. The GGUF rows give medians over three trials. Disk and cache conditions varied across GGUF runs. Timing excludes input hashing, artifact hashing and independent verification.

| Source and platform | Wall time (s) | Input MB/s | Peak RSS (MiB) | Logical I/O amplification | Extra disk (GB) |
|---|---:|---:|---:|---:|---:|
| SmolLM2 135M Q4_K_M, Windows HDD | 3.33 | 31.7 | 7.40 | 6.152× | 0.21 |
| SmolLM2 135M Q4_K_M, Debian WSL SSD | 5.07 | 20.8 | 18.65 | 6.152× | 0.21 |
| SmolLM2 1.7B Q4_K_M, Windows HDD | 700.29 | 1.5 | 7.35 | 6.200× | 2.11 |
| SmolLM2 1.7B Q4_K_M, Windows SSD | 38.42 | 27.5 | 7.65 | 6.200× | 2.11 |
| OpenLLaMA derivative 3B Q4_K_M, Windows SSD | 70.47 | 36.6 | 6.20 | 6.261× | 5.16 |
| Emma-500 7B Q4_K_M, Windows SSD | 62.61 | 65.2 | 6.03 | 6.273× | 8.16 |

The Dhir-2B Windows HDD source-warmed series recorded a 271.43 s median at 14.96 MB/s, a 19.03 MiB peak working set median and 6.05× process I/O amplification. The cold-input optimized trial took 277.93 s at 14.61 MB/s. Safetensors process counters and GGUF logical counters use different measurement boundaries. [Safetensors source-warmed and cold-input series](../rif-conversion/io-optimization.md) · [GGUF methods and phase measurements](qualification.md)

Allow approximately the snapshot size plus the output size in free disk for conversion, in addition to existing input files. Place the staging allocation on the destination volume. File-backed inspection and validation also need disk for a private artifact snapshot. Source-backed validation holds source and artifact snapshots concurrently. Peak process memory depends on bounded metadata, shard read buffers and decoder or consumer allocations. The table records observed conversion memory under those workloads.

## Handoff validation

| Check | Windows x64 MSVC | Debian x64 under WSL |
|---|---|---|
| Locked offline workspace tests, all targets | 69 passed | 70 passed |
| Workspace formatting | Passed | Passed |
| Locked offline workspace Clippy, all targets, warnings denied | Passed | Passed |

The handoff tests cover CLI inspection, source comparison, unsupported source versions, argument error classification, unknown runtime profile revisions, backend model rejection and packed projection rejection for a tied output. Passing admission preserves access to the same validated artifact and resolves both tied roles to identical bytes. [Handoff tests](../../engine-format/tests/handoff.rs)

An additional Windows GNU build was blocked during dependency compilation by the installed MinGW assembler's lack of x86-64 support.

## Remaining runtime and conversion work

- Implement and qualify backend graph/profile validation and the first execution backend. Start with explicit capability reporting for dense and packed role uses, planned tensor and KV memory, and token-ID parity with a reference model.
- Qualify HFAS and GGTK tokenizer loaders separately using token sequences, special tokens and chat-template behavior. Existing evidence covers stored bytes, including embedded templates.
- Extend architecture, producer and encoding support through explicit profiles with independent differential tests. Untagged GGUF Q/K ordering still depends on the producer contract.
- Measure phase-specific OS I/O, controlled cache states and dedicated snapshot placement. Evaluate bounded positional row reads or source-ordered layouts with the same staged verification and publication guarantees.
