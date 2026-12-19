
# RIF conversion architecture v2 — research and implementation plan

**Date:** 18 December 2026  
**Status:** SnapshotExact, fused verification, and the Safetensors and GGUF adapters are implemented. Alternate source policies and pipeline optimizations remain proposals.  
**Scope:** Native Rust conversion and artifact validation (Milestone 2B.1); prepares the reusable I/O layer for GGUF (2C). Milestone 2C.6 makes RIF 1.1 the sole native artifact for all adapters. This is an independent inference engine, not affiliated with a product or model family.

The current implementation and local Windows profiling file were not available for direct source-code review in this session. Baseline data comes from the user's reported measured DHIR-2B run; exact phase-to-file operation attribution must be confirmed in the repository. The literature review targets relevant checkpoint I/O, serialization, immutability and publication research; it is not a claim to have surveyed every paper ever published.

## 1. Evidence and diagnosis

| Metric | Reported baseline |
|---|---:|
| Source BF16 weight bytes | 4,060,334,080 |
| Source tensors verified exactly | 310 |
| Total wall time | 607.6 s |
| Effective source throughput | 6.68 MB/s |
| Application-level file reads + writes | 29.82 GB |
| I/O amplification versus weight bytes | 7.34x |
| CRC CPU work / reported wall-time share | 29.3 s / 4.8% |
| Earlier conversion time under different conditions | 853.13 s |
| Earlier peak working set | 19 MiB |

Phase wall times: source snapshots 215.8 s (35.5%), RIF writing 155.0 s (25.5%), RIF reopen/checksums 79.8 s (13.1%), source/output and auxiliary comparison 155.0 s (25.5%). Aggregate I/O / wall time is approximately 49.1 MB/s, NOT a physical device-bandwidth measurement. Cache, background disk activity, sync and overlapping CPU activity can change the result. The earlier 853.13 s run is not a controlled comparison.

Eliminating a 4.07 GB reread would reduce logical I/O from 29.82 to about 25.75 GB (13.6%), or approximately 6.34x. It does not establish a wall-time speedup. If CRC time were entirely on the serial critical path and became zero, Amdahl's law would cap its isolated gain at roughly 1.05x; measure overlap before treating that as a precise bound.

## 2. Research synthesis

| Source | Transferable finding | Implication for RIF | Boundary |
|---|---|---|---|
| [ServerlessLLM, OSDI 2024][1], sections 4, 7.2 | Offset-indexed contiguous tensor storage, reusable buffers, bulk I/O, concurrent pipeline; 16 MB chunks and four CPU cores in the authors' setup. | Build an offset plan before moving weight bytes; overlap stages. | SSD-to-GPU loading on high-end servers, not CPU-to-disk format conversion. Do not copy GPU-specific layouts or extrapolate speedups. |
| [ByteCheckpoint, NSDI 2025][2], sections 3–5 | Planner/engine/storage separation; avoid redundant I/O; asynchronous pipelines and monitoring. Reported up to 9.96x saving and 8.80x loading improvements. | Separate architecture adapters from reusable conversion executor and storage policies; avoid repeated reads of tensors. | Distributed training checkpointing and resharding, not local RIF conversion. |
| [DataStates-LLM, HPDC 2024][3], sections 4–5 | Stable tensor values allow background capture and staging. | Explicit source stability is a precondition for dropping full snapshots. | Training immutability windows differ from files potentially mutated by another process. |
| [DataStates-LLM, 2026][4], sections IV–V | Distinguish tensor bytes from control metadata; coalesce fragments, overlap bulk I/O and serialization. One torch.save experiment measured ~22% serialization overhead. | Preserve data bytes rather than deserialize all weights into numerical objects; plan metadata separately. | That serialization breakdown is not the measured RIF bottleneck. |
| [MMAP in DBMSs, CIDR 2022][5], sections 3–4 | Explicit I/O offers control; mmap performance suffered during page eviction and across multiple SSDs. | Buffered, explicit streaming reads for one-off conversion; use mmap selectively for immutable runtime files. | Database scan benchmarks, not a universal claim that mmap is slower. |
| [Check-N-Run, NSDI 2022][6] | Differential checkpoints and quantization reduce bytes moved for large training states. | In the future, content-addressed reuse for identical tensors/artifacts; quantization changes bytes and needs quality validation. | Differential training checkpoints are not appropriate for the first complete RIF conversion. |
| [HPC ML I/O survey, ACM Computing Surveys 2025][7] | ML I/O patterns and bottlenecks differ by lifecycle phase and hardware. | Measure the conversion separately from model loading and inference. | Survey, not a RIF benchmark. |
| [Crash-consistent applications, OSDI 2014][8] | Publication correctness depends on filesystem persistence semantics. | Treat file completion, verification, no-clobber commit and durability as separate state transitions. | Validate platform-specific semantics on Windows and Linux. |

Production engineering references: [InstantTensor][9] streams Safetensors toward GPU with reusable data transfers; its reported H200 performance is not a disk-to-disk conversion benchmark. [Model Streamer][10] overlaps storage reads with consumer copies. [Tensorizer][11] uses independent streams and configurable concurrent readers. [Safetensors spec][12] exposes tensor byte ranges. [llama.cpp conversion and GGUF writer][13] use a separate metadata/layout-writing phase and tensor-writing phase. [vLLM load config][14] exposes multiple loading strategies rather than forcing a single strategy for all storage environments. These support the architecture choices below, not an implied performance guarantee.

## 3. Proposed architecture

```mermaid
flowchart TD
    S[Safetensors directory] --> I[Input adapter and bounded parser]
    G[GGUF file, M2C] --> I
    I --> P[Architecture normalization and ConversionPlan]
    I --> Q[Source stability policy]
    Q --> E[Bounded streaming executor]
    P --> E
    E --> W[RIF 1.1 staged writer]
    W --> V[Single final streaming verifier]
    Q --> V
    P --> V
    V --> C[Atomic no-clobber publication]
    C --> R[Immutable RIF artifact]
    R --> L[Independent runtime loader]
```

### 3.1 Metadata / planning layer

Read bounded headers, configuration, manifest, tokenizer files and auxiliary metadata. Validate regular files, path containment (including links/reparse points), checked dimensions and ranges, exact shard coverage, known dtype, architecture semantics, tied references and limits. Keep immutable descriptors, not full tensor allocations. Reject unsupported architectures, operations or encodings.

Build a deterministic plan before any payload output. Each tensor operation specifies source file identity and byte range, destination tensor ID, logical shape, storage encoding, output range and transformation (identity initially). Include output sections, padding, aliases, expected size and auxiliary bytes. Use checked u64 arithmetic and bounded metadata sizes. Tied aliases refer to one canonical payload; do not deduplicate distinct learned tensors just because their shapes match.

Prefer sequential access to input and output. Preserve RIF v1 layout constraints and existing golden fixtures. If the format permits physical payload order to differ from directory order, choose source-offset order to reduce seeks. If exact existing output ordering is required, use the current ordering or an explicitly planned compatible positional-write path. Do not promise both arbitrary reordering and a one-pass whole-file SHA-256 unless the execution ordering actually supports it.

### 3.2 Source stability / access policy

Separate safe streaming from unsafe mmap. Retain current private snapshot API for arbitrary borrowed file views. A read handle alone, a read-only permission bit, mtime or a file size check does not prove immutability; a same-length write can alter data. See [memmap2 safety][15].

- **SnapshotExact (portable default initially):** copy unknown/mutable/non-seekable input to a private snapshot once, validate its index, and convert from that snapshot. This provides stable captured bytes, but does not prove the original file was consistent during the copy. For publisher identity, separately verify trusted digests.
- **StableExact (capability-gated):** use a provably stable, seekable open source; no source snapshot. On Windows local supported filesystems, investigate an open handle that permits read sharing but denies write/delete sharing, retained across conversion and verification; fail closed on sharing violation or unsupported semantics. Confirm file identity and protect root directory traversal. Microsoft documents conflicts with existing writable mappings and file handles ([CreateFile][16], [Rust OpenOptionsExt][17]). On Linux, consider authenticated fs-verity artifacts ([kernel documentation][18]) or a managed immutable source created/controlled by the engine; advisory locks alone do not suffice. Source config and index must have equivalent stability. Retain snapshot fallback.
- **DigestVerified (optional, explicit policy):** if the complete checkpoint has authenticated/pinned publisher digests, verify the exact source header and payload bytes consumed in source physical order during streaming. Compute expected per-tensor or range SHA-256 on canonical output bytes, then verify hashes on a final output scan alongside existing CRC. This is cryptographic equivalence, NOT a literal final byte-for-byte comparison. If conversion ordering requires extra passes, count them. Do not silently substitute it for existing strict mode. A digest calculated from an arbitrary untrusted mutable input without trusted expected identity is not proof of a consistent publisher checkpoint.

No direct safe mmap APIs over arbitrary mutable source files. The converter only needs explicit owned buffer reads, not borrowed model-lifetime references. A production runtime loader may use immutable mappings later under a documented, enforceable lifetime contract.

### 3.3 Streaming executor

Start with portable synchronous buffered reads/writes, or a minimal bounded pipeline:

```text
reader -> bounded chunk buffer -> transform + expected metadata/digest -> writer
                     ^                               |
                     +---------- buffer recycle -----+
```

Use a reusable pool of 2–4 chunks; start testing 1, 4, 8 and 16 MiB, depth 1/2/4. Default proposal: 4 x 8 MiB = 32 MiB payload pool plus bounded metadata. Budget all memory and avoid holding complete large tensor matrices; pass raw BF16/FP16/FP32 bytes unchanged for identity conversion. Validate short reads, ranges, overflow and all worker errors. Queue backpressure; cancel atomically; no detached writers.

In phase 1 use one reader and one writer; retain a synchronous baseline. More threads may make a single HDD or SSD slower due to competing reads and writes. Profile queue depth, cache, CPU and disk utilization before increasing concurrency. Coalesce contiguous ranges but preserve tensor boundaries and expected order. Use explicit-offset operations only where needed. The Windows FileExt seek methods and Unix FileExt positional methods have different semantics; use per-worker independent file positions or a correctly specified positional-I/O abstraction, and test concurrency. Do not share a seek cursor across threads.

Compute format-defined checksums while writing, without rereading data just to calculate the value. If checksum ordering depends on file layout, obey the RIF 1.1 specification: use ordered chunks, a mathematically correct combination of the same CRC variant, or a counted extra pass. Never substitute CRC32C for CRC32/IEEE (or vice versa), and do not change on-disk checksums in an optimization patch.

### 3.4 Staged validation (highest priority)

Create the staged artifact once in a protected private staging directory on the destination filesystem, with no-clobber semantics. Use a dedicated internal verifier that reads from the actual protected staged file, not a second full RIF snapshot. The public reader's snapshot fallback stays unchanged.

After finalizing headers and directories:
1. Parse and validate the final RIF metadata against the plan, including aliases, coverage, expected size and auxiliary sections.
2. Stream the finalized RIF payload in one traversal. For every chunk, update the mandated CRC and compare exactly with the corresponding stable source bytes in strict modes. For DigestVerified mode compare independent computed digests of logical output against expected digests from input processing.
3. Validate padding and all checksummed regions according to the spec. Check tie mappings separately. Always compare metadata against the plan; tensor bytes alone cannot detect wrong names, shapes or architecture semantics.
4. No output modification after final verification (except deliberate, audited metadata handling before re-verifying). Ensure same file identity between verification and publication. If private staging cannot ensure this, fall back to existing safe behavior. A cached readback detects logical mistakes/corruption visible to that read; do not call it a physical media scrub.

For exact modes, source bytes read during verification must be stable source bytes, not merely the buffer used to write the artifact. This preserves a true independent final source-to-output compare. For future quantized conversions, verify against the specified transformation and quantify numerical error rather than comparing compressed bytes with original float bytes.

### 3.5 Publication and runtime access

State machine: Planned -> Writing -> Finalized -> Verified -> Committed (or Failed). A failed conversion must leave no valid-looking final artifact. Refuse overwrite and test two simultaneous publishers. Create staging on the same filesystem; flush buffers and synchronize according to documented durability policy; publish through tested no-replace atomic destination-name operation. On Linux consider renameat2 RENAME_NOREPLACE and file/directory sync; on Windows use tested no-replace publication and appropriate flushing. Atomic visibility is distinct from power-loss durability. [tempfile persist docs][19] note cross-platform caveats; [Windows FlushFileBuffers][20] warns about per-write flush overhead. Do not weaken existing durability to gain benchmark numbers.

Future managed artifact store (separate follow-up): key artifacts by source checkpoint identity, canonical architecture, conversion options, RIF version and converter semantic version. A cached output may be reused only if it is complete and still trusted. Never key by file name or mtime alone. Preserve a single-file canonical RIF; optional future backend-specific packed artifacts need explicit compatibility metadata. Linux fs-verity may make runtime direct mapping safer while reporting corruption as errors/SIGBUS; its direct-I/O limitations and security model matter. No such dependency is required for M2B.1.

## 4. I/O accounting and expected impact

Let S = original logical weight bytes, O = output logical payload bytes. For lossless same-precision DHIR-2B, S is approximately O. Ignore small metadata, padding and filesystem-internal traffic in these analytical models.

| Path | Idealized logical I/O | DHIR 4.06 GB |
|---|---|---:|
| Current measured workflow | 7.34S | 29.82 GB |
| Remove one redundant read (estimate) | ~6.34S | 25.75 GB |
| SnapshotExact, one snapshot + streaming conversion + fused exact validation | 4S+2O | ~24.36 GB |
| StableExact, no snapshots, final exact comparison | 2S+2O | ~16.24 GB |
| DigestVerified, pinned one-pass source, final digest+CRC scan | S+2O | ~12.18 GB |
| Bare conversion without final verification | S+O | ~8.12 GB |

For SnapshotExact: source read + snapshot write (2S), snapshot read + output write (S+O), snapshot re-read + output read (S+O) = 4S+2O ~=6S. StableExact = source read+output write, then source re-read+output read. DigestVerified = source read+output write, then output read; valid only when source digest and canonical expected output digests are accumulated during the same consumed source pass. This profile does not satisfy the legacy literal byte-comparison requirement. Extra reads for layout/whole-file digest, source consistency, auxiliary files or sync may increase actual traffic.

| Effective aggregate logical I/O rate | Current 29.82 GB | StableExact 16.24 GB | DigestVerified 12.18 GB |
|---:|---:|---:|---:|
| 50 MB/s | 596.4 s | 324.8 s | 243.6 s |
| 100 MB/s | 298.2 s | 162.4 s | 121.8 s |
| 200 MB/s | 149.1 s | 81.2 s | 60.9 s |
| 500 MB/s | 59.6 s | 32.5 s | 24.4 s |

These are I/O-only scenarios, not predictions or measured results; the effective rate is a workload-level read+write rate, not separately measured NVMe bandwidth. Baseline phase timings may not scale linearly with bytes. Do not claim a 30-second target until storage benchmarking supports it.

## 5. Rust code organization (proposed, adapt to current tree)

```text
weights/
  safetensors/
  gguf/                  # M2C
converter/
  adapters/              # architecture mapping, Llama/DHIR
  plan.rs                # validated source/destination ranges
  source.rs              # SnapshotExact / StableExact capabilities
  executor.rs            # bounded buffer pool and ordered I/O
  verify.rs              # combined CRC + comparison
  publish.rs             # staging and commit
  metrics.rs             # logical I/O accounting
format/
  reader.rs              # public reader retains existing safety policy
  writer.rs              # RIF 1.1
  validation.rs          # shared checked metadata and checksum primitives
conformance/
  conversion/
  failure_injection/
  benchmarks/
```

Do not force a crate migration if the current engine-format layout can support these separations as modules. Reuse existing validation logic; do not fork a less strict parser for the fast path.

## 6. Implementation sequence and gates

**M2B.1A — one-pass verification**
- Baseline instrument opens, reads/writes, seeks, syncs, snapshot paths and logical bytes per phase. Use Windows DiskSpd on disposable test files for storage microbenchmarks ([DiskSpd][21]); separately inspect OS disk vs file I/O counters/ETW. Record filesystem, SSD/HDD, free space, CPU/RAM, temp location, antivirus and cache conditions; do not disable protections.
- Protected internal staged reader, shared validators, fuse final checksum scan and exact compare. Preserve existing public API, RIF format and strict validation.
- Gate: remove measured redundant pass, all 310 DHIR source tensors exact, all previous fixtures/tests pass, no publication on failure. Report wall time and I/O, including uncertainty.

**M2B.1B — bounded streaming executor**
- Metadata plan, raw identity copy, pooled buffers; compare synchronous vs pipeline. Tune chunk size and depth independently; set explicit max memory budget.
- Gate: predicted vs measured counts agree within documented metadata overhead, bounded working set; no regression in deterministic golden fixtures; no deadlocks or leaks.

**M2B.1C — stable source capability**
- Implement platform-specific stable-source proof and safe fallback. Test existing handles/mappings, file mutation, truncation, renaming, symlinks/reparse points and unsupported storage. Start with Windows (user's development OS); validate Linux independently.
- Gate: StableExact near 4x payload I/O for equal-size local input/output where supported; all 310 tensors byte-for-byte. SnapshotExact remains default until security and portability review passes. Optional DigestVerified only after separately approving changed verification semantics.

**M2C — GGUF**
- Use same plan/executor/verify/publish path. Architecture adapters own permutation and logical tensor mapping; preserve supported mixed GGUF encodings, including individual tensor types within Q4_K_M, and retain dense precision. Validate transformed numeric values against an independent decoder. Quantized RIF execution remains M4. Do not assume floating-point expansions have the same source/output size.

## 7. Benchmarks and safety acceptance criteria

- Use Tiny Llama, SmolLM2-135M, official pinned DHIR-2B and common supported multi-GB models. Use the identical artifact source and requested storage precision on the same physical volume.
- At least 3 runs per configuration (prefer 5); report median/range and cold/warm cache separately. Interleave baseline/optimized runs to reduce drift, document compiler/revision and memory. Exclude downloading/build from conversion time; include validation and sync in end-to-end wall time.
- Compare llama.cpp on a mutually supported checkpoint, pin its commit and command, measure conversion-only and independently validated total separately. Confirm logical equivalence after expected dtype/layout transforms. A published MiniCPM5-2B example reports 5.039 GB BF16 GGUF in 32.3/35.0/41.2 seconds ([benchmark][22]); it is not a comparable DHIR or same-host run.
- Track logical read/write bytes, physical device I/O where measurable, phase wall/CPU time, queue stalls, number of calls, sync count/time, peak working set, page cache, output size, temporary disk watermark and correctness.
- Set performance acceptance relative to baseline and measured local bandwidth. Target a meaningful reduction in logical bytes first; assess 60–120 seconds only when measured hardware throughput makes that realistic.
- Failure injection: malicious headers, excessive allocations, truncated payload, wrong lengths/checksums, correct checksum for wrong source bytes, source mutation (including same-length writes), alias corruption, metadata/name shape changes, output partial writes, ENOSPC, permission errors, process termination before/after commit, cancellation, two concurrent publishers, pre-existing target. Validate exact comparison can reject corrupted payload even if its CRC was recomputed.
- Keep existing RIF 1.1 bytes and golden fixtures stable. Reject RIF 1.0 at the version prefix and direct users to reconvert their source checkpoint. Do not remove any correctness validation simply to improve a timing.

## 8. Decision record

1. Use one RIF 1.1 writer and reader for dense and packed tensors. Preserve the runtime boundary and independent architecture configuration revisions.
2. Default initially to SnapshotExact; optimize protected staging and fused verification first.
3. Make StableExact capability-gated. Require proof, not an unsafe promise.
4. Treat DigestVerified as a distinct opt-in trade-off (strong integrity, not literal direct comparison).
5. Prefer portable buffered I/O before platform-specific asynchronous/direct I/O. Windows unbuffered I/O requires alignment ([Microsoft file buffering][23]); direct I/O is an experiment, not an unconditional improvement.
6. Treat CRC acceleration as secondary; preserve the exact RIF checksum polynomial and encoding.
7. Defer GPU-direct loading, distributed resharding, new physical formats, compression and native quantization to their intended milestones.

## Sources

[1]: https://www.usenix.org/system/files/osdi24-fu.pdf "Fu et al. ServerlessLLM, OSDI 2024, sections 4 and 7.2"
[2]: https://www.usenix.org/system/files/nsdi25-wan-borui.pdf "Wan et al. ByteCheckpoint, NSDI 2025"
[3]: https://arxiv.org/html/2406.10707v1 "Maurya et al. DataStates-LLM, HPDC 2024"
[4]: https://arxiv.org/html/2601.16956v1 "Maurya et al. DataStates-LLM, 2026"
[5]: https://www.cidrdb.org/cidr2022/papers/p13-crotty.pdf "Crotty, Leis, Pavlo, CIDR 2022"
[6]: https://www.usenix.org/system/files/nsdi22-paper-eisenman.pdf "Eisenman et al. Check-N-Run"
[7]: https://escholarship.org/uc/item/8tc828xw "Lewis, Bez, Byna, ACM Computing Surveys 2025"
[8]: https://www.usenix.org/conference/osdi14/technical-sessions/presentation/pillai "Pillai et al., OSDI 2014"
[9]: https://github.com/scitix/InstantTensor "InstantTensor repository"
[10]: https://github.com/dsx-ai-factory/model-streamer "Model Streamer"
[11]: https://github.com/coreweave/tensorizer "Tensorizer"
[12]: https://github.com/safetensors/safetensors/blob/main/README.md "Safetensors format"
[13]: https://github.com/ggml-org/llama.cpp/blob/master/convert_hf_to_gguf.py "llama.cpp conversion CLI"
[14]: https://docs.vllm.ai/en/stable/api/vllm/config/load/ "vLLM loading configuration"
[15]: https://docs.rs/memmap2/latest/memmap2/struct.Mmap.html "memmap2 safety"
[16]: https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilea "Windows CreateFile share mode"
[17]: https://doc.rust-lang.org/stable/std/os/windows/fs/trait.OpenOptionsExt.html "Rust Windows OpenOptionsExt"
[18]: https://docs.kernel.org/filesystems/fsverity.html "Linux fs-verity"
[19]: https://docs.rs/tempfile/latest/tempfile/struct.NamedTempFile.html "Rust tempfile publication caveats"
[20]: https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-flushfilebuffers "Windows FlushFileBuffers"
[21]: https://github.com/microsoft/diskspd "Microsoft DiskSpd"
[22]: https://jacar.es/en/import-hugging-face-model-into-ollama/ "Independently reported llama.cpp 2B conversion"
[23]: https://learn.microsoft.com/windows/win32/fileio/file-buffering "Windows file buffering"
