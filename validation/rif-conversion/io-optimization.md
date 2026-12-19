# Milestone 2B.1 conversion I/O

## File operations

| Phase | Reads | Writes and filesystem operations |
|---|---|---|
| Load checkpoint metadata | Configuration, manifest, and available auxiliary files under the checkpoint directory handle | Buffer metadata and assets in memory |
| Snapshot safetensors shards | Each shard's prefix, header, and declared payload through a confined source handle | Copy the validated header and payload into a private disk snapshot, flush, and check source EOF |
| Write the artifact | Read each owned source tensor from its private snapshot. Take auxiliary bytes from memory. | Stream the RIF header, directory, section contents, and CRC trailers to a staged file on the destination volume |
| Sync | Flush buffered writes and call `sync_all` on the staged handle | Persist staged file contents before validation |
| Validate and compare | Rewind that handle, then read the RIF once in physical order. Read each original tensor's comparison bytes from its source snapshot. | Compare and checksum chunks in memory |
| Publish | Use the staged file that completed readback | Atomically publish with no clobber. Release the snapshots and staging directory. |

The [baseline profile](profile.md) recorded a whole RIF checksum scan followed
by a separate exact comparison. That comparison re-read every owned RIF tensor
and auxiliary section and read the embedding again for the synthesized tied
output. The initial scan also re-read metadata and descriptors after checksum
validation and sought to inspect tensor padding.

The optimized converter checksums and parses metadata and descriptors from
the bytes it reads in order. During the weight scan it validates each
alignment gap and feeds each chunk to the section CRC and exact comparator.
Each owned payload is visited once. A synthesized alias is validated through
the verified owner and the checked reference. If the source physically stores
an alias tensor, its independent bytes are compared against the same chunk.
The explicit-alias path uses a reusable 1 MiB buffer so that alternating
between source tensors in one shard preserves efficient read-ahead.
Auxiliary payloads go through the same checksum-and-compare pass.

Conversion uses a private staging directory beneath the trusted output
directory. Unix staging directories use mode 0700. On Windows staging
inherits the output directory's access controls. The converter seeks to
offset zero on the existing staging handle and hands a read-only interface
to the validator. The validator reads through the final CRC and checks EOF.
Publication uses the original staged file after this check. The standalone
verifier can independently recheck a published artifact through the general
RIF reader, including RIF 1.0 files whose sections appear in another order.

## Before-and-after I/O

The initial source-warmed pair used the pinned official Dhir-2B checkpoint,
Windows x64 release builds, and the same source, snapshot, and output volume.
Each artifact contained 311 logical tensors and occupied 4,067,196,523 bytes.
Exact comparison passed for all 310 stored source tensors, covering
4,060,334,080 bytes across both shards.

| Phase | Baseline process read bytes | Optimized process read bytes |
|---|---:|---:|
| Shard snapshots | 4,060,369,608 | 4,060,369,608 |
| RIF writing | 4,148,174,848 | 4,148,174,848 |
| Readback and exact comparison | 13,480,497,692 | 8,215,371,371 |
| Configuration, manifest, auxiliary files, and publication | 6,836,854 | 6,836,854 |
| **Total** | **21,695,879,002** | **16,430,752,681** |

The readback change removed **5,265,126,321 process read bytes** from this
workload. Snapshot and artifact writes still account for about 8.128 GB.
Both builds fed exactly 8,134,392,566 bytes to CRC updates across writing
and readback. This records CRC coverage independently of the read savings.
Process read requests fell from 20,769 to 15,744.

### RIF bytes consumed during final verification

| RIF reads at the reader interface | Milestone 2B baseline | Single-pass conversion |
|---|---:|---:|
| Header, directory, section contents, padding, and CRC trailers | 4,067,196,523 | 4,067,196,523 |
| Metadata, tensor directory, and tensor padding rereads | 51,470 | 0 |
| Exact comparison of owned tensor and auxiliary bytes | 4,067,144,641 | 0 additional bytes |
| Exact comparison of the synthesized tied output | 536,870,912 | 0 additional bytes |
| **Total RIF bytes read** | **8,671,263,546** | **4,067,196,523** |

These counts come from the Dhir-2B artifact's section and tensor lengths and
the baseline reader's call sequence. The fused pass consumes 4,604,067,023
fewer RIF bytes. The process counters above also include snapshot reads
and any repeated reads caused by buffered seeks.

The original 607.638-second profile is retained as historical context.
The controlled source-warmed and cold-input cohorts below use the same
instrumentation, with separate measurements for each cache condition.

### Current implementation rerun

The instrumented release build on Windows 10 x64 used Rust 1.100.1 MSVC,
an Intel Core i5-10300H, and 8 GB RAM. The pinned Dhir-2B checkpoint, snapshots,
and output shared the NTFS `D:` volume on an ST1000LM049-2GH172 hard drive.
Build time is excluded. This is a separate run from the historical
baseline. It used the host's existing cache state with no deliberate
checkpoint pre-read or cache eviction.

| Metric | Historical baseline | Current rerun |
|---|---:|---:|
| Process read bytes | 21,695,879,002 | 16,430,752,681 |
| Process write bytes | 8,127,566,890 | 8,127,566,739 |
| **Total process I/O bytes** | **29,823,445,892** | **24,558,319,420** |
| Readback and exact comparison (s) | 234.901 | 92.753 |
| **Conversion wall time (s)** | **607.638** | **301.193** |

All 310 source tensors across both shards matched exactly over
4,060,334,080 payload bytes. The published artifact contains 311 logical tensors.
Both runs processed 8,134,392,566 CRC input bytes across writing and readback.
The current converter's peak working set was 20,246,528 bytes.

Four volume samples just before conversion averaged 0.03 MB/s read and
0.15 MB/s write. During conversion, 148 samples averaged 54.20 MB/s read and
27.16 MB/s write, with a median queue length of 2.78 and a maximum of 11.69.
The volume counters include background and delayed I/O. Background activity
and cache residency were uncontrolled. Logs are in
`target/m2b-1-verified-profile`.

### Source-warmed comparison

Two completed trials per build were measured in baseline, optimized,
optimized, baseline order. Baseline runs took 339.563 and 287.941 seconds.
Optimized runs took 276.595 and 266.258 seconds. An interrupted attempt
crossed a host clock gap and was excluded from the timing cohort.

| Median metric | Baseline | Optimized |
|---|---:|---:|
| Conversion wall time (s) | 313.752 | 271.427 |
| Effective throughput (MB/s) | 12.94 | 14.96 |
| Process read bytes | 21,695,879,002 | 16,430,752,681 |
| Process write bytes, rounded | 8,127,566,888 | 8,127,566,739 |
| I/O amplification | 7.35× | 6.05× |
| CRC update time (s) | 38.981 | 51.193 |
| Peak working set (bytes) | 19,963,904 | 19,949,568 |

| Median phase wall time (s) | Baseline | Optimized |
|---|---:|---:|
| Snapshot both shards | 86.587 | 89.512 |
| Write RIF | 101.501 | 93.978 |
| Sync RIF | 0.285 | 0.332 |
| Readback validation and exact comparison | 124.565 | 87.179 |
| Input preparation and publication | 0.814 | 0.424 |

Median conversion time fell **13.5%**, and median readback time fell
**30.0%**. Aggregate process I/O fell **17.7%**, from 29.82 GB to 24.56 GB.
Volume activity and CRC timing varied between trials. CRC byte counts and
read savings were consistent across both cache cohorts.

### Cold-input comparison

Each trial used its own fresh unbuffered copy. Both copies matched the
pinned SHA-256 digests after conversion. The copy and post-run hash times
are outside the converter measurements.

| Metric | Baseline | Optimized |
|---|---:|---:|
| Conversion wall time (s) | 349.375 | 277.926 |
| Effective throughput (MB/s) | 11.62 | 14.61 |
| Process read bytes | 21,695,879,002 | 16,430,752,681 |
| Process write bytes | 8,127,566,888 | 8,127,566,739 |
| I/O amplification | 7.35× | 6.05× |
| CRC update time (s) | 58.298 | 60.879 |
| Peak working set (bytes) | 19,980,288 | 19,980,288 |

| Phase wall time (s) | Baseline | Optimized |
|---|---:|---:|
| Snapshot both shards | 83.469 | 76.472 |
| Write RIF | 146.167 | 106.989 |
| Sync RIF | 0.375 | 0.699 |
| Readback validation and exact comparison | 118.389 | 93.346 |
| Input preparation and publication | 0.974 | 0.418 |

The optimized conversion took 20.4% less time in this pair and read
5.265 GB fewer bytes. Source copying and artifact writing also varied between
the runs, so the readback phase and measured byte counts are the direct
evidence for the I/O change. This cohort has one trial per build.

### Remaining bottlenecks

The three largest phases in the optimized source-warmed runs were RIF writing
(94.0 s median), private shard snapshotting (89.5 s), and the combined readback
(87.2 s). The readback still reads the complete RIF and the corresponding
private source bytes for exact comparison. All stages used the same volume.
CRC updates still cover the written and readback section bytes. The combined
median time for sync and atomic publication was under one second.

## Regression validation

All 47 Windows workspace tests, Cargo formatting, and Clippy with warnings
denied passed. The direct readback tests cover a successful forward-only
read with short reads and an EOF check, a payload mismatch, a bad checksum
trailer with correct payload bytes, changed metadata, truncation, an
incorrect tied target, an auxiliary payload mismatch, and nonzero tensor
padding. The content and descriptor mutation tests recompute the affected
section CRC to exercise the independent validation. The sharded conversion
test covers an explicit tied head larger than 1 MiB and rejects a mismatch
in the last byte before publication. The earlier optimized tiny fixture
also matched the Milestone 2B artifact byte-for-byte.

## Reproduce the comparison

Use the pinned Dhir-2B source and digests from the
[checkpoint reproduction guide](reproduce.md). Build the two instrumented
release executables before timing. A prior instrumented baseline executable
can be reused. This example uses Windows PowerShell with Cargo and Python
3.11 or later on PATH.

```powershell
$model = 'target/m2b/dhir'
python validation/rif-conversion/profile_windows.py --model $model --repo D:/path/to/milestone-2b --work target/2b-baseline-build --build-only
python validation/rif-conversion/profile_windows.py --model $model --work target/2b1-optimized-build --build-only

function Invoke-WarmedDhirConversion($engine, $run) {
    New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
    New-Item -ItemType Directory -Path "$run/snapshots" -ErrorAction Stop | Out-Null
    @'
import hashlib
from pathlib import Path
import sys
for path in sorted(Path(sys.argv[1]).glob("*.safetensors")):
    with path.open("rb") as source:
        print(path.name, hashlib.file_digest(source, "sha256").hexdigest(), flush=True)
'@ | python - $model | Tee-Object "$run/source-warmup.txt"
    if ($LASTEXITCODE -ne 0) { throw "Source pre-read failed" }
    python validation/rif-conversion/measure_windows.py $engine convert --model $model --output "$run/profiled.rif" --snapshot-dir "$run/snapshots" --source zenteiq-ai/Dhir-2B --source-revision 7cbe444cd1e45e25197cfa0f683b2cb575858169 | Tee-Object "$run/conversion.log"
    if ($LASTEXITCODE -ne 0) { throw "Conversion failed" }
}

Invoke-WarmedDhirConversion target/2b-baseline-build/build/release/engine.exe target/2b-run
Invoke-WarmedDhirConversion target/2b1-optimized-build/build/release/engine.exe target/2b1-run
Invoke-WarmedDhirConversion target/2b1-optimized-build/build/release/engine.exe target/2b1-repeat
Invoke-WarmedDhirConversion target/2b-baseline-build/build/release/engine.exe target/2b-repeat
```

Use fresh run directories on the same volume. Exclude build and source
pre-read times. The phase probe reports process I/O, including bytes delivered
by the OS cache. The Windows wrapper records peak resident working set.

In the source-warmed cohort, each run reads and hashes both source shards
immediately before starting a new converter process. This
standardizes the pre-read without assuming that Windows keeps every page
resident. The supplied 607.638-second result came from an uncontrolled cache
state and belongs in a separate cohort.

For the cold-input cohort, create a fresh checkpoint directory for each
trial using unbuffered copies on the same volume. Convert before hashing the
copies. This controls OS file-cache population during the copy. Device caches,
OS metadata caches, and background activity remain host-dependent.
[Robocopy documentation](https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/robocopy)

```powershell
function Invoke-ColdInputDhirConversion($engine, $run) {
    New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
    New-Item -ItemType Directory -Path "$run/snapshots" -ErrorAction Stop | Out-Null
    $files = @('config.json', 'generation_config.json', 'model.safetensors.index.json',
               '*.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')
    robocopy $model "$run/input" @files /J /NOOFFLOAD /R:0 /W:0
    if ($LASTEXITCODE -ge 8) { throw "Unbuffered copy failed" }
    python validation/rif-conversion/measure_windows.py $engine convert --model "$run/input" --output "$run/profiled.rif" --snapshot-dir "$run/snapshots" --source zenteiq-ai/Dhir-2B --source-revision 7cbe444cd1e45e25197cfa0f683b2cb575858169 | Tee-Object "$run/conversion.log"
    if ($LASTEXITCODE -ne 0) { throw "Conversion failed" }
    Get-FileHash "$run/input/*.safetensors" -Algorithm SHA256
}

Invoke-ColdInputDhirConversion target/2b-baseline-build/build/release/engine.exe target/2b-cold
Invoke-ColdInputDhirConversion target/2b1-optimized-build/build/release/engine.exe target/2b1-cold
```

Compare the hashes against the pinned inputs after each run.
