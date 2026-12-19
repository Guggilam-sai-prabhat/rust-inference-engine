# Dhir-2B conversion baseline profile

The Milestone 2B run converted 4,060,334,080 bytes of source payload in
853.130 seconds, an effective rate of 4.76 MB/s. This profile measures the same
pinned checkpoint and conversion path. Timing and Windows process counters run
in a separate copy of the source tree. [Milestone 2B conformance report](report.md)

## Results

The profiled conversion took **607.638 seconds (6.68 MB/s)** and passed exact
comparison for all 310 source tensors across both shards. The published RIF
contains 311 logical tensors. These are two separate runs of the same
conversion path under uncontrolled cache and background I/O conditions.

| Phase | Wall time (s) | CPU time (s) | Process reads (GB) | Process writes (GB) | CRC update time (s) |
|---|---:|---:|---:|---:|---:|
| Snapshot both shards | 215.784 | 5.125 | 4.060 | 4.060 | — |
| Stream and write RIF | 154.969 | 18.641 | 4.148 | 4.067 | 14.743 |
| Sync RIF | 0.810 | 0.000 | — | — | — |
| Reopen and scan RIF checksums | 79.753 | 16.281 | 4.071 | — | 14.521 |
| Validate RIF structure and tensor descriptors | 0.182 | 0.000 | 0.002 | — | — |
| Compare tensors and auxiliary sections | 154.965 | 4.719 | 9.407 | — | — |
| Prepare inputs, plan, and publish | 1.175 | 0.031 | 0.007 | — | — |
| **Total** | **607.638** | **44.797** | **21.696** | **8.128** | **29.265** |

The process moved **29.82 GB**, or **7.35×** the source tensor payload. The
checksum scan reads essentially the whole RIF before exact comparison reads
the RIF and the private source snapshots again. The synthesized tied output
also triggers another embedding comparison. Its two logical reads total
1.074 GB. Snapshotting alone consumed 35.5% of elapsed time.

The 301 volume samples averaged 37.9 MB/s read and 13.8 MB/s write, with a
median disk queue length of 4.76. The process used 44.8 CPU seconds across
607.6 wall seconds, and CRC updates accounted for 4.8% of wall time.
These measurements put file traffic ahead of CRC computation as a
performance target on this host.

### File-buffer sweep

| File request size | Forward copy (s) | Forward sync (s) | Reverse copy (s) | Reverse sync (s) |
|---|---:|---:|---:|---:|
| 64 KiB | 6.252 | 1.126 | 0.053 | 1.901 |
| 256 KiB | 0.042 | 1.355 | 0.075 | 1.232 |
| 1 MiB | 0.075 | 2.857 | 0.036 | 1.944 |
| 4 MiB | 0.055 | 2.135 | 0.052 | 2.799 |

The first read of the sample was the slow outlier. The warm copies varied
from 0.036 to 0.075 seconds, and sync time varied from 1.13 to 2.86 seconds.
Cache and sync variation dominated differences between request sizes. The
real conversion averaged about 1 MiB per bulk file request.

### Optimization priority

First test a validation path that checks the RIF CRCs and compares tensor
payloads during the same sequential readback. It would target one roughly
4.07 GB reread while retaining structure checks and exact comparisons. A
second candidate is resolving the synthesized output alias through its
already verified owner. An explicitly stored output head still needs its
source bytes checked. Benchmark those changes end to end before changing
buffer sizes or the CRC implementation.

## Method

The release build runs `engine convert` over both official Dhir-2B shards at
revision `7cbe444cd1e45e25197cfa0f683b2cb575858169`. Input, private snapshots,
and output share the `D:` volume on the Windows x64 test host. The run uses the
existing source files and preserves the normal byte-for-byte comparison before
atomic publication.

The probe takes Windows process I/O and CPU counter deltas at phase boundaries.
Process I/O counts transferred bytes at the operating-system interface,
including operations served by the cache. A separate `typeperf` sampler
records volume-wide disk traffic and queue length every two seconds. Disk
samples can include background processes and delayed writes. The run used the
host's existing cache state. Checksum time measures wall time inside the CRC-32
update routine and is already included in the write and readback phases.

The file-buffer sweep uses a 64 MiB prefix of the larger shard. It times a
sequential copy to a temporary file on the same volume and measures the
file sync separately. It uses raw file objects in Python with OS caching
enabled. Buffer sizes are tried in ascending and descending order to expose
order and cache effects. This isolates file request size from the converter's
64 KiB transfer chunks and roughly 1 MiB file buffers. The sweep measures
storage behavior on the test host.

## Reproduce

Prepare the pinned input and build dependencies using the
[reproduction instructions](reproduce.md). On Windows, run the profiler from
the workspace root with Cargo and Python 3.11 or later on PATH. Point
`--repo` at the Milestone 2B source tree to reproduce the baseline.

```powershell
python validation/rif-conversion/profile_windows.py --repo D:/path/to/milestone-2b --model target/m2b/dhir --work target/m2b-profile --source zenteiq-ai/Dhir-2B --source-revision 7cbe444cd1e45e25197cfa0f683b2cb575858169
```

Choose a new work directory on the checkpoint volume with at least 8.2 GB
available for temporary model data and the output, plus space for the build.
The profiler saves `conversion.log`, `disk.csv`, `buffers.tsv`, and the
validated `profiled.rif` there. Each `PROFILE` row lists phase, elapsed seconds,
CPU seconds, process read bytes, process write bytes, read requests, write
requests, CRC update seconds, and CRC bytes, in that order.

[Milestone 2B.1 before-and-after comparison](io-optimization.md)
