# Milestone 2C.2 validation report

## Compatibility and scope

[RIF 1.1](../../docs/RIF_FORMAT_SPEC_v1.1.md) retains the RIF 1.0 signature, sections, 40-byte record prefix, raw dtype rules, alignment, alias structure and checksum algorithm. It assigns encoding IDs `0x0100`–`0x0104` and `0x0110`–`0x0114` and layout ID `2` for block tensors. Raw tensors still use encoding and layout `1` and retain support for empty tensors and rank-zero scalars. Block tensors use logical F32, require positive dimensions and store whole blocks per row. Logical element count and encoded size are checked independently. The block registry requires finite binary16 parameters and preserves their encoded bits, including signed zero and subnormals.

| Path | 1.0 artifact | 1.1 artifact |
|---|---|---|
| Earlier 1.0 reader | Accepted the existing mixed dense fixture | Rejected the mixed quantized fixture with `unsupported RIF version 1.1` |
| Current reader | Preserves existing dense behavior and arbitrary section order | Validates dense or mixed packed tensors, aliases and CRCs |
| Existing writer and Safetensors CLI | Default output | Explicit version-aware writer is available for native 1.1 callers |

The previous reader was the locally preserved Milestone 2B.1 release binary. The existing 1.0 fixture still matches native writer output byte-for-byte. The 1.1 mixed fixture also matches native writer output byte-for-byte. The snapshot safety and Safetensors staging/no-clobber tests exercise the existing guarantees. `engine inspect` reports the artifact version and, for 1.1, the encoding name alongside its existing numeric fields. `engine validate` reports the version it actually validated.

The reader validates block parameters while calculating the weight CRC. After snapshot capture it consumes each section, its CRC and its alignment padding once through the validation reader interface. The read-count test also covers a fixture with the weight section first. The writer sizes the transfer buffer to a whole number of encoded blocks. A short underlying read is completed before those blocks are checked. The staged Safetensors verifier shares the descriptor and encoded-stream validators while requiring its expected 1.0 container and raw tensor descriptors.

## Conformance evidence

The fixtures contain all ten block encodings, a dense F16 tensor and a forward alias. A separate fixture is the worked 524-byte specification example. Its reordered variant places the weights before the descriptors. Test mutations cover unsupported versions and IDs, rank and row geometry, wrong sizes and dtypes, shape arithmetic overflow, alias mismatches, padding, CRC, truncated payloads, short reads and nonfinite scale/offset inputs with recomputed CRCs. The streaming test crosses a 64 KiB boundary inside a Q8_0 block and reads it through 11-byte source reads. The reference decoder is exercised on hand-computed Q4_0 values and on 160 pinned upstream blocks (23,040 reconstructed binary32 values), including signed zeros, subnormals, finite extremes and varied bit planes. It matches the upstream reference bit-for-bit.

The independent [fixture generator](../../conformance/fixtures/rif/generate_v11.py) serializes the RIF framing with Python `struct` and `zlib`. Decoded vectors were generated with Python 3.12.1 and NumPy 1.26.4 using the [pinned upstream Python decoder](https://github.com/ggml-org/llama.cpp/blob/e75ee11024befa163cbc0398f9e697e4b32c5f2c/gguf-py/gguf/quants.py). The generator checks the normalized SHA-256 of all three upstream modules it loads. The worked example and mixed fixture serialization use no Rust writer.

| Fixture | Bytes | SHA-256 |
|---|---:|---|
| `v11-mixed.rif` | 14,692 | `677c418af14b86faa1597b548290c11514974957b4a6abf84a8d259e5faae3f2` |
| `v11-example.rif` | 524 | `6489f3538758a9098ea52a1db2eb05a3ec6a87b097e261d4ffc20b5d5ba31eb4` |
| `v11-reordered.rif` | 547 | `1d0cb09b318eb570902bee5823708b13508057dde618a5fe6557a5cc67cdb911` |
| `v11-decoded.f32le` | 92,160 | `c6eb9bd228b01c4dd8270238d34221d08af970484f4fd3b3ce4899997ad72523` |

To regenerate the fixture and repeat workspace validation, use a checkout of llama.cpp at `e75ee11024befa163cbc0398f9e697e4b32c5f2c` and make NumPy available to Python. The Rust suite uses the checked-in fixture bytes and has no Python or upstream runtime requirement.

```text
python -B conformance/fixtures/rif/generate_v11.py <checkout>/gguf-py/gguf
cargo fmt --all -- --check
cargo test --locked --workspace
cargo test --locked --workspace --all-targets
cargo clippy --locked --workspace --all-targets -- -D warnings
```

Validation used Rust 1.100.1 on both platforms.

| Platform | Workspace tests | Workspace formatting | All-targets Clippy with warnings denied |
|---|---|---|---|
| Windows 10 x64, MSVC | 58 passed | Passed | Passed |
| Debian 11.7 x86_64 under WSL, GNU | 59 passed, including the Unix-only symlink test | Passed | Passed |

## Windows storage measurements

Windows 10 x64 (build 19045), Intel Core i5-10300H, Rust 1.100.1 MSVC release build, with temporary artifacts and snapshots on the same NTFS `D:` volume. The [benchmark](../../conformance/examples/measure_rif_storage.rs) generated finite zero-valued bytes directly as a stream. Each case is three trials with interleaved raw and Q4_K runs. Write time includes file sync. Read time includes creating a private complete snapshot and validating it. Peak working set is the largest process peak among the three trials, measured with the [Windows process counter harness](../rif-conversion/measure_windows.py).

| Payload bytes | RIF 1.1 storage | Median write + sync | Median snapshot + validate | Max peak working set |
|---:|---|---:|---:|---:|
| 67,108,752 | Raw F32 | 1.067 s | 0.262 s | 5,820,416 bytes |
| 67,108,752 | Q4_K | 0.903 s | 0.250 s | 5,537,792 bytes |
| 268,435,440 | Raw F32 | 4.073 s | 1.523 s | 5,533,696 bytes |
| 268,435,440 | Q4_K | 3.512 s | 2.811 s | 5,537,792 bytes |

Large-file snapshot and validation times ranged from 1.250 to 13.826 seconds for raw and 2.196 to 12.905 seconds for Q4_K. Uncontrolled cache state and background I/O prevent attributing the timing differences to scale validation. Peak working set stayed below 5.6 MiB across the tested file sizes. Validation uses a 64 KiB transfer buffer and bounded metadata, plus the existing 1 MiB buffered snapshot I/O. The snapshot adds temporary disk space approximately equal to the artifact size.

```powershell
cargo build --release --locked -p engine-conformance --example measure_rif_storage
foreach ($size in @(64, 256)) {
    foreach ($kind in @('raw', 'q4_k', 'q4_k', 'raw', 'raw', 'q4_k')) {
        python -B validation/rif-conversion/measure_windows.py target/release/examples/measure_rif_storage.exe target $size $kind
    }
}
```

## Remaining work

- Milestone 2C.3 owns the GGUF adapter, model profile and layout normalization. The standalone 2C.0 compatibility audit was unavailable in the checkout and prior repository search. Producer and model coverage still needs reconciliation before the GGUF importer is qualified.
- Kernel selection, optimized execution, and model-level quantized inference validation belong to the runtime track.
- The wire registry covers the ten assigned block encodings. Q8_K and other unassigned encodings are outside it. Canonical blocks have no partial rows or hardware-specific packing.
- Public file and stream validation retains the private disk snapshot. The general sequential writer requires a staged sink when the caller needs atomic publication. The existing Safetensors converter supplies that staging.
