# Runtime Milestone 5D.4 — Memory-Mapping Safety Review (Phase 5D.4.13)

**Target Boundary:** [`weights/src/snapshot.rs`](file:///d:/rust-inference/rust-inference-engine/weights/src/snapshot.rs) (`PrivateSnapshot`, `MappedPrivateSnapshot`, `map_private_file`) and callers [`engine-format/src/reader.rs`](file:///d:/rust-inference/rust-inference-engine/engine-format/src/reader.rs) (`RifReader::into_mapped_weight_source`) and [`engine-format/src/source.rs`](file:///d:/rust-inference/rust-inference-engine/engine-format/src/source.rs) (`MappedRifWeightSource`).  
**Audited Dependencies:** `tempfile = 3.27.0`, `memmap2 = 0.9.12` (pinned in [`Cargo.lock`](file:///d:/rust-inference/rust-inference-engine/Cargo.lock)).  
**Review Date:** 2026-12-29  
**Approval Status:** **PENDING EXPLICIT MAINTAINER APPROVAL** (experimental; isolated from default CLI execution; Phase 5D.4.14 full mapped qualification remains **BLOCKED** pending sign-off).

---

## 1. Scope and Inventory of `unsafe` Code

Workspace-wide `#![forbid(unsafe_code)]` is enforced on every runtime crate (`engine-tensor`, `engine-kvcache`, `engine-backend`, `engine-backend-cpu`, `engine-format`, `engine-tokenizer`, `engine-sampler`, `engine-models`, `engine-cli`, `engine-conformance`). The **sole** `unsafe` memory-mapping site in the entire workspace is inside `engine-weights` (`#![deny(unsafe_code)]`), scoped with `#[allow(unsafe_code)]` to a single 10-line private function:

- [`weights/src/snapshot.rs`](file:///d:/rust-inference/rust-inference-engine/weights/src/snapshot.rs#L139-L169): `fn map_private_file(snapshot: File, len: usize) -> io::Result<Mmap>` invoking `MmapOptions::new().len(len).no_probe_handle().map(&snapshot)`.

Note: `engine-cpu-kernels` separately contains CPU SIMD intrinsic `unsafe` blocks audited in Runtime 5A–5C; `engine-weights/src/safetensors.rs` contains zero `unsafe` blocks. No new `unsafe` code was added in Runtime 5D.4.

---

## 2. Lifecycle and Ownership Audit

### 2.1 Snapshot Creation (`PrivateSnapshot::create`)
- Accepts only `directory: Option<&Path>` (never an existing file path or caller-supplied `File` handle).
- Delegates directly to `tempfile::tempfile()` / `tempfile::tempfile_in(path)`.
- The inner `file: File` field is private to `weights::snapshot`; no `AsRawFd`, `AsRawHandle`, `try_clone()`, or path accessor is exposed.

### 2.2 Snapshot Population & Validation (`RifReader::snapshot`)
- [`engine-format/src/reader.rs`](file:///d:/rust-inference/rust-inference-engine/engine-format/src/reader.rs#L211-L246) copies the source RIF file sequentially into `PrivateSnapshot`, requires exact EOF on the source stream, flushes the `BufWriter`, and then validates the header, section directory, CRC32C checksums of all sections, metadata, and tensor payload ranges directly against `PrivateSnapshot` before constructing `RifReader<PrivateSnapshot>`.
- Original source path replacement, truncation, modification, or deletion after `RifReader::snapshot` completes has **zero effect** on `PrivateSnapshot` (complete source mutation isolation).

### 2.3 Sealing & Mapping (`PrivateSnapshot::into_readonly_map`)
- Consumes `self` by value, ensuring no `PrivateSnapshot` wrapper or `Write` implementation can survive mapping.
- Calls `self.file.flush()`, re-checks `self.file.metadata()?.len() == expected_len`, validates `expected_len <= isize::MAX as u64` and `usize::try_from(expected_len)`, and calls `map_private_file(self.file, len)`.
- Drops `snapshot: File` immediately upon successful `map()`.

### 2.4 Tensor-Range Views & Cleanup (`MappedRifWeightSource`)
- Wraps `MappedPrivateSnapshot` in `Arc<dyn AsRef<[u8]> + Send + Sync>` ([`engine-format/src/source.rs`](file:///d:/rust-inference/rust-inference-engine/engine-format/src/source.rs#L653-L725)).
- Verifies `mapped_len as u64 == index.file_len()` on construction.
- Every `mapped_tensor_view(tensor_id)` validates `start = payload_offset`, `len = payload_len`, `start + len <= mapped_len` with checked arithmetic, returning `MappedPayloadView { backing: Arc::clone(&self.backing), range }`.
- `CpuWeight` holds `SharedWeightBytes` (`Arc` + validated range), guaranteeing the `MappedPrivateSnapshot` outlives every borrowed slice and unmaps deterministically (`munmap` on Unix, `UnmapViewOfFile` + `CloseHandle` on Windows) only when the final `Arc` reference drops.

---

## 3. Platform-Specific Kernel & Crate Forensic Review

### 3.1 Linux (`tempfile 3.27.0` + `memmap2 0.9.12`)

Audited directly against `tempfile-3.27.0/src/file/imp/unix.rs` and `memmap2-0.9.12/src/unix.rs`:

| Check | Observed Implementation Behavior | Safety Assessment |
|---|---|---|
| Temporary file creation | On Linux (`#[cfg(target_os = "linux")]`), `tempfile::tempfile_in` calls `open(dir, O_RDWR \| O_TMPFILE)` (without `O_EXCL` and without explicit `0o600` mode override on the `O_TMPFILE` branch; relies on default `0o666 & ~umask`). If the filesystem returns `EOPNOTSUPP`, `EISDIR`, or `ENOENT` (e.g., WSL1, older kernels, certain FUSE/NFS mounts), it falls back to `create_unlinked`: `open(".tmpXXXXXX", O_RDWR \| O_CREAT \| O_EXCL, 0o600)` followed immediately by `fs::remove_file(path)`. | **Nuanced finding:** On `O_TMPFILE`, the inode has no directory entry at all. On the fallback `create_unlinked` path, there is a narrow microsecond TOCTOU window between `open` (`0o600`) and `unlink` during which a same-UID process could open or hard-link `.tmpXXXXXX`. |
| Writable descriptor lifetime | `map_private_file` drops `snapshot: File` immediately after `mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, 0)`. `memmap2::unix::MmapInner` retains only `{ ptr, len }` and holds **zero** file descriptors. | Strong after `mmap()` completes: `/proc/<pid>/fd/<n>` no longer exists once `snapshot` drops. |
| Reopening via `/proc` | During snapshot population (before `mmap()`), `/proc/<pid>/fd/<n>` exists for same-UID/root processes. After `drop(snapshot)`, the mapping still appears in `/proc/<pid>/map_files/<start>-<end>`, which on Linux requires `CAP_SYS_ADMIN` (or `PTRACE_MODE_READ_FSCREDS` / same-UID depending on kernel config and `YAMA` ptrace scope) to open, and the inode is not sealed with `F_SEAL_WRITE`/`F_SEAL_SHRINK` (which only apply to `memfd_create` / `shm`, not disk-backed `O_TMPFILE`). | Acceptable **only** under a trusted-same-UID / trusted-process threat model (root or same-UID debugging processes can already `ptrace` or write `/proc/<pid>/mem`, violating Rust memory safety for any process). |
| Mapping lifetime & cleanup | Kernel VMA pins the unlinked inode until `munmap(ptr, map_len)` runs in `MmapInner::drop`, at which point the kernel reclaims the anonymous inode and disk blocks automatically (even on `SIGKILL`). | Sound and leak-free on clean exit and crash. |
| Truncation & `SIGBUS` | Because no path exists and our fd is closed, unprivileged external truncation is impossible under the threat model. However, **hardware/media I/O errors**, **backing disk removal**, **filesystem corruption**, or **sparse-file ENOSPC** (not applicable here since we write all bytes sequentially, unless the backing filesystem is copy-on-write/thin-provisioned or network-mounted) deliver uncatchable synchronous **`SIGBUS`**, terminating the process. | Residual OS/media risk — inherent to file-backed `mmap` on POSIX; cannot be converted into Rust `Result`. |

### 3.2 Windows (`tempfile 3.27.0` + `memmap2 0.9.12`)

Audited directly against `tempfile-3.27.0/src/file/imp/windows.rs` and `memmap2-0.9.12/src/windows.rs`:

| Check | Observed Implementation Behavior | Safety Assessment |
|---|---|---|
| File-sharing & delete-on-close | `tempfile::tempfile_in` calls `CreateFileW` with `CREATE_NEW`, `GENERIC_READ \| GENERIC_WRITE`, **`share_mode(0)`** (exclusive — denies `FILE_SHARE_READ`, `FILE_SHARE_WRITE`, `FILE_SHARE_DELETE`), and `FILE_ATTRIBUTE_TEMPORARY \| FILE_FLAG_DELETE_ON_CLOSE`. | Strong isolation: Windows refuses any other `CreateFileW` open (even by the same user) for read, write, delete, or rename while any handle to the temporary file remains open. |
| `no_probe_handle()` effect | Without `.no_probe_handle()`, `memmap2` probes `PAGE_READWRITE` and `PAGE_EXECUTE_READ` and creates a writable section before calling `VirtualProtect(..., PAGE_READONLY)`. With `.no_probe_handle()`, `memmap2-0.9.12/src/windows.rs:226-248` sets `write = false, exec = false`, calling `CreateFileMappingW(handle, NULL, PAGE_READONLY, 0, 0, NULL)` and `MapViewOfFile(mapping, FILE_MAP_READ, ...)` and closing the section handle immediately. | Essential and verified: the kernel section object and mapped view are strictly read-only (`PAGE_READONLY` / `FILE_MAP_READ`). |
| Writable handle lifetime (**Critical Audit Finding**) | `weights/src/snapshot.rs` drops `snapshot: File` immediately after `map()`. **However, `memmap2-0.9.12/src/windows.rs:195-210` calls `DuplicateHandle(cur, handle, cur, &mut new_handle, 0, 0, DUPLICATE_SAME_ACCESS)` inside `MmapInner::new` and retains `new_handle` until `MmapInner::drop`!** Because `snapshot` had `GENERIC_WRITE`, `new_handle` privately retains write access inside `MmapInner` (unexposed to safe Rust, never written through by `Mmap`, and needed to keep `FILE_FLAG_DELETE_ON_CLOSE` armed until `UnmapViewOfFile` completes). | **Documentation discrepancy fixed in `weights/src/snapshot.rs`:** On Windows, a private duplicated handle with write rights persists inside `memmap2::MmapInner` until drop (preventing any external open via `share_mode(0)` and deleting the file on `CloseHandle`). Within a trusted process, no code accesses this handle; a same-process unsafe attacker or `SeDebugPrivilege` process could duplicate it. |
| File replacement & truncation | While `MmapInner` holds the `share_mode(0)` handle and active read-only section, NTFS prevents truncation (`SetEndOfFile` / `SetFileInformationByHandle` fails with `STATUS_USER_MAPPED_FILE`) and prevents external opens/renames/deletes (`ERROR_SHARING_VIOLATION`). | Strong OS-enforced anti-truncation and anti-mutation guarantee on local NTFS. |
| Cleanup & crash behavior | `MmapInner::drop` calls `UnmapViewOfFile(ptr)` followed by `CloseHandle(new_handle)`, triggering `FILE_FLAG_DELETE_ON_CLOSE` removal. On abnormal process termination, the Windows kernel unmaps the view and closes all handles, also deleting the temporary file. | Clean and leak-free on local NTFS. |
| In-page I/O errors | Backing storage read failures on NTFS/removable drives raise SEH **`EXCEPTION_IN_PAGE_ERROR` (`0xC0000006`)**, immediately terminating the process (not catchable as Rust `Result`). | Residual OS/media risk — inherent to Windows file mappings. |

---

## 4. Explicit Soundness Invariant & Threat Model

The `unsafe` call in `map_private_file` is sound **if and only if all of the following preconditions hold**:

1. **Supported platforms:** 64-bit Linux (`x86_64` / `aarch64`, native local ext4/xfs/btrfs/tmpfs supporting `O_TMPFILE` or private directory `0700`) and 64-bit Windows (`x86_64`, local NTFS volume).
2. **Local non-network snapshot directory:** `--snapshot-dir` (or OS temp dir) resides on a local, non-removable, POSIX/NTFS-compliant filesystem — **never** NFS, SMB/CIFS, FUSE, sshfs, or removable media.
3. **Trusted process & single-tenant UID model:** No hostile code executes inside the same process address space, under the same OS user account (`ptrace` / `/proc/<pid>/mem` / same-UID `CreateRemoteThread`), or with administrative privileges (`root`, `CAP_SYS_ADMIN`, `SeDebugPrivilege`).
4. **Private snapshot exclusivity:** `MappedPrivateSnapshot` is constructed *only* from `PrivateSnapshot::into_readonly_map`, which owns the sole `File` returned by `tempfile::tempfile[_in]`, never exposes a filesystem path or raw handle, verifies exact byte length after flushing, enforces `.no_probe_handle()`, and drops `PrivateSnapshot` before exposing `&[u8]`.
5. **Accepted residual risk:** Hardware/media failures (`SIGBUS` / `EXCEPTION_IN_PAGE_ERROR`) terminate the process rather than returning `io::Error`; callers requiring fail-soft I/O error recovery on unreliable media **must** use `Resident`, `Streaming`, or `Hybrid` residency instead.

### Explicitly Unsupported Environments for Mapped Mode
- Network filesystems (NFS, SMB, CIFS, WebDAV, FUSE).
- World-writable temp directories on Unix without `O_TMPFILE` support (due to the brief `create_unlinked` race window before `unlink`).
- WSL1 translation layers (do not provide native Linux `O_TMPFILE` guarantees).
- 32-bit address spaces (`usize < 8`, where >2 GiB models exceed `isize::MAX`).
- Multi-tenant / untrusted-same-UID environments.

### Recommended Hardening Improvements Prior to Maintainer Approval (Deferred — Do Not Expand `unsafe` Unapproved)
1. **Linux:** Consider `memfd_create` + `F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE` only for RAM-backed small snapshots, or on disk-backed `O_TMPFILE` pass explicit `mode(0o600)` and check `fstatfs` to reject known network filesystems (`NFS_SUPER_MAGIC`, `SMB_SUPER_MAGIC`, `CIFS_MAGIC_NUMBER`, `FUSE_SUPER_MAGIC`).
2. **Windows:** Consider verifying the snapshot volume is `DRIVE_FIXED` (`GetDriveTypeW`) and reopening/duplicating with read-only access or verifying `memmap2` handle rights before approving production use.
3. **General:** Keep `Mapped` explicitly opt-in (`--allow-experimental-mapped`) and never the default residency policy.

---

## 5. Approval Status & Runtime Isolation Policy

| Item | Status |
|---|---|
| Safety audit completed | **YES** (2026-12-29) |
| Soundness invariant & threat model documented | **YES** (Section 4 above) |
| Windows `memmap2` duplicated-handle doc discrepancy fixed | **YES** ([`weights/src/snapshot.rs`](file:///d:/rust-inference/rust-inference-engine/weights/src/snapshot.rs)) |
| Default execution isolated from `Mapped` | **YES** (default policy is `Resident`; `Streaming` and `Hybrid` use 100% safe `Read + Seek` I/O) |
| CLI opt-in isolation enforced | **YES** ([`cli/src/main.rs`](file:///d:/rust-inference/rust-inference-engine/cli/src/main.rs) rejects `--weight-residency mapped` unless `--allow-experimental-mapped` is explicitly passed) |
| **Maintainer Safety Sign-Off** | **PENDING MAINTAINER APPROVAL** (not self-approved) |
| **Phase 5D.4.14 Mapped Residency Qualification** | **BLOCKED** (per Section 21: execute only after explicit maintainer approval) |
