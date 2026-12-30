//! Narrowly scoped, private-snapshot storage and read-only memory mapping boundary.
//!
//! Only newly created, process-private temporary files created internally via
//! `tempfile::tempfile` / `tempfile::tempfile_in` can be converted into a
//! [`MappedPrivateSnapshot`]. Arbitrary caller-supplied paths or external `File`
//! handles are never accepted for memory mapping.

use memmap2::{Mmap, MmapOptions};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::{Deref, Range};
use std::path::Path;

/// A process-private temporary file created exclusively by this module.
///
/// - On Linux/Unix, `tempfile` creates an anonymous `O_TMPFILE` inode or an
///   immediately unlinked `0600` temporary file, leaving no path for external
///   processes to open or mutate.
/// - On Windows, `tempfile` opens the temporary file with `share_mode(0)` and
///   `FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE`, preventing any
///   other handle or process from opening, writing, or truncating the file and
///   automatically removing it when the final handle closes.
#[derive(Debug)]
pub struct PrivateSnapshot {
    file: File,
}

impl PrivateSnapshot {
    /// Create a fresh process-private temporary file in `directory` (or the OS
    /// default temporary directory when `None`).
    pub fn create(directory: Option<&Path>) -> io::Result<Self> {
        let file = match directory {
            Some(path) => tempfile::tempfile_in(path)?,
            None => tempfile::tempfile()?,
        };
        Ok(Self { file })
    }

    /// Seal this private snapshot and create a read-only virtual memory mapping
    /// covering exactly `expected_len` bytes, dropping our writable `File`
    /// handle immediately afterward.
    ///
    /// On Unix, the kernel VMA retains the unlinked inode reference and zero
    /// file descriptors remain open in the process. On Windows, `memmap2`
    /// retains an internal private `DuplicateHandle` (`DUPLICATE_SAME_ACCESS`)
    /// inside `MmapInner` to keep the `FILE_FLAG_DELETE_ON_CLOSE` temporary
    /// file alive until `UnmapViewOfFile` + `CloseHandle` run on drop, while
    /// `no_probe_handle()` ensures the section object and mapped view are
    /// strictly `PAGE_READONLY` / `FILE_MAP_READ`.
    ///
    /// **Safety status:** Experimental — pending explicit maintainer safety
    /// approval (see `validation/runtime-5d4/mapped-storage-safety-review.md`).
    ///
    /// Fails closed if the actual snapshot size disagrees with `expected_len` or
    /// exceeds platform slice-length limits (`isize::MAX`).
    pub fn into_readonly_map(mut self, expected_len: u64) -> io::Result<MappedPrivateSnapshot> {
        self.file.flush()?;
        let actual_len = self.file.metadata()?.len();
        if actual_len != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "private snapshot length mismatch: expected {expected_len} bytes, found {actual_len} bytes"
                ),
            ));
        }
        if expected_len > isize::MAX as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("snapshot length {expected_len} exceeds platform address-space limit"),
            ));
        }
        let len = usize::try_from(expected_len).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("snapshot length {expected_len} exceeds usize"),
            )
        })?;
        let map = map_private_file(self.file, len)?;
        Ok(MappedPrivateSnapshot { map })
    }
}

impl Read for PrivateSnapshot {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.file.read(buf)
    }
}

impl Write for PrivateSnapshot {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.file.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

impl Seek for PrivateSnapshot {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.file.seek(pos)
    }
}

/// Immutable, read-only memory mapping over a sealed [`PrivateSnapshot`].
///
/// The underlying mapping is `Send + Sync`, owns the backing storage lifetime
/// (including the duplicated exclusive handle on Windows and kernel VMA
/// reference on Unix), and unmaps cleanly on drop.
#[derive(Debug)]
pub struct MappedPrivateSnapshot {
    map: Mmap,
}

impl MappedPrivateSnapshot {
    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.map
    }

    pub fn get(&self, range: Range<usize>) -> Option<&[u8]> {
        self.map.get(range)
    }
}

impl Deref for MappedPrivateSnapshot {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.map
    }
}

impl AsRef<[u8]> for MappedPrivateSnapshot {
    fn as_ref(&self) -> &[u8] {
        &self.map
    }
}

/// Single isolated `unsafe` memory-mapping boundary for a newly created,
/// unexposed private temporary file under our sole control.
#[allow(unsafe_code)]
fn map_private_file(snapshot: File, len: usize) -> io::Result<Mmap> {
    // SAFETY: `snapshot` was created exclusively by `PrivateSnapshot::create`
    // via `tempfile::tempfile` / `tempfile::tempfile_in` (anonymous `O_TMPFILE`
    // or immediately unlinked `0600` inode on Unix; `share_mode(0)` +
    // `FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE` on Windows). No
    // path or clone of the handle escapes `PrivateSnapshot`. We flush and
    // verify the exact byte length before mapping, pass `.no_probe_handle()` so
    // Windows creates a strictly `PAGE_READONLY` / `FILE_MAP_READ` section and
    // view (never `PAGE_READWRITE`), and immediately drop our `snapshot` handle
    // after `map()` succeeds (leaving zero open fds on Unix, and only
    // `memmap2`'s unexposed private handle on Windows until drop). Within the
    // trusted-process, local-filesystem threat model documented in
    // `validation/runtime-5d4/mapped-storage-safety-review.md`, no unprivileged
    // actor can mutate or truncate the backing storage while the mapping lives.
    // Note: backing storage I/O faults (SIGBUS on Unix / EXCEPTION_IN_PAGE_ERROR
    // on Windows) remain uncatchable OS-level faults inherent to file-backed
    // mappings; mapped mode remains experimental pending maintainer approval.
    let map = unsafe {
        MmapOptions::new()
            .len(len)
            .no_probe_handle()
            .map(&snapshot)?
    };
    drop(snapshot);
    Ok(map)
}
