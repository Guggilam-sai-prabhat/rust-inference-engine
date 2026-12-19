"""Run a command and report its Windows peak resident working set in bytes."""

import ctypes
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path


class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("page_fault_count", wintypes.DWORD),
        ("peak_working_set", ctypes.c_size_t),
        ("working_set", ctypes.c_size_t),
        ("quota_peak_paged_pool", ctypes.c_size_t),
        ("quota_paged_pool", ctypes.c_size_t),
        ("quota_peak_nonpaged_pool", ctypes.c_size_t),
        ("quota_nonpaged_pool", ctypes.c_size_t),
        ("pagefile", ctypes.c_size_t),
        ("peak_pagefile", ctypes.c_size_t),
    ]


def main(argv):
    if sys.platform != "win32" or not argv:
        raise SystemExit("usage on Windows: measure_windows.py <executable> [arguments...]")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_process = kernel.OpenProcess
    open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    open_process.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    counters = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    counters.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    counters.restype = wintypes.BOOL

    started = time.perf_counter()
    command = [str(Path(argv[0]).resolve(strict=True)), *argv[1:]]
    with tempfile.TemporaryFile() as output, subprocess.Popen(
        command, creationflags=subprocess.CREATE_NO_WINDOW, stdout=output, stderr=subprocess.STDOUT,
    ) as child:
        handle = open_process(0x0400 | 0x0010, False, child.pid)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            memory = ProcessMemoryCounters()
            memory.cb = ctypes.sizeof(memory)
            peak = 0
            while True:
                if counters(handle, ctypes.byref(memory), memory.cb):
                    peak = max(peak, memory.peak_working_set)
                if child.poll() is not None:
                    break
                time.sleep(0.002)
            elapsed = time.perf_counter() - started
            output.seek(0)
            sys.stdout.buffer.write(output.read())
            print(f"Process wall time {elapsed:.3f} s, peak working set {peak} bytes")
            if not peak and child.returncode == 0:
                raise RuntimeError("process exited before its working set could be measured")
            return child.returncode
        finally:
            close(handle)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
