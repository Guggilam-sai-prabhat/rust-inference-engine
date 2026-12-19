"""Repeat release conversions and record per-trial logical I/O and process counters."""
import argparse
import ctypes
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rif-conversion"))
from measure_windows import ProcessMemoryCounters


def windows_run(command):
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    times = kernel.GetProcessTimes
    times.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    memory_info = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    memory_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    with tempfile.TemporaryFile() as output, subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                          creationflags=subprocess.CREATE_NO_WINDOW) as child:
        handle = kernel.OpenProcess(0x0400 | 0x0010, False, child.pid)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            memory = ProcessMemoryCounters()
            memory.cb = ctypes.sizeof(memory)
            peak = 0
            while True:
                if memory_info(handle, ctypes.byref(memory), memory.cb):
                    peak = max(peak, memory.peak_working_set)
                if child.poll() is not None:
                    break
                time.sleep(0.002)
            output.seek(0)
            out = output.read().decode(errors="replace")
            if child.returncode:
                raise RuntimeError(out.strip())
            clock = [wintypes.FILETIME() for _ in range(4)]
            if not times(handle, *(ctypes.byref(t) for t in clock)):
                raise ctypes.WinError(ctypes.get_last_error())
            if not peak:
                raise RuntimeError("process exited before working set measurement")
            cpu = sum((t.dwHighDateTime << 32) | t.dwLowDateTime for t in clock[2:]) / 1e7
            return out, peak, cpu
        finally:
            kernel.CloseHandle(handle)


def linux_run(command):
    with tempfile.TemporaryFile() as output:
        actions = [(os.POSIX_SPAWN_DUP2, output.fileno(), fd) for fd in (1, 2)]
        pid = os.posix_spawn(command[0], list(map(os.fspath, command)), os.environ, file_actions=actions)
        _, status, usage = os.wait4(pid, 0)
        output.seek(0)
        out = output.read().decode(errors="replace")
        if os.waitstatus_to_exitcode(status):
            raise RuntimeError(out.strip())
        return out, usage.ru_maxrss * 1024, usage.ru_utime + usage.ru_stime


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def measurement(engine, source, artifact, scratch, model):
    command = [engine, "convert", "--model", source, "--output", artifact, "--snapshot-dir", scratch,
               "--source", model["repository"], "--source-revision", model["revision"]]
    start = time.perf_counter()
    out, rss, cpu = windows_run(command) if sys.platform == "win32" else linux_run(command)
    wall = time.perf_counter() - start
    source_bytes, rif_bytes = source.stat().st_size, artifact.stat().st_size
    counters = re.search(r"snapshot planning (\d+) bytes/(\d+) seeks, write (\d+) bytes/(\d+) seeks, "
                         r"verification (\d+) bytes/(\d+) seeks", out)
    timing = next(line for line in out.splitlines() if line.startswith("GGUF timings ms: "))
    if not counters:
        raise RuntimeError(out)
    phases = {key: float(value) for key, value in re.findall(r"(\w+)=([\d.]+)", timing)}
    planning, plan_seek, writing, write_seek, verify, verify_seek = map(int, counters.groups())
    logical_read = source_bytes + planning + writing + verify + rif_bytes
    logical_write = source_bytes + rif_bytes
    return {"wall_s": wall, "source_bytes": source_bytes, "rif_bytes": rif_bytes,
            "input_MB_s": source_bytes / wall / 1e6, "cpu_s": cpu, "cpu_pct_one_core": 100 * cpu / wall,
            "peak_rss_bytes": rss, "temporary_file_bytes": source_bytes + rif_bytes,
            "logical_read_bytes": logical_read, "logical_write_bytes": logical_write,
            "amplification_vs_source": (logical_read + logical_write) / source_bytes,
            "planning_read_bytes": planning, "writing_read_bytes": writing, "verification_read_bytes": verify,
            "planning_seeks": plan_seek, "writing_seeks": write_seek, "verification_seeks": verify_seek,
            "phase_ms": phases, "rif_sha256": digest(artifact)}


def storage(scratch, mib):
    block = os.urandom(1 << 20)
    path = scratch / "sequential.bin"
    start = time.perf_counter()
    with path.open("xb") as file:
        for _ in range(mib):
            file.write(block)
        file.flush()
        os.fsync(file.fileno())
    write_s = time.perf_counter() - start
    start = time.perf_counter()
    buffer = bytearray(len(block))
    with path.open("rb") as file:
        while file.readinto(buffer):
            pass
    read_s = time.perf_counter() - start
    path.unlink()
    return {"bytes": mib * len(block), "write_sync_MB_s": mib * len(block) / write_s / 1e6,
            "read_after_write_MB_s": mib * len(block) / read_s / 1e6}


def main(args):
    models = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected = [model for model in models if not args.model or model["id"] in args.model]
    if not selected or args.trials < 2 or args.storage_mib < 1:
        raise ValueError("select models, at least two trials and a positive storage baseline size")
    if sys.platform != "win32" and not sys.platform.startswith("linux"):
        raise RuntimeError("process counters are implemented for Windows and Linux")
    with tempfile.TemporaryDirectory(dir=args.output, prefix="qualification-") as directory:
        scratch = Path(directory)
        print(json.dumps({"storage": [storage(scratch, args.storage_mib) for _ in range(args.trials)]}), flush=True)
        for model in selected:
            source = (args.inputs / model["filename"]).resolve(strict=True)
            if source.stat().st_size != model["size"] or digest(source) != model["sha256"]:
                raise ValueError(f"publisher digest or length mismatch: {source}")
            artifact = scratch / "run.rif"
            trials = []
            for _ in range(args.trials):
                trials.append(measurement(args.engine.resolve(strict=True), source, artifact, scratch, model))
                print(json.dumps({"model": model["id"], "trial": len(trials), **trials[-1]}), flush=True)
                if len(trials) < args.trials:
                    artifact.unlink()
            if len({trial["rif_sha256"] for trial in trials}) != 1:
                raise ValueError(f"nondeterministic output: {source}")
            summary = {key: statistics.median(trial[key] for trial in trials)
                       for key in ("wall_s", "input_MB_s", "cpu_pct_one_core", "amplification_vs_source")}
            summary["wall_range_s"] = [min(t["wall_s"] for t in trials), max(t["wall_s"] for t in trials)]
            summary["max_peak_rss_bytes"] = max(t["peak_rss_bytes"] for t in trials)
            print(json.dumps({"model": model["id"], "summary": summary}), flush=True)
            if args.upstream:
                result = subprocess.check_output([sys.executable, "-B", Path(__file__).with_name("compare.py"),
                                                  args.upstream, source, artifact,
                                                  "--rust-decoder", args.rust_decoder.resolve(strict=True)], text=True)
                print(json.dumps({"model": model["id"], "conformance": json.loads(result)}), flush=True)
            artifact.unlink()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "manifest", "inputs", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--model", action="append")
    cli.add_argument("--trials", type=int, default=3)
    cli.add_argument("--storage-mib", type=int, default=256)
    cli.add_argument("--upstream", type=Path)
    cli.add_argument("--rust-decoder", type=Path)
    args = cli.parse_args()
    if bool(args.upstream) != bool(args.rust_decoder):
        cli.error("--upstream and --rust-decoder must be provided together")
    main(args)
