"""Measure conversion phases in an isolated Windows build."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path


def instrument(repo, workspace):
    workspace.mkdir()
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(repo / name, workspace / name)
    members = tomllib.loads((repo / "Cargo.toml").read_text(encoding="utf-8"))
    for name in members["workspace"]["members"]:
        target = workspace / name
        target.mkdir(parents=True)
        shutil.copyfile(repo / name / "Cargo.toml", target / "Cargo.toml")
        shutil.copytree(repo / name / "src", target / "src")

    src = workspace / "engine-format" / "src"
    shutil.copyfile(Path(__file__).with_name("profile_probe_windows.rs"), src / "profile_probe.rs")

    def replace(file, before, after):
        path = src / file
        text = path.read_text(encoding="utf-8")
        if text.count(before) != 1:
            raise ValueError(f"profiling anchor changed in {file}: {before}")
        path.write_text(text.replace(before, after), encoding="utf-8")

    def mark(file, anchor, phase, indent=4):
        replace(file, anchor, f'{anchor}\n{" " * indent}crate::profile_probe::mark("{phase}");')

    replace("lib.rs", "#![forbid(unsafe_code)]", "#![deny(unsafe_code)]\n\nmod profile_probe;")
    replace("checkpoint/mod.rs", "    match output.symlink_metadata() {",
            '    crate::profile_probe::mark("start");\n    match output.symlink_metadata() {')
    optimized = (src / "checkpoint" / "readback.rs").is_file()
    staging_dir = "staging.path()" if optimized else "parent"
    mark("checkpoint/mod.rs", f"    let mut output_file = tempfile::NamedTempFile::new_in({staging_dir})?;",
         "tensor_plan_and_assets")
    mark("checkpoint/mod.rs", "        buffered.flush()?;\n    }", "write_rif")
    mark("checkpoint/mod.rs", "    output_file.as_file().sync_all()?;", "sync_rif")
    if optimized:
        replace("checkpoint/mod.rs", "    output_file.persist_noclobber(output).map_err(|error| {",
                '    crate::profile_probe::mark("validate_rif_and_compare");\n'
                "    output_file.persist_noclobber(output).map_err(|error| {")
    else:
        mark("checkpoint/mod.rs",
             "    let mut rif = RifReader::from_private_file(output_file.as_file().try_clone()?, options.limits)?;",
             "rif_structure")
        mark("checkpoint/mod.rs", "    checkpoint.verify(&mut rif)?;\n    let bytes = rif.index().file_len();",
             "compare_tensors_and_assets")
        replace("reader.rs", "    let section = |id| {",
                '    crate::profile_probe::mark("read_and_checksum_rif");\n    let section = |id| {')
    replace("checkpoint/mod.rs", "    Ok(checkpoint.report(bytes, started.elapsed()))",
            '    crate::profile_probe::mark("publish");\n'
            "    Ok(checkpoint.report(bytes, started.elapsed()))")
    replace("checkpoint/source.rs", "            let snapshot = SnapshotSafetensors::from_file(",
            '            crate::profile_probe::mark("prepare_shard");\n'
            "            let snapshot = SnapshotSafetensors::from_file(")
    replace("checkpoint/source.rs", "            weights.file_bytes += snapshot.file_len();",
            '            crate::profile_probe::mark("snapshot_shard");\n'
            "            weights.file_bytes += snapshot.file_len();")
    replace("wire.rs", "        for &byte in bytes {",
            "        let started = std::time::Instant::now();\n        for &byte in bytes {")
    replace("wire.rs", " ^ CRC_TABLE[((self.0 as u8) ^ byte) as usize];\n        }",
            " ^ CRC_TABLE[((self.0 as u8) ^ byte) as usize];\n        }\n"
            "        crate::profile_probe::crc(started.elapsed(), bytes.len());")


def buffer_sweep(shard, work):
    sample_size = 64 << 20
    if shard.stat().st_size < sample_size:
        raise ValueError("buffer probe requires a shard at least 64 MiB")
    sizes = [64, 256, 1024, 4096]
    with (work / "buffers.tsv").open("w", encoding="utf-8") as report:
        print("round\tbuffer_kib\tcopy_seconds\tsync_seconds", file=report)
        for round_index, order in enumerate((sizes, sizes[::-1]), start=1):
            for kib in order:
                buffer = memoryview(bytearray(kib << 10))
                with shard.open("rb", buffering=0) as source, tempfile.TemporaryFile(
                    dir=work, buffering=0,
                ) as output:
                    started = time.perf_counter()
                    remaining = sample_size
                    while remaining:
                        length = source.readinto(buffer[:remaining])
                        if not length:
                            raise OSError("source truncated during buffer probe")
                        if output.write(buffer[:length]) != length:
                            raise OSError("short write during buffer probe")
                        remaining -= length
                    copied = time.perf_counter()
                    os.fsync(output.fileno())
                    synced = time.perf_counter()
                print(f"{round_index}\t{kib}\t{copied-started:.6f}\t{synced-copied:.6f}",
                      file=report, flush=True)


def main():
    if sys.platform != "win32":
        raise SystemExit("This profiling harness requires Windows")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--model", type=Path, required=True)
    args.add_argument("--work", type=Path, required=True, help="new directory on the input volume")
    args.add_argument("--source")
    args.add_argument("--source-revision")
    args.add_argument("--repo", type=Path, help="source tree to instrument")
    args.add_argument("--build-only", action="store_true", help="prepare a binary for a separate run")
    args = args.parse_args()
    repo = args.repo.resolve(strict=True) if args.repo else Path(__file__).resolve().parents[2]
    model = args.model.resolve(strict=True)
    work = args.work.resolve()
    if work.drive.casefold() != model.drive.casefold():
        raise SystemExit("use the same volume for input and scratch to match the baseline")
    work.mkdir(parents=True)
    snapshots = work / "snapshots"
    snapshots.mkdir()
    workspace = work / "workspace"
    instrument(repo, workspace)
    build = work / "build"
    subprocess.run(
        ["cargo", "build", "--locked", "--offline", "--release", "-p", "engine-format",
         "--bin", "engine", "--target-dir", build], cwd=workspace, check=True,
    )
    if args.build_only:
        print(build / "release" / "engine.exe")
        return
    command = [build / "release" / "engine.exe", "convert", "--model", model,
               "--output", work / "profiled.rif", "--snapshot-dir", snapshots]
    if args.source is not None:
        command.extend(["--source", args.source])
    if args.source_revision is not None:
        command.extend(["--source-revision", args.source_revision])
    volume = f"\\LogicalDisk({work.drive})"
    counters = [volume + suffix for suffix in (
        r"\Disk Read Bytes/sec", r"\Disk Write Bytes/sec", r"\Avg. Disk Queue Length",
    )]
    with (work / "disk.csv").open("w", encoding="utf-8") as disk, subprocess.Popen(
        ["typeperf", *counters, "-si", "2"], stdout=disk, stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW,
    ) as sampler:
        try:
            with (work / "conversion.log").open("w", encoding="utf-8") as log, subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            ) as child:
                for line in child.stdout:
                    print(line.rstrip(), flush=True)
                    log.write(line)
                    log.flush()
                if child.wait():
                    raise subprocess.CalledProcessError(child.returncode, command)
        finally:
            if sampler.poll() is None:
                sampler.terminate()
    buffer_sweep(max(model.glob("*.safetensors"), key=lambda path: path.stat().st_size), work)
    print(f"Profile and buffer sweep saved in {work}")


if __name__ == "__main__":
    main()
