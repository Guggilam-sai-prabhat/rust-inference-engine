"""Reproducible Runtime Milestone 5A CPU profiling and reference benchmark runner.

Runs:
  1. `hardware` : Portable CPU feature detection, timer overhead calibration, and
                  cache/DRAM memory bandwidth benchmarks.
  2. `micro`    : Operator-level microbenchmarks (block decoding, dense/quantized
                  matvec/matmul, RMSNorm, RoPE, SwiGLU, reshape copy, sampling).
  3. `overhead` : Quantifies profiling instrumentation overhead (`off` vs
                  `operator` vs `block-decode`) across dense and quantized models.
  4. `e2e`      : End-to-end profiling (prefill and incremental decode separately)
                  across all five qualified models, measuring Windows PeakWorkingSetSize
                  and process CPU utilization (`GetProcessTimes`), plus context-length
                  and stochastic-sampling sensitivity runs.
  5. `llama`    : Independent upstream `llama.cpp` CPU-only reference benchmarks
                  (`llama-bench` and `llama-completion`, single-threaded `-t 1` and
                  multithreaded `-t 4`, `-t 8`) on the original `.gguf` files with
                  verified identical prompt token IDs.

Usage:
  python validation/runtime-5a/run_benchmarks.py --stage all
  python validation/runtime-5a/run_benchmarks.py --stage hardware micro overhead
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
SNAP_DIR = REPO_ROOT / "target" / "runtime4-snap"
RIF_DIR = REPO_ROOT / "target" / "runtime4-models"
GGUF_DIR = REPO_ROOT / "target" / "gguf-qualification"
BENCH_EXE = REPO_ROOT / "target" / "rif-msvc" / "release" / "examples" / "bench_cpu_profile.exe"
LLAMA_BENCH = Path(r"D:\llama.cpp\bin\llama-bench.exe")
LLAMA_COMPLETION = Path(r"D:\llama.cpp\bin\llama-completion.exe")

# Realistic prompt string verified to tokenize identically in native Rust and llama.cpp.
STANDARD_PROMPT = (
    "Gravity is a fundamental force of nature that governs the motion of planets, "
    "stars, and galaxies across the universe. It attracts every mass toward every "
    "other mass in space."
)

QUALIFIED_MODELS = [
    ("smollm2-135m-f16", "SmolLM2-135M-Instruct-f16.rif", "SmolLM2-135M-Instruct-f16.gguf"),
    ("smollm2-135m-q8_0", "SmolLM2-135M-Instruct-Q8_0.rif", "SmolLM2-135M-Instruct-Q8_0.gguf"),
    ("smollm2-135m-q4_k_m", "SmolLM2-135M-Instruct-Q4_K_M.rif", "SmolLM2-135M-Instruct-Q4_K_M.gguf"),
    ("smollm2-135m-q6_k", "SmolLM2-135M-Instruct-Q6_K.rif", "SmolLM2-135M-Instruct-Q6_K.gguf"),
    ("smollm2-1.7b-q4_k_m", "SmolLM2-1.7B-Instruct-Q4_K_M.rif", "SmolLM2-1.7B-Instruct-Q4_K_M.gguf"),
]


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


class FILETIME(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", wintypes.DWORD),
        ("dwHighDateTime", wintypes.DWORD),
    ]


def filetime_to_seconds(ft: FILETIME) -> float:
    ticks = (ft.dwHighDateTime << 32) | ft.dwLowDateTime
    return ticks * 1e-7


def run_monitored(command: list[str], cwd: Path | None = None) -> dict[str, Any]:
    """Run a subprocess on Windows and capture stdout, stderr, wall time, peak RSS, and CPU times."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_process = kernel.OpenProcess
    open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    open_process.restype = wintypes.HANDLE
    close_handle = kernel.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    get_times = kernel.GetProcessTimes
    get_times.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(FILETIME),
        ctypes.POINTER(FILETIME),
        ctypes.POINTER(FILETIME),
        ctypes.POINTER(FILETIME),
    ]
    get_times.restype = wintypes.BOOL

    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    get_mem = psapi.GetProcessMemoryInfo
    get_mem.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    get_mem.restype = wintypes.BOOL

    logical_cpus = os.cpu_count() or 1
    started = time.perf_counter()
    with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
        with subprocess.Popen(
            command,
            cwd=str(cwd or REPO_ROOT),
            creationflags=subprocess.CREATE_NO_WINDOW,
            stdin=subprocess.DEVNULL,
            stdout=out_f,
            stderr=err_f,
        ) as child:
            handle = open_process(0x0400 | 0x0010, False, child.pid)
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                mem = ProcessMemoryCounters()
                mem.cb = ctypes.sizeof(mem)
                peak_ws = 0
                peak_pf = 0
                while True:
                    if get_mem(handle, ctypes.byref(mem), mem.cb):
                        peak_ws = max(peak_ws, int(mem.peak_working_set))
                        peak_pf = max(peak_pf, int(mem.peak_pagefile))
                    if child.poll() is not None:
                        break
                    time.sleep(0.002)
                if get_mem(handle, ctypes.byref(mem), mem.cb):
                    peak_ws = max(peak_ws, int(mem.peak_working_set))
                    peak_pf = max(peak_pf, int(mem.peak_pagefile))
                t_create, t_exit, t_kernel, t_user = FILETIME(), FILETIME(), FILETIME(), FILETIME()
                user_s = 0.0
                kernel_s = 0.0
                if get_times(
                    handle,
                    ctypes.byref(t_create),
                    ctypes.byref(t_exit),
                    ctypes.byref(t_kernel),
                    ctypes.byref(t_user),
                ):
                    user_s = filetime_to_seconds(t_user)
                    kernel_s = filetime_to_seconds(t_kernel)
            finally:
                close_handle(handle)
            wall_s = time.perf_counter() - started
            out_f.seek(0)
            err_f.seek(0)
            stdout = out_f.read().decode("utf-8", errors="replace")
            stderr = err_f.read().decode("utf-8", errors="replace")
            cpu_s = user_s + kernel_s
            return {
                "returncode": child.returncode,
                "wall_s": wall_s,
                "user_cpu_s": user_s,
                "kernel_cpu_s": kernel_s,
                "total_cpu_s": cpu_s,
                "cpu_utilization_cores": cpu_s / wall_s if wall_s > 0 else 0.0,
                "cpu_utilization_pct_of_machine": (
                    (cpu_s / (wall_s * logical_cpus)) * 100.0 if wall_s > 0 else 0.0
                ),
                "peak_working_set_bytes": peak_ws,
                "peak_pagefile_bytes": peak_pf,
                "stdout": stdout,
                "stderr": stderr,
            }


def write_json(name: str, payload: Any) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[saved] {path}")


def stage_hardware() -> None:
    print("=== Stage: hardware ===")
    res = run_monitored([str(BENCH_EXE), "hardware", "--json"])
    if res["returncode"] != 0:
        raise RuntimeError(f"hardware failed: {res['stderr']}")
    data = json.loads(res["stdout"])
    write_json("hardware.json", data)


def stage_micro() -> None:
    print("=== Stage: micro ===")
    res = run_monitored([str(BENCH_EXE), "micro", "--json"])
    if res["returncode"] != 0:
        raise RuntimeError(f"micro failed: {res['stderr']}")
    data = json.loads(res["stdout"])
    write_json("micro.json", data)


def stage_overhead() -> None:
    print("=== Stage: overhead ===")
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for key, rif_name in [
        ("smollm2-135m-f16", "SmolLM2-135M-Instruct-f16.rif"),
        ("smollm2-135m-q8_0", "SmolLM2-135M-Instruct-Q8_0.rif"),
        ("smollm2-135m-q4_k_m", "SmolLM2-135M-Instruct-Q4_K_M.rif"),
    ]:
        print(f"  overhead: {key} ...")
        res = run_monitored(
            [
                str(BENCH_EXE),
                "overhead",
                "--model",
                str(RIF_DIR / rif_name),
                "--snapshot-dir",
                str(SNAP_DIR),
                "--prompt-len",
                "32",
                "--gen-tokens",
                "16",
                "--iters",
                "3",
                "--json",
            ]
        )
        if res["returncode"] != 0:
            raise RuntimeError(f"overhead {key} failed: {res['stderr']}")
        results[key] = json.loads(res["stdout"])
    write_json("overhead.json", results)


def run_rust_e2e(
    label: str,
    rif_name: str,
    *,
    prompt: str | None = None,
    prompt_len: int | None = None,
    gen_tokens: int = 16,
    max_context: int = 512,
    profile_mode: str = "operator",
    sampling: str = "greedy",
) -> dict[str, Any]:
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(BENCH_EXE),
        "e2e",
        "--model",
        str(RIF_DIR / rif_name),
        "--snapshot-dir",
        str(SNAP_DIR),
        "--gen-tokens",
        str(gen_tokens),
        "--max-context",
        str(max_context),
        "--profile",
        profile_mode,
        "--sampling",
        sampling,
        "--json",
    ]
    if prompt is not None:
        cmd.extend(["--prompt", prompt])
    elif prompt_len is not None:
        cmd.extend(["--prompt-len", str(prompt_len)])
    print(f"  e2e [{label}] profile={profile_mode} sampling={sampling} ...")
    res = run_monitored(cmd)
    if res["returncode"] != 0:
        raise RuntimeError(f"e2e {label} failed: {res['stderr']}")
    parsed = json.loads(res["stdout"])
    parsed["process_metrics"] = {
        "wall_s": res["wall_s"],
        "user_cpu_s": res["user_cpu_s"],
        "kernel_cpu_s": res["kernel_cpu_s"],
        "total_cpu_s": res["total_cpu_s"],
        "cpu_utilization_cores": res["cpu_utilization_cores"],
        "cpu_utilization_pct_of_machine": res["cpu_utilization_pct_of_machine"],
        "peak_working_set_bytes": res["peak_working_set_bytes"],
        "peak_pagefile_bytes": res["peak_pagefile_bytes"],
    }
    return parsed


def stage_e2e() -> None:
    print("=== Stage: e2e ===")
    primary: dict[str, Any] = {}
    for key, rif_name, _ in QUALIFIED_MODELS:
        primary[key] = {
            "unprofiled": run_rust_e2e(
                f"{key}-off",
                rif_name,
                prompt=STANDARD_PROMPT,
                gen_tokens=16,
                max_context=512,
                profile_mode="off",
                sampling="greedy",
            ),
            "operator_profile": run_rust_e2e(
                f"{key}-op",
                rif_name,
                prompt=STANDARD_PROMPT,
                gen_tokens=16,
                max_context=512,
                profile_mode="operator",
                sampling="greedy",
            ),
        }

    # Sensitivity checks: context length (prompt_len=128) and stochastic sampling.
    sensitivity = {
        "smollm2-135m-q4_k_m-ctx128": run_rust_e2e(
            "q4km-ctx128",
            "SmolLM2-135M-Instruct-Q4_K_M.rif",
            prompt_len=128,
            gen_tokens=16,
            max_context=512,
            profile_mode="operator",
            sampling="greedy",
        ),
        "smollm2-135m-q4_k_m-stochastic": run_rust_e2e(
            "q4km-stoch",
            "SmolLM2-135M-Instruct-Q4_K_M.rif",
            prompt=STANDARD_PROMPT,
            gen_tokens=16,
            max_context=512,
            profile_mode="operator",
            sampling="stochastic",
        ),
        "smollm2-135m-f16-ctx128": run_rust_e2e(
            "f16-ctx128",
            "SmolLM2-135M-Instruct-f16.rif",
            prompt_len=128,
            gen_tokens=16,
            max_context=512,
            profile_mode="operator",
            sampling="greedy",
        ),
    }
    write_json("e2e.json", {"primary": primary, "sensitivity": sensitivity})


def parse_llama_completion_timings(stderr: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m_prompt = re.search(
        r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?\(\s*([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second\)",
        stderr,
    )
    if m_prompt:
        out["prompt_eval_ms"] = float(m_prompt.group(1))
        out["prompt_tokens"] = int(m_prompt.group(2))
        out["prompt_ms_per_tok"] = float(m_prompt.group(3))
        out["prompt_tok_per_s"] = float(m_prompt.group(4))
    m_eval = re.search(
        r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs.*?\(\s*([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second\)",
        stderr,
    )
    if m_eval:
        out["eval_ms"] = float(m_eval.group(1))
        out["eval_tokens"] = int(m_eval.group(2))
        out["eval_ms_per_tok"] = float(m_eval.group(3))
        out["eval_tok_per_s"] = float(m_eval.group(4))
    m_sample = re.search(
        r"sampling time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs",
        stderr,
    )
    if m_sample:
        out["sampling_ms"] = float(m_sample.group(1))
        out["sampling_runs"] = int(m_sample.group(2))
    m_load = re.search(r"load time\s*=\s*([\d.]+)\s*ms", stderr)
    if m_load:
        out["load_ms"] = float(m_load.group(1))
    # Extract printed prompt token IDs from --verbose-prompt output (with optional timestamp/level prefix)
    token_ids = [
        int(x)
        for x in re.findall(r"(?:^|\sI\s+)\s*(\d+)\s*->\s*'", stderr, flags=re.MULTILINE)
    ]
    if token_ids:
        out["prompt_token_ids"] = token_ids
    return out


def stage_llama() -> None:
    print("=== Stage: llama.cpp reference ===")
    if not LLAMA_BENCH.exists() or not LLAMA_COMPLETION.exists():
        raise FileNotFoundError(f"llama.cpp binaries not found at {LLAMA_BENCH.parent}")

    bench_results: dict[str, Any] = {}
    completion_results: dict[str, Any] = {}

    for key, _, gguf_name in QUALIFIED_MODELS:
        gguf_path = GGUF_DIR / gguf_name
        print(f"  llama-bench (matched F32 KV + default F16/FA): {key} ...")
        # Matched config: CPU-only, F32 KV cache, FlashAttention off, threads 1, 4, 8
        reps = "2" if "1.7b" in key else "3"
        res_f32 = run_monitored(
            [
                str(LLAMA_BENCH),
                "-m",
                str(gguf_path),
                "-ngl",
                "0",
                "-dev",
                "none",
                "-t",
                "1,4,8",
                "-p",
                "32",
                "-n",
                "16",
                "-r",
                reps,
                "-fa",
                "0",
                "-ctk",
                "f32",
                "-ctv",
                "f32",
                "-o",
                "json",
            ]
        )
        if res_f32["returncode"] != 0:
            raise RuntimeError(f"llama-bench f32 {key} failed: {res_f32['stderr']}")
        # Default llama.cpp CPU config: F16 KV cache, FlashAttention auto/on, threads 1, 4
        res_def = run_monitored(
            [
                str(LLAMA_BENCH),
                "-m",
                str(gguf_path),
                "-ngl",
                "0",
                "-dev",
                "none",
                "-t",
                "1,4",
                "-p",
                "32",
                "-n",
                "16",
                "-r",
                reps,
                "-fa",
                "1",
                "-ctk",
                "f16",
                "-ctv",
                "f16",
                "-o",
                "json",
            ]
        )
        if res_def["returncode"] != 0:
            raise RuntimeError(f"llama-bench default {key} failed: {res_def['stderr']}")

        bench_results[key] = {
            "matched_f32_kv_no_fa": json.loads(res_f32["stdout"]),
            "default_f16_kv_fa": json.loads(res_def["stdout"]),
        }

        # End-to-end exact same prompt string via llama-completion (-t 1 and -t 4)
        completion_results[key] = {}
        for threads in [1, 4]:
            print(f"  llama-completion -t {threads}: {key} ...", flush=True)
            res_c = run_monitored(
                [
                    str(LLAMA_COMPLETION),
                    "-m",
                    str(gguf_path),
                    "-ngl",
                    "0",
                    "-dev",
                    "none",
                    "-t",
                    str(threads),
                    "-tb",
                    str(threads),
                    "-c",
                    "512",
                    "-n",
                    "16",
                    "-no-cnv",
                    "--perf",
                    "--temp",
                    "0",
                    "--repeat-penalty",
                    "1.0",
                    "--ignore-eos",
                    "-fa",
                    "off",
                    "-ctk",
                    "f32",
                    "-ctv",
                    "f32",
                    "--no-display-prompt",
                    "--verbose-prompt",
                    "-p",
                    STANDARD_PROMPT,
                ]
            )
            if res_c["returncode"] != 0:
                raise RuntimeError(f"llama-completion {key} t={threads} failed: {res_c['stderr']}")
            timings = parse_llama_completion_timings(res_c["stderr"])
            completion_results[key][f"t{threads}"] = {
                "timings": timings,
                "generated_text": res_c["stdout"],
                "process_metrics": {
                    "wall_s": res_c["wall_s"],
                    "user_cpu_s": res_c["user_cpu_s"],
                    "kernel_cpu_s": res_c["kernel_cpu_s"],
                    "total_cpu_s": res_c["total_cpu_s"],
                    "cpu_utilization_cores": res_c["cpu_utilization_cores"],
                    "cpu_utilization_pct_of_machine": res_c["cpu_utilization_pct_of_machine"],
                    "peak_working_set_bytes": res_c["peak_working_set_bytes"],
                },
            }

    write_json(
        "llama_reference.json",
        {
            "llama_bench": bench_results,
            "llama_completion": completion_results,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        nargs="+",
        choices=["hardware", "micro", "overhead", "e2e", "llama", "all"],
        default=["all"],
    )
    args = parser.parse_args()
    stages = (
        ["hardware", "micro", "overhead", "e2e", "llama"]
        if "all" in args.stage
        else args.stage
    )
    for stage in stages:
        if stage == "hardware":
            stage_hardware()
        elif stage == "micro":
            stage_micro()
        elif stage == "overhead":
            stage_overhead()
        elif stage == "e2e":
            stage_e2e()
        elif stage == "llama":
            stage_llama()


if __name__ == "__main__":
    main()
