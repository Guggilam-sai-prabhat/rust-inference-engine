"""Reproducible Runtime Milestone 5B CPU optimization benchmark & qualification runner.

Uses the exact model fixtures, prompt token IDs, and methodology from Runtime 5A
to qualify single-threaded dense and quantized (`Q8_0`, `Q5_0`, `Q4_K`, `Q6_K`)
CPU optimizations across all five qualified RIF 1.1 models.

Stages:
  1. `micro`  : Scalar vs Optimized microbenchmarks (dense/quantized matvec,
                matmul, vocab output projection, non-GEMM ops) with repeated runs.
  2. `verify` : Real-model numerical parity (prefill & decode max abs error,
                cosine similarity, top-1/top-5 & 16/16 greedy token match) between
                `ScalarReference` and `Optimized` across all five qualified models.
  3. `e2e`    : Repeated unprofiled (`profile=off`) and profiled (`profile=operator`)
                end-to-end runs comparing `scalar` vs `optimized` on the same
                release binary, capturing Windows `PeakWorkingSetSize`, CPU times,
                effective weight bandwidth, and temporary buffer memory, plus
                context-length (`ctx=128`) and stochastic sensitivity runs.

Usage:
  python validation/runtime-5b/run_benchmarks.py --stage all
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import tempfile
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
SNAP_DIR = REPO_ROOT / "target" / "runtime4-snap"
RIF_DIR = REPO_ROOT / "target" / "runtime4-models"
BENCH_EXE = REPO_ROOT / "target" / "rif-msvc" / "release" / "examples" / "bench_cpu_profile.exe"

STANDARD_PROMPT = (
    "Gravity is a fundamental force of nature that governs the motion of planets, "
    "stars, and galaxies across the universe. It attracts every mass toward every "
    "other mass in space."
)

QUALIFIED_MODELS = [
    ("smollm2-135m-f16", "SmolLM2-135M-Instruct-f16.rif"),
    ("smollm2-135m-q8_0", "SmolLM2-135M-Instruct-Q8_0.rif"),
    ("smollm2-135m-q4_k_m", "SmolLM2-135M-Instruct-Q4_K_M.rif"),
    ("smollm2-135m-q6_k", "SmolLM2-135M-Instruct-Q6_K.rif"),
    ("smollm2-1.7b-q4_k_m", "SmolLM2-1.7B-Instruct-Q4_K_M.rif"),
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
    return ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) * 1e-7


def run_monitored(command: list[str], cwd: Path | None = None) -> dict[str, Any]:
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
                t_c, t_e, t_k, t_u = FILETIME(), FILETIME(), FILETIME(), FILETIME()
                user_s = kernel_s = 0.0
                if get_times(handle, ctypes.byref(t_c), ctypes.byref(t_e), ctypes.byref(t_k), ctypes.byref(t_u)):
                    user_s = filetime_to_seconds(t_u)
                    kernel_s = filetime_to_seconds(t_k)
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
    print(f"[saved] {path}", flush=True)


def stage_micro() -> None:
    print("=== Stage: micro (scalar vs optimized, 3 reps each) ===", flush=True)
    out: dict[str, Any] = {}
    for mode in ("scalar", "optimized"):
        runs = []
        for rep in range(3):
            print(f"  micro [{mode}] rep {rep + 1}/3 ...", flush=True)
            res = run_monitored([str(BENCH_EXE), "micro", "--cpu-mode", mode, "--json"])
            if res["returncode"] != 0:
                raise RuntimeError(f"micro {mode} failed: {res['stderr']}")
            runs.append(json.loads(res["stdout"]))
        # Compute per-operator median across reps.
        med_ops = []
        for idx in range(len(runs[0]["operators"])):
            base = dict(runs[0]["operators"][idx])
            base["us_per_call"] = statistics.median(r["operators"][idx]["us_per_call"] for r in runs)
            base["gflops_or_melem_s"] = statistics.median(
                r["operators"][idx]["gflops_or_melem_s"] for r in runs
            )
            base["effective_gb_s"] = statistics.median(
                r["operators"][idx]["effective_gb_s"] for r in runs
            )
            med_ops.append(base)
        out[mode] = {
            "kernel_selection": runs[0]["kernel_selection"],
            "median_operators": med_ops,
            "runs": runs,
        }
    write_json("micro.json", out)


def stage_verify() -> None:
    print("=== Stage: verify (optimized vs scalar numerical parity on all 5 models) ===", flush=True)
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for key, rif_name in QUALIFIED_MODELS:
        print(f"  verify [{key}] ...", flush=True)
        res = run_monitored(
            [
                str(BENCH_EXE),
                "verify",
                "--model",
                str(RIF_DIR / rif_name),
                "--snapshot-dir",
                str(SNAP_DIR),
                "--prompt",
                STANDARD_PROMPT,
                "--gen-tokens",
                "16",
                "--max-context",
                "512",
                "--json",
            ]
        )
        if res["returncode"] != 0:
            raise RuntimeError(f"verify {key} failed: {res['stderr']}")
        results[key] = json.loads(res["stdout"])
        r = results[key]
        print(
            f"    -> prefill max_abs={r['prefill_max_abs_err']:.2e} cos={r['prefill_cosine_sim']:.9f} "
            f"dec1 max_abs={r['decode_step1_max_abs_err']:.2e} greedy={r['greedy_tokens_matched']}/{r['greedy_tokens_total']}",
            flush=True,
        )
    write_json("verify.json", results)


def run_rust_e2e(
    label: str,
    rif_name: str,
    *,
    cpu_mode: str,
    prompt: str | None = None,
    prompt_len: int | None = None,
    gen_tokens: int = 16,
    max_context: int = 512,
    profile_mode: str = "off",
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
        "--cpu-mode",
        cpu_mode,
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
    print(f"  e2e [{label}] mode={cpu_mode} profile={profile_mode} sampling={sampling} ...", flush=True)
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


def summarize_repeated(runs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "reps": len(runs),
        "prefill_s_median": statistics.median(r["prefill_s"] for r in runs),
        "prefill_tok_per_s_median": statistics.median(r["prefill_tok_per_s"] for r in runs),
        "ttft_s_median": statistics.median(r["ttft_s"] for r in runs),
        "decode_s_median": statistics.median(r["decode_s"] for r in runs),
        "decode_ms_per_tok_median": statistics.median(r["decode_ms_per_tok"] for r in runs),
        "decode_tok_per_s_median": statistics.median(r["decode_tok_per_s"] for r in runs),
        "decode_effective_weight_gb_s_median": statistics.median(
            r["decode_effective_weight_gb_s"] for r in runs
        ),
        "peak_working_set_bytes_median": int(
            statistics.median(r["process_metrics"]["peak_working_set_bytes"] for r in runs)
        ),
        "transformed_weight_bytes": runs[0]["transformed_weight_bytes"],
        "peak_temp_buffer_bytes": runs[0]["peak_temp_buffer_bytes"],
        "unique_weight_bytes": runs[0]["unique_weight_bytes"],
        "runs": runs,
    }


def stage_e2e() -> None:
    print("=== Stage: e2e (scalar vs optimized on 5B release binary, repeated) ===", flush=True)
    primary: dict[str, Any] = {}
    for key, rif_name in QUALIFIED_MODELS:
        is_large = "1.7b" in key
        opt_reps = 2 if is_large else 3
        scalar_reps = 1 if is_large else 2

        opt_runs = [
            run_rust_e2e(
                f"{key}-opt-r{i+1}",
                rif_name,
                cpu_mode="optimized",
                prompt=STANDARD_PROMPT,
                profile_mode="off",
            )
            for i in range(opt_reps)
        ]
        opt_prof = run_rust_e2e(
            f"{key}-opt-op",
            rif_name,
            cpu_mode="optimized",
            prompt=STANDARD_PROMPT,
            profile_mode="operator",
        )
        scalar_runs = [
            run_rust_e2e(
                f"{key}-scalar-r{i+1}",
                rif_name,
                cpu_mode="scalar",
                prompt=STANDARD_PROMPT,
                profile_mode="off",
            )
            for i in range(scalar_reps)
        ]
        primary[key] = {
            "optimized_unprofiled": summarize_repeated(opt_runs),
            "optimized_operator_profile": opt_prof,
            "scalar_unprofiled": summarize_repeated(scalar_runs),
        }

    sensitivity = {
        "smollm2-135m-q4_k_m-ctx128-opt": run_rust_e2e(
            "q4km-ctx128-opt",
            "SmolLM2-135M-Instruct-Q4_K_M.rif",
            cpu_mode="optimized",
            prompt_len=128,
            profile_mode="operator",
        ),
        "smollm2-135m-q4_k_m-stochastic-opt": run_rust_e2e(
            "q4km-stoch-opt",
            "SmolLM2-135M-Instruct-Q4_K_M.rif",
            cpu_mode="optimized",
            prompt=STANDARD_PROMPT,
            profile_mode="operator",
            sampling="stochastic",
        ),
        "smollm2-135m-f16-ctx128-opt": run_rust_e2e(
            "f16-ctx128-opt",
            "SmolLM2-135M-Instruct-f16.rif",
            cpu_mode="optimized",
            prompt_len=128,
            profile_mode="operator",
        ),
    }
    write_json("e2e.json", {"primary": primary, "sensitivity": sensitivity})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        nargs="+",
        choices=["micro", "verify", "e2e", "all"],
        default=["all"],
    )
    args = parser.parse_args()
    stages = ["micro", "verify", "e2e"] if "all" in args.stage else args.stage
    for stage in stages:
        if stage == "micro":
            stage_micro()
        elif stage == "verify":
            stage_verify()
        elif stage == "e2e":
            stage_e2e()


if __name__ == "__main__":
    main()
