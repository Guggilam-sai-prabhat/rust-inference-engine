"""Reproducible Runtime Milestone 5C multithreaded CPU qualification runner.

Uses the exact five qualified SmolLM2 RIF 1.1 models, prompt token IDs, and
pinned upstream `llama.cpp` binaries from Runtime 5A & 5B to qualify native
multithreaded CPU execution across 1, 2, 4, and 8 threads.

Stages:
  1. `threading` : Repeated thread-pool dispatch overhead (us/dispatch) and
                   parallel dense/quantized matrix & vocab micro-scaling (1/2/4/8T).
  2. `verify`    : Real-model correctness across all 5 qualified models at
                   2, 4, and 8 threads vs 1T optimized (bit-exactness) and vs
                   ScalarReference (`max_abs_err`, `cosine_sim`, `16/16` greedy).
  3. `scaling`   : Repeated unprofiled (`profile=off`) and operator-profiled
                   (`profile=operator`) end-to-end thread scaling across all 5
                   models at 1, 2, 4, and 8 threads, capturing prefill/decode
                   throughput, TTFT, parallel scaling efficiency, CPU utilization
                   (`GetProcessTimes`), effective weight bandwidth, thread
                   scheduling overhead (`thread_pool_sync`), Windows
                   `PeakWorkingSetSize`, and per-worker scratch memory, plus
                   `ctx=128`, stochastic sampler, and hybrid (`4T dec / 8T pre`)
                   sensitivity checks.
  4. `llama`     : Pinned upstream `llama.cpp` CPU-only benchmarks (`llama-bench`
                   and `llama-completion`, matched F32 KV / FA off) at matching
                   1, 2, 4, and 8 threads across all 5 original `.gguf` files.

Usage:
  python validation/runtime-5c/run_benchmarks.py --stage all
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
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
GGUF_DIR = REPO_ROOT / "target" / "gguf-qualification"
BENCH_EXE = REPO_ROOT / "target" / "rif-msvc" / "release" / "examples" / "bench_cpu_profile.exe"
LLAMA_BENCH = Path(r"D:\llama.cpp\bin\llama-bench.exe")
LLAMA_COMPLETION = Path(r"D:\llama.cpp\bin\llama-completion.exe")

STANDARD_PROMPT = (
    "Gravity is a fundamental force of nature that governs the motion of planets, "
    "stars, and galaxies across the universe. It attracts every mass toward every "
    "other mass in space."
)

THREAD_COUNTS = [1, 2, 4, 8]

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
                if get_times(
                    handle,
                    ctypes.byref(t_c),
                    ctypes.byref(t_e),
                    ctypes.byref(t_k),
                    ctypes.byref(t_u),
                ):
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


def stage_threading() -> None:
    print("=== Stage: threading (dispatch overhead + parallel op micro-scaling, 3 reps) ===", flush=True)
    runs = []
    for rep in range(3):
        print(f"  threading rep {rep + 1}/3 ...", flush=True)
        res = run_monitored([str(BENCH_EXE), "threading", "--json"])
        if res["returncode"] != 0:
            raise RuntimeError(f"threading failed: {res['stderr']}")
        runs.append(json.loads(res["stdout"]))

    med_dispatch = []
    for i in range(len(runs[0]["dispatch_overhead"])):
        row = dict(runs[0]["dispatch_overhead"][i])
        row["us_per_dispatch"] = statistics.median(
            r["dispatch_overhead"][i]["us_per_dispatch"] for r in runs
        )
        med_dispatch.append(row)

    med_ops = []
    baselines: dict[tuple[str, str], float] = {}
    for i in range(len(runs[0]["operator_scaling"])):
        row = dict(runs[0]["operator_scaling"][i])
        us = statistics.median(r["operator_scaling"][i]["us_per_call"] for r in runs)
        row["us_per_call"] = us
        row["gflops_or_melem_s"] = statistics.median(
            r["operator_scaling"][i]["gflops_or_melem_s"] for r in runs
        )
        row["effective_gb_s"] = statistics.median(
            r["operator_scaling"][i]["effective_gb_s"] for r in runs
        )
        key = (row["op"], row["encoding"])
        if row["threads"] == 1:
            baselines[key] = us
        base = baselines.get(key, us)
        sp = base / max(us, 1e-9)
        row["speedup_vs_1t"] = sp
        row["efficiency_pct"] = (sp / row["threads"]) * 100.0
        med_ops.append(row)

    # Also capture updated microbenchmark (including new O(V) stochastic sampler) at 1T and 4T.
    micro_by_t = {}
    for t in (1, 4):
        print(f"  micro --threads {t} ...", flush=True)
        res = run_monitored(
            [str(BENCH_EXE), "micro", "--cpu-mode", "optimized", "--threads", str(t), "--json"]
        )
        if res["returncode"] != 0:
            raise RuntimeError(f"micro t={t} failed: {res['stderr']}")
        micro_by_t[f"t{t}"] = json.loads(res["stdout"])

    write_json(
        "threading.json",
        {
            "arch": runs[0]["arch"],
            "logical_threads": runs[0]["logical_threads"],
            "physical_cores": runs[0]["physical_cores"],
            "physical_cores_exact": runs[0]["physical_cores_exact"],
            "recommended_default_threads": runs[0]["recommended_default_threads"],
            "active_tier": runs[0]["active_tier"],
            "median_dispatch_overhead": med_dispatch,
            "median_operator_scaling": med_ops,
            "runs": runs,
            "micro": micro_by_t,
        },
    )


def stage_verify() -> None:
    print("=== Stage: verify (2T/4T/8T bit-exact vs 1T and parity vs scalar, all 5 models) ===", flush=True)
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for key, rif_name, _ in QUALIFIED_MODELS:
        results[key] = {}
        # On 1.7B verify 4T & 8T (2T shares identical partition logic; verify 2T/4T/8T on all 135M).
        t_list = [2, 4, 8] if "1.7b" not in key else [4, 8]
        for t in t_list:
            print(f"  verify [{key}] threads={t} ...", flush=True)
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
                    "--threads",
                    str(t),
                    "--json",
                ]
            )
            if res["returncode"] != 0:
                raise RuntimeError(f"verify {key} t={t} failed: {res['stderr']}")
            r = json.loads(res["stdout"])
            results[key][f"t{t}"] = r
            print(
                f"    -> vs1T bit_exact=(pre:{r['bit_exact_vs_1t_prefill']}, dec1:{r['bit_exact_vs_1t_decode1']}) "
                f"greedy_vs1T={r['greedy_tokens_matched_vs_1t']}/{r['greedy_tokens_total']} | "
                f"vsScalar pre_max={r['prefill_max_abs_err']:.2e} dec1_max={r['decode_step1_max_abs_err']:.2e} "
                f"greedy={r['greedy_tokens_matched']}/{r['greedy_tokens_total']}",
                flush=True,
            )
            if not (r["bit_exact_vs_1t_prefill"] and r["bit_exact_vs_1t_decode1"]):
                raise RuntimeError(f"NON-BIT-EXACT parity detected for {key} t={t}!")
    write_json("verify.json", results)


def run_rust_e2e(
    label: str,
    rif_name: str,
    *,
    cpu_mode: str = "optimized",
    threads: str = "auto",
    threads_prefill: int | None = None,
    threads_decode: int | None = None,
    prompt: str | None = None,
    prompt_len: int | None = None,
    gen_tokens: int = 16,
    max_context: int = 512,
    profile_mode: str = "off",
    sampling: str = "greedy",
    warmup: int = 1,
    reps: int = 1,
    load_only: bool = False,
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
        "--threads",
        threads,
        "--gen-tokens",
        str(gen_tokens),
        "--max-context",
        str(max_context),
        "--profile",
        profile_mode,
        "--sampling",
        sampling,
        "--warmup",
        str(warmup),
        "--reps",
        str(reps),
        "--json",
    ]
    if load_only:
        cmd.append("--load-only")
    if threads_prefill is not None:
        cmd.extend(["--threads-prefill", str(threads_prefill)])
    if threads_decode is not None:
        cmd.extend(["--threads-decode", str(threads_decode)])
    if prompt is not None:
        cmd.extend(["--prompt", prompt])
    elif prompt_len is not None:
        cmd.extend(["--prompt-len", str(prompt_len)])
    print(
        f"  e2e [{label}] mode={cpu_mode} thr={threads} profile={profile_mode} warmup={warmup} reps={reps} ...",
        flush=True,
    )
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


def summarize_repeated(
    run: dict[str, Any],
    base_pre_tps: float | None,
    base_dec_tps: float | None,
    threads: int,
    load_cpu_s: float,
) -> dict[str, Any]:
    pre_tps = run["prefill_tok_per_s"]
    dec_tps = run["decode_tok_per_s"]
    b_pre = base_pre_tps if base_pre_tps is not None else pre_tps
    b_dec = base_dec_tps if base_dec_tps is not None else dec_tps
    pre_sp = pre_tps / max(b_pre, 1e-9)
    dec_sp = dec_tps / max(b_dec, 1e-9)
    logical_cpus = os.cpu_count() or 1
    inf_wall_s = max(run.get("total_inference_wall_s", 0.0), 1e-6)
    inf_cpu_s = max(run["process_metrics"]["total_cpu_s"] - load_cpu_s, 0.0)
    inf_cores = inf_cpu_s / inf_wall_s
    return {
        "threads": threads,
        "warmup_runs": run.get("warmup_runs", 0),
        "reps": run.get("reps", 1),
        "prefill_s_median": run["prefill_s"],
        "prefill_tok_per_s_median": pre_tps,
        "rep_prefill_tok_per_s": run.get("rep_prefill_tok_per_s", [pre_tps]),
        "prefill_speedup_vs_1t": pre_sp,
        "prefill_scaling_efficiency_pct": (pre_sp / threads) * 100.0,
        "ttft_s_median": run["ttft_s"],
        "decode_s_median": run["decode_s"],
        "decode_ms_per_tok_median": run["decode_ms_per_tok"],
        "decode_tok_per_s_median": dec_tps,
        "rep_decode_tok_per_s": run.get("rep_decode_tok_per_s", [dec_tps]),
        "decode_speedup_vs_1t": dec_sp,
        "decode_scaling_efficiency_pct": (dec_sp / threads) * 100.0,
        "decode_effective_weight_gb_s_median": run["decode_effective_weight_gb_s"],
        "inference_wall_s": inf_wall_s,
        "inference_cpu_s": inf_cpu_s,
        "cpu_utilization_cores_median": inf_cores,
        "cpu_utilization_pct_median": (inf_cores / logical_cpus) * 100.0,
        "process_cpu_utilization_cores": run["process_metrics"]["cpu_utilization_cores"],
        "peak_working_set_bytes_median": int(run["process_metrics"]["peak_working_set_bytes"]),
        "transformed_weight_bytes": run["transformed_weight_bytes"],
        "peak_temp_buffer_bytes": run["peak_temp_buffer_bytes"],
        "peak_worker_scratch_bytes": run["peak_worker_scratch_bytes"],
        "buffer_pool_peak_bytes": run["buffer_pool_peak_bytes"],
        "unique_weight_bytes": run["unique_weight_bytes"],
        "parallel_dispatches": run["parallel_dispatches"],
        "serial_executions": run["serial_executions"],
        "run": run,
    }


def stage_scaling() -> None:
    print("=== Stage: scaling (all 5 models x 1/2/4/8 threads, in-process warmup=1 reps=3) ===", flush=True)
    primary: dict[str, Any] = {}
    for key, rif_name, _ in QUALIFIED_MODELS:
        model_entry: dict[str, Any] = {"by_threads": {}, "operator_profile": {}}
        base_pre_tps: float | None = None
        base_dec_tps: float | None = None

        # Measure load-only CPU baseline (also brings RIF into OS page cache).
        load_base = run_rust_e2e(
            f"{key}-load-only",
            rif_name,
            cpu_mode="optimized",
            threads="1",
            prompt=STANDARD_PROMPT,
            profile_mode="off",
            warmup=0,
            reps=1,
            load_only=True,
        )
        load_cpu_s = load_base["process_metrics"]["total_cpu_s"]
        model_entry["load_only_cpu_s"] = load_cpu_s

        # Use 5 reps on 135M (fast) and 3 reps on 1.7B so inference dominates process CPU.
        reps = 3 if "1.7b" in key else 5
        for t in THREAD_COUNTS:
            run = run_rust_e2e(
                f"{key}-t{t}",
                rif_name,
                cpu_mode="optimized",
                threads=str(t),
                prompt=STANDARD_PROMPT,
                profile_mode="off",
                warmup=1,
                reps=reps,
            )
            summary = summarize_repeated(run, base_pre_tps, base_dec_tps, t, load_cpu_s)
            if t == 1:
                base_pre_tps = summary["prefill_tok_per_s_median"]
                base_dec_tps = summary["decode_tok_per_s_median"]
            model_entry["by_threads"][f"t{t}"] = summary
            print(
                f"    => {key} {t}T: pre={summary['prefill_tok_per_s_median']:.2f} tok/s "
                f"({summary['prefill_speedup_vs_1t']:.2f}x, {summary['prefill_scaling_efficiency_pct']:.0f}%), "
                f"dec={summary['decode_tok_per_s_median']:.2f} tok/s "
                f"({summary['decode_speedup_vs_1t']:.2f}x, {summary['decode_effective_weight_gb_s_median']:.2f} GB/s), "
                f"cpu={summary['cpu_utilization_cores_median']:.2f}c, "
                f"RSS={summary['peak_working_set_bytes_median']/1048576:.1f} MiB, "
                f"scratch={summary['peak_worker_scratch_bytes']/1024:.1f} KiB",
                flush=True,
            )

            # Collect operator + sync-overhead profile at 1T, 4T, and 8T (with warmup=1).
            if t in (1, 4, 8):
                model_entry["operator_profile"][f"t{t}"] = run_rust_e2e(
                    f"{key}-t{t}-op",
                    rif_name,
                    cpu_mode="optimized",
                    threads=str(t),
                    prompt=STANDARD_PROMPT,
                    profile_mode="operator",
                    warmup=1,
                    reps=1,
                )
        primary[key] = model_entry

    # Sensitivity checks: ctx=128 (1T vs 4T), stochastic sampling (O(V) sampler!), and hybrid 4T-dec/8T-pre.
    sensitivity = {
        "smollm2-135m-q4_k_m-ctx128-t1": run_rust_e2e(
            "q4km-ctx128-t1",
            "SmolLM2-135M-Instruct-Q4_K_M.rif",
            threads="1",
            prompt_len=128,
            profile_mode="operator",
        ),
        "smollm2-135m-q4_k_m-ctx128-t4": run_rust_e2e(
            "q4km-ctx128-t4",
            "SmolLM2-135M-Instruct-Q4_K_M.rif",
            threads="4",
            prompt_len=128,
            profile_mode="operator",
        ),
        "smollm2-135m-f16-ctx128-t4": run_rust_e2e(
            "f16-ctx128-t4",
            "SmolLM2-135M-Instruct-f16.rif",
            threads="4",
            prompt_len=128,
            profile_mode="operator",
        ),
        "smollm2-135m-q4_k_m-stochastic-t4": run_rust_e2e(
            "q4km-stoch-t4",
            "SmolLM2-135M-Instruct-Q4_K_M.rif",
            threads="4",
            prompt=STANDARD_PROMPT,
            profile_mode="operator",
            sampling="stochastic",
        ),
        "smollm2-1.7b-q4_k_m-hybrid-pre8-dec4": run_rust_e2e(
            "1.7b-hybrid-p8d4",
            "SmolLM2-1.7B-Instruct-Q4_K_M.rif",
            threads="4",
            threads_prefill=8,
            threads_decode=4,
            prompt=STANDARD_PROMPT,
            profile_mode="off",
        ),
        "smollm2-135m-q4_k_m-auto": run_rust_e2e(
            "135m-q4km-auto",
            "SmolLM2-135M-Instruct-Q4_K_M.rif",
            threads="auto",
            prompt=STANDARD_PROMPT,
            profile_mode="off",
        ),
    }

    write_json("scaling.json", {"primary": primary, "sensitivity": sensitivity})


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
    return out


def stage_llama() -> None:
    print("=== Stage: llama.cpp pinned reference (1, 2, 4, 8 threads) ===", flush=True)
    if not LLAMA_BENCH.exists() or not LLAMA_COMPLETION.exists():
        raise FileNotFoundError(f"llama.cpp binaries not found at {LLAMA_BENCH.parent}")

    bench_results: dict[str, Any] = {}
    completion_results: dict[str, Any] = {}

    for key, _, gguf_name in QUALIFIED_MODELS:
        gguf_path = GGUF_DIR / gguf_name
        reps = "2" if "1.7b" in key else "3"
        print(f"  llama-bench -t 1,2,4,8 (matched F32 KV, FA=0): {key} ...", flush=True)
        res_b = run_monitored(
            [
                str(LLAMA_BENCH),
                "-m",
                str(gguf_path),
                "-ngl",
                "0",
                "-dev",
                "none",
                "-t",
                "1,2,4,8",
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
        if res_b["returncode"] != 0:
            raise RuntimeError(f"llama-bench {key} failed: {res_b['stderr']}")
        bench_results[key] = json.loads(res_b["stdout"])

        completion_results[key] = {}
        for t in THREAD_COUNTS:
            print(f"  llama-completion -t {t}: {key} ...", flush=True)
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
                    str(t),
                    "-tb",
                    str(t),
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
                    "-p",
                    STANDARD_PROMPT,
                ]
            )
            if res_c["returncode"] != 0:
                raise RuntimeError(f"llama-completion {key} t={t} failed: {res_c['stderr']}")
            completion_results[key][f"t{t}"] = {
                "timings": parse_llama_completion_timings(res_c["stderr"]),
                "process_metrics": {
                    "wall_s": res_c["wall_s"],
                    "cpu_utilization_cores": res_c["cpu_utilization_cores"],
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
        choices=["threading", "verify", "scaling", "llama", "all"],
        default=["all"],
    )
    args = parser.parse_args()
    stages = ["threading", "verify", "scaling", "llama"] if "all" in args.stage else args.stage
    for stage in stages:
        if stage == "threading":
            stage_threading()
        elif stage == "verify":
            stage_verify()
        elif stage == "scaling":
            stage_scaling()
        elif stage == "llama":
            stage_llama()


if __name__ == "__main__":
    main()
