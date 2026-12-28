"""Reproducible Runtime Milestone 5D CPU qualification runner.

Runs clean Runtime 5C baseline capture (from archived `bench_cpu_profile_5c.exe`)
as well as Runtime 5D operator microbenchmarks, attention & KV-cache A/B
comparisons, grouped-projection A/B comparisons, context-length & decode scaling,
thread scaling, numerical correctness verification, end-to-end qualification, and
pinned upstream `llama.cpp` reference comparisons.

Usage:
  python validation/runtime-5d/run_benchmarks.py --stage baseline
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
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
BENCH_5C_EXE = REPO_ROOT / "target" / "bench-5c" / "bench_cpu_profile_5c.exe"
BENCH_5D_EXE = REPO_ROOT / "target" / "rif-msvc" / "release" / "examples" / "bench_cpu_profile.exe"
LLAMA_BENCH = Path(r"D:\llama.cpp\bin\llama-bench.exe")
LLAMA_COMPLETION = Path(r"D:\llama.cpp\bin\llama-completion.exe")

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


def run_e2e_exe(
    exe: Path,
    label: str,
    rif_name: str,
    *,
    cpu_mode: str = "optimized",
    threads: str = "4",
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
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(exe),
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
    if threads_prefill is not None:
        cmd.extend(["--threads-prefill", str(threads_prefill)])
    if threads_decode is not None:
        cmd.extend(["--threads-decode", str(threads_decode)])
    if prompt is not None:
        cmd.extend(["--prompt", prompt])
    elif prompt_len is not None:
        cmd.extend(["--prompt-len", str(prompt_len)])
    if extra_args:
        cmd.extend(extra_args)
    print(
        f"  [{label}] thr={threads} profile={profile_mode} warmup={warmup} reps={reps} ...",
        flush=True,
    )
    res = run_monitored(cmd)
    if res["returncode"] != 0:
        raise RuntimeError(f"{label} failed: {res['stderr']}")
    parsed = json.loads(res["stdout"])
    parsed["process_metrics"] = {
        "wall_s": res["wall_s"],
        "user_cpu_s": res["user_cpu_s"],
        "kernel_cpu_s": res["kernel_cpu_s"],
        "total_cpu_s": res["total_cpu_s"],
        "cpu_utilization_cores": res["cpu_utilization_cores"],
        "peak_working_set_bytes": res["peak_working_set_bytes"],
        "peak_pagefile_bytes": res["peak_pagefile_bytes"],
    }
    return parsed


def stage_baseline() -> None:
    print("=== Stage: baseline (clean Runtime 5C audit before 5D changes) ===", flush=True)
    if not BENCH_5C_EXE.exists():
        raise FileNotFoundError(f"Clean 5C binary not found at {BENCH_5C_EXE}")

    hw_res = run_monitored([str(BENCH_5C_EXE), "hardware", "--json"])
    if hw_res["returncode"] != 0:
        raise RuntimeError(hw_res["stderr"])
    hardware = json.loads(hw_res["stdout"])

    micro_1t_res = run_monitored(
        [str(BENCH_5C_EXE), "micro", "--cpu-mode", "optimized", "--threads", "1", "--json"]
    )
    micro_4t_res = run_monitored(
        [str(BENCH_5C_EXE), "micro", "--cpu-mode", "optimized", "--threads", "4", "--json"]
    )
    micro = {
        "t1": json.loads(micro_1t_res["stdout"]),
        "t4": json.loads(micro_4t_res["stdout"]),
    }

    models_out: dict[str, Any] = {}
    for key, rif_name, _ in QUALIFIED_MODELS:
        reps = 3 if "1.7b" in key else 5
        entry: dict[str, Any] = {"by_threads": {}, "operator_profile": {}}
        for t in (1, 4, 8):
            r = run_e2e_exe(
                BENCH_5C_EXE,
                f"5c-{key}-t{t}",
                rif_name,
                threads=str(t),
                prompt=STANDARD_PROMPT,
                gen_tokens=16,
                max_context=512,
                profile_mode="off",
                warmup=1,
                reps=reps,
            )
            pre_vals = r.get("rep_prefill_tok_per_s", [r["prefill_tok_per_s"]])
            dec_vals = r.get("rep_decode_tok_per_s", [r["decode_tok_per_s"]])
            entry["by_threads"][f"t{t}"] = {
                "threads": t,
                "reps": reps,
                "prefill_tok_per_s_median": r["prefill_tok_per_s"],
                "prefill_tok_per_s_min": min(pre_vals),
                "prefill_tok_per_s_max": max(pre_vals),
                "decode_tok_per_s_median": r["decode_tok_per_s"],
                "decode_tok_per_s_min": min(dec_vals),
                "decode_tok_per_s_max": max(dec_vals),
                "ttft_ms_median": r["ttft_s"] * 1000.0,
                "decode_ms_per_tok_median": r["decode_ms_per_tok"],
                "decode_effective_weight_gb_s": r["decode_effective_weight_gb_s"],
                "peak_rss_mib": r["process_metrics"]["peak_working_set_bytes"] / (1024.0 * 1024.0),
                "kv_utilized_bytes": r["kv_utilized_bytes"],
                "kv_allocated_bytes": r["kv_allocated_bytes"],
                "peak_worker_scratch_bytes": r["peak_worker_scratch_bytes"],
                "buffer_pool_peak_bytes": r["buffer_pool_peak_bytes"],
                "parallel_dispatches": r["parallel_dispatches"],
                "serial_executions": r["serial_executions"],
                "raw": r,
            }
            print(
                f"    => 5C {key} {t}T: pre={r['prefill_tok_per_s']:.2f} tok/s "
                f"dec={r['decode_tok_per_s']:.2f} tok/s RSS={r['process_metrics']['peak_working_set_bytes']/1048576:.2f} MiB",
                flush=True,
            )
        entry["operator_profile"]["t4"] = run_e2e_exe(
            BENCH_5C_EXE,
            f"5c-{key}-t4-op",
            rif_name,
            threads="4",
            prompt=STANDARD_PROMPT,
            gen_tokens=16,
            max_context=512,
            profile_mode="operator",
            warmup=1,
            reps=1,
        )
        models_out[key] = entry

    context_profiles: dict[str, Any] = {}
    for ctx_len in (32, 128, 256, 512, 1024):
        max_ctx = max(512, ctx_len + 32)
        context_profiles[f"ctx{ctx_len}"] = run_e2e_exe(
            BENCH_5C_EXE,
            f"5c-135m-q4km-ctx{ctx_len}-t4-op",
            "SmolLM2-135M-Instruct-Q4_K_M.rif",
            threads="4",
            prompt_len=ctx_len,
            gen_tokens=16,
            max_context=max_ctx,
            profile_mode="operator",
            warmup=1,
            reps=1,
        )

    write_json(
        "baseline.json",
        {
            "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_commit": "8b6bd68",
            "platform": platform.platform(),
            "hardware": hardware,
            "micro": micro,
            "models": models_out,
            "context_profiles_135m_q4_k_m_t4": context_profiles,
        },
    )


def stage_micro() -> None:
    print("=== Stage: micro (elementwise, attention A/B, kv_cache, grouped_projections) ===", flush=True)
    if not BENCH_5D_EXE.exists():
        raise FileNotFoundError(f"5D binary not found at {BENCH_5D_EXE}")

    # 1. Elementwise microbenchmarks + SiLU numerical audit
    print("  running bench-elementwise ...", flush=True)
    res_ew = run_monitored([str(BENCH_5D_EXE), "bench-elementwise", "--json"])
    if res_ew["returncode"] != 0:
        raise RuntimeError(res_ew["stderr"])
    write_json("elementwise.json", json.loads(res_ew["stdout"]))

    # 2. KV cache append & growth microbenchmark
    print("  running bench-kvcache ...", flush=True)
    res_kv = run_monitored([str(BENCH_5D_EXE), "bench-kvcache", "--json"])
    if res_kv["returncode"] != 0:
        raise RuntimeError(res_kv["stderr"])
    write_json("kv_cache.json", json.loads(res_kv["stdout"]))

    # 3. Attention microbenchmark + real-model Attention A/B (Workload F)
    print("  running bench-attention ...", flush=True)
    res_att = run_monitored([str(BENCH_5D_EXE), "bench-attention", "--json"])
    if res_att["returncode"] != 0:
        raise RuntimeError(res_att["stderr"])
    att_micro = json.loads(res_att["stdout"])

    print("  running real-model Attention A/B on SmolLM2-135M Q4_K_M (4T) ...", flush=True)
    ab_variants = [
        ("token_scalar_5c_attn", ["--kv-layout", "token-major", "--attn-algo", "scalar"]),
        ("token_simd", ["--kv-layout", "token-major", "--attn-algo", "simd"]),
        ("head_simd", ["--kv-layout", "head-major", "--attn-algo", "simd"]),
        ("head_tiled_16", ["--kv-layout", "head-major", "--attn-algo", "tiled", "--attn-tile", "16"]),
        ("head_tiled_32", ["--kv-layout", "head-major", "--attn-algo", "tiled", "--attn-tile", "32"]),
        ("head_tiled_64", ["--kv-layout", "head-major", "--attn-algo", "tiled", "--attn-tile", "64"]),
        ("head_tiled_128", ["--kv-layout", "head-major", "--attn-algo", "tiled", "--attn-tile", "128"]),
        ("head_auto", ["--kv-layout", "head-major", "--attn-algo", "auto", "--attn-tile", "32"]),
    ]
    real_ab: dict[str, Any] = {}
    for ctx_label, p_kw, max_c, reps in [
        ("ctx34", {"prompt": STANDARD_PROMPT}, 512, 5),
        ("ctx512", {"prompt_len": 512}, 576, 3),
    ]:
        real_ab[ctx_label] = {}
        for vname, flags in ab_variants:
            r = run_e2e_exe(
                BENCH_5D_EXE,
                f"attn-ab-{ctx_label}-{vname}",
                "SmolLM2-135M-Instruct-Q4_K_M.rif",
                threads="4",
                gen_tokens=16,
                max_context=max_c,
                profile_mode="off",
                warmup=1,
                reps=reps,
                extra_args=flags,
                **p_kw,
            )
            r_op = run_e2e_exe(
                BENCH_5D_EXE,
                f"attn-ab-{ctx_label}-{vname}-op",
                "SmolLM2-135M-Instruct-Q4_K_M.rif",
                threads="4",
                gen_tokens=16,
                max_context=max_c,
                profile_mode="operator",
                warmup=1,
                reps=1,
                extra_args=flags,
                **p_kw,
            )
            real_ab[ctx_label][vname] = {
                "prefill_tok_per_s": r["prefill_tok_per_s"],
                "decode_tok_per_s": r["decode_tok_per_s"],
                "ttft_ms": r["ttft_s"] * 1000.0,
                "decode_ms_per_tok": r["decode_ms_per_tok"],
                "peak_attention_scratch_bytes": r["peak_attention_scratch_bytes"],
                "peak_rss_mib": r["process_metrics"]["peak_working_set_bytes"] / 1048576.0,
                "unprofiled": r,
                "operator_profile": r_op,
            }
    write_json(
        "attention.json",
        {
            "micro": att_micro,
            "real_model_ab_135m_q4_k_m_4t": real_ab,
        },
    )

    # 4. Grouped projections micro + real-model A/B (Workload E)
    print("  running bench-grouped ...", flush=True)
    res_grp = run_monitored([str(BENCH_5D_EXE), "bench-grouped", "--json"])
    if res_grp["returncode"] != 0:
        raise RuntimeError(res_grp["stderr"])
    grp_micro = json.loads(res_grp["stdout"])

    print("  running real-model Grouped vs Independent A/B (4T, all 5 models) ...", flush=True)
    grp_real: dict[str, Any] = {}
    for key, rif_name, _ in QUALIFIED_MODELS:
        reps = 3 if "1.7b" in key else 5
        grp_real[key] = {}
        for mode_label, flag in [("independent", "off"), ("grouped", "on")]:
            r = run_e2e_exe(
                BENCH_5D_EXE,
                f"grp-ab-{key}-{mode_label}",
                rif_name,
                threads="4",
                prompt=STANDARD_PROMPT,
                gen_tokens=16,
                max_context=512,
                profile_mode="off",
                warmup=1,
                reps=reps,
                extra_args=["--grouped-proj", flag],
            )
            r_op = run_e2e_exe(
                BENCH_5D_EXE,
                f"grp-ab-{key}-{mode_label}-op",
                rif_name,
                threads="4",
                prompt=STANDARD_PROMPT,
                gen_tokens=16,
                max_context=512,
                profile_mode="operator",
                warmup=1,
                reps=1,
                extra_args=["--grouped-proj", flag],
            )
            grp_real[key][mode_label] = {
                "prefill_tok_per_s": r["prefill_tok_per_s"],
                "decode_tok_per_s": r["decode_tok_per_s"],
                "prefill_dispatches_per_run": r["prefill_dispatches_per_run"],
                "decode_dispatches_per_run": r["decode_dispatches_per_run"],
                "prefill_sync_overhead_ms": r_op["prefill_sync_overhead_ms"],
                "decode_sync_overhead_ms": r_op["decode_sync_overhead_ms"],
                "unprofiled": r,
                "operator_profile": r_op,
            }
    write_json(
        "grouped_projections.json",
        {
            "micro": grp_micro,
            "real_model_ab_4t": grp_real,
        },
    )


def stage_correctness() -> None:
    print("=== Stage: correctness (real-model verify across all 5 models & attention algos) ===", flush=True)
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    by_model: dict[str, Any] = {}
    for key, rif_name, _ in QUALIFIED_MODELS:
        by_model[key] = {}
        t_list = [2, 4, 8] if "1.7b" not in key else [4, 8]
        for t in t_list:
            print(f"  verify [{key}] threads={t} algo=auto ...", flush=True)
            res = run_monitored(
                [
                    str(BENCH_5D_EXE),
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
            by_model[key][f"t{t}"] = r
            print(
                f"    -> vs1T exact=(pre:{r['bit_exact_vs_1t_prefill']}, dec1:{r['bit_exact_vs_1t_decode1']}) "
                f"| vsScalar pre_max={r['prefill_max_abs_err']:.2e} dec1_max={r['decode_step1_max_abs_err']:.2e} "
                f"greedy={r['greedy_tokens_matched']}/{r['greedy_tokens_total']}",
                flush=True,
            )
            if not (r["bit_exact_vs_1t_prefill"] and r["bit_exact_vs_1t_decode1"]):
                raise RuntimeError(f"NON-BIT-EXACT parity detected for {key} t={t}!")

    # Verify SimdStandard vs SimdTiled (tile=64) vs Auto at prompt_len=128 on SmolLM2-135M Q4_K_M & F16!
    attn_algo_verify: dict[str, Any] = {}
    for key, rif_name in [
        ("smollm2-135m-f16", "SmolLM2-135M-Instruct-f16.rif"),
        ("smollm2-135m-q4_k_m", "SmolLM2-135M-Instruct-Q4_K_M.rif"),
    ]:
        attn_algo_verify[key] = {}
        for algo in ("auto", "simd", "tiled"):
            print(f"  verify [{key}] prompt_len=128 algo={algo} threads=4 ...", flush=True)
            res = run_monitored(
                [
                    str(BENCH_5D_EXE),
                    "verify",
                    "--model",
                    str(RIF_DIR / rif_name),
                    "--snapshot-dir",
                    str(SNAP_DIR),
                    "--prompt-len",
                    "128",
                    "--gen-tokens",
                    "16",
                    "--max-context",
                    "256",
                    "--threads",
                    "4",
                    "--attn-algo",
                    algo,
                    "--attn-tile",
                    "32",
                    "--json",
                ]
            )
            if res["returncode"] != 0:
                raise RuntimeError(f"verify {key} algo={algo} failed: {res['stderr']}")
            r = json.loads(res["stdout"])
            attn_algo_verify[key][algo] = r
            if not (r["bit_exact_vs_1t_prefill"] and r["bit_exact_vs_1t_decode1"]):
                raise RuntimeError(f"NON-BIT-EXACT parity for {key} algo={algo}!")

    write_json(
        "correctness.json",
        {
            "workload_a_by_model": by_model,
            "ctx128_attention_algorithms": attn_algo_verify,
        },
    )


def summarize_e2e(r: dict[str, Any]) -> dict[str, Any]:
    pre_vals = r.get("rep_prefill_tok_per_s", [r["prefill_tok_per_s"]])
    dec_vals = r.get("rep_decode_tok_per_s", [r["decode_tok_per_s"]])
    return {
        "prefill_tok_per_s_median": r["prefill_tok_per_s"],
        "prefill_tok_per_s_min": min(pre_vals),
        "prefill_tok_per_s_max": max(pre_vals),
        "decode_tok_per_s_median": r["decode_tok_per_s"],
        "decode_tok_per_s_min": min(dec_vals),
        "decode_tok_per_s_max": max(dec_vals),
        "ttft_ms_median": r["ttft_s"] * 1000.0,
        "decode_ms_per_tok_median": r["decode_ms_per_tok"],
        "decode_effective_weight_gb_s": r["decode_effective_weight_gb_s"],
        "peak_rss_mib": r["process_metrics"]["peak_working_set_bytes"] / 1048576.0,
        "kv_utilized_bytes": r["kv_utilized_bytes"],
        "kv_allocated_bytes": r["kv_allocated_bytes"],
        "peak_worker_scratch_bytes": r["peak_worker_scratch_bytes"],
        "peak_attention_scratch_bytes": r.get("peak_attention_scratch_bytes", 0),
        "rope_table_bytes": r.get("rope_table_bytes", 0),
        "buffer_pool_peak_bytes": r["buffer_pool_peak_bytes"],
        "buffer_pool_reuse_hits": r.get("buffer_pool_reuse_hits", 0),
        "buffer_pool_alloc_misses": r.get("buffer_pool_alloc_misses", 0),
        "prefill_dispatches_per_run": r.get("prefill_dispatches_per_run", 0),
        "decode_dispatches_per_run": r.get("decode_dispatches_per_run", 0),
        "raw": r,
    }


def stage_e2e() -> None:
    print("=== Stage: e2e (interleaved same-session 5C vs 5D Workload A across all 5 models) ===", flush=True)
    models_out: dict[str, Any] = {}
    for key, rif_name, _ in QUALIFIED_MODELS:
        reps = 3 if "1.7b" in key else 5
        entry: dict[str, Any] = {"interleaved_5c_vs_5d": {}, "t1_5d": None, "operator_profile_5d_t4": None}
        # Interleave 5C and 5D immediately back-to-back per (model, threads) to minimize thermal drift.
        for t in (4, 8):
            r_5c = run_e2e_exe(
                BENCH_5C_EXE,
                f"interleaved-5c-{key}-t{t}",
                rif_name,
                threads=str(t),
                prompt=STANDARD_PROMPT,
                gen_tokens=16,
                max_context=512,
                profile_mode="off",
                warmup=1,
                reps=reps,
            )
            r_5d = run_e2e_exe(
                BENCH_5D_EXE,
                f"interleaved-5d-{key}-t{t}",
                rif_name,
                threads=str(t),
                prompt=STANDARD_PROMPT,
                gen_tokens=16,
                max_context=512,
                profile_mode="off",
                warmup=1,
                reps=reps,
            )
            pre_gain_pct = ((r_5d["prefill_tok_per_s"] / r_5c["prefill_tok_per_s"]) - 1.0) * 100.0
            dec_gain_pct = ((r_5d["decode_tok_per_s"] / r_5c["decode_tok_per_s"]) - 1.0) * 100.0
            print(
                f"    => {key} {t}T: pre {r_5c['prefill_tok_per_s']:.2f} -> {r_5d['prefill_tok_per_s']:.2f} ({pre_gain_pct:+.1f}%) | "
                f"dec {r_5c['decode_tok_per_s']:.2f} -> {r_5d['decode_tok_per_s']:.2f} ({dec_gain_pct:+.1f}%)",
                flush=True,
            )
            entry["interleaved_5c_vs_5d"][f"t{t}"] = {
                "runtime_5c": summarize_e2e(r_5c),
                "runtime_5d": summarize_e2e(r_5d),
                "prefill_speedup_pct": pre_gain_pct,
                "decode_speedup_pct": dec_gain_pct,
            }

        r_1t = run_e2e_exe(
            BENCH_5D_EXE,
            f"5d-{key}-t1",
            rif_name,
            threads="1",
            prompt=STANDARD_PROMPT,
            gen_tokens=16,
            max_context=512,
            profile_mode="off",
            warmup=1,
            reps=reps,
        )
        entry["t1_5d"] = summarize_e2e(r_1t)

        entry["operator_profile_5d_t4"] = run_e2e_exe(
            BENCH_5D_EXE,
            f"5d-{key}-t4-op",
            rif_name,
            threads="4",
            prompt=STANDARD_PROMPT,
            gen_tokens=16,
            max_context=512,
            profile_mode="operator",
            warmup=1,
            reps=1,
        )
        models_out[key] = entry

    # Profiling instrumentation overhead check on SmolLM2-135M Q4_K_M 4T
    print("  running profiler instrumentation overhead check ...", flush=True)
    res_ov = run_monitored(
        [
            str(BENCH_5D_EXE),
            "overhead",
            "--model",
            str(RIF_DIR / "SmolLM2-135M-Instruct-Q4_K_M.rif"),
            "--snapshot-dir",
            str(SNAP_DIR),
            "--prompt-len",
            "34",
            "--gen-tokens",
            "16",
            "--threads",
            "4",
            "--iters",
            "5",
            "--json",
        ]
    )
    overhead = json.loads(res_ov["stdout"]) if res_ov["returncode"] == 0 else None

    write_json(
        "e2e.json",
        {
            "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "platform": platform.platform(),
            "models": models_out,
            "profiler_overhead_135m_q4_k_m_4t": overhead,
        },
    )


def stage_context_scaling() -> None:
    print("=== Stage: context_scaling (Workload B & C: 32..4096 tokens, 5C vs 5D) ===", flush=True)
    # 1. SmolLM2-135M Q4_K_M 4T across 32, 128, 256, 512, 1024, 2048, 4096
    smol135_q4: dict[str, Any] = {}
    for ctx_len in (32, 128, 256, 512, 1024, 2048, 4096):
        max_ctx = max(512, ctx_len + 32)
        reps = 5 if ctx_len <= 256 else (3 if ctx_len <= 1024 else 1)
        warmup = 1 if ctx_len <= 2048 else 0

        r_5d = run_e2e_exe(
            BENCH_5D_EXE,
            f"ctx-5d-135m-{ctx_len}",
            "SmolLM2-135M-Instruct-Q4_K_M.rif",
            threads="4",
            prompt_len=ctx_len,
            gen_tokens=16,
            max_context=max_ctx,
            profile_mode="off",
            warmup=warmup,
            reps=reps,
        )
        r_5d_op = run_e2e_exe(
            BENCH_5D_EXE,
            f"ctx-5d-135m-{ctx_len}-op",
            "SmolLM2-135M-Instruct-Q4_K_M.rif",
            threads="4",
            prompt_len=ctx_len,
            gen_tokens=16,
            max_context=max_ctx,
            profile_mode="operator",
            warmup=0,
            reps=1,
        )
        # Also run clean 5C head-to-head up to ctx=2048 (4096 on 5C scalar attention takes ~1 min+ alone).
        r_5c = None
        if ctx_len <= 2048:
            r_5c = run_e2e_exe(
                BENCH_5C_EXE,
                f"ctx-5c-135m-{ctx_len}",
                "SmolLM2-135M-Instruct-Q4_K_M.rif",
                threads="4",
                prompt_len=ctx_len,
                gen_tokens=16,
                max_context=max_ctx,
                profile_mode="off",
                warmup=1 if ctx_len <= 512 else 0,
                reps=3 if ctx_len <= 512 else 1,
            )
        smol135_q4[f"ctx{ctx_len}"] = {
            "prompt_len": ctx_len,
            "max_context": max_ctx,
            "runtime_5d": summarize_e2e(r_5d),
            "runtime_5d_operator_profile": r_5d_op,
            "runtime_5c": summarize_e2e(r_5c) if r_5c else None,
        }
        c5_str = (
            f" (vs 5C pre={r_5c['prefill_tok_per_s']:.1f}, dec={r_5c['decode_tok_per_s']:.1f})"
            if r_5c
            else ""
        )
        print(
            f"    => 135M ctx={ctx_len}: 5D pre={r_5d['prefill_tok_per_s']:.2f} tok/s "
            f"dec={r_5d['decode_tok_per_s']:.2f} tok/s{c5_str}",
            flush=True,
        )

    # 2. SmolLM2-1.7B Q4_K_M 4T across 32, 128, 256, 512 (longer contexts omitted for laptop thermal/time budget)
    smol17b_q4: dict[str, Any] = {}
    for ctx_len in (32, 128, 256, 512):
        max_ctx = max(512, ctx_len + 32)
        reps = 3 if ctx_len <= 128 else 1
        r_5d = run_e2e_exe(
            BENCH_5D_EXE,
            f"ctx-5d-1.7b-{ctx_len}",
            "SmolLM2-1.7B-Instruct-Q4_K_M.rif",
            threads="4",
            prompt_len=ctx_len,
            gen_tokens=16,
            max_context=max_ctx,
            profile_mode="off",
            warmup=1 if ctx_len <= 128 else 0,
            reps=reps,
        )
        r_5d_op = run_e2e_exe(
            BENCH_5D_EXE,
            f"ctx-5d-1.7b-{ctx_len}-op",
            "SmolLM2-1.7B-Instruct-Q4_K_M.rif",
            threads="4",
            prompt_len=ctx_len,
            gen_tokens=16,
            max_context=max_ctx,
            profile_mode="operator",
            warmup=0,
            reps=1,
        )
        r_5c = run_e2e_exe(
            BENCH_5C_EXE,
            f"ctx-5c-1.7b-{ctx_len}",
            "SmolLM2-1.7B-Instruct-Q4_K_M.rif",
            threads="4",
            prompt_len=ctx_len,
            gen_tokens=16,
            max_context=max_ctx,
            profile_mode="off",
            warmup=0,
            reps=1,
        )
        smol17b_q4[f"ctx{ctx_len}"] = {
            "prompt_len": ctx_len,
            "max_context": max_ctx,
            "runtime_5d": summarize_e2e(r_5d),
            "runtime_5d_operator_profile": r_5d_op,
            "runtime_5c": summarize_e2e(r_5c),
        }
        print(
            f"    => 1.7B ctx={ctx_len}: 5D pre={r_5d['prefill_tok_per_s']:.2f} (5C {r_5c['prefill_tok_per_s']:.2f}), "
            f"dec={r_5d['decode_tok_per_s']:.2f} (5C {r_5c['decode_tok_per_s']:.2f})",
            flush=True,
        )

    write_json(
        "context_scaling.json",
        {
            "smollm2_135m_q4_k_m_4t": smol135_q4,
            "smollm2_1_7b_q4_k_m_4t": smol17b_q4,
            "omitted_combinations": [
                "SmolLM2-1.7B Q4_K_M ctx=1024/2048/4096 omitted on 4C/8 GiB host due to ~1-4 min per-run prefill wall time and RAM headroom with 32 KV heads FP32 cache (24L * 2 * 4096 * 32 * 64 * 4 = 1.50 GiB KV cache + 1.0 GiB weights on ~2 GiB free RAM).",
                "Runtime 5C scalar-attention baseline at ctx=4096 on 135M omitted because quadratic scalar attention exceeded ~60s per single run (5C is measured up to ctx=2048).",
            ],
        },
    )


def stage_thread_scaling() -> None:
    print("=== Stage: thread_scaling (Workload D: 1/2/4/8/auto + split prefill/decode) ===", flush=True)
    res_thr = run_monitored([str(BENCH_5D_EXE), "threading", "--json"])
    if res_thr["returncode"] != 0:
        raise RuntimeError(res_thr["stderr"])
    threading_micro = json.loads(res_thr["stdout"])

    models_out: dict[str, Any] = {}
    for key, rif_name, reps in [
        ("smollm2-135m-q4_k_m", "SmolLM2-135M-Instruct-Q4_K_M.rif", 5),
        ("smollm2-1.7b-q4_k_m", "SmolLM2-1.7B-Instruct-Q4_K_M.rif", 3),
    ]:
        entry: dict[str, Any] = {}
        for label, thr, pt, dt in [
            ("t1", "1", None, None),
            ("t2", "2", None, None),
            ("t4", "4", None, None),
            ("t8", "8", None, None),
            ("auto", "auto", None, None),
            ("split_p4_d8", "8", 4, 8),
            ("split_p8_d4", "8", 8, 4),
        ]:
            r = run_e2e_exe(
                BENCH_5D_EXE,
                f"thr-{key}-{label}",
                rif_name,
                threads=thr,
                threads_prefill=pt,
                threads_decode=dt,
                prompt=STANDARD_PROMPT,
                gen_tokens=16,
                max_context=512,
                profile_mode="off",
                warmup=1,
                reps=reps,
            )
            entry[label] = summarize_e2e(r)
            print(
                f"    => {key} {label}: pre={r['prefill_tok_per_s']:.2f} tok/s dec={r['decode_tok_per_s']:.2f} tok/s",
                flush=True,
            )
        models_out[key] = entry

    write_json(
        "thread_scaling.json",
        {
            "threading_micro": threading_micro,
            "models": models_out,
        },
    )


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
    print("=== Stage: llama.cpp pinned CPU reference (4T & 8T + 135M context scaling) ===", flush=True)
    if not LLAMA_BENCH.exists() or not LLAMA_COMPLETION.exists():
        raise FileNotFoundError(f"llama.cpp binaries not found at {LLAMA_BENCH.parent}")

    bench_results: dict[str, Any] = {}
    completion_results: dict[str, Any] = {}

    for key, _, gguf_name in QUALIFIED_MODELS:
        gguf_path = GGUF_DIR / gguf_name
        reps = "3" if "1.7b" in key else "5"
        print(f"  llama-bench -t 4,8 (matched F32 KV, FA=0): {key} ...", flush=True)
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
                "4,8",
                "-p",
                "34",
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
        for t in (4, 8):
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

    # Context scaling reference via llama-bench on SmolLM2-135M Q4_K_M at 4T (F32 KV, FA=0 & FA=1)
    print("  llama-bench context scaling (SmolLM2-135M Q4_K_M, 4T, p32..p2048) ...", flush=True)
    res_ctx = run_monitored(
        [
            str(LLAMA_BENCH),
            "-m",
            str(GGUF_DIR / "SmolLM2-135M-Instruct-Q4_K_M.gguf"),
            "-ngl",
            "0",
            "-dev",
            "none",
            "-t",
            "4",
            "-p",
            "32,128,256,512,1024,2048",
            "-n",
            "0",
            "-r",
            "3",
            "-fa",
            "0,1",
            "-ctk",
            "f32",
            "-ctv",
            "f32",
            "-o",
            "json",
        ]
    )
    if res_ctx["returncode"] != 0:
        raise RuntimeError(f"llama-bench ctx failed: {res_ctx['stderr']}")

    write_json(
        "llama_reference.json",
        {
            "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "llama_bench": bench_results,
            "llama_completion": completion_results,
            "llama_bench_context_scaling_135m_q4_k_m_4t": json.loads(res_ctx["stdout"]),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        nargs="+",
        choices=[
            "baseline",
            "micro",
            "correctness",
            "e2e",
            "context_scaling",
            "thread_scaling",
            "llama",
            "all_5d",
        ],
        default=["all_5d"],
    )
    args = parser.parse_args()
    stages = (
        ["micro", "correctness", "e2e", "context_scaling", "thread_scaling", "llama"]
        if "all_5d" in args.stage
        else args.stage
    )
    for stage in stages:
        if stage == "baseline":
            stage_baseline()
        elif stage == "micro":
            stage_micro()
        elif stage == "correctness":
            stage_correctness()
        elif stage == "e2e":
            stage_e2e()
        elif stage == "context_scaling":
            stage_context_scaling()
        elif stage == "thread_scaling":
            stage_thread_scaling()
        elif stage == "llama":
            stage_llama()


if __name__ == "__main__":
    main()
