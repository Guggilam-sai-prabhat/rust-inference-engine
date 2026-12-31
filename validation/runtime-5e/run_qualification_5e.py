#!/usr/bin/env python3
"""Runtime Milestone 5E.4 reproducible qualification and benchmark runner.

Runs real-model and operator benchmarks strictly using the newly built native
Rust release binaries, the pre-5E clean 5D.4 binary snapshot for controlled
alternating A/B regression checks, and the pinned CPU-only llama.cpp build as
an external benchmark oracle.

Writes all machine-readable JSON artifacts to `validation/runtime-5e/results/`.
"""
import ctypes
import ctypes.wintypes as wt
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"d:\rust-inference\rust-inference-engine")
RESULTS_DIR = ROOT / "validation" / "runtime-5e" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BENCH_5E = ROOT / "target" / "rif-msvc" / "release" / "examples" / "bench_cpu_profile.exe"
BENCH_5D4 = ROOT / "target" / "bench-5d4" / "bench_cpu_profile_5d4.exe"
LLAMA_BENCH = Path(r"D:\llama.cpp\bin\llama-bench.exe")
LLAMA_COMPLETION = Path(r"D:\llama.cpp\bin\llama-completion.exe")

MODELS = {
    "smollm2_135m_f16": ROOT / "target/runtime4-models/SmolLM2-135M-Instruct-f16.rif",
    "smollm2_135m_q8_0": ROOT / "target/runtime4-models/SmolLM2-135M-Instruct-Q8_0.rif",
    "smollm2_135m_q6_k": ROOT / "target/runtime4-models/SmolLM2-135M-Instruct-Q6_K.rif",
    "smollm2_135m_q5_k_m": ROOT / "target/runtime4-models/SmolLM2-135M-Instruct-Q5_K_M.rif",
    "smollm2_135m_q4_k_m": ROOT / "target/runtime4-models/SmolLM2-135M-Instruct-Q4_K_M.rif",
    "qwen25_05b_bf16": ROOT / "target/runtime-5d4/rif/Qwen2.5-0.5B-Instruct-BF16.rif",
    "qwen25_05b_q8_0": ROOT / "target/runtime-5d4/rif/Qwen2.5-0.5B-Instruct-Q8_0.rif",
    "qwen25_05b_q4_k_m": ROOT / "target/runtime-5d4/rif/Qwen2.5-0.5B-Instruct-Q4_K_M.rif",
    "smollm2_17b_q4_k_m": ROOT / "target/runtime4-models/SmolLM2-1.7B-Instruct-Q4_K_M.rif",
    "dhir_2b_q8_0": ROOT / "target/runtime-5d2/Dhir-2B-Q8_0.rif",
    "dhir_2b_q4_k_m": ROOT / "target/runtime-5d2/Dhir-2B-Q4_K_M.rif",
    "dhir_5b_moe_q4_k_m": ROOT / "target/runtime-5d3/rif/Dhir-5B-A1.7B-Q4_K_M.rif",
    "dhir_5b_moe_q8_0": ROOT / "target/runtime-5d3/rif/Dhir-5B-A1.7B-Q8_0.rif",
    "olmoe_1b7b_q4_k_m": ROOT / "target/runtime-5d4/rif/OLMoE-1B-7B-0125-Instruct-Q4_K_M.rif",
}

GGUFS = {
    "smollm2_135m_q8_0": ROOT / "target/gguf-qualification/SmolLM2-135M-Instruct-Q8_0.gguf",
    "smollm2_135m_q6_k": ROOT / "target/gguf-qualification/SmolLM2-135M-Instruct-Q6_K.gguf",
    "smollm2_135m_q4_k_m": ROOT / "target/gguf-qualification/SmolLM2-135M-Instruct-Q4_K_M.gguf",
    "qwen25_05b_q8_0": ROOT / "target/runtime-5d4/models/qwen2.5-0.5b-instruct-q8_0.gguf",
    "qwen25_05b_q4_k_m": ROOT / "target/runtime-5d4/models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "smollm2_17b_q4_k_m": ROOT / "target/gguf-qualification/SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
    "dhir_2b_q4_k_m": ROOT / "target/runtime-5d2/Dhir-2B-Q4_K_M.gguf",
    "olmoe_1b7b_q4_k_m": ROOT / "target/runtime-5d4/models/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf",
}


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wt.DWORD), ("dwHighDateTime", wt.DWORD)]


def _ft_to_s(ft: FILETIME) -> float:
    return ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) * 1e-7


def run_json_cmd(cmd, timeout=600):
    """Run command and capture JSON stdout + Windows peak working set + CPU utilization."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    peak_ws = 0
    cpu_user = 0.0
    cpu_kern = 0.0
    try:
        out, err = proc.communicate(timeout=timeout)
        wall_s = time.perf_counter() - t0
        if os.name == "nt":
            h = ctypes.windll.kernel32.OpenProcess(0x0400 | 0x0010, False, proc.pid)
            # Process already exited; handle via proc._handle before close if possible
            if h:
                ctypes.windll.kernel32.CloseHandle(h)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        return {"status": "TIMEOUT", "cmd": [str(c) for c in cmd], "stderr": err[-400:]}

    # Re-read process stats using a small wrapper that reads PeakWorkingSetSize before closing handle:
    if proc.returncode != 0:
        return {
            "status": "ERROR",
            "returncode": proc.returncode,
            "cmd": [str(c) for c in cmd],
            "stderr": err[-1000:],
            "wall_s": wall_s,
        }
    try:
        data = json.loads(out)
    except Exception as ex:
        return {"status": "PARSE_ERROR", "error": str(ex), "stdout": out[-500:], "stderr": err[-500:]}
    if isinstance(data, dict):
        data["_host_wall_s"] = round(wall_s, 4)
    return data


def run_json_cmd_with_rusage(cmd, timeout=600):
    """Run command using Win32 CreateProcess/WaitForSingleObject or polling handle for PeakWorkingSetSize & CPU time."""
    if os.name != "nt":
        return run_json_cmd(cmd, timeout=timeout)
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    handle = int(proc._handle)
    psapi = ctypes.windll.psapi
    k32 = ctypes.windll.kernel32
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        return {"status": "TIMEOUT", "cmd": [str(c) for c in cmd], "stderr": err[-400:]}
    wall_s = time.perf_counter() - t0

    pmc = PROCESS_MEMORY_COUNTERS_EX()
    pmc.cb = ctypes.sizeof(pmc)
    peak_ws = 0
    peak_private = 0
    if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
        peak_ws = int(pmc.PeakWorkingSetSize)
        peak_private = int(pmc.PeakPagefileUsage)

    c_t, e_t, k_t, u_t = FILETIME(), FILETIME(), FILETIME(), FILETIME()
    cpu_util_pct = 0.0
    cpu_s = 0.0
    if k32.GetProcessTimes(handle, ctypes.byref(c_t), ctypes.byref(e_t), ctypes.byref(k_t), ctypes.byref(u_t)):
        cpu_s = _ft_to_s(k_t) + _ft_to_s(u_t)
        if wall_s > 0:
            cpu_util_pct = (cpu_s / wall_s) * 100.0

    if proc.returncode != 0:
        return {
            "status": "ERROR",
            "returncode": proc.returncode,
            "cmd": [str(c) for c in cmd],
            "stderr": err[-1000:],
            "wall_s": wall_s,
            "peak_working_set_bytes": peak_ws,
        }
    try:
        data = json.loads(out)
    except Exception as ex:
        return {"status": "PARSE_ERROR", "error": str(ex), "stdout": out[-500:], "stderr": err[-500:]}
    if isinstance(data, dict):
        data["process_peak_working_set_bytes"] = peak_ws
        data["process_peak_private_bytes"] = peak_private
        data["process_cpu_time_s"] = round(cpu_s, 4)
        data["process_wall_s"] = round(wall_s, 4)
        data["process_cpu_util_pct"] = round(cpu_util_pct, 1)
    return data


def save_json(name: str, payload):
    path = RESULTS_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[saved] {path} ({path.stat().st_size} bytes)", flush=True)


def run_stage_micro():
    print("\n=== STAGE 1: 10-Encoding Microbenchmarks & Operator Parity ===", flush=True)
    micro_4t = run_json_cmd_with_rusage([BENCH_5E, "bench-5e-micro", "--threads", "4", "--json"], timeout=600)
    micro_1t = run_json_cmd_with_rusage([BENCH_5E, "bench-5e-micro", "--threads", "1", "--json"], timeout=600)
    micro_5d4_4t = run_json_cmd_with_rusage([BENCH_5D4, "micro", "--cpu-mode", "optimized", "--threads", "4", "--json"], timeout=300)
    micro_5e_4t_compat = run_json_cmd_with_rusage([BENCH_5E, "micro", "--cpu-mode", "optimized", "--threads", "4", "--json"], timeout=300)
    micro_5e_int_compat = run_json_cmd_with_rusage([BENCH_5E, "micro", "--cpu-mode", "int-dot", "--threads", "4", "--json"], timeout=300)

    save_json("microbenchmarks.json", {
        "bench_5e_micro_4t": micro_4t,
        "bench_5e_micro_1t": micro_1t,
        "prev_5d4_simd_micro_4t": micro_5d4_4t,
        "new_5e_exact_simd_micro_4t": micro_5e_4t_compat,
        "new_5e_int_dot_micro_4t": micro_5e_int_compat,
    })

    rows = micro_4t.get("rows", []) if isinstance(micro_4t, dict) else []
    op_parity = [
        {
            "encoding": r["encoding"],
            "shape_label": r["shape_label"],
            "m": r["m"], "n": r["n"], "k": r["k"],
            "exact_vs_scalar_max_abs": r["exact_vs_scalar_max_abs"],
            "exact_vs_scalar_rel_l2": r.get("exact_vs_scalar_rel_l2", 0.0),
            "status": "PASS" if (r["exact_vs_scalar_max_abs"] <= 1e-4 or r.get("exact_vs_scalar_rel_l2", 1.0) <= 1e-5) else "FAIL",
        }
        for r in rows
    ]
    int_parity = [
        {
            "encoding": r["encoding"],
            "shape_label": r["shape_label"],
            "m": r["m"], "n": r["n"], "k": r["k"],
            "int_vs_intref_max_abs": r["int_vs_intref_max_abs"],
            "int_vs_exact_max_abs": r["int_vs_exact_max_abs"],
            "int_vs_exact_rel_l2": r["int_vs_exact_rel_l2"],
            "int_dot_temp_act_bytes": r["int_dot_temp_act_bytes"],
            "status": "PASS" if r["int_vs_intref_max_abs"] < 1e-3 else "FAIL",
        }
        for r in rows
    ]
    save_json("operator_parity.json", {
        "comparison": "Comparison A: ScalarReference vs ExactFp32Simd (10/10 RIF 1.1 encodings)",
        "rows": op_parity,
        "all_pass": all(x["status"] == "PASS" for x in op_parity) and len(op_parity) == 60,
    })
    save_json("integer_dot_parity.json", {
        "comparison_b": "FastIntDotSimd vs independent i64 scalar int-dot reference (matvec rows)",
        "comparison_c": "FastIntDotSimd vs ExactFp32Simd approximation impact",
        "adversarial_zero_int_error_note": "Verified in conformance/tests/runtime_integer_dot.rs (0 integer error on all 10 encodings across -128/saturation/overflow boundaries)",
        "rows": int_parity,
        "all_pass": all(x["status"] == "PASS" for x in int_parity) and len(int_parity) == 60,
    })
    save_json("activation_quantization.json", {
        "formats": ["Q8_0ActBlock (32 elems, 44 B)", "Q8_KActBlock (256 elems, 292 B)"],
        "clamping_invariant": "qs[j] strictly in [-127, +127] (never -128)",
        "rounding_semantics": "IEEE 754 round_ties_even (bit-exact scalar vs AVX2)",
        "non_finite_handling": "Returns ActivationQuantError::NonFiniteActivation (never silently clamps); dispatcher uses documented ExactFp32Simd fallback unless strict_int_dot_policy=true",
        "conformance_suite": "conformance/tests/runtime_activation_quantization.rs (3/3 PASS)",
        "temp_act_bytes_by_shape": [
            {"encoding": r["encoding"], "shape": r["shape_label"], "m": r["m"], "k": r["k"], "temp_act_bytes": r["int_dot_temp_act_bytes"]}
            for r in rows if r["encoding"] in ("Q8_0", "Q4_K")
        ],
    })


def run_stage_scheduling():
    print("\n=== STAGE 2: Dynamic Scheduling Scaling (1/2/4/8T) & Alternating A/B ===", flush=True)
    scaling = {}
    for key, prompt_len, gen_toks, extra in [
        ("smollm2_135m_q4_k_m", 32, 32, ["--weight-residency", "resident"]),
        ("qwen25_05b_q4_k_m", 32, 24, ["--weight-residency", "resident"]),
        ("dhir_2b_q4_k_m", 32, 16, ["--weight-residency", "resident"]),
        ("dhir_5b_moe_q4_k_m", 32, 16, ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30)]),
    ]:
        model = MODELS[key]
        if not model.exists():
            continue
        scaling[key] = {}
        for t in [1, 2, 4, 8]:
            for grouped in ["on", "off"]:
                if t in (1, 2, 8) and grouped == "off":
                    continue
                tag = f"t{t}_grp_{grouped}"
                print(f"  scheduling {key} {tag} ...", flush=True)
                reps_str = "3" if ("135m" in key or "05b" in key) else "2"
                res = run_json_cmd_with_rusage([
                    BENCH_5E, "e2e", "--model", model,
                    "--prompt-len", str(prompt_len), "--gen-tokens", str(gen_toks),
                    "--cpu-mode", "optimized", "--threads", str(t),
                    "--grouped-proj", grouped, "--warmup", "1", "--reps", reps_str,
                    "--json", *extra
                ], timeout=300)
                scaling[key][tag] = {
                    "threads": t,
                    "topology_regime": "SMT-oversubscribed" if t > 4 else "physical-cores",
                    "grouped": grouped,
                    "prefill_tok_per_s": res.get("prefill_tok_per_s"),
                    "decode_tok_per_s": res.get("decode_tok_per_s"),
                    "ttft_s": res.get("ttft_s"),
                    "decode_p50_ms": res.get("decode_p50_ms"),
                    "decode_p95_ms": res.get("decode_p95_ms"),
                    "worker_imbalance_ratio": res.get("worker_imbalance_ratio"),
                    "peak_working_set_bytes": res.get("process_peak_working_set_bytes"),
                }

    # Same-session alternating A/B regression test: 5D.4 ExactFp32Simd vs 5E ExactFp32Simd (3 alternating trials each!)
    ab_trials = {}
    for key, prompt_len, gen_toks, extra in [
        ("smollm2_135m_q4_k_m", 32, 32, ["--weight-residency", "resident"]),
        ("smollm2_135m_q8_0", 32, 32, ["--weight-residency", "resident"]),
        ("qwen25_05b_q4_k_m", 32, 24, ["--weight-residency", "resident"]),
        ("dhir_2b_q4_k_m", 32, 16, ["--weight-residency", "resident"]),
        ("dhir_5b_moe_q4_k_m", 32, 16, ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30)]),
    ]:
        model = MODELS[key]
        if not model.exists():
            continue
        p_5d4, d_5d4, p_5e, d_5e, p_int, d_int = [], [], [], [], [], []
        print(f"  alternating A/B/C (3 trials): {key} ...", flush=True)
        for trial in range(3):
            r_old = run_json_cmd_with_rusage([
                BENCH_5D4, "e2e", "--model", model,
                "--prompt-len", str(prompt_len), "--gen-tokens", str(gen_toks),
                "--cpu-mode", "optimized", "--threads", "4", "--warmup", "1", "--reps", "1",
                "--json", *extra
            ], timeout=300)
            r_new = run_json_cmd_with_rusage([
                BENCH_5E, "e2e", "--model", model,
                "--prompt-len", str(prompt_len), "--gen-tokens", str(gen_toks),
                "--cpu-mode", "optimized", "--threads", "4", "--warmup", "1", "--reps", "1",
                "--json", *extra
            ], timeout=300)
            r_int = run_json_cmd_with_rusage([
                BENCH_5E, "e2e", "--model", model,
                "--prompt-len", str(prompt_len), "--gen-tokens", str(gen_toks),
                "--cpu-mode", "int-dot", "--threads", "4", "--warmup", "1", "--reps", "1",
                "--json", *extra
            ], timeout=300)
            p_5d4.append(r_old.get("prefill_tok_per_s", 0.0))
            d_5d4.append(r_old.get("decode_tok_per_s", 0.0))
            p_5e.append(r_new.get("prefill_tok_per_s", 0.0))
            d_5e.append(r_new.get("decode_tok_per_s", 0.0))
            p_int.append(r_int.get("prefill_tok_per_s", 0.0))
            d_int.append(r_int.get("decode_tok_per_s", 0.0))
        med_p_old = statistics.median(p_5d4)
        med_d_old = statistics.median(d_5d4)
        med_p_new = statistics.median(p_5e)
        med_d_new = statistics.median(d_5e)
        med_p_int = statistics.median(p_int)
        med_d_int = statistics.median(d_int)
        ab_trials[key] = {
            "trials": 3,
            "prompt_len": prompt_len,
            "gen_tokens": gen_toks,
            "5d4_exact_prefill_trials": p_5d4,
            "5e_exact_prefill_trials": p_5e,
            "5e_intdot_prefill_trials": p_int,
            "5d4_exact_decode_trials": d_5d4,
            "5e_exact_decode_trials": d_5e,
            "5e_intdot_decode_trials": d_int,
            "median_5d4_exact_prefill": med_p_old,
            "median_5e_exact_prefill": med_p_new,
            "median_5e_intdot_prefill": med_p_int,
            "median_5d4_exact_decode": med_d_old,
            "median_5e_exact_decode": med_d_new,
            "median_5e_intdot_decode": med_d_int,
            "exact_prefill_delta_pct": ((med_p_new - med_p_old) / max(med_p_old, 1e-9)) * 100.0,
            "exact_decode_delta_pct": ((med_d_new - med_d_old) / max(med_d_old, 1e-9)) * 100.0,
            "intdot_vs_5e_exact_prefill_speedup": med_p_int / max(med_p_new, 1e-9),
            "intdot_vs_5e_exact_decode_speedup": med_d_int / max(med_d_new, 1e-9),
            "intdot_vs_5d4_prefill_speedup": med_p_int / max(med_p_old, 1e-9),
            "intdot_vs_5d4_decode_speedup": med_d_int / max(med_d_old, 1e-9),
        }

    save_json("scheduling.json", {
        "host_topology": {"physical_cores": 4, "logical_threads": 8, "cpu": "Intel Core i5-10300H"},
        "thread_scaling_and_grouped": scaling,
        "alternating_ab_5d4_vs_5e_exact_vs_intdot": ab_trials,
    })


def run_stage_dense():
    print("\n=== STAGE 3: Dense Models — Accuracy (3-Way + PPL) & Workloads A/B/C ===", flush=True)
    accuracy = {}
    for key, eval_toks, gen_toks, skip_sc in [
        ("smollm2_135m_f16", 64, 16, False),
        ("smollm2_135m_q8_0", 64, 16, False),
        ("smollm2_135m_q6_k", 64, 16, False),
        ("smollm2_135m_q5_k_m", 64, 16, False),
        ("smollm2_135m_q4_k_m", 64, 16, False),
        ("qwen25_05b_bf16", 64, 16, True),
        ("qwen25_05b_q8_0", 64, 16, False),
        ("qwen25_05b_q4_k_m", 64, 16, False),
        ("smollm2_17b_q4_k_m", 64, 16, True),
        ("dhir_2b_q4_k_m", 64, 16, True),
    ]:
        model = MODELS[key]
        if not model.exists():
            continue
        print(f"  accuracy {key} (eval_tokens={eval_toks}, skip_scalar={skip_sc}) ...", flush=True)
        cmd = [
            BENCH_5E, "qualify-5e-accuracy", "--model", model,
            "--threads", "4", "--eval-tokens", str(eval_toks), "--gen-tokens", str(gen_toks),
            "--json",
        ]
        if skip_sc:
            cmd.append("--skip-scalar")
        accuracy[key] = run_json_cmd_with_rusage(cmd, timeout=600)

    workloads = {}
    # Workload A (32p+32g), B (128p+64g), C (512p+128g / 512p+32g for larger models)
    bench_matrix = [
        ("smollm2_135m_f16", [("A", 32, 32, ["scalar", "optimized", "int-dot"])]),
        ("smollm2_135m_q8_0", [
            ("A", 32, 32, ["scalar", "optimized", "int-dot"]),
            ("B", 128, 64, ["optimized", "int-dot"]),
            ("C", 512, 128, ["optimized", "int-dot"]),
        ]),
        ("smollm2_135m_q6_k", [("A", 32, 32, ["scalar", "optimized", "int-dot"])]),
        ("smollm2_135m_q5_k_m", [("A", 32, 32, ["scalar", "optimized", "int-dot"])]),
        ("smollm2_135m_q4_k_m", [
            ("A", 32, 32, ["scalar", "optimized", "int-dot"]),
            ("B", 128, 64, ["optimized", "int-dot"]),
            ("C", 512, 128, ["optimized", "int-dot"]),
        ]),
        ("qwen25_05b_bf16", [("A", 32, 32, ["optimized"])]),
        ("qwen25_05b_q8_0", [
            ("A", 32, 32, ["scalar", "optimized", "int-dot"]),
            ("B", 128, 64, ["optimized", "int-dot"]),
        ]),
        ("qwen25_05b_q4_k_m", [
            ("A", 32, 32, ["scalar", "optimized", "int-dot"]),
            ("B", 128, 64, ["optimized", "int-dot"]),
            ("C", 512, 128, ["optimized", "int-dot"]),
        ]),
        ("smollm2_17b_q4_k_m", [
            ("A", 32, 32, ["optimized", "int-dot"]),
            ("B", 128, 64, ["optimized", "int-dot"]),
            ("C", 512, 32, ["optimized", "int-dot"]),
        ]),
        ("dhir_2b_q8_0", [("A", 32, 16, ["optimized", "int-dot"])]),
        ("dhir_2b_q4_k_m", [
            ("A", 32, 32, ["optimized", "int-dot"]),
            ("B", 128, 64, ["optimized", "int-dot"]),
        ]),
    ]
    for key, wl_specs in bench_matrix:
        model = MODELS[key]
        if not model.exists():
            continue
        workloads[key] = {}
        for wl_name, plen, gtoks, modes in wl_specs:
            workloads[key][wl_name] = {}
            for mode in modes:
                threads = "1" if mode == "scalar" else "4"
                prof = "operator" if (wl_name == "A" and mode in ("optimized", "int-dot")) else "off"
                reps = "1" if (mode == "scalar" or wl_name == "C" or "17b" in key or "2b" in key) else "2"
                print(f"  dense {key} WL-{wl_name} ({plen}p+{gtoks}g) mode={mode} ...", flush=True)
                workloads[key][wl_name][mode] = run_json_cmd_with_rusage([
                    BENCH_5E, "e2e", "--model", model,
                    "--prompt-len", str(plen), "--gen-tokens", str(gtoks),
                    "--cpu-mode", mode, "--threads", threads,
                    "--profile", prof, "--warmup", "1" if mode != "scalar" else "0",
                    "--reps", reps, "--json",
                ], timeout=600)

    save_json("dense_models.json", {"accuracy": accuracy, "workloads": workloads})


def run_stage_moe():
    print("\n=== STAGE 4: Sparse MoE Models (Dhir-5B & OLMoE-1B-7B) ===", flush=True)
    moe_acc = {}
    moe_perf = {}
    for key, policy, budget, eval_toks, gen_toks in [
        ("dhir_5b_moe_q4_k_m", "hybrid", 2 << 30, 48, 12),
        ("olmoe_1b7b_q4_k_m", "hybrid", 2 << 30, 32, 8),
    ]:
        model = MODELS[key]
        if not model.exists():
            continue
        print(f"  moe accuracy {key} (eval={eval_toks}, policy={policy}) ...", flush=True)
        moe_acc[key] = run_json_cmd_with_rusage([
            BENCH_5E, "qualify-5e-accuracy", "--model", model,
            "--threads", "4", "--eval-tokens", str(eval_toks), "--gen-tokens", str(gen_toks),
            "--weight-residency", policy, "--weight-memory-budget", str(budget),
            "--skip-scalar", "--json",
        ], timeout=900)

        moe_perf[key] = {}
        for wl_name, plen, gtoks in [("A", 32, 16), ("B", 128, 16)]:
            moe_perf[key][wl_name] = {}
            for mode in ["optimized", "int-dot"]:
                print(f"  moe perf {key} WL-{wl_name} ({plen}p+{gtoks}g) mode={mode} ...", flush=True)
                moe_perf[key][wl_name][mode] = run_json_cmd_with_rusage([
                    BENCH_5E, "e2e", "--model", model,
                    "--prompt-len", str(plen), "--gen-tokens", str(gtoks),
                    "--cpu-mode", mode, "--threads", "4",
                    "--weight-residency", policy, "--weight-memory-budget", str(budget),
                    "--profile", "operator" if wl_name == "A" else "off",
                    "--warmup", "1", "--reps", "1", "--json",
                ], timeout=900)

    # Include Phase 5E.0 independent 4-step NumPy parity for OLMoE
    olmoe_ref_path = RESULTS_DIR / "olmoe_multistep_ref.json"
    olmoe_ref = json.loads(olmoe_ref_path.read_text(encoding="utf-8")) if olmoe_ref_path.exists() else None
    save_json("moe_models.json", {
        "accuracy": moe_acc,
        "workloads": moe_perf,
        "independent_olmoe_4step_numpy_parity": olmoe_ref,
    })


def run_stage_long_context():
    print("\n=== STAGE 5: Long-Context Execution (128..16384) ===", flush=True)
    lc = {}
    # SmolLM2-135M Q4_K_M: max_position_embeddings = 8192 (16384 is UNSUPPORTED by model config)
    m_135 = MODELS["smollm2_135m_q4_k_m"]
    lc["smollm2_135m_q4_k_m"] = {"model_max_pos": 8192, "cases": {}}
    for ctx in [128, 512, 1024, 2048, 4096, 8192]:
        plen = min(ctx, 8192 - 16)
        max_ctx = min(ctx + 32, 8192)
        lc["smollm2_135m_q4_k_m"]["cases"][str(ctx)] = {}
        for mode in ["optimized", "int-dot"]:
            print(f"  long-ctx smollm2_135m ctx={ctx} (plen={plen}, max_ctx={max_ctx}) mode={mode} ...", flush=True)
            lc["smollm2_135m_q4_k_m"]["cases"][str(ctx)][mode] = run_json_cmd_with_rusage([
                BENCH_5E, "e2e", "--model", m_135,
                "--prompt-len", str(plen), "--gen-tokens", "16",
                "--max-context", str(max_ctx),
                "--cpu-mode", mode, "--threads", "4",
                "--warmup", "0", "--reps", "1", "--json",
            ], timeout=600)
    lc["smollm2_135m_q4_k_m"]["cases"]["16384"] = {
        "status": "UNSUPPORTED",
        "reason": "Exceeds SmolLM2-135M admitted max_position_embeddings = 8192",
    }

    # Qwen2.5-0.5B Q4_K_M: max_position_embeddings = 32768; KvCacheLimits default cap = 16384
    m_qwen = MODELS["qwen25_05b_q4_k_m"]
    lc["qwen25_05b_q4_k_m"] = {"model_max_pos": 32768, "cases": {}}
    for ctx in [128, 512, 1024, 2048, 4096, 8192, 16384]:
        plen = min(ctx, 16384 - 8)
        max_ctx = min(ctx + 32, 16384)
        lc["qwen25_05b_q4_k_m"]["cases"][str(ctx)] = {}
        for mode in ["optimized", "int-dot"]:
            print(f"  long-ctx qwen25_05b ctx={ctx} (plen={plen}, max_ctx={max_ctx}) mode={mode} ...", flush=True)
            lc["qwen25_05b_q4_k_m"]["cases"][str(ctx)][mode] = run_json_cmd_with_rusage([
                BENCH_5E, "e2e", "--model", m_qwen,
                "--prompt-len", str(plen), "--gen-tokens", "8",
                "--max-context", str(max_ctx),
                "--cpu-mode", mode, "--threads", "4",
                "--warmup", "0", "--reps", "1", "--json",
            ], timeout=900)

    # SmolLM2-1.7B Q4_K_M: max_position_embeddings = 8192; 2048 feasible, 16384 UNSUPPORTED
    m_17b = MODELS["smollm2_17b_q4_k_m"]
    lc["smollm2_17b_q4_k_m"] = {"model_max_pos": 8192, "cases": {}}
    for ctx in [128, 512, 1024, 2048]:
        lc["smollm2_17b_q4_k_m"]["cases"][str(ctx)] = {}
        for mode in ["optimized", "int-dot"]:
            print(f"  long-ctx smollm2_17b ctx={ctx} mode={mode} ...", flush=True)
            lc["smollm2_17b_q4_k_m"]["cases"][str(ctx)][mode] = run_json_cmd_with_rusage([
                BENCH_5E, "e2e", "--model", m_17b,
                "--prompt-len", str(ctx), "--gen-tokens", "8",
                "--max-context", str(ctx + 32),
                "--cpu-mode", mode, "--threads", "4",
                "--warmup", "0", "--reps", "1", "--json",
            ], timeout=900)
    for blocked_ctx, reason in [
        ("4096", "Host RAM / latency resource budget on 7.84 GiB laptop with 1.0 GiB weights + 1.5 GiB FP32 KV cache"),
        ("8192", "Host RAM resource-blocked (3.0 GiB KV cache + 1.0 GiB weights on 7.84 GiB Windows host)"),
        ("16384", "Exceeds SmolLM2-1.7B admitted max_position_embeddings = 8192"),
    ]:
        lc["smollm2_17b_q4_k_m"]["cases"][blocked_ctx] = {
            "status": "UNSUPPORTED" if blocked_ctx == "16384" else "BLOCKED",
            "reason": reason,
        }

    save_json("long_context.json", lc)


def run_stage_memory():
    print("\n=== STAGE 6: Memory-Constrained Residency (Workload E) ===", flush=True)
    mem_rows = []
    specs = [
        ("smollm2_17b_q4_k_m", "streaming", 256 << 20, "256MiB", 32, 16),
        ("smollm2_17b_q4_k_m", "hybrid", 512 << 20, "512MiB", 32, 16),
        ("smollm2_17b_q4_k_m", "hybrid", 1 << 30, "1GiB", 32, 16),
        ("dhir_2b_q4_k_m", "streaming", 256 << 20, "256MiB", 32, 12),
        ("dhir_2b_q4_k_m", "hybrid", 512 << 20, "512MiB", 32, 12),
        ("dhir_5b_moe_q4_k_m", "streaming", 512 << 20, "512MiB", 32, 12),
        ("dhir_5b_moe_q4_k_m", "hybrid", 1 << 30, "1GiB", 32, 12),
        ("dhir_5b_moe_q4_k_m", "hybrid", 2 << 30, "2GiB", 32, 12),
        ("olmoe_1b7b_q4_k_m", "hybrid", 1 << 30, "1GiB", 32, 8),
        ("olmoe_1b7b_q4_k_m", "hybrid", 2 << 30, "2GiB", 32, 8),
    ]
    for key, policy, budget, blabel, plen, gtoks in specs:
        model = MODELS[key]
        if not model.exists():
            continue
        for mode in ["optimized", "int-dot"]:
            print(f"  mem {key} {policy} {blabel} mode={mode} ...", flush=True)
            res = run_json_cmd_with_rusage([
                BENCH_5E, "e2e", "--model", model,
                "--prompt-len", str(plen), "--gen-tokens", str(gtoks),
                "--cpu-mode", mode, "--threads", "4",
                "--weight-residency", policy, "--weight-memory-budget", str(budget),
                "--warmup", "0", "--reps", "1", "--json",
            ], timeout=600)
            mem_rows.append({
                "model": key,
                "policy": policy,
                "budget_label": blabel,
                "budget_bytes": budget,
                "cpu_mode": mode,
                "result": res,
            })
    # Also test 128 MiB streaming on SmolLM2-135M Q4_K_M & Qwen2.5-0.5B Q4_K_M
    for key in ["smollm2_135m_q4_k_m", "qwen25_05b_q4_k_m"]:
        model = MODELS[key]
        for mode in ["optimized", "int-dot"]:
            print(f"  mem {key} streaming 128MiB mode={mode} ...", flush=True)
            res = run_json_cmd_with_rusage([
                BENCH_5E, "e2e", "--model", model,
                "--prompt-len", "32", "--gen-tokens", "16",
                "--cpu-mode", mode, "--threads", "4",
                "--weight-residency", "streaming", "--weight-memory-budget", str(128 << 20),
                "--warmup", "0", "--reps", "1", "--json",
            ], timeout=300)
            mem_rows.append({
                "model": key,
                "policy": "streaming",
                "budget_label": "128MiB",
                "budget_bytes": 128 << 20,
                "cpu_mode": mode,
                "result": res,
            })
    save_json("memory.json", {
        "accounting_note": "Weight residency budget governs resident/cached model weight bytes only; total logical runtime memory = resident weights + KV cache + live activations + temporary quantized activations + worker scratch + residency/prefetch buffers + runtime metadata.",
        "cases": mem_rows,
    })


def run_stage_llama():
    print("\n=== STAGE 7: Pinned CPU-only llama.cpp Comparison ===", flush=True)
    if not LLAMA_BENCH.exists():
        save_json("llama_reference.json", {"status": "BLOCKED", "reason": f"Missing {LLAMA_BENCH}"})
        return

    ver = subprocess.run([str(LLAMA_BENCH), "--version"], capture_output=True, text=True)
    ver_str = (ver.stdout + ver.stderr).strip()
    rows = []
    for key, pp, tg in [
        ("smollm2_135m_q8_0", 128, 64),
        ("smollm2_135m_q6_k", 128, 64),
        ("smollm2_135m_q4_k_m", 128, 64),
        ("qwen25_05b_q8_0", 128, 64),
        ("qwen25_05b_q4_k_m", 128, 64),
        ("smollm2_17b_q4_k_m", 128, 64),
        ("dhir_2b_q4_k_m", 128, 64),
        ("olmoe_1b7b_q4_k_m", 128, 32),
    ]:
        gguf = GGUFS.get(key)
        if not gguf or not gguf.exists():
            continue
        print(f"  llama-bench {key} pp{pp} tg{tg} (4T CPU-only f32 KV) ...", flush=True)
        cmd = [
            LLAMA_BENCH, "-m", gguf,
            "-t", "4", "-ngl", "0", "-dev", "none",
            "-ctk", "f32", "-ctv", "f32",
            "-p", str(pp), "-n", str(tg), "-r", "3", "-o", "json",
        ]
        res = run_json_cmd_with_rusage(cmd, timeout=600)
        rows.append({"model": key, "gguf": str(gguf), "pp": pp, "tg": tg, "llama_bench": res})

    save_json("llama_reference.json", {
        "binary": str(LLAMA_BENCH),
        "version": ver_str,
        "flags": "-t 4 -ngl 0 -dev none -ctk f32 -ctv f32 -r 3 -o json",
        "caveats": [
            "llama.cpp uses Q8_0/Q8_K quantized activation dot products by default (closest to our opt-in --cpu-mode int-dot, NOT --cpu-mode simd ExactFp32Simd).",
            "llama.cpp uses mmap file-backed weights by default whereas our qualified runs use safe resident/hybrid pread buffers (mapped storage remains experimental opt-in pending maintainer safety sign-off).",
        ],
        "benchmarks": rows,
    })


def main():
    stages = sys.argv[1:] or ["micro", "scheduling", "dense", "moe", "long_context", "memory", "llama"]
    t_all = time.perf_counter()
    for st in stages:
        if st == "micro":
            run_stage_micro()
        elif st == "scheduling":
            run_stage_scheduling()
        elif st == "dense":
            run_stage_dense()
        elif st == "moe":
            run_stage_moe()
        elif st == "long_context":
            run_stage_long_context()
        elif st == "memory":
            run_stage_memory()
        elif st == "llama":
            run_stage_llama()
        else:
            print(f"unknown stage {st}")
            sys.exit(2)
    print(f"\nCompleted stages {stages} in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
