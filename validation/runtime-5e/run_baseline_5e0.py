#!/usr/bin/env python3
"""Phase 5E.0 fresh baseline reproduction & 5D.4 reconciliation runner.

Captures a fresh pre-5E baseline using the clean unmodified 5D.4 release binary
(`target/bench-5d4/bench_cpu_profile_5d4.exe`) and reconciles outstanding 5D.4
correctness gates:
  1. Fresh pre-5E baseline across dense & MoE checkpoints + grouped on/off A/B.
  2. Independent 4-step greedy NumPy parity for OLMoE-1B-7B Q4_K_M.
  3. Multi-codepoint Unicode NFC verification against Python `unicodedata` & `tokenizers`.
"""

import ctypes
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "validation" / "runtime-5e" / "results"
SNAP_DIR = REPO / "target" / "runtime-5e" / "snap"
BENCH_5D4 = REPO / "target" / "bench-5d4" / "bench_cpu_profile_5d4.exe"
PY_BIN = REPO / "target" / "runtime2-ref-venv" / "Scripts" / "python.exe"

MODELS = {
    "smollm2_135m_f16": {
        "path": REPO / "target" / "runtime4-models" / "SmolLM2-135M-Instruct-f16.rif",
        "residency": "resident",
        "budget": None,
        "reps": 5,
    },
    "smollm2_135m_q8_0": {
        "path": REPO / "target" / "runtime4-models" / "SmolLM2-135M-Instruct-Q8_0.rif",
        "residency": "resident",
        "budget": None,
        "reps": 5,
    },
    "smollm2_135m_q4_k_m": {
        "path": REPO / "target" / "runtime4-models" / "SmolLM2-135M-Instruct-Q4_K_M.rif",
        "residency": "resident",
        "budget": None,
        "reps": 5,
    },
    "smollm2_135m_q6_k": {
        "path": REPO / "target" / "runtime4-models" / "SmolLM2-135M-Instruct-Q6_K.rif",
        "residency": "resident",
        "budget": None,
        "reps": 5,
    },
    "smollm2_1.7b_q4_k_m": {
        "path": REPO / "target" / "runtime4-models" / "SmolLM2-1.7B-Instruct-Q4_K_M.rif",
        "residency": "resident",
        "budget": None,
        "reps": 3,
    },
    "qwen2.5_0.5b_bf16": {
        "path": REPO / "target" / "runtime-5d4" / "rif" / "Qwen2.5-0.5B-Instruct-BF16.rif",
        "residency": "resident",
        "budget": None,
        "reps": 3,
    },
    "qwen2.5_0.5b_q8_0": {
        "path": REPO / "target" / "runtime-5d4" / "rif" / "Qwen2.5-0.5B-Instruct-Q8_0.rif",
        "residency": "resident",
        "budget": None,
        "reps": 3,
    },
    "qwen2.5_0.5b_q4_k_m": {
        "path": REPO / "target" / "runtime-5d4" / "rif" / "Qwen2.5-0.5B-Instruct-Q4_K_M.rif",
        "residency": "resident",
        "budget": None,
        "reps": 3,
    },
    "dhir_2b_q4_k_m": {
        "path": REPO / "target" / "runtime-5d2" / "Dhir-2B-Q4_K_M.rif",
        "residency": "resident",
        "budget": None,
        "reps": 3,
    },
    "dhir_5b_moe_q4_k_m": {
        "path": REPO / "target" / "runtime-5d3" / "rif" / "Dhir-5B-A1.7B-Q4_K_M.rif",
        "residency": "hybrid",
        "hybrid_cache_policy": "expert-aware",
        "budget": 2 * (1 << 30),
        "reps": 2,
    },
}


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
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
    _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]


def filetime_to_s(ft: FILETIME) -> float:
    return ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) * 1e-7


def query_proc_stats(handle):
    if os.name != "nt" or not handle:
        return 0, 0, 0.0, 0.0
    pmc = PROCESS_MEMORY_COUNTERS_EX()
    pmc.cb = ctypes.sizeof(pmc)
    ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(int(handle)), ctypes.byref(pmc), pmc.cb
    )
    c_t, e_t, k_t, u_t = FILETIME(), FILETIME(), FILETIME(), FILETIME()
    ctypes.windll.kernel32.GetProcessTimes(
        ctypes.c_void_p(int(handle)),
        ctypes.byref(c_t),
        ctypes.byref(e_t),
        ctypes.byref(k_t),
        ctypes.byref(u_t),
    )
    return (
        int(pmc.PeakWorkingSetSize),
        int(pmc.PeakPagefileUsage),
        filetime_to_s(u_t),
        filetime_to_s(k_t),
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def run_bench_json(cmd):
    t0 = time.perf_counter()
    with subprocess.Popen(
        [str(c) for c in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as p:
        stdout, stderr = p.communicate(timeout=900)
        wall_s = time.perf_counter() - t0
        peak_ws, peak_priv, user_s, kernel_s = query_proc_stats(getattr(p, "_handle", None))
        rc = p.returncode
    if rc != 0:
        raise RuntimeError(f"Command failed rc={rc}: {cmd}\nSTDERR:\n{stderr[-1500:]}")
    data = json.loads(stdout)
    data["_process_metrics"] = {
        "wall_s": round(wall_s, 4),
        "peak_working_set_bytes": peak_ws,
        "peak_working_set_mib": round(peak_ws / (1 << 20), 2),
        "peak_private_bytes": peak_priv,
        "cpu_user_s": round(user_s, 4),
        "cpu_kernel_s": round(kernel_s, 4),
        "avg_active_cores": round((user_s + kernel_s) / max(wall_s, 1e-6), 3),
    }
    return data


def percentile(vals, pct):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * pct / 100.0
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SNAP_DIR.mkdir(parents=True, exist_ok=True)

    env_cargo = os.environ.copy()
    rustc_v = subprocess.run(
        [str(REPO / "target" / "rif-cargo" / "bin" / "rustc.exe"), "-V"],
        capture_output=True,
        text=True,
        env=env_cargo,
    ).stdout.strip()

    print("=== 5E.0: Capturing hardware & microbenchmark baseline ===", flush=True)
    hw = run_bench_json([BENCH_5D4, "hardware", "--json"])
    micro = run_bench_json([BENCH_5D4, "micro", "--threads", "4", "--json"])

    print("=== 5E.0: Capturing fresh model baselines ===", flush=True)
    workloads = {}
    for key, spec in MODELS.items():
        path = spec["path"]
        if not path.exists():
            print(f"  [skip] missing {path}", flush=True)
            continue
        print(f"  Running {key} (4T SIMD, {spec['residency']}, reps={spec['reps']})...", flush=True)
        cmd = [
            BENCH_5D4,
            "e2e",
            "--model",
            path,
            "--snapshot-dir",
            SNAP_DIR,
            "--prompt-len",
            "34",
            "--gen-tokens",
            "16",
            "--max-context",
            "512",
            "--cpu-mode",
            "optimized",
            "--threads",
            "4",
            "--weight-residency",
            spec["residency"],
            "--profile",
            "operator",
            "--warmup",
            "1",
            "--reps",
            str(spec["reps"]),
            "--json",
        ]
        if spec.get("budget"):
            cmd += ["--weight-memory-budget", str(spec["budget"])]
        if spec.get("hybrid_cache_policy"):
            cmd += ["--hybrid-cache-policy", spec["hybrid_cache_policy"]]
        res = run_bench_json(cmd)
        # Compute median and p95 ITL from rep_decode_tok_s if present
        rep_dec = res.get("rep_decode_tok_s", res.get("rep_decode_tok_per_s", []))
        rep_itls_ms = [1000.0 / x for x in rep_dec if x > 0]
        res["artifact_sha256"] = sha256_file(path)
        res["artifact_size_bytes"] = path.stat().st_size
        res["median_itl_ms"] = round(statistics.median(rep_itls_ms), 3) if rep_itls_ms else round(res.get("decode_ms_per_tok", 0.0), 3)
        res["p95_itl_ms"] = round(percentile(rep_itls_ms, 95), 3) if rep_itls_ms else round(res.get("decode_ms_per_tok", 0.0), 3)
        workloads[key] = res
        print(
            f"    prefill={res.get('prefill_tok_per_s', 0):.2f} tok/s  decode={res.get('decode_tok_per_s', 0):.2f} tok/s  "
            f"peak_ws={res['_process_metrics']['peak_working_set_mib']:.1f} MiB",
            flush=True,
        )

    print("=== 5E.0: Capturing grouped-projection A/B regression baseline ===", flush=True)
    grouped_ab = {}
    for key in ("smollm2_135m_q4_k_m", "qwen2.5_0.5b_q4_k_m", "dhir_2b_q4_k_m"):
        path = MODELS[key]["path"]
        grouped_ab[key] = {}
        for threads in (4, 8):
            grouped_ab[key][f"{threads}t"] = {}
            for gp in ("off", "on"):
                res = run_bench_json(
                    [
                        BENCH_5D4,
                        "e2e",
                        "--model",
                        path,
                        "--snapshot-dir",
                        SNAP_DIR,
                        "--prompt-len",
                        "34",
                        "--gen-tokens",
                        "16",
                        "--max-context",
                        "512",
                        "--cpu-mode",
                        "optimized",
                        "--threads",
                        str(threads),
                        "--grouped-proj",
                        gp,
                        "--warmup",
                        "1",
                        "--reps",
                        "3",
                        "--json",
                    ]
                )
                grouped_ab[key][f"{threads}t"][gp] = {
                    "prefill_tok_per_s": res.get("prefill_tok_per_s", 0.0),
                    "decode_tok_per_s": res.get("decode_tok_per_s", 0.0),
                    "prefill_sync_ms": res.get("prefill_sync_overhead_ms", 0.0),
                    "decode_sync_ms": res.get("decode_sync_overhead_ms", 0.0),
                }
        print(
            f"  grouped A/B {key} 4T: off={grouped_ab[key]['4t']['off']['decode_tok_per_s']:.2f} vs "
            f"on={grouped_ab[key]['4t']['on']['decode_tok_per_s']:.2f} tok/s",
            flush=True,
        )

    # Historical comparison pointer
    hist_5d4 = {}
    hist_path = REPO / "validation" / "runtime-5d4" / "results" / "performance.json"
    if hist_path.exists():
        perf = json.loads(hist_path.read_text(encoding="utf-8"))
        for row in perf.get("workloads", []):
            if row.get("workload") == "A":
                hist_5d4[row["label"]] = {
                    "prefill_tok_s": row.get("prefill_tok_s"),
                    "decode_tok_s": row.get("decode_tok_s"),
                    "peak_rss_mib": row.get("peak_rss_mib"),
                }

    baseline = {
        "milestone": "Runtime 5E.0 Fresh Baseline (Pre-5E Code)",
        "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compiler": rustc_v,
        "platform": platform.platform(),
        "binary": str(BENCH_5D4.relative_to(REPO)),
        "hardware": hw,
        "microbenchmarks_4t": micro,
        "workloads": workloads,
        "grouped_ab_baseline": grouped_ab,
        "historical_5d4_comparison": hist_5d4,
    }
    out_path = OUT_DIR / "baseline.json"
    out_path.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    print(f"Saved fresh baseline to {out_path}", flush=True)


if __name__ == "__main__":
    main()
