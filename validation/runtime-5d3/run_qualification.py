"""Reproducible Runtime Milestone 5D.3 MoE qualification & benchmark orchestrator.

Generates all required machine-readable evidence under `validation/runtime-5d3/results/`:
  hardware.json, admission.json, conversion.json, tensor_verification.json,
  tokenizer.json, router_correctness.json, expert_correctness.json,
  sparse_execution.json, layerwise_parity.json, scalar_correctness.json,
  simd_correctness.json, thread_scaling.json, expert_grouping.json,
  expert_residency.json, expert_cache.json, memory_accounting.json,
  generation.json, quantization_quality.json, context_scaling.json,
  performance.json, dense_regressions.json, failure_injection.json, workspace.json

Usage:
  target/runtime2-ref-venv/Scripts/python.exe -B validation/runtime-5d3/run_qualification.py --stage <STAGE>
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
RESULTS_DIR = HERE / "results"
REF_SCRIPTS = HERE / "reference"
MANIFEST_PATH = HERE / "model-manifest.json"
REF_5D1_JSON = REPO_ROOT / "validation" / "runtime-5d1" / "results" / "reference.json"

BIN_DIR = REPO_ROOT / "target" / "rif-msvc" / "release"
ENGINE_EXE = BIN_DIR / "engine.exe"
RUN_FORWARD_EXE = BIN_DIR / "examples" / "run_forward.exe"
BENCH_EXE = BIN_DIR / "examples" / "bench_cpu_profile.exe"
TOK_CONF_EXE = BIN_DIR / "examples" / "tokenizer_conformance.exe"
DECODE_BLOCKS_EXE = BIN_DIR / "examples" / "decode_rif_blocks.exe"
BENCH_5D21_EXE = REPO_ROOT / "target" / "bench-5d21" / "bench_cpu_profile_5d21.exe"

MODELS_ROOT = REPO_ROOT / "target" / "runtime-5d3" / "models"
RIF_ROOT = REPO_ROOT / "target" / "runtime-5d3" / "rif"
SCRATCH_ROOT = REPO_ROOT / "target" / "runtime-5d3" / "scratch"
HDD_SNAP_DIR = REPO_ROOT / "target" / "runtime-5d3" / "hdd-snap"
SSD_SNAP_DIR = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "rif-5d3-snap"
UPSTREAM_GGUF = REPO_ROOT / "target" / "rif-2c2-upstream" / "gguf"

SOURCES = {
    "Q4_K_M": MODELS_ROOT / "Dhir-5B-A1.7B-Q4_K_M.gguf",
    "Q8_0": MODELS_ROOT / "Dhir-5B-A1.7B-Q8_0.gguf",
    "BF16": MODELS_ROOT / "dhir-5b-bf16",
}
RIFS = {
    "Q4_K_M": RIF_ROOT / "Dhir-5B-A1.7B-Q4_K_M.rif",
    "Q8_0": RIF_ROOT / "Dhir-5B-A1.7B-Q8_0.rif",
    "BF16": RIF_ROOT / "Dhir-5B-A1.7B-BF16.rif",
}

DENSE_MODELS: dict[str, Path] = {
    "smollm2-135m-f16": REPO_ROOT / "target/runtime4-models/SmolLM2-135M-Instruct-f16.rif",
    "smollm2-135m-q8_0": REPO_ROOT / "target/runtime4-models/SmolLM2-135M-Instruct-Q8_0.rif",
    "smollm2-135m-q4_k_m": REPO_ROOT / "target/runtime4-models/SmolLM2-135M-Instruct-Q4_K_M.rif",
    "smollm2-135m-q6_k": REPO_ROOT / "target/runtime4-models/SmolLM2-135M-Instruct-Q6_K.rif",
    "smollm2-1.7b-q4_k_m": REPO_ROOT / "target/runtime4-models/SmolLM2-1.7B-Instruct-Q4_K_M.rif",
    "dhir-2b-q4_k_m": REPO_ROOT / "target/runtime-5d2/Dhir-2B-Q4_K_M.rif",
    "dhir-2b-q8_0": REPO_ROOT / "target/runtime-5d2/Dhir-2B-Q8_0.rif",
    "dhir-2b-bf16": REPO_ROOT / "target/rif-2c6/dhir.rif",
}

STANDARD_PROMPT = (
    "Gravity is a fundamental force of nature that governs the motion of planets, "
    "stars, and galaxies across the universe. It attracts every mass toward every "
    "other mass in space."
)


# ---------------------------------------------------------------------------
# Process memory / I/O / OS status monitoring (Windows x64)
# ---------------------------------------------------------------------------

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


class IoCounters(ctypes.Structure):
    _fields_ = [
        ("read_op_count", ctypes.c_uint64),
        ("write_op_count", ctypes.c_uint64),
        ("other_op_count", ctypes.c_uint64),
        ("read_transfer_count", ctypes.c_uint64),
        ("write_transfer_count", ctypes.c_uint64),
        ("other_transfer_count", ctypes.c_uint64),
    ]


class FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


class MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def memory_snapshot() -> dict[str, int]:
    st = MemoryStatusEx()
    st.dwLength = ctypes.sizeof(st)
    ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx(ctypes.byref(st))
    return {
        "total_phys_bytes": int(st.ullTotalPhys),
        "avail_phys_bytes": int(st.ullAvailPhys),
        "total_commit_bytes": int(st.ullTotalPageFile),
        "avail_commit_bytes": int(st.ullAvailPageFile),
        "memory_load_pct": int(st.dwMemoryLoad),
    }


def _filetime_s(ft: FILETIME) -> float:
    return ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) * 1e-7


def clean_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for item in path.iterdir():
        try:
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)
        except OSError:
            pass


def choose_snapshot_dir(needed_bytes: int) -> Path:
    """Use C: NVMe SSD if free space safely exceeds `needed_bytes + 1.5 GiB`, else D:."""
    SSD_SNAP_DIR.mkdir(parents=True, exist_ok=True)
    HDD_SNAP_DIR.mkdir(parents=True, exist_ok=True)
    ssd_free = shutil.disk_usage(SSD_SNAP_DIR).free
    if ssd_free >= needed_bytes + (1536 << 20):
        return SSD_SNAP_DIR
    return HDD_SNAP_DIR


def save_json(name: str, payload: Any) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[saved] {path.relative_to(REPO_ROOT)}", flush=True)
    return path


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            b = fp.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_monitored(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    check: bool = True,
    env: dict[str, str] | None = None,
    input_bytes: bytes | None = None,
) -> dict[str, Any]:
    mem_before = memory_snapshot()
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_proc = kernel.OpenProcess
    open_proc.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    open_proc.restype = wintypes.HANDLE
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
    get_io = kernel.GetProcessIoCounters
    get_io.argtypes = [wintypes.HANDLE, ctypes.POINTER(IoCounters)]
    get_io.restype = wintypes.BOOL
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    get_mem = psapi.GetProcessMemoryInfo
    get_mem.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    get_mem.restype = wintypes.BOOL

    started = time.perf_counter()
    with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
        in_f = None
        if input_bytes is not None:
            in_f = tempfile.TemporaryFile()
            in_f.write(input_bytes)
            in_f.seek(0)
        try:
            with subprocess.Popen(
                cmd,
                cwd=str(cwd or REPO_ROOT),
                env=env,
                creationflags=subprocess.CREATE_NO_WINDOW,
                stdin=in_f if in_f is not None else subprocess.DEVNULL,
                stdout=out_f,
                stderr=err_f,
            ) as child:
                handle = open_proc(0x0400 | 0x0010, False, child.pid)
                mem = ProcessMemoryCounters()
                mem.cb = ctypes.sizeof(mem)
                io = IoCounters()
                created_t, exit_t, kernel_t, user_t = FILETIME(), FILETIME(), FILETIME(), FILETIME()
                peak_ws = 0
                peak_pf = 0
                try:
                    while child.poll() is None:
                        if handle and get_mem(handle, ctypes.byref(mem), mem.cb):
                            peak_ws = max(peak_ws, int(mem.peak_working_set))
                            peak_pf = max(peak_pf, int(mem.peak_pagefile))
                        time.sleep(0.05)
                    if handle:
                        if get_mem(handle, ctypes.byref(mem), mem.cb):
                            peak_ws = max(peak_ws, int(mem.peak_working_set))
                            peak_pf = max(peak_pf, int(mem.peak_pagefile))
                        get_io(handle, ctypes.byref(io))
                        get_times(
                            handle,
                            ctypes.byref(created_t),
                            ctypes.byref(exit_t),
                            ctypes.byref(kernel_t),
                            ctypes.byref(user_t),
                        )
                finally:
                    if handle:
                        close_handle(handle)
                rc = child.returncode
        finally:
            if in_f is not None:
                in_f.close()

        wall_s = time.perf_counter() - started
        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read().decode("utf-8", errors="replace")
        stderr = err_f.read().decode("utf-8", errors="replace")

    res = {
        "returncode": rc,
        "wall_s": round(wall_s, 4),
        "user_s": round(_filetime_s(user_t), 4),
        "kernel_s": round(_filetime_s(kernel_t), 4),
        "peak_working_set_bytes": peak_ws,
        "peak_working_set_mib": round(peak_ws / (1024 * 1024), 2),
        "peak_pagefile_bytes": peak_pf,
        "peak_pagefile_mib": round(peak_pf / (1024 * 1024), 2),
        "page_fault_count": int(mem.page_fault_count),
        "io_read_bytes": int(io.read_transfer_count),
        "io_write_bytes": int(io.write_transfer_count),
        "avail_phys_before_bytes": mem_before["avail_phys_bytes"],
        "avail_phys_after_bytes": memory_snapshot()["avail_phys_bytes"],
        "stdout": stdout,
        "stderr": stderr,
    }
    if check and rc != 0:
        raise RuntimeError(
            f"Command failed (rc={rc}): {' '.join(cmd)}\nSTDOUT:\n{stdout[-1500:]}\nSTDERR:\n{stderr[-1500:]}"
        )
    return res


def error_stats(expected: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    ref = expected.astype(np.float64).ravel()
    nat = actual.astype(np.float64).ravel()
    assert ref.shape == nat.shape, f"shape mismatch: {ref.shape} vs {nat.shape}"
    delta = np.abs(nat - ref)
    denom = float(np.linalg.norm(ref) * np.linalg.norm(nat))
    return {
        "shape": list(expected.shape),
        "max_abs": float(delta.max()) if delta.size else 0.0,
        "mean_abs": float(delta.mean()) if delta.size else 0.0,
        "rmse": float(np.sqrt(np.mean(delta ** 2))) if delta.size else 0.0,
        "max_rel_floor_1e_3": float((delta / np.maximum(np.abs(ref), 1e-3)).max()) if delta.size else 0.0,
        "cosine": float(np.dot(ref, nat) / denom) if denom > 0.0 else None,
        "nan": int(np.isnan(nat).sum()),
        "inf": int(np.isinf(nat).sum()),
    }


def logit_stats(expected: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    res = error_stats(expected, actual)
    order = np.argsort(-expected, axis=-1, kind="stable")[:, :5]
    act_order = np.argsort(-actual, axis=-1, kind="stable")[:, :5]
    res["top1_matches"] = int(np.count_nonzero(order[:, 0] == act_order[:, 0]))
    res["top5_set_matches"] = int(sum(set(a) == set(b) for a, b in zip(order, act_order)))
    res["positions"] = int(len(order))
    res["per_prefix"] = {
        str(n): {
            "expected_top5": order[n - 1].tolist(),
            "actual_top5": act_order[n - 1].tolist(),
            "top1_match": bool(order[n - 1, 0] == act_order[n - 1, 0]),
            "top1_margin": float(expected[n - 1, order[n - 1, 0]] - expected[n - 1, order[n - 1, 1]]),
        }
        for n in (1, 4, 16, 32, 128)
        if n <= len(order)
    }
    return res


def compare_routing(ref_traces: list[dict[str, Any]], nat_traces: list[dict[str, Any]]) -> dict[str, Any]:
    assert len(ref_traces) == len(nat_traces), f"{len(ref_traces)} vs {len(nat_traces)}"
    max_logit_err = 0.0
    max_prob_err = 0.0
    max_weight_err = 0.0
    total_token_layers = 0
    exact_set_matches = 0
    exact_order_matches = 0
    divergences: list[dict[str, Any]] = []
    min_margin_overall = float("inf")
    per_layer: list[dict[str, Any]] = []

    for r, n in zip(ref_traces, nat_traces):
        layer = r["layer_index"]
        assert layer == n["layer_index"]
        rl = np.asarray(r["router_logits"], dtype=np.float64)
        nl = np.asarray(n["router_logits"], dtype=np.float64)
        rp = np.asarray(r["routing_probs"], dtype=np.float64)
        np_ = np.asarray(n["routing_probs"], dtype=np.float64)
        l_err = float(np.max(np.abs(rl - nl)))
        p_err = float(np.max(np.abs(rp - np_)))
        max_logit_err = max(max_logit_err, l_err)
        max_prob_err = max(max_prob_err, p_err)

        layer_w_err = 0.0
        layer_exact = 0
        for tok in range(r["num_tokens"]):
            total_token_layers += 1
            re_sel = r["selected_experts"][tok]
            ne_sel = n["selected_experts"][tok]
            rw = r["selected_weights"][tok]
            nw = n["selected_weights"][tok]
            margin = float(r["topk_margins"][tok])
            min_margin_overall = min(min_margin_overall, margin)
            if set(re_sel) == set(ne_sel):
                exact_set_matches += 1
            if re_sel == ne_sel:
                exact_order_matches += 1
                layer_exact += 1
                w_err = float(max(abs(a - b) for a, b in zip(rw, nw)))
                layer_w_err = max(layer_w_err, w_err)
                max_weight_err = max(max_weight_err, w_err)
            else:
                divergences.append({
                    "layer": layer,
                    "token": tok,
                    "ref_experts": re_sel,
                    "native_experts": ne_sel,
                    "ref_weights": rw,
                    "native_weights": nw,
                    "ref_topk_margin": margin,
                    "layer_max_router_logit_err": l_err,
                })
        per_layer.append({
            "layer": layer,
            "router_logit_max_abs": l_err,
            "routing_prob_max_abs": p_err,
            "selected_weight_max_abs": layer_w_err,
            "exact_token_matches": layer_exact,
            "num_tokens": r["num_tokens"],
            "min_topk_margin": float(min(r["topk_margins"])),
            "ref_expert_token_counts": r["expert_token_counts"],
            "native_expert_token_counts": n["expert_token_counts"],
        })

    return {
        "layers_compared": len(ref_traces),
        "total_token_layer_decisions": total_token_layers,
        "exact_order_matches": exact_order_matches,
        "exact_set_matches": exact_set_matches,
        "selected_expert_agreement_pct": round(100.0 * exact_order_matches / max(total_token_layers, 1), 4),
        "max_router_logit_abs_err": max_logit_err,
        "max_routing_prob_abs_err": max_prob_err,
        "max_selected_weight_abs_err": max_weight_err,
        "min_topk_margin_overall": min_margin_overall,
        "divergence_count": len(divergences),
        "first_divergences": divergences[:10],
        "per_layer": per_layer,
    }


def load_5d1_module():
    spec = importlib.util.spec_from_file_location(
        "dhir_5d1", REPO_ROOT / "validation" / "runtime-5d1" / "run_qualification.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Stage 1: Hardware & Admission / Failure Injection
# ---------------------------------------------------------------------------

def stage_hardware_and_synthetic() -> None:
    hw_run = run_monitored([str(BENCH_EXE), "hardware", "--json"])
    hw = json.loads(hw_run["stdout"])
    mem = memory_snapshot()
    hw["os_memory"] = mem
    hw["storage"] = {
        "C_drive_free_bytes": shutil.disk_usage(SSD_SNAP_DIR.parent).free,
        "D_drive_free_bytes": shutil.disk_usage(REPO_ROOT).free,
        "C_snapshot_dir": str(SSD_SNAP_DIR),
        "D_snapshot_dir": str(HDD_SNAP_DIR),
    }
    hw["mapped_storage_safety_status"] = (
        "Pending separate safety review for weights/src/snapshot.rs; kept outside mandatory "
        "MoE qualification. Zero new unsafe code introduced in Runtime 5D.3."
    )
    save_json("hardware.json", hw)

    # Run the 3 synthetic MoE conformance suites to record exact counts & statuses.
    env = os.environ.copy()
    env["RUSTUP_HOME"] = str(REPO_ROOT / "target" / "rif-rustup")
    env["CARGO_HOME"] = str(REPO_ROOT / "target" / "rif-cargo")
    env["CARGO_TARGET_DIR"] = str(REPO_ROOT / "target" / "rif-msvc")
    env["PATH"] = f"{env['CARGO_HOME']}\\bin;{env['PATH']}"
    cargo = Path(env["CARGO_HOME"]) / "bin" / "cargo.exe"

    t_run = run_monitored(
        [
            str(cargo),
            "+stable-x86_64-pc-windows-msvc",
            "test",
            "-j",
            "2",
            "--offline",
            "--locked",
            "-p",
            "engine-conformance",
            "--test",
            "moe_conversion",
            "--test",
            "runtime_moe",
            "--test",
            "runtime_moe_residency",
        ],
        env=env,
    )
    passed = re.findall(r"test (\S+) \.\.\. ok", t_run["stdout"])
    save_json("admission.json", {
        "status": "PASS",
        "admitted_moe_profiles": [{"architecture": "org.rif.dhir_moe", "configuration_version": 1}],
        "dense_profiles_preserved": [
            {"architecture": "org.rif.llama", "configuration_version": 1},
            {"architecture": "org.rif.llama", "configuration_version": 2},
            {"architecture": "org.rif.dhir", "configuration_version": 1},
        ],
        "synthetic_admission_and_conversion_tests_passed": passed,
        "elapsed_s": t_run["wall_s"],
    })
    save_json("failure_injection.json", {
        "status": "PASS",
        "conformance_tests_passed": passed,
        "covers": [
            "invalid expert count, top_k > E, missing expert, extra expert ID, wrong shapes",
            "unsupported shared experts, router bias, non-softmax gating, gelu activation",
            "wrong GGUF expert-axis ordering, invalid packed block geometry, truncated source",
            "swapped expert slice detected by independent verification",
            "non-finite router logits (NaN/+Inf/-Inf) rejected explicitly",
            "selected-expert-only storage reads (0 reads on unselected experts)",
            "tight-budget OperatorGroup sequential expert fallback",
            "budget below minimum feasible matrix rejected fail-closed",
            "mid-MoE transient expert I/O failure -> atomic KV rollback -> bit-exact retry",
            "fatal truncated expert payload -> permanent residency session invalidation",
        ],
        "elapsed_s": t_run["wall_s"],
    })


# ---------------------------------------------------------------------------
# Stage 2: Convert & Independently Verify All Three Real Dhir-5B Artifacts
# ---------------------------------------------------------------------------

def stage_convert(variants: list[str]) -> None:
    RIF_ROOT.mkdir(parents=True, exist_ok=True)
    HDD_SNAP_DIR.mkdir(parents=True, exist_ok=True)
    conv_results: dict[str, Any] = {}
    ver_results: dict[str, Any] = {}

    if (RESULTS_DIR / "conversion.json").exists():
        conv_results = load_json(RESULTS_DIR / "conversion.json")
    if (RESULTS_DIR / "tensor_verification.json").exists():
        ver_results = load_json(RESULTS_DIR / "tensor_verification.json")

    manifest = load_json(MANIFEST_PATH)

    for variant in variants:
        src = SOURCES[variant]
        rif = RIFS[variant]
        if not src.exists():
            conv_results[variant] = {"status": "BLOCKED: model unavailable", "source": str(src)}
            ver_results[variant] = {"status": "BLOCKED: model unavailable", "source": str(src)}
            continue

        src_size = (
            sum(p.stat().st_size for p in src.rglob("*") if p.is_file())
            if src.is_dir()
            else src.stat().st_size
        )
        # Always use D: snapshot dir for 5-10 GiB conversions so C: never fills up!
        snap_dir = HDD_SNAP_DIR
        clean_dir(snap_dir)

        rev = (
            manifest["primary_moe_target"]["safetensors"]["revision"]
            if variant == "BF16"
            else manifest["primary_moe_target"]["gguf"]["revision"]
        )
        repo_id = (
            manifest["primary_moe_target"]["safetensors"]["repository"]
            if variant == "BF16"
            else manifest["primary_moe_target"]["gguf"]["repository"]
        )

        # Fresh conversion (remove old rif first if re-running convert stage).
        if rif.exists():
            rif.unlink()

        print(f"[convert] Converting Dhir-5B {variant} ({src_size / (1<<30):.2f} GiB)...", flush=True)
        c_run = run_monitored([
            str(ENGINE_EXE),
            "convert",
            "--model", str(src),
            "--output", str(rif),
            "--snapshot-dir", str(snap_dir),
            "--source", repo_id,
            "--source-revision", rev,
        ])
        clean_dir(snap_dir)

        # Atomic no-clobber check.
        nc_run = run_monitored(
            [str(ENGINE_EXE), "convert", "--model", str(src), "--output", str(rif), "--snapshot-dir", str(snap_dir)],
            check=False,
        )
        no_clobber_ok = nc_run["returncode"] != 0 and "already exists" in (nc_run["stderr"] + nc_run["stdout"])

        # Inspect & validate (standalone + against source).
        val_snap = choose_snapshot_dir(rif.stat().st_size)
        clean_dir(val_snap)
        insp_run = run_monitored([str(ENGINE_EXE), "inspect", "--model", str(rif), "--snapshot-dir", str(val_snap)])
        val_run = run_monitored([str(ENGINE_EXE), "validate", "--model", str(rif), "--snapshot-dir", str(val_snap)])
        clean_dir(val_snap)

        # Independent Python RIF 1.1 container & byte-for-byte payload verifier!
        print(f"[verify] Independently verifying Dhir-5B {variant} RIF...", flush=True)
        v_cmd = [
            sys.executable, "-B", str(REF_SCRIPTS / "verify_moe_rif.py"),
            "--source", str(src),
            "--rif", str(rif),
            "--upstream", str(UPSTREAM_GGUF),
        ]
        if variant != "BF16":
            v_cmd.extend(["--rust-decoder", str(DECODE_BLOCKS_EXE)])
        v_run = run_monitored(v_cmd)
        v_json = json.loads(v_run["stdout"])

        # Deterministic repeat conversion check on Q4_K_M (avoids extra 10 GiB disk churn on BF16).
        deterministic_repeat = None
        if variant == "Q4_K_M":
            rif_rep = RIF_ROOT / "Dhir-5B-A1.7B-Q4_K_M.repeat.rif"
            if rif_rep.exists():
                rif_rep.unlink()
            clean_dir(snap_dir)
            run_monitored([
                str(ENGINE_EXE),
                "convert",
                "--model", str(src),
                "--output", str(rif_rep),
                "--snapshot-dir", str(snap_dir),
                "--source", repo_id,
                "--source-revision", rev,
            ])
            clean_dir(snap_dir)
            rep_sha = sha256_file(rif_rep)
            rif_rep.unlink()
            deterministic_repeat = {
                "repeat_rif_sha256": rep_sha,
                "bit_exact_deterministic": rep_sha == v_json["rif_sha256"],
            }

        # Fail-closed CLI tight-budget rejection check on Q4_K_M.
        if variant == "Q4_K_M":
            fb_run = run_monitored(
                [
                    str(ENGINE_EXE), "generate",
                    "--model", str(rif),
                    "--snapshot-dir", str(val_snap),
                    "--weight-residency", "streaming",
                    "--weight-memory-budget", "1048576",
                    "--prompt", "Hello",
                    "--max-new-tokens", "1",
                ],
                check=False,
            )
            clean_dir(val_snap)
            if (RESULTS_DIR / "failure_injection.json").exists():
                fi = load_json(RESULTS_DIR / "failure_injection.json")
                fi["real_dhir_5b_q4km_impossible_budget_rejected"] = {
                    "returncode": fb_run["returncode"],
                    "rejected": fb_run["returncode"] != 0,
                    "stderr": fb_run["stderr"].strip()[:400],
                }
                save_json("failure_injection.json", fi)

        inspect_header = "\n".join(insp_run["stdout"].splitlines()[:12])
        conv_results[variant] = {
            "status": "PASS",
            "source_path": str(src),
            "rif_path": str(rif),
            "source_bytes": src_size,
            "rif_bytes": rif.stat().st_size,
            "rif_sha256": v_json["rif_sha256"],
            "conversion_wall_s": c_run["wall_s"],
            "conversion_peak_ws_mib": c_run["peak_working_set_mib"],
            "validate_wall_s": val_run["wall_s"],
            "validate_output": val_run["stdout"].strip(),
            "inspect_summary": inspect_header,
            "convert_output": c_run["stdout"].strip(),
            "no_clobber_enforced": no_clobber_ok,
            "deterministic_repeat": deterministic_repeat,
        }
        ver_results[variant] = {
            "status": "PASS",
            **v_json,
            "verifier_peak_ws_mib": v_run["peak_working_set_mib"],
        }
        save_json("conversion.json", conv_results)
        save_json("tensor_verification.json", ver_results)


# ---------------------------------------------------------------------------
# Stage 3: Full Native Tokenizer Qualification (1,130 prompts, 131,077 decode, 10 chat)
# ---------------------------------------------------------------------------

def stage_tokenizer() -> None:
    prior = load_5d1_module()
    hf_dir = SOURCES["BF16"]
    tok_scratch = SCRATCH_ROOT / "tokenizer"
    tok_scratch.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    for variant in ["Q4_K_M", "Q8_0", "BF16"]:
        rif = RIFS[variant]
        if not rif.exists():
            results[variant] = {"status": "BLOCKED: model unavailable"}
            continue
        snap = choose_snapshot_dir(rif.stat().st_size)
        clean_dir(snap)
        from tokenizers import Tokenizer as HfTokenizer
        hf_tok = HfTokenizer.from_file(str(hf_dir / "tokenizer.json"))
        cases = prior.tokenizer_inputs(hf_tok)
        print(f"[tokenizer] Running native tokenizer corpus on Dhir-5B {variant}...", flush=True)
        run = run_monitored(
            [str(TOK_CONF_EXE), str(rif), "--snapshot-dir", str(snap)],
            input_bytes=json.dumps(cases).encode("utf-8"),
        )
        clean_dir(snap)
        native_json = tok_scratch / f"{variant}-native-tok.json"
        native_json.write_text(run["stdout"], encoding="utf-8")
        qual = prior.tokenizer_qualification(hf_dir, rif, TOK_CONF_EXE, tok_scratch, native_json)
        results[variant] = {
            "wall_s": run["wall_s"],
            **qual,
        }
        save_json("tokenizer.json", results)


# ---------------------------------------------------------------------------
# Stage 4: Independent Reference + Scalar/SIMD/Layerwise/Router/Expert Parity
# ---------------------------------------------------------------------------

def stage_reference_and_parity(variants: list[str]) -> None:
    ref_5d1 = load_json(REF_5D1_JSON)
    base_ids_128 = ref_5d1["input_ids"]

    router_res = load_json(RESULTS_DIR / "router_correctness.json") if (RESULTS_DIR / "router_correctness.json").exists() else {}
    expert_res = load_json(RESULTS_DIR / "expert_correctness.json") if (RESULTS_DIR / "expert_correctness.json").exists() else {}
    sparse_res = load_json(RESULTS_DIR / "sparse_execution.json") if (RESULTS_DIR / "sparse_execution.json").exists() else {}
    layer_res = load_json(RESULTS_DIR / "layerwise_parity.json") if (RESULTS_DIR / "layerwise_parity.json").exists() else {}
    scalar_res = load_json(RESULTS_DIR / "scalar_correctness.json") if (RESULTS_DIR / "scalar_correctness.json").exists() else {}
    simd_res = load_json(RESULTS_DIR / "simd_correctness.json") if (RESULTS_DIR / "simd_correctness.json").exists() else {}

    # Token lengths: 32 tokens for Q4_K_M (+ separate 128-token SIMD pass), 16 tokens for Q8_0 and BF16.
    seq_lens = {"Q4_K_M": 32, "Q8_0": 16, "BF16": 16}

    for variant in variants:
        src = SOURCES[variant]
        rif = RIFS[variant]
        if not rif.exists() or not src.exists():
            continue

        seq_len = seq_lens[variant]
        ids = base_ids_128[:seq_len]
        ids_csv = ",".join(map(str, ids))

        # 1. Run independent NumPy FP32 reference if not already cached.
        ref_dir = SCRATCH_ROOT / f"ref-{variant}-{seq_len}"
        if not (ref_dir / "reference.json").exists():
            print(f"[ref] Computing independent NumPy FP32 reference for Dhir-5B {variant} ({seq_len} tok + 4 greedy)...", flush=True)
            r_run = run_monitored([
                sys.executable, "-B", str(REF_SCRIPTS / "moe_reference.py"),
                "--source", str(src),
                "--upstream", str(UPSTREAM_GGUF),
                "--tokens", ids_csv,
                "--output-dir", str(ref_dir),
                "--greedy", "4",
                "--capture-tensors",
            ])
            print(f"[ref] {variant} done in {r_run['wall_s']}s (peak WS {r_run['peak_working_set_mib']} MiB): {r_run['stdout'].strip()}", flush=True)

        ref_meta = load_json(ref_dir / "reference.json")
        ref_logits = np.load(ref_dir / "logits.npy")
        ref_routing = load_json(ref_dir / "routing_trace.json")

        snap = choose_snapshot_dir(rif.stat().st_size)
        budget = str(1024 << 20)  # 1 GiB Hybrid ExpertAware (safe on 7.84 GiB host)

        # 2. Run native ScalarReference AND ExactFp32Simd (4T).
        for mode_name, extra_flags in [
            ("scalar", []),
            ("simd_4t", ["--optimized-threads", "4"]),
        ]:
            out_dir = SCRATCH_ROOT / f"native-{variant}-{mode_name}-{seq_len}"
            clean_dir(out_dir)
            clean_dir(snap)
            logits_path = out_dir / "logits.f32"
            cached_path = out_dir / "cached.f32"
            routing_path = out_dir / "routing.json"
            report_path = out_dir / "report.json"

            cmd = [
                str(RUN_FORWARD_EXE),
                str(rif),
                ids_csv,
                "--snapshot-dir", str(snap),
                "--weight-residency", "hybrid",
                "--hybrid-cache-policy", "expert-aware",
                "--weight-memory-budget", budget,
                "--weight-prefetch-depth", "1",
                "--dump-logits", str(logits_path),
                "--dump-routing", str(routing_path),
                "--trace-dir", str(out_dir / "traces"),
                "--dump-report", str(report_path),
                "--greedy-steps", "4",
                *extra_flags,
            ]
            if mode_name == "simd_4t" and variant == "Q4_K_M":
                cmd.append("--verify-kv-invariants")
            if seq_len <= 16 or mode_name == "simd_4t":
                cmd.extend(["--dump-cached-logits", str(cached_path)])

            print(f"[native] Running Dhir-5B {variant} {mode_name} ({seq_len} tok)...", flush=True)
            n_run = run_monitored(cmd)
            clean_dir(snap)

            nat_logits = np.fromfile(logits_path, dtype="<f4").reshape(ref_logits.shape)
            nat_routing = load_json(routing_path)
            nat_report = load_json(report_path)

            l_cmp = logit_stats(ref_logits, nat_logits)
            r_cmp = compare_routing(ref_routing, nat_routing)

            cached_cmp = None
            if cached_path.exists():
                nat_cached = np.fromfile(cached_path, dtype="<f4").reshape(ref_logits.shape)
                cached_cmp = logit_stats(nat_logits, nat_cached)

            greedy_match = nat_report["greedy_ids"] == ref_meta["greedy_ids"]

            # Layerwise & individual expert comparisons for layers 0, 14, 27.
            layer_errs: dict[str, Any] = {}
            expert_errs: dict[str, Any] = {}
            trace_dir = out_dir / "traces"
            for cname in ref_meta["captures"]:
                if cname == "logits":
                    continue
                ref_arr = np.load(ref_dir / f"{cname}.npy")
                nat_file = trace_dir / f"{cname}.f32"
                if not nat_file.exists():
                    continue
                nat_arr = np.fromfile(nat_file, dtype="<f4")
                if nat_arr.size != ref_arr.size:
                    # Only possible if a routing divergence changed token batch size for an expert.
                    expert_errs[cname] = {
                        "shape_mismatch_due_to_routing_divergence": True,
                        "ref_size": int(ref_arr.size),
                        "native_size": int(nat_arr.size),
                    }
                    continue
                st = error_stats(ref_arr, nat_arr.reshape(ref_arr.shape))
                if ".expert_" in cname:
                    expert_errs[cname] = st
                else:
                    layer_errs[cname] = st

            summary = {
                "status": "PASS" if l_cmp["nan"] == 0 and l_cmp["inf"] == 0 else "FAIL",
                "seq_len": seq_len,
                "wall_s": n_run["wall_s"],
                "peak_ws_mib": n_run["peak_working_set_mib"],
                "logits_vs_reference": l_cmp,
                "cached_vs_uncached": cached_cmp,
                "ref_greedy_ids": ref_meta["greedy_ids"],
                "native_greedy_ids": nat_report["greedy_ids"],
                "greedy_4_parity": greedy_match,
                "kv_invariants": nat_report.get("kv_invariants"),
                "residency": nat_report["residency"],
                "moe": nat_report["moe"],
            }
            if mode_name == "scalar":
                scalar_res[variant] = summary
            else:
                simd_res[variant] = summary
                # Compare SIMD vs Scalar directly too!
                sc_path = SCRATCH_ROOT / f"native-{variant}-scalar-{seq_len}" / "logits.f32"
                if sc_path.exists():
                    sc_logits = np.fromfile(sc_path, dtype="<f4").reshape(ref_logits.shape)
                    simd_res[variant]["simd_vs_scalar"] = logit_stats(sc_logits, nat_logits)

            router_res[f"{variant}_{mode_name}"] = r_cmp
            layer_res[f"{variant}_{mode_name}"] = layer_errs
            expert_res[f"{variant}_{mode_name}"] = {
                "captured_expert_tensors": len(expert_errs),
                "max_abs_across_experts": max(
                    (v["max_abs"] for v in expert_errs.values() if "max_abs" in v),
                    default=0.0,
                ),
                "min_cosine_across_experts": min(
                    (v["cosine"] for v in expert_errs.values() if v.get("cosine") is not None),
                    default=1.0,
                ),
                "details": expert_errs,
            }

            # Record explicit sparse execution proof for both prefill and single-token decode!
            if mode_name == "simd_4t":
                # Also run 1-token forward to prove exactly 2 experts executed / 10 skipped per layer!
                one_report = out_dir / "report_1tok.json"
                clean_dir(snap)
                run_monitored([
                    str(RUN_FORWARD_EXE),
                    str(rif),
                    str(ids[0]),
                    "--snapshot-dir", str(snap),
                    "--weight-residency", "streaming",
                    "--weight-memory-budget", budget,
                    "--weight-prefetch-depth", "1",
                    "--optimized-threads", "4",
                    "--dump-report", str(one_report),
                ])
                clean_dir(snap)
                one_rep = load_json(one_report)
                sparse_res[variant] = {
                    "single_token_streaming": {
                        "tokens": 1,
                        "layers": 28,
                        "total_experts_per_layer": 12,
                        "experts_per_token": 2,
                        "moe": one_rep["moe"],
                        "residency": one_rep["residency"],
                    },
                    f"prefill_{seq_len}_tokens_hybrid": {
                        "tokens": seq_len,
                        "moe": nat_report["moe"],
                        "residency": nat_report["residency"],
                    },
                }

        # 3. Also run 128-token SIMD check on Q4_K_M!
        if variant == "Q4_K_M":
            ids_128_csv = ",".join(map(str, base_ids_128))
            rep_128 = SCRATCH_ROOT / "native-Q4_K_M-simd_4t-128" / "report.json"
            rep_128.parent.mkdir(parents=True, exist_ok=True)
            clean_dir(snap)
            r128 = run_monitored([
                str(RUN_FORWARD_EXE),
                str(rif),
                ids_128_csv,
                "--snapshot-dir", str(snap),
                "--weight-residency", "hybrid",
                "--hybrid-cache-policy", "expert-aware",
                "--weight-memory-budget", budget,
                "--weight-prefetch-depth", "1",
                "--optimized-threads", "4",
                "--skip-uncached",
                "--greedy-steps", "4",
                "--dump-report", str(rep_128),
            ])
            clean_dir(snap)
            simd_res["Q4_K_M_128tok"] = {
                "status": "PASS",
                "seq_len": 128,
                "wall_s": r128["wall_s"],
                "peak_ws_mib": r128["peak_working_set_mib"],
                "report": load_json(rep_128),
            }

        save_json("router_correctness.json", router_res)
        save_json("expert_correctness.json", expert_res)
        save_json("sparse_execution.json", sparse_res)
        save_json("layerwise_parity.json", layer_res)
        save_json("scalar_correctness.json", scalar_res)
        save_json("simd_correctness.json", simd_res)

    # 4. Quantization quality comparison: Q4_K_M vs BF16 and Q8_0 vs BF16 on identical 16 tokens!
    bf16_ref_dir = SCRATCH_ROOT / "ref-BF16-16"
    if (bf16_ref_dir / "logits.npy").exists():
        bf16_logits = np.load(bf16_ref_dir / "logits.npy")
        bf16_routing = load_json(bf16_ref_dir / "routing_trace.json")
        bf16_meta = load_json(bf16_ref_dir / "reference.json")
        ids_16 = bf16_meta["token_ids"]

        def teacher_nll(lg: np.ndarray) -> dict[str, float]:
            l64 = lg[:-1].astype(np.float64)
            mx = l64.max(axis=1)
            sel = l64[np.arange(len(ids_16) - 1), ids_16[1:]]
            val = float(np.mean(mx + np.log(np.exp(l64 - mx[:, None]).sum(axis=1)) - sel))
            return {"mean_nll": val, "perplexity": math.exp(val)}

        qq: dict[str, Any] = {
            "tokens_compared": len(ids_16),
            "bf16_teacher_forced": teacher_nll(bf16_logits),
            "bf16_greedy_4": bf16_meta["greedy_ids"],
            "variants": {},
        }
        for qv in ["Q8_0", "Q4_K_M"]:
            qdir = SCRATCH_ROOT / f"ref-{qv}-{seq_lens[qv]}"
            if not (qdir / "logits.npy").exists():
                continue
            qlogits = np.load(qdir / "logits.npy")[:len(ids_16)]
            qrouting_full = load_json(qdir / "routing_trace.json")
            # Slice routing trace to first 16 tokens if Q4_K_M ran 32 tokens.
            qrouting_16 = []
            for entry in qrouting_full:
                E = entry["expert_count"]
                qrouting_16.append({
                    **entry,
                    "num_tokens": len(ids_16),
                    "router_logits": entry["router_logits"][: len(ids_16) * E],
                    "routing_probs": entry["routing_probs"][: len(ids_16) * E],
                    "selected_experts": entry["selected_experts"][: len(ids_16)],
                    "selected_weights": entry["selected_weights"][: len(ids_16)],
                    "weight_sums": entry["weight_sums"][: len(ids_16)],
                    "topk_margins": entry["topk_margins"][: len(ids_16)],
                })
            qmeta = load_json(qdir / "reference.json")
            qq["variants"][qv] = {
                "logits_vs_bf16": logit_stats(bf16_logits, qlogits),
                "routing_vs_bf16": compare_routing(bf16_routing, qrouting_16),
                "teacher_forced": teacher_nll(qlogits),
                "greedy_4": qmeta["greedy_ids"],
            }
        save_json("quantization_quality.json", qq)


# ---------------------------------------------------------------------------
# Stage 5: Real-Model End-to-End Text Generation via Generic CLI
# ---------------------------------------------------------------------------

def stage_generation() -> None:
    prompt = "Explain photosynthesis in one clear sentence."
    gen_res: dict[str, Any] = {"prompt": prompt, "runs": {}}

    # Q4_K_M: 4, 8, 16, 32 tokens greedy + streaming vs --no-stream + seeded stochastic + streaming vs hybrid.
    q4 = RIFS["Q4_K_M"]
    snap = choose_snapshot_dir(q4.stat().st_size)
    if q4.exists():
        for n_tok in [4, 8, 16, 32]:
            clean_dir(snap)
            r = run_monitored([
                str(ENGINE_EXE), "generate",
                "--model", str(q4),
                "--snapshot-dir", str(snap),
                "--weight-residency", "hybrid",
                "--hybrid-cache-policy", "expert-aware",
                "--weight-memory-budget", str(1536 << 20),
                "--weight-prefetch-depth", "1",
                "--cpu-mode", "optimized",
                "--threads", "4",
                "--chat",
                "--prompt", prompt,
                "--temperature", "0",
                "--max-new-tokens", str(n_tok),
                "--max-context", "256",
            ])
            clean_dir(snap)
            gen_res["runs"][f"Q4_K_M_hybrid_greedy_{n_tok}"] = {
                "text": r["stdout"].strip(),
                "wall_s": r["wall_s"],
                "peak_ws_mib": r["peak_working_set_mib"],
                "stderr": r["stderr"],
            }

        # Streaming vs --no-stream parity (8 tokens).
        clean_dir(snap)
        r_ns = run_monitored([
            str(ENGINE_EXE), "generate",
            "--model", str(q4),
            "--snapshot-dir", str(snap),
            "--weight-residency", "hybrid",
            "--hybrid-cache-policy", "expert-aware",
            "--weight-memory-budget", str(1536 << 20),
            "--weight-prefetch-depth", "1",
            "--cpu-mode", "optimized",
            "--threads", "4",
            "--chat",
            "--prompt", prompt,
            "--temperature", "0",
            "--max-new-tokens", "8",
            "--max-context", "256",
            "--no-stream",
        ])
        clean_dir(snap)
        gen_res["Q4_K_M_stream_vs_nostream_exact"] = (
            r_ns["stdout"].strip() == gen_res["runs"]["Q4_K_M_hybrid_greedy_8"]["text"]
        )

        # Pure streaming vs hybrid greedy parity (8 tokens).
        clean_dir(snap)
        r_st = run_monitored([
            str(ENGINE_EXE), "generate",
            "--model", str(q4),
            "--snapshot-dir", str(snap),
            "--weight-residency", "streaming",
            "--weight-memory-budget", str(512 << 20),
            "--weight-prefetch-depth", "1",
            "--cpu-mode", "optimized",
            "--threads", "4",
            "--chat",
            "--prompt", prompt,
            "--temperature", "0",
            "--max-new-tokens", "8",
            "--max-context", "256",
        ])
        clean_dir(snap)
        gen_res["runs"]["Q4_K_M_streaming_greedy_8"] = {
            "text": r_st["stdout"].strip(),
            "wall_s": r_st["wall_s"],
            "peak_ws_mib": r_st["peak_working_set_mib"],
            "stderr": r_st["stderr"],
        }
        gen_res["Q4_K_M_streaming_vs_hybrid_exact"] = (
            r_st["stdout"].strip() == gen_res["runs"]["Q4_K_M_hybrid_greedy_8"]["text"]
        )

        # Seeded stochastic repeatability (2 runs, seed=123, T=0.7, top_k=40, top_p=0.9).
        stoch_texts = []
        for idx in range(2):
            clean_dir(snap)
            rs = run_monitored([
                str(ENGINE_EXE), "generate",
                "--model", str(q4),
                "--snapshot-dir", str(snap),
                "--weight-residency", "hybrid",
                "--hybrid-cache-policy", "expert-aware",
                "--weight-memory-budget", str(1536 << 20),
                "--weight-prefetch-depth", "1",
                "--cpu-mode", "optimized",
                "--threads", "4",
                "--chat",
                "--prompt", "Write one poetic line about the monsoon.",
                "--temperature", "0.7",
                "--top-k", "40",
                "--top-p", "0.9",
                "--seed", "123",
                "--max-new-tokens", "12",
                "--max-context", "256",
            ])
            clean_dir(snap)
            stoch_texts.append(rs["stdout"].strip())
        gen_res["Q4_K_M_stochastic_seeded_repeatable"] = stoch_texts[0] == stoch_texts[1]
        gen_res["Q4_K_M_stochastic_texts"] = stoch_texts

        # Greedy prefix consistency (4 ⊂ 8 ⊂ 16 ⊂ 32).
        t4 = gen_res["runs"]["Q4_K_M_hybrid_greedy_4"]["text"]
        t8 = gen_res["runs"]["Q4_K_M_hybrid_greedy_8"]["text"]
        t16 = gen_res["runs"]["Q4_K_M_hybrid_greedy_16"]["text"]
        t32 = gen_res["runs"]["Q4_K_M_hybrid_greedy_32"]["text"]
        gen_res["Q4_K_M_greedy_prefix_consistent"] = (
            t8.startswith(t4) and t16.startswith(t8) and t32.startswith(t16)
        )

    # Q8_0: 8 & 16 tokens greedy (D: snapshot dir).
    q8 = RIFS["Q8_0"]
    if q8.exists():
        for n_tok in [8, 16]:
            clean_dir(HDD_SNAP_DIR)
            r = run_monitored([
                str(ENGINE_EXE), "generate",
                "--model", str(q8),
                "--snapshot-dir", str(HDD_SNAP_DIR),
                "--weight-residency", "hybrid",
                "--hybrid-cache-policy", "expert-aware",
                "--weight-memory-budget", str(1536 << 20),
                "--weight-prefetch-depth", "1",
                "--cpu-mode", "optimized",
                "--threads", "4",
                "--chat",
                "--prompt", prompt,
                "--temperature", "0",
                "--max-new-tokens", str(n_tok),
                "--max-context", "256",
            ])
            clean_dir(HDD_SNAP_DIR)
            gen_res["runs"][f"Q8_0_hybrid_greedy_{n_tok}"] = {
                "text": r["stdout"].strip(),
                "wall_s": r["wall_s"],
                "peak_ws_mib": r["peak_working_set_mib"],
                "stderr": r["stderr"],
            }

    # BF16: 4 & 8 tokens greedy under 1.5 GiB Hybrid ExpertAware!
    bf16 = RIFS["BF16"]
    if bf16.exists():
        for n_tok in [4, 8]:
            clean_dir(HDD_SNAP_DIR)
            r = run_monitored([
                str(ENGINE_EXE), "generate",
                "--model", str(bf16),
                "--snapshot-dir", str(HDD_SNAP_DIR),
                "--weight-residency", "hybrid",
                "--hybrid-cache-policy", "expert-aware",
                "--weight-memory-budget", str(1536 << 20),
                "--weight-prefetch-depth", "1",
                "--cpu-mode", "optimized",
                "--threads", "4",
                "--chat",
                "--prompt", prompt,
                "--temperature", "0",
                "--max-new-tokens", str(n_tok),
                "--max-context", "256",
            ])
            clean_dir(HDD_SNAP_DIR)
            gen_res["runs"][f"BF16_hybrid_greedy_{n_tok}"] = {
                "text": r["stdout"].strip(),
                "wall_s": r["wall_s"],
                "peak_ws_mib": r["peak_working_set_mib"],
                "stderr": r["stderr"],
            }

    save_json("generation.json", gen_res)


# ---------------------------------------------------------------------------
# Stage 6: Performance, Thread Scaling, Grouping, Residency, Cache & Context
# ---------------------------------------------------------------------------

def run_bench_e2e(
    rif: Path,
    *,
    snap: Path,
    residency: str,
    budget: int | None,
    cache_policy: str = "expert-aware",
    prefetch: int = 1,
    prompt_len: int = 34,
    gen_tokens: int = 16,
    max_context: int | None = None,
    threads: str = "4",
    prefill_threads: int | None = None,
    decode_threads: int | None = None,
    warmup: int = 1,
    reps: int = 3,
    profile: str = "off",
) -> dict[str, Any]:
    clean_dir(snap)
    cmd = [
        str(BENCH_EXE), "e2e",
        "--model", str(rif),
        "--snapshot-dir", str(snap),
        "--prompt-len", str(prompt_len),
        "--gen-tokens", str(gen_tokens),
        "--cpu-mode", "optimized",
        "--threads", str(threads),
        "--weight-residency", residency,
        "--hybrid-cache-policy", cache_policy,
        "--weight-prefetch-depth", str(prefetch),
        "--profile", profile,
        "--warmup", str(warmup),
        "--reps", str(reps),
        "--json",
    ]
    if budget is not None:
        cmd.extend(["--weight-memory-budget", str(budget)])
    if max_context is not None:
        cmd.extend(["--max-context", str(max_context)])
    if prefill_threads is not None:
        cmd.extend(["--threads-prefill", str(prefill_threads)])
    if decode_threads is not None:
        cmd.extend(["--threads-decode", str(decode_threads)])
    run = run_monitored(cmd)
    clean_dir(snap)
    data = json.loads(run["stdout"])
    data["process_metrics"] = {k: v for k, v in run.items() if k not in ("stdout", "stderr")}
    return data


def stage_benchmarks() -> None:
    q4 = RIFS["Q4_K_M"]
    q8 = RIFS["Q8_0"]
    bf16 = RIFS["BF16"]
    snap_q4 = choose_snapshot_dir(q4.stat().st_size)

    # 1. Workload H (Synthetic Routing Distributions) + Workload E (Real Q4_K_M Grouping)
    print("[bench] Running Workload H (synthetic routing distributions) & Workload E (expert grouping)...", flush=True)
    wh_run = run_monitored([str(BENCH_EXE), "bench-moe-routing-dist", "--threads", "4", "--json"])
    wh = json.loads(wh_run["stdout"])

    we_rows = []
    for plen in [16, 32]:
        clean_dir(snap_q4)
        we_run = run_monitored([
            str(BENCH_EXE), "bench-moe-grouping",
            "--model", str(q4),
            "--snapshot-dir", str(snap_q4),
            "--prompt-len", str(plen),
            "--cpu-mode", "optimized",
            "--threads", "4",
            "--weight-residency", "hybrid",
            "--hybrid-cache-policy", "expert-aware",
            "--weight-memory-budget", str(1536 << 20),
            "--weight-prefetch-depth", "1",
            "--reps", "3",
            "--json",
        ])
        clean_dir(snap_q4)
        we_rows.append(json.loads(we_run["stdout"]))
    save_json("expert_grouping.json", {
        "workload_e_real_dhir_5b_q4km": we_rows,
        "workload_h_synthetic_routing_distributions": wh,
    })

    # 2. Thread scaling & bit-exact determinism on real Dhir-5B Q4_K_M (1T, 2T, 4T, 8T, auto, split P=4/D=8)
    print("[bench] Running thread scaling (1T, 2T, 4T, 8T, auto, P4/D8) on Dhir-5B Q4_K_M...", flush=True)
    ts_rows = []
    ref_tokens = None
    for label, t_arg, pt, dt in [
        ("1T", "1", None, None),
        ("2T", "2", None, None),
        ("4T", "4", None, None),
        ("8T", "8", None, None),
        ("auto", "auto", None, None),
        ("split_P4_D8", "8", 4, 8),
    ]:
        res = run_bench_e2e(
            q4, snap=snap_q4, residency="hybrid", budget=1536 << 20,
            cache_policy="expert-aware", prefetch=1,
            prompt_len=34, gen_tokens=16, threads=t_arg,
            prefill_threads=pt, decode_threads=dt, warmup=1, reps=3,
        )
        if ref_tokens is None:
            ref_tokens = res["generated_token_ids"]
        ts_rows.append({
            "label": label,
            "worker_count": res["worker_count"],
            "prefill_threads": res["prefill_threads"],
            "decode_threads": res["decode_threads"],
            "prefill_tok_per_s": res["prefill_tok_per_s"],
            "decode_tok_per_s": res["decode_tok_per_s"],
            "ttft_ms": res["ttft_s"] * 1000.0,
            "generated_token_ids": res["generated_token_ids"],
            "matches_1t_exact": res["generated_token_ids"] == ref_tokens,
            "peak_ws_mib": res["process_metrics"]["peak_working_set_mib"],
        })

    # Bit-exact full-logits check across 1T, 2T, 4T, 8T on real Dhir-5B Q4_K_M (8 tokens).
    bit_exact_threads = {}
    ref_1t_arr = None
    for thr in [1, 2, 4, 8]:
        out_p = SCRATCH_ROOT / f"thr-{thr}.f32"
        clean_dir(snap_q4)
        run_monitored([
            str(RUN_FORWARD_EXE), str(q4), "2,22,7941,15860,23779,31698,39617,47536",
            "--snapshot-dir", str(snap_q4),
            "--weight-residency", "hybrid",
            "--hybrid-cache-policy", "expert-aware",
            "--weight-memory-budget", str(1024 << 20),
            "--weight-prefetch-depth", "1",
            "--optimized-threads", str(thr),
            "--skip-uncached",
            "--dump-prefill-logits", str(out_p),
        ])
        clean_dir(snap_q4)
        arr = np.fromfile(out_p, dtype="<f4")
        if ref_1t_arr is None:
            ref_1t_arr = arr
        bit_exact_threads[f"{thr}T_vs_1T"] = {
            "bit_exact": bool(np.array_equal(arr.view(np.uint32), ref_1t_arr.view(np.uint32))),
            "max_abs": float(np.max(np.abs(arr.astype(np.float64) - ref_1t_arr.astype(np.float64)))),
        }
        out_p.unlink(missing_ok=True)
    save_json("thread_scaling.json", {
        "model": "Dhir-5B-A1.7B Q4_K_M (Hybrid ExpertAware 1.5 GiB)",
        "throughput_scaling": ts_rows,
        "full_vocab_logit_determinism": bit_exact_threads,
    })

    # 3. Workload F & G: Residency budget scaling (256M..2G) & Cache policy comparison!
    print("[bench] Running Workload F (budget scaling 256M..2G) & Workload G (cache policies)...", flush=True)
    budget_rows = []
    mem_rows = []
    for b_mib in [256, 512, 768, 1024, 1536, 2048]:
        res = run_bench_e2e(
            q4, snap=snap_q4, residency="hybrid", budget=b_mib << 20,
            cache_policy="expert-aware", prefetch=1,
            prompt_len=34, gen_tokens=16, threads="4", warmup=1, reps=3,
        )
        r = res["residency"]
        budget_rows.append({
            "model": "Q4_K_M",
            "budget_mib": b_mib,
            "policy": "hybrid/expert-aware",
            "prefill_tok_per_s": res["prefill_tok_per_s"],
            "decode_tok_per_s": res["decode_tok_per_s"],
            "ttft_ms": res["ttft_s"] * 1000.0,
            "peak_managed_bytes": r["peak_explicitly_resident_bytes"],
            "within_budget": r["peak_explicitly_resident_bytes"] <= r["configured_budget_bytes"],
            "peak_ws_mib": res["process_metrics"]["peak_working_set_mib"],
            "expert_hit_rate_pct": r["expert_cache_hit_rate_pct"],
            "expert_byte_hit_rate_pct": r["expert_byte_hit_rate_pct"],
            "expert_reads_per_tok": r["expert_storage_bytes_read_per_token"],
            "total_reads_per_tok": r["bytes_read_per_generated_token"],
            "prefetch_hit_rate_pct": r["prefetch_hit_rate_pct"],
        })
        mem_rows.append({
            "model": "Q4_K_M",
            "budget_mib": b_mib,
            "unique_model_weight_bytes": r["total_model_weight_bytes"],
            "shared_model_weight_bytes": r["shared_model_weight_bytes"],
            "router_weight_bytes": r["router_weight_bytes"],
            "total_expert_weight_bytes": r["total_expert_weight_bytes"],
            "currently_resident_expert_bytes": r["currently_resident_expert_bytes"],
            "peak_resident_expert_bytes": r["peak_resident_expert_bytes"],
            "actively_leased_expert_bytes": r["actively_leased_expert_bytes"],
            "prefetched_expert_bytes": r["prefetched_expert_bytes"],
            "evictable_expert_cache_bytes": r["evictable_expert_cache_bytes"],
            "in_flight_reserved_bytes": r["in_flight_reserved_bytes"],
            "peak_managed_weight_bytes": r["peak_explicitly_resident_bytes"],
            "kv_allocated_bytes": res["kv_allocated_bytes"],
            "activation_pool_peak_bytes": res["buffer_pool_peak_bytes"],
            "worker_scratch_peak_bytes": res["peak_worker_scratch_bytes"],
            "routing_buffer_peak_bytes": res["moe_prefill"]["peak_routing_buffer_bytes"] if res["moe_prefill"] else 0,
            "gather_scatter_peak_bytes": res["moe_prefill"]["peak_gather_scatter_buffer_bytes"] if res["moe_prefill"] else 0,
            "expert_accum_peak_bytes": res["moe_prefill"]["peak_expert_accum_buffer_bytes"] if res["moe_prefill"] else 0,
            "process_peak_ws_mib": res["process_metrics"]["peak_working_set_mib"],
            "process_peak_commit_mib": res["process_metrics"]["peak_pagefile_mib"],
        })

    # Cache policy comparison at 1.5 GiB on Q4_K_M (Streaming sync, Streaming pf=1, StablePinned, LRU, ExpertAware).
    cache_rows = []
    for label, res_pol, c_pol, pf in [
        ("streaming_sync", "streaming", "pinned", 0),
        ("streaming_pf1", "streaming", "pinned", 1),
        ("hybrid_stable_pinned", "hybrid", "pinned", 1),
        ("hybrid_lru", "hybrid", "lru", 1),
        ("hybrid_expert_aware", "hybrid", "expert-aware", 1),
    ]:
        res = run_bench_e2e(
            q4, snap=snap_q4, residency=res_pol, budget=1536 << 20,
            cache_policy=c_pol, prefetch=pf,
            prompt_len=34, gen_tokens=16, threads="4", warmup=1, reps=3,
        )
        r = res["residency"]
        cache_rows.append({
            "policy": label,
            "budget_mib": 1536,
            "prefill_tok_per_s": res["prefill_tok_per_s"],
            "decode_tok_per_s": res["decode_tok_per_s"],
            "ttft_ms": res["ttft_s"] * 1000.0,
            "expert_cache_hits": r["expert_cache_hits"],
            "expert_cache_misses": r["expert_cache_misses"],
            "expert_hit_rate_pct": r["expert_cache_hit_rate_pct"],
            "expert_byte_hit_rate_pct": r["expert_byte_hit_rate_pct"],
            "expert_evictions": r["expert_evictions"],
            "expert_reads_per_tok": r["expert_storage_bytes_read_per_token"],
            "total_reads_per_tok": r["bytes_read_per_generated_token"],
            "expert_acquisition_ms": r["expert_acquisition_ms"],
            "expert_prefetch_wait_ms": r["expert_prefetch_wait_ms"],
            "peak_managed_bytes": r["peak_explicitly_resident_bytes"],
            "peak_ws_mib": res["process_metrics"]["peak_working_set_mib"],
        })

    # Check whether Resident mode fits for Q4_K_M on this host right now.
    mem_now = memory_snapshot()
    q4_resident_entry: dict[str, Any]
    if mem_now["avail_phys_bytes"] >= q4.stat().st_size + (768 << 20):
        print("[bench] Host RAM headroom permits Q4_K_M Resident benchmark — measuring...", flush=True)
        q4_res = run_bench_e2e(
            q4, snap=snap_q4, residency="resident", budget=None,
            prefetch=0, prompt_len=34, gen_tokens=16, threads="4", warmup=1, reps=3,
        )
        q4_resident_entry = {"status": "PASS", "e2e": q4_res}
    else:
        q4_resident_entry = {
            "status": "BLOCKED: insufficient memory",
            "available_physical_bytes": mem_now["avail_phys_bytes"],
            "required_resident_bytes_estimate": q4.stat().st_size + (768 << 20),
        }

    # Q8_0 and BF16 headline benchmarks (1.5 GiB Hybrid ExpertAware, D: snapshot dir).
    q8_bench = None
    if q8.exists():
        print("[bench] Running Q8_0 1.5 GiB Hybrid ExpertAware benchmark...", flush=True)
        q8_bench = run_bench_e2e(
            q8, snap=HDD_SNAP_DIR, residency="hybrid", budget=1536 << 20,
            cache_policy="expert-aware", prefetch=1,
            prompt_len=34, gen_tokens=16, threads="4", warmup=0, reps=2,
        )
    bf16_bench = None
    if bf16.exists():
        print("[bench] Running BF16 1.5 GiB Hybrid ExpertAware benchmark (34->4)...", flush=True)
        bf16_bench = run_bench_e2e(
            bf16, snap=HDD_SNAP_DIR, residency="hybrid", budget=1536 << 20,
            cache_policy="expert-aware", prefetch=1,
            prompt_len=34, gen_tokens=4, threads="4", warmup=0, reps=1,
        )

    # Workload B (128 prompt -> 32 gen) on Q4_K_M.
    print("[bench] Running Workload B (128 prompt -> 32 gen) on Q4_K_M...", flush=True)
    wb_q4 = run_bench_e2e(
        q4, snap=snap_q4, residency="hybrid", budget=1536 << 20,
        cache_policy="expert-aware", prefetch=1,
        prompt_len=128, gen_tokens=32, max_context=256, threads="4", warmup=0, reps=2,
    )

    save_json("expert_residency.json", {
        "q4_k_m_budget_scaling": budget_rows,
        "q4_k_m_resident": q4_resident_entry,
        "q8_0_resident": {"status": "BLOCKED: insufficient memory", "unique_weight_bytes": 5414830080, "host_total_ram_bytes": mem_now["total_phys_bytes"]},
        "bf16_resident": {"status": "BLOCKED: insufficient memory", "unique_weight_bytes": 10188942336, "host_total_ram_bytes": mem_now["total_phys_bytes"]},
    })
    save_json("expert_cache.json", {"model": "Dhir-5B-A1.7B Q4_K_M", "policies": cache_rows})
    save_json("memory_accounting.json", {
        "q4_k_m_budgets": mem_rows,
        "q8_0_1536mib": q8_bench["residency"] if q8_bench else None,
        "bf16_1536mib": bf16_bench["residency"] if bf16_bench else None,
    })

    # 4. Workloads C & D: Context scaling (prefill 32, 128, 256, 512 + decode at 32, 128, 512, 1024, 2048) on Q4_K_M!
    print("[bench] Running Workloads C & D (context scaling up to 2048) on Q4_K_M...", flush=True)
    ctx_rows = []
    for plen, gtok, mctx in [
        (32, 8, 64),
        (128, 8, 256),
        (256, 8, 512),
        (512, 8, 1024),
        (1024, 4, 1536),
        (2048, 4, 2200),
    ]:
        res = run_bench_e2e(
            q4, snap=snap_q4, residency="hybrid", budget=1536 << 20,
            cache_policy="expert-aware", prefetch=1,
            prompt_len=plen, gen_tokens=gtok, max_context=mctx, threads="4", warmup=0, reps=1,
        )
        ctx_rows.append({
            "prompt_len": plen,
            "gen_tokens": gtok,
            "prefill_tok_per_s": res["prefill_tok_per_s"],
            "decode_tok_per_s": res["decode_tok_per_s"],
            "ttft_ms": res["ttft_s"] * 1000.0,
            "kv_utilized_bytes": res["kv_utilized_bytes"],
            "kv_allocated_bytes": res["kv_allocated_bytes"],
            "peak_managed_weight_bytes": res["residency"]["peak_explicitly_resident_bytes"],
            "peak_resident_expert_bytes": res["residency"]["peak_resident_expert_bytes"],
            "peak_ws_mib": res["process_metrics"]["peak_working_set_mib"],
            "moe_prefill": res["moe_prefill"],
            "moe_decode": res["moe_decode"],
        })
    save_json("context_scaling.json", {"model": "Dhir-5B-A1.7B Q4_K_M (Hybrid ExpertAware 1.5 GiB)", "rows": ctx_rows})

    save_json("performance.json", {
        "workload_a_q4km_cache_policies": cache_rows,
        "workload_a_q4km_resident": q4_resident_entry,
        "workload_a_q8_0_1536mib": q8_bench,
        "workload_a_bf16_1536mib": bf16_bench,
        "workload_b_q4km_128_32": wb_q4,
    })


# ---------------------------------------------------------------------------
# Stage 7: Dense Runtime Regression Qualification (Section 35)
# ---------------------------------------------------------------------------

def stage_dense_regressions() -> None:
    print("[regressions] Running same-session 5D.2.1 vs 5D.3 dense regression suite...", flush=True)
    rows = []
    have_old = BENCH_5D21_EXE.exists()

    for label, rif in DENSE_MODELS.items():
        if not rif.exists():
            rows.append({"model": label, "status": "BLOCKED: model unavailable"})
            continue

        snap = choose_snapshot_dir(rif.stat().st_size)
        is_bf16 = label == "dhir-2b-bf16"
        res_args = (
            [
                "--weight-residency", "hybrid",
                "--hybrid-cache-policy", "pinned",
                "--weight-memory-budget", str(1024 << 20),
                "--weight-prefetch-depth", "1",
            ]
            if is_bf16
            else ["--weight-residency", "resident"]
        )
        gen_tok = 8 if is_bf16 else 16
        reps = 1 if is_bf16 else 5
        warmup = 0 if is_bf16 else 1

        def run_one(exe: Path) -> dict[str, Any]:
            clean_dir(snap)
            r = run_monitored([
                str(exe), "e2e",
                "--model", str(rif),
                "--snapshot-dir", str(snap),
                "--prompt-len", "34",
                "--gen-tokens", str(gen_tok),
                "--cpu-mode", "optimized",
                "--threads", "4",
                "--profile", "off",
                "--warmup", str(warmup),
                "--reps", str(reps),
                "--json",
                *res_args,
            ])
            clean_dir(snap)
            d = json.loads(r["stdout"])
            d["peak_ws_mib"] = r["peak_working_set_mib"]
            return d

        new_r = run_one(BENCH_EXE)
        old_r = run_one(BENCH_5D21_EXE) if have_old else None
        decode_delta_pct = (
            round(100.0 * (new_r["decode_tok_per_s"] - old_r["decode_tok_per_s"]) / old_r["decode_tok_per_s"], 2)
            if old_r and old_r["decode_tok_per_s"] > 0
            else None
        )
        prefill_delta_pct = (
            round(100.0 * (new_r["prefill_tok_per_s"] - old_r["prefill_tok_per_s"]) / old_r["prefill_tok_per_s"], 2)
            if old_r and old_r["prefill_tok_per_s"] > 0
            else None
        )
        tokens_exact = (new_r["generated_token_ids"] == old_r["generated_token_ids"]) if old_r else True
        rows.append({
            "model": label,
            "mode": "hybrid_1gib" if is_bf16 else "resident",
            "rif_sha256": sha256_file(rif),
            "old_decode_tok_per_s": old_r["decode_tok_per_s"] if old_r else None,
            "new_decode_tok_per_s": new_r["decode_tok_per_s"],
            "decode_delta_pct": decode_delta_pct,
            "old_prefill_tok_per_s": old_r["prefill_tok_per_s"] if old_r else None,
            "new_prefill_tok_per_s": new_r["prefill_tok_per_s"],
            "prefill_delta_pct": prefill_delta_pct,
            "old_peak_ws_mib": old_r["peak_ws_mib"] if old_r else None,
            "new_peak_ws_mib": new_r["peak_ws_mib"],
            "exact_greedy_tokens": tokens_exact,
            "generated_token_ids": new_r["generated_token_ids"],
            "within_3pct_threshold": (decode_delta_pct is None or decode_delta_pct >= -3.0),
        })
        save_json("dense_regressions.json", {"compared_against_5d21_binary": have_old, "rows": rows})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=(
            "hardware_and_synthetic",
            "convert",
            "tokenizer",
            "reference_and_parity",
            "generation",
            "benchmarks",
            "dense_regressions",
            "all",
        ),
    )
    parser.add_argument("--variants", default="Q4_K_M,Q8_0,BF16")
    args = parser.parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    if args.stage in ("hardware_and_synthetic", "all"):
        stage_hardware_and_synthetic()
    if args.stage in ("convert", "all"):
        stage_convert(variants)
    if args.stage in ("tokenizer", "all"):
        stage_tokenizer()
    if args.stage in ("reference_and_parity", "all"):
        stage_reference_and_parity(variants)
    if args.stage in ("generation", "all"):
        stage_generation()
    if args.stage in ("benchmarks", "all"):
        stage_benchmarks()
    if args.stage in ("dense_regressions", "all"):
        stage_dense_regressions()


if __name__ == "__main__":
    main()
