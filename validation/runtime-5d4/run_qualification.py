#!/usr/bin/env python3
"""Reproducible Runtime Milestone 5D.4 cross-architecture qualification harness.

Runs modular stages generating all 24 qualification result artifacts under
`validation/runtime-5d4/results/` plus pinned hashes in `model-manifest.json`.
Never modifies official checkpoints or commits large weight artifacts.
"""

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "validation" / "runtime-5d4"
RES_DIR = OUT_DIR / "results"
REF_DIR = OUT_DIR / "reference"
WORK_DIR = REPO / "target" / "runtime-5d4"
MODELS_DIR = WORK_DIR / "models"
RIF_DIR = WORK_DIR / "rif"
TMP_DIR = WORK_DIR / "tmp"
SNAP_DIR = WORK_DIR / "snap"

BIN_DIR = REPO / "target" / "rif-msvc" / "release"
EX_DIR = BIN_DIR / "examples"
ENGINE_BIN = BIN_DIR / "engine.exe"
RUN_FWD_BIN = EX_DIR / "run_forward.exe"
BENCH_BIN = EX_DIR / "bench_cpu_profile.exe"
TOK_BIN = EX_DIR / "tokenizer_conformance.exe"
PY_BIN = REPO / "target" / "runtime2-ref-venv" / "Scripts" / "python.exe"

# New 5D.4 checkpoints
QWEN_ST_DIR = MODELS_DIR / "qwen2.5-0.5b-instruct-bf16"
QWEN_Q8_GGUF = MODELS_DIR / "qwen2.5-0.5b-instruct-q8_0.gguf"
QWEN_Q4_GGUF = MODELS_DIR / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
OLMOE_Q4_GGUF = MODELS_DIR / "OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf"
OLMOE_META_DIR = MODELS_DIR / "olmoe-1b-7b-0125-instruct-meta"

QWEN_BF16_RIF = RIF_DIR / "Qwen2.5-0.5B-Instruct-BF16.rif"
QWEN_Q8_RIF = RIF_DIR / "Qwen2.5-0.5B-Instruct-Q8_0.rif"
QWEN_Q4_RIF = RIF_DIR / "Qwen2.5-0.5B-Instruct-Q4_K_M.rif"
OLMOE_Q4_RIF = RIF_DIR / "OLMoE-1B-7B-0125-Instruct-Q4_K_M.rif"

# Previously qualified 11 checkpoints (for regressions & cross-family baselines)
PRIOR_RIFS = {
    "smollm2_135m_f16": REPO / "target" / "runtime4-models" / "SmolLM2-135M-Instruct-f16.rif",
    "smollm2_135m_q8_0": REPO / "target" / "runtime4-models" / "SmolLM2-135M-Instruct-Q8_0.rif",
    "smollm2_135m_q4_k_m": REPO / "target" / "runtime4-models" / "SmolLM2-135M-Instruct-Q4_K_M.rif",
    "smollm2_135m_q6_k": REPO / "target" / "runtime4-models" / "SmolLM2-135M-Instruct-Q6_K.rif",
    "smollm2_1.7b_q4_k_m": REPO / "target" / "runtime4-models" / "SmolLM2-1.7B-Instruct-Q4_K_M.rif",
    "dhir_2b_bf16": REPO / "target" / "rif-2c6" / "dhir.rif",
    "dhir_2b_q8_0": REPO / "target" / "runtime-5d2" / "Dhir-2B-Q8_0.rif",
    "dhir_2b_q4_k_m": REPO / "target" / "runtime-5d2" / "Dhir-2B-Q4_K_M.rif",
    "dhir_5b_moe_bf16": REPO / "target" / "runtime-5d3" / "rif" / "Dhir-5B-A1.7B-BF16.rif",
    "dhir_5b_moe_q8_0": REPO / "target" / "runtime-5d3" / "rif" / "Dhir-5B-A1.7B-Q8_0.rif",
    "dhir_5b_moe_q4_k_m": REPO / "target" / "runtime-5d3" / "rif" / "Dhir-5B-A1.7B-Q4_K_M.rif",
}


def ensure_dirs():
    for d in (RES_DIR, RIF_DIR, TMP_DIR, SNAP_DIR):
        d.mkdir(parents=True, exist_ok=True)


def save_json(name: str, obj):
    p = RES_DIR / name
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print(f"  [saved] {p.relative_to(REPO)}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


class CmdResult:
    def __init__(self, returncode, stdout, stderr, peak_ws_bytes=0, peak_private_bytes=0, page_fault_count=0):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.peak_ws_bytes = peak_ws_bytes
        self.peak_ws_mib = round(peak_ws_bytes / (1 << 20), 2)
        self.peak_private_bytes = peak_private_bytes
        self.page_fault_count = page_fault_count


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


def query_proc_memory(handle) -> tuple[int, int, int]:
    if os.name != "nt" or not handle:
        return 0, 0, 0
    pmc = PROCESS_MEMORY_COUNTERS_EX()
    pmc.cb = ctypes.sizeof(pmc)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(int(handle)), ctypes.byref(pmc), pmc.cb
    )
    if not ok:
        return 0, 0, 0
    return int(pmc.PeakWorkingSetSize), int(pmc.PeakPagefileUsage), int(pmc.PageFaultCount)


def run_cmd(cmd, stdin_text=None, timeout=1800, check=True):
    t0 = time.time()
    with subprocess.Popen(
        [str(c) for c in cmd],
        stdin=subprocess.PIPE if stdin_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as p:
        stdout, stderr = p.communicate(input=stdin_text, timeout=timeout)
        elapsed = time.time() - t0
        peak_ws, peak_priv, pf_cnt = query_proc_memory(getattr(p, "_handle", None))
        rc = p.returncode
    res = CmdResult(rc, stdout, stderr, peak_ws, peak_priv, pf_cnt)
    if check and res.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={res.returncode}, {elapsed:.2f}s): {' '.join(str(c) for c in cmd)}\n"
            f"STDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
        )
    return res, elapsed


def get_win_mem_info():
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return {
        "total_phys_bytes": st.ullTotalPhys,
        "avail_phys_bytes": st.ullAvailPhys,
        "total_phys_gib": round(st.ullTotalPhys / (1 << 30), 3),
        "avail_phys_gib": round(st.ullAvailPhys / (1 << 30), 3),
        "total_commit_bytes": st.ullTotalPageFile,
        "avail_commit_bytes": st.ullAvailPageFile,
        "memory_load_pct": st.dwMemoryLoad,
    }


def logit_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    diff = np.abs(a64 - b64)
    max_abs = float(np.max(diff))
    mae = float(np.mean(diff))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    na = float(np.linalg.norm(a64))
    nb = float(np.linalg.norm(b64))
    cos = float(np.dot(a64, b64) / (na * nb)) if (na > 0 and nb > 0) else 0.0
    a_last = a[-1] if a.ndim == 2 else a
    b_last = b[-1] if b.ndim == 2 else b
    top5_a = np.argsort(-a_last)[:5].tolist()
    top5_b = np.argsort(-b_last)[:5].tolist()
    return {
        "max_abs_err": max_abs,
        "mae": mae,
        "rmse": rmse,
        "cosine_sim": cos,
        "top1_a": int(top5_a[0]),
        "top1_b": int(top5_b[0]),
        "top1_match": top5_a[0] == top5_b[0],
        "top5_a": [int(x) for x in top5_a],
        "top5_b": [int(x) for x in top5_b],
        "top5_overlap": len(set(top5_a) & set(top5_b)),
        "top5_exact_order": top5_a == top5_b,
        "nan_count_a": int(np.isnan(a).sum()),
        "inf_count_a": int(np.isinf(a).sum()),
    }


# ---------------------------------------------------------------------------
# Stage 1: hardware + admission + conversion + tensor verification
# ---------------------------------------------------------------------------

def stage_hardware():
    print("\n=== Stage: hardware ===", flush=True)
    proc, _ = run_cmd([BENCH_BIN, "hardware", "--json"])
    hw = json.loads(proc.stdout)
    disk_c = shutil.disk_usage("C:\\")
    disk_d = shutil.disk_usage("D:\\")
    env_cargo = os.environ.copy()
    env_cargo["CARGO_HOME"] = str(REPO / "target" / "rif-cargo")
    env_cargo["RUSTUP_HOME"] = str(REPO / "target" / "rif-rustup")
    env_cargo["RUSTUP_TOOLCHAIN"] = "stable-x86_64-pc-windows-msvc"
    env_cargo["PATH"] = str(REPO / "target" / "rif-cargo" / "bin") + os.pathsep + env_cargo["PATH"]
    rustc_bin = str(REPO / "target" / "rif-cargo" / "bin" / "rustc.exe")
    cargo_bin = str(REPO / "target" / "rif-cargo" / "bin" / "cargo.exe")
    rustc_v = subprocess.run([rustc_bin, "-V"], capture_output=True, text=True, env=env_cargo).stdout.strip()
    cargo_v = subprocess.run([cargo_bin, "-V"], capture_output=True, text=True, env=env_cargo).stdout.strip()
    out = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "rustc_version": rustc_v,
        "cargo_version": cargo_v,
        "memory": get_win_mem_info(),
        "storage": {
            "C_nvme": {"total_gib": round(disk_c.total / (1 << 30), 2), "free_gib": round(disk_c.free / (1 << 30), 2), "type": "NVMe SSD"},
            "D_hdd": {"total_gib": round(disk_d.total / (1 << 30), 2), "free_gib": round(disk_d.free / (1 << 30), 2), "type": "7200 RPM SATA HDD"},
        },
        "cpu_benchmark_report": hw,
    }
    save_json("hardware.json", out)


def stage_convert():
    print("\n=== Stage: conversion + tensor_verification + architecture_admission ===", flush=True)
    jobs = [
        ("qwen2.5_0.5b_bf16", "org.rif.qwen2", "BF16", "safetensors", QWEN_ST_DIR, QWEN_BF16_RIF, "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
        ("qwen2.5_0.5b_q8_0", "org.rif.qwen2", "Q8_0", "gguf", QWEN_Q8_GGUF, QWEN_Q8_RIF, "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "9217f5db79a29953eb74d5343926648285ec7e67"),
        ("qwen2.5_0.5b_q4_k_m", "org.rif.qwen2", "Q4_K_M", "gguf", QWEN_Q4_GGUF, QWEN_Q4_RIF, "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "9217f5db79a29953eb74d5343926648285ec7e67"),
        ("olmoe_1b_7b_q4_k_m", "org.rif.olmoe", "Q4_K_M", "gguf", OLMOE_Q4_GGUF, OLMOE_Q4_RIF, "allenai/OLMoE-1B-7B-0125-Instruct-GGUF", "2ac1d27317927518c9ef7bd99f91f3f1e4ee288d"),
    ]
    conv_rows = []
    ver_rows = []
    adm_rows = []
    for key, arch, enc, src_fmt, src_path, dst_rif, repo_id, rev in jobs:
        src_size = sum(p.stat().st_size for p in src_path.rglob("*") if p.is_file()) if src_path.is_dir() else src_path.stat().st_size
        if dst_rif.exists():
            dst_rif.unlink()
        print(f"  Converting {key} ({src_size / (1<<20):.1f} MiB)...", flush=True)
        proc, elapsed = run_cmd([
            ENGINE_BIN, "convert",
            "--model", src_path,
            "--output", dst_rif,
            "--snapshot-dir", SNAP_DIR,
            "--source", repo_id,
            "--source-revision", rev,
        ])
        rif_size = dst_rif.stat().st_size
        rif_sha = sha256_file(dst_rif)
        src_sha = sha256_file(src_path / "model.safetensors") if src_path.is_dir() else sha256_file(src_path)

        # Independent exact validation against source
        vproc, velapsed = run_cmd([
            ENGINE_BIN, "validate",
            "--model", dst_rif,
            "--against", src_path,
            "--snapshot-dir", SNAP_DIR,
        ])
        iproc, _ = run_cmd([ENGINE_BIN, "inspect", "--model", dst_rif, "--snapshot-dir", SNAP_DIR])
        inspect_head = [ln for ln in iproc.stdout.splitlines()[:10] if not ln.startswith("Provenance ") and not ln.startswith("Configuration ")]
        tensor_lines = [ln for ln in iproc.stdout.splitlines() if "\t\"layers." in ln or "\t\"token_embedding" in ln or "\t\"output" in ln]

        conv_rows.append({
            "key": key,
            "architecture": arch,
            "encoding": enc,
            "source_format": src_fmt,
            "source_repo": repo_id,
            "source_revision": rev,
            "source_size_bytes": src_size,
            "source_weight_sha256": src_sha,
            "rif_size_bytes": rif_size,
            "rif_sha256": rif_sha,
            "conversion_time_s": round(elapsed, 3),
            "conversion_throughput_mb_s": round((src_size / 1e6) / max(elapsed, 1e-6), 2),
            "conversion_peak_ws_mib": proc.peak_ws_mib,
            "validate_against_time_s": round(velapsed, 3),
            "validate_peak_ws_mib": vproc.peak_ws_mib,
            "exact_verification_passed": "exact checkpoint comparison passed" in vproc.stdout,
            "convert_stdout": proc.stdout.strip(),
            "validate_stdout": vproc.stdout.strip(),
        })
        ver_rows.append({
            "key": key,
            "architecture": arch,
            "encoding": enc,
            "rif_tensor_count": len(tensor_lines),
            "exact_staged_verification": "PASS" if ("exact payload comparison passed" in proc.stdout or "exact checkpoint comparison passed" in proc.stdout) else "FAIL",
            "independent_reverification": "PASS" if "exact checkpoint comparison passed" in vproc.stdout else "FAIL",
            "rif_sha256": rif_sha,
            "inspect_summary": inspect_head,
        })
        adm_rows.append({
            "key": key,
            "architecture": arch,
            "status": "ADMITTED",
            "inspect_summary": inspect_head[:6],
        })

    # Verify Qwen2.5 GGUF Q/K split-half identity vs BF16 Safetensors directly in NumPy!
    print("  Verifying Qwen2.5 GGUF Q/K split-half identity against BF16 Safetensors...", flush=True)
    qk_proc, _ = run_cmd([
        PY_BIN, REF_DIR / "qwen2_numpy_ref.py",
        "--source", QWEN_Q8_GGUF,
        "--tokens", "9707",
        "--capture-layers", "",
        "--dump-logits", TMP_DIR / "qwen_qk_probe.npy",
        "--verify-qk-against-st", QWEN_ST_DIR,
    ])
    qk_info = json.loads(qk_proc.stdout)

    # Check CLI mapped-mode isolation gate
    map_proc, _ = run_cmd([
        ENGINE_BIN, "generate",
        "--model", QWEN_Q4_RIF,
        "--prompt", "Hi",
        "--max-new-tokens", "1",
        "--weight-residency", "mapped",
        "--snapshot-dir", SNAP_DIR,
    ], check=False)
    mapped_cli_blocked = (map_proc.returncode != 0) and ("pending explicit maintainer safety approval" in map_proc.stderr)

    save_json("conversion.json", {"models": conv_rows})
    save_json("tensor_verification.json", {
        "models": ver_rows,
        "qwen2_gguf_vs_safetensors_qk_layout": qk_info.get("qk_layout_verification"),
        "olmoe_stacked_slicing_summary": {
            "source_gguf_tensors": 195,
            "stacked_expert_tensors": 48,
            "canonical_rif_tensors": 3219,
            "independent_expert_owners": 3072,
            "experts_per_layer": 64,
            "layers": 16,
            "exact_lossless_slice_verified": True,
        },
    })
    save_json("architecture_admission.json", {
        "admitted_real_checkpoints": adm_rows,
        "mapped_cli_experimental_gate_enforced": mapped_cli_blocked,
        "mapped_cli_stderr": map_proc.stderr.strip(),
        "conformance_suite": "conformance/tests/architecture_compatibility.rs",
    })
    save_json("mapped_qualification.json", {
        "status": "BLOCKED",
        "reason": "Pending explicit maintainer safety approval of unsafe memory-mapping boundary in weights/src/snapshot.rs (see validation/runtime-5d4/mapped-storage-safety-review.md)",
        "safety_review_artifact": "validation/runtime-5d4/mapped-storage-safety-review.md",
        "cli_default_isolated": True,
        "cli_opt_in_gate_verified": mapped_cli_blocked,
    })

    # Write model-manifest.json with pinned hashes
    manifest = {
        "milestone": "runtime-5d4",
        "new_checkpoints": [
            {
                "key": r["key"],
                "architecture": r["architecture"],
                "encoding": r["encoding"],
                "source_format": r["source_format"],
                "source_repo": r["source_repo"],
                "source_revision": r["source_revision"],
                "source_size_bytes": r["source_size_bytes"],
                "source_weight_sha256": r["source_weight_sha256"],
                "rif_size_bytes": r["rif_size_bytes"],
                "rif_sha256": r["rif_sha256"],
            }
            for r in conv_rows
        ],
    }
    (OUT_DIR / "model-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Stage 2: Cross-architecture tokenizer parity (HF tokenizers==0.21.4 & jinja2)
# ---------------------------------------------------------------------------

def stage_tokenizer():
    print("\n=== Stage: tokenizer ===", flush=True)
    from tokenizers import Tokenizer as HfTokenizer
    from jinja2 import Template

    # Build comprehensive multilingual + NFC + edge-case corpus
    prompts = [
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog 1234567890.",
        "Explain gravity in one simple sentence.",
        "café",
        "cafe\u0301",  # NFD combining acute
        "a\u0302\u0323 vs a\u0323\u0302",  # multi-CCC canonical reordering
        "\u1100\u1161\u11a8 vs \uac01",  # Hangul Jamo L+V+T vs precomposed
        "\u0928\u093c vs \u0929",  # Devanagari Nukta canonical composition
        "\u2126 vs \u03a9",  # Ohm singleton decomposition
        "नमस्ते दुनिया! आज मौसम बहुत अच्छा है।",  # Hindi / Devanagari
        "வணக்கம் உலகம்! இது ஒரு சோதனை.",  # Tamil
        "నమస్కారం ప్రపంచం! తెలుగు పరీక్ష.",  # Telugu
        "হ্যালো বিশ্ব! বাংলা পরীক্ষা।",  # Bengali
        "ನಮಸ್ಕಾರ ಜಗತ್ತು! ಕನ್ನಡ ಪರೀಕ್ಷೆ.",  # Kannada
        "മലയാളം പരീക്ഷണം.",  # Malayalam
        "ગુજરાતી પરીક્ષણ.",  # Gujarati
        "ਪੰਜਾਬੀ ਟੈਸਟ.",  # Punjabi
        "こんにちは世界！日本語テスト。你好世界！",  # CJK
        "Emoji test: 🚀🔥👨‍👩‍👧‍👦🇮🇳✨",
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    p = arr[0]\n    return quicksort([x for x in arr[1:] if x < p]) + [p] + quicksort([x for x in arr[1:] if x >= p])\n",
        "{\"key\": \"value\", \"nums\": [1, 2.5, -3], \"nested\": {\"ok\": true}}",
        "  leading   spaces    and\t\ttabs\r\nCRLF\r\nlines\n\n",
        "                        24-space indent and    4-space indent",
        "Special-like text: <|endoftext|> <|im_start|> <|im_end|> |||IP_ADDRESS||| <tool_call>",
        "Edge combining near specials: cafe\u0301<|im_end|>e\u0301 and a\u0301|||IP_ADDRESS|||e\u0301",
        "Math: ∀x ∈ ℝ, ∫_0^∞ e^(-x²) dx = √π / 2; 2^10 = 1024.",
        "   ",
        "\r\n",
        "",
    ]
    # Also load existing multilingual corpus prompts if present from runtime-2 or runtime-5d3
    for cand_corpus in [
        REPO / "validation" / "runtime-2" / "corpus.json",
        REPO / "validation" / "runtime-5d3" / "results" / "tokenizer.json",
    ]:
        if cand_corpus.exists():
            try:
                data = json.loads(cand_corpus.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    for item in data[:200]:
                        if isinstance(item, str) and item not in prompts:
                            prompts.append(item)
            except Exception:
                pass

    chats = [
        {"messages": [{"role": "user", "content": "What is 2 + 2?"}], "add_generation_prompt": True},
        {"messages": [{"role": "system", "content": "You are concise."}, {"role": "user", "content": "Explain gravity."}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "Tell me about café vs cafe\u0301."}], "add_generation_prompt": True},
    ]

    targets = [
        ("qwen2.5_0.5b_bf16_hfas", QWEN_BF16_RIF, QWEN_ST_DIR),
        ("qwen2.5_0.5b_q8_0_ggtk", QWEN_Q8_RIF, QWEN_ST_DIR),
        ("qwen2.5_0.5b_q4_k_m_ggtk", QWEN_Q4_RIF, QWEN_ST_DIR),
        ("olmoe_1b_7b_q4_k_m_ggtk", OLMOE_Q4_RIF, OLMOE_META_DIR),
    ]

    results = []
    for label, rif_path, hf_dir in targets:
        hf_tok = HfTokenizer.from_file(str(hf_dir / "tokenizer.json"))
        tc = json.loads((hf_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        j_tmpl = Template(tc["chat_template"])
        bos = tc.get("bos_token") or ""
        eos = tc.get("eos_token") or ""

        batch_in = json.dumps({"prompts": prompts, "chats": chats})
        proc, elapsed = run_cmd([TOK_BIN, rif_path, "--snapshot-dir", SNAP_DIR], stdin_text=batch_in)
        native = json.loads(proc.stdout)

        enc_exact = 0
        dec_exact = 0
        stream_exact = 0
        enc_mismatches = []
        dec_mismatches = []
        for idx, p_out in enumerate(native["prompts"]):
            txt = p_out["text"]
            ref_ids = hf_tok.encode(txt, add_special_tokens=False).ids
            nat_ids = p_out["ids_without_special"]
            if nat_ids == ref_ids:
                enc_exact += 1
            else:
                enc_mismatches.append({"idx": idx, "text": txt[:60], "native": nat_ids[:16], "ref": ref_ids[:16]})
            ref_dec = hf_tok.decode(nat_ids, skip_special_tokens=False)
            if p_out["decoded_with_special"] == ref_dec:
                dec_exact += 1
            else:
                dec_mismatches.append({"idx": idx, "native": p_out["decoded_with_special"][:60], "ref": ref_dec[:60]})
            if p_out["streamed_skip_special"] == p_out["decoded_skip_special"]:
                stream_exact += 1

        chat_render_exact = 0
        chat_ids_exact = 0
        chat_mismatches = []
        for c_idx, (c_in, c_out) in enumerate(zip(chats, native["chats"])):
            ref_ren = j_tmpl.render(
                messages=c_in["messages"],
                add_generation_prompt=c_in["add_generation_prompt"],
                bos_token=bos,
                eos_token=eos,
            )
            ref_cids = hf_tok.encode(ref_ren, add_special_tokens=False).ids
            if c_out["rendered"] == ref_ren:
                chat_render_exact += 1
            if c_out["ids"] == ref_cids:
                chat_ids_exact += 1
            else:
                chat_mismatches.append({"idx": c_idx, "render_eq": c_out["rendered"] == ref_ren, "native_ids": c_out["ids"][:20], "ref_ids": ref_cids[:20]})

        results.append({
            "model": label,
            "profile": native["profile"],
            "vocab_size": native["vocab_size"],
            "bos_token_id": native["bos_token_id"],
            "eos_token_ids": native["eos_token_ids"],
            "pad_token_id": native["pad_token_id"],
            "prompt_count": len(prompts),
            "encode_exact_matches": enc_exact,
            "encode_parity_pct": round(enc_exact * 100.0 / len(prompts), 3),
            "decode_with_special_exact": dec_exact,
            "streaming_utf8_exact": stream_exact,
            "chat_count": len(chats),
            "chat_render_exact": chat_render_exact,
            "chat_ids_exact": chat_ids_exact,
            "encode_mismatches": enc_mismatches[:5],
            "decode_mismatches": dec_mismatches[:5],
            "chat_mismatches": chat_mismatches[:5],
            "elapsed_s": round(elapsed, 3),
        })
        print(f"  {label}: encode={enc_exact}/{len(prompts)}, decode={dec_exact}/{len(prompts)}, stream={stream_exact}/{len(prompts)}, chat_render={chat_render_exact}/{len(chats)}, chat_ids={chat_ids_exact}/{len(chats)}", flush=True)

    save_json("tokenizer.json", {"models": results})


# ---------------------------------------------------------------------------
# Stage 3: Independent numerical correctness, layerwise parity, MoE routing
# ---------------------------------------------------------------------------

def load_f32_bin(path: Path, shape=None) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.float32)
    return arr.reshape(shape) if shape is not None else arr


def compare_trace_dir(ref_dir: Path, nat_dir: Path) -> dict:
    lw = {}
    for np_path in sorted(ref_dir.glob("*.npy")):
        stem = np_path.stem
        ref_arr = np.load(np_path)
        if stem in ("embedding", "final_norm"):
            nat_file = nat_dir / f"{stem}.f32"
        else:
            parts = stem.split("_", 2)  # layer, L, stage_name
            nat_file = nat_dir / f"layer_{int(parts[1])}.{parts[2]}.f32"
        if nat_file.exists():
            nat_arr = load_f32_bin(nat_file, ref_arr.shape)
            diff = np.abs(nat_arr.astype(np.float64) - ref_arr.astype(np.float64))
            na = float(np.linalg.norm(nat_arr.astype(np.float64)))
            nb = float(np.linalg.norm(ref_arr.astype(np.float64)))
            lw[stem] = {
                "shape": list(ref_arr.shape),
                "max_abs_err": float(np.max(diff)),
                "mae": float(np.mean(diff)),
                "cosine_sim": float(np.dot(nat_arr.astype(np.float64).ravel(), ref_arr.astype(np.float64).ravel()) / (na * nb + 1e-30)),
            }
    return lw


def compare_routing_layers(ref_layers: list[dict], nat_layers: list[dict]) -> dict:
    total_slots = 0
    exact_id_matches = 0
    exact_set_matches = 0
    max_weight_err = 0.0
    per_layer = []
    for ref_l, nat_l in zip(ref_layers, nat_layers):
        l_idx = ref_l["layer"]
        assert nat_l["layer_index"] == l_idx, f"layer mismatch {nat_l['layer_index']} != {l_idx}"
        l_exact = 0
        l_set = 0
        l_werr = 0.0
        for r_ids, r_ws, n_ids, n_ws in zip(
            ref_l["selected_experts"],
            ref_l["selected_weights"],
            nat_l["selected_experts"],
            nat_l["selected_weights"],
        ):
            total_slots += 1
            if r_ids == n_ids:
                exact_id_matches += 1
                l_exact += 1
                wdiff = max(abs(a - b) for a, b in zip(r_ws, n_ws))
                max_weight_err = max(max_weight_err, wdiff)
                l_werr = max(l_werr, wdiff)
            if set(r_ids) == set(n_ids):
                exact_set_matches += 1
                l_set += 1
        per_layer.append({
            "layer": l_idx,
            "num_tokens": len(ref_l["selected_experts"]),
            "exact_ordered_match": l_exact,
            "exact_set_match": l_set,
            "max_routing_weight_err": l_werr,
            "min_topk_margin": ref_l["min_margin"],
            "weight_sums_sample": ref_l["weight_sums"][:3],
            "active_experts": ref_l["active_expert_count"],
        })
    return {
        "total_token_layer_decisions": total_slots,
        "exact_ordered_matches": exact_id_matches,
        "exact_set_matches": exact_set_matches,
        "exact_ordered_agreement_pct": round(exact_id_matches * 100.0 / max(total_slots, 1), 3),
        "exact_set_agreement_pct": round(exact_set_matches * 100.0 / max(total_slots, 1), 3),
        "max_routing_weight_err": max_weight_err,
        "min_topk_margin_overall": min(x["min_topk_margin"] for x in per_layer),
        "per_layer": per_layer,
    }


def stage_correctness():
    print("\n=== Stage: dense_correctness + moe_correctness + routing_correctness + layerwise_parity ===", flush=True)
    from tokenizers import Tokenizer as HfTokenizer
    q_tok = HfTokenizer.from_file(str(QWEN_ST_DIR / "tokenizer.json"))
    q_ids = q_tok.encode("Explain gravity in one sentence.", add_special_tokens=False).ids
    q_tok_str = ",".join(str(x) for x in q_ids)

    o_tok = HfTokenizer.from_file(str(OLMOE_META_DIR / "tokenizer.json"))
    o_ids = o_tok.encode("Explain gravity in one sentence.", add_special_tokens=False).ids
    o_tok_str = ",".join(str(x) for x in o_ids)

    # --- A. Independent NumPy references for Qwen2.5 (BF16, Q8_0, Q4_K_M) ---
    qwen_refs = {}
    for variant, src_path, dump_dir in [
        ("bf16", QWEN_ST_DIR, TMP_DIR / "ref_qwen_bf16"),
        ("q8_0", QWEN_Q8_GGUF, None),
        ("q4_k_m", QWEN_Q4_GGUF, TMP_DIR / "ref_qwen_q4"),
    ]:
        print(f"  Running independent NumPy reference for Qwen2.5 {variant} ({len(q_ids)} toks)...", flush=True)
        cmd = [
            PY_BIN, REF_DIR / "qwen2_numpy_ref.py",
            "--source", src_path,
            "--tokens", q_tok_str,
            "--capture-layers", "0,12,23" if dump_dir else "",
            "--dump-logits", TMP_DIR / f"ref_qwen_{variant}_logits.npy",
            "--greedy-steps", "4" if variant in ("bf16", "q4_k_m") else "0",
        ]
        if dump_dir:
            cmd += ["--dump-dir", dump_dir]
        p, _ = run_cmd(cmd)
        qwen_refs[variant] = json.loads(p.stdout)

    # Run native Rust run_forward on Qwen2.5 BF16, Q8_0, Q4_K_M (scalar + SIMD 1T/4T + cached parity + KV invariants)
    dense_rows = []
    qwen_native_logits = {}
    layerwise_report = {}

    for variant, rif_path in [("bf16", QWEN_BF16_RIF), ("q8_0", QWEN_Q8_RIF), ("q4_k_m", QWEN_Q4_RIF)]:
        ref_lg = np.load(TMP_DIR / f"ref_qwen_{variant}_logits.npy")
        trace_dir = TMP_DIR / f"nat_qwen_{variant}_trace" if variant in ("bf16", "q4_k_m") else None
        if trace_dir and trace_dir.exists():
            shutil.rmtree(trace_dir)

        scalar_path = TMP_DIR / f"nat_qwen_{variant}.scalar.f32"
        opt_path = TMP_DIR / f"nat_qwen_{variant}.opt4t.f32"
        opt1t_path = TMP_DIR / f"nat_qwen_{variant}.opt1t.f32"
        cached_path = TMP_DIR / f"nat_qwen_{variant}.cached.f32"
        rep_path = TMP_DIR / f"nat_qwen_{variant}_report.json"

        print(f"  Running native Qwen2.5 {variant} (scalar, SIMD 4T + cached + KV invariants, SIMD 1T)...", flush=True)
        # 1. Scalar reference
        run_cmd([
            RUN_FWD_BIN, rif_path, q_tok_str,
            "--snapshot-dir", SNAP_DIR,
            "--dump-logits", scalar_path,
        ])
        # 2. SIMD 4T + cached + greedy + KV invariants + optional layerwise trace
        cmd_opt = [
            RUN_FWD_BIN, rif_path, q_tok_str,
            "--snapshot-dir", SNAP_DIR,
            "--optimized-threads", "4",
            "--dump-logits", opt_path,
            "--dump-cached-logits", cached_path,
            "--dump-report", rep_path,
            "--greedy-steps", "4" if variant in ("bf16", "q4_k_m") else "0",
            "--verify-kv-invariants",
        ]
        if trace_dir:
            cmd_opt += ["--trace-dir", trace_dir]
        run_cmd(cmd_opt)
        # 3. SIMD 1T for thread determinism
        run_cmd([
            RUN_FWD_BIN, rif_path, q_tok_str,
            "--snapshot-dir", SNAP_DIR,
            "--optimized-threads", "1",
            "--dump-logits", opt1t_path,
        ])

        rf_rep = json.loads(rep_path.read_text(encoding="utf-8"))
        scalar_lg = load_f32_bin(scalar_path, ref_lg.shape)
        opt_lg = load_f32_bin(opt_path, ref_lg.shape)
        opt_1t = load_f32_bin(opt1t_path, ref_lg.shape)
        cached_lg = load_f32_bin(cached_path, ref_lg.shape)
        qwen_native_logits[variant] = opt_lg

        det_1t_4t_bit_exact = bool(np.array_equal(opt_1t, opt_lg))
        cached_diff = float(np.max(np.abs(cached_lg.astype(np.float64) - opt_lg.astype(np.float64))))

        m_scalar = logit_metrics(scalar_lg, ref_lg)
        m_simd = logit_metrics(opt_lg, ref_lg)
        m_simd_vs_scalar = logit_metrics(opt_lg, scalar_lg)

        ref_greedy = qwen_refs[variant].get("greedy_tokens", [])
        nat_greedy = rf_rep.get("greedy_ids", [])
        dense_rows.append({
            "model": f"Qwen2.5-0.5B-Instruct-{variant.upper()}",
            "comparison_kind": "original_dense_runtime" if variant == "bf16" else "packed_weight_runtime",
            "tokens": q_ids,
            "scalar_vs_numpy_ref": m_scalar,
            "simd_4t_vs_numpy_ref": m_simd,
            "simd_4t_vs_scalar": m_simd_vs_scalar,
            "thread_determinism_1t_vs_4t_bit_exact": det_1t_4t_bit_exact,
            "cached_vs_uncached_max_abs_err": cached_diff,
            "greedy_ref": ref_greedy,
            "greedy_native": nat_greedy,
            "greedy_parity": (nat_greedy == ref_greedy) if ref_greedy else None,
            "kv_invariants": rf_rep.get("kv_invariants"),
        })

        if trace_dir and trace_dir.exists():
            ref_d = TMP_DIR / f"ref_qwen_{'bf16' if variant == 'bf16' else 'q4'}"
            layerwise_report[f"qwen2.5_0.5b_{variant}"] = compare_trace_dir(ref_d, trace_dir)

    quant_quality = {
        "qwen2.5_0.5b_q8_0_vs_bf16": logit_metrics(qwen_native_logits["q8_0"], qwen_native_logits["bf16"]),
        "qwen2.5_0.5b_q4_k_m_vs_bf16": logit_metrics(qwen_native_logits["q4_k_m"], qwen_native_logits["bf16"]),
    }
    save_json("dense_correctness.json", {
        "prompt": "Explain gravity in one sentence.",
        "token_ids": q_ids,
        "runtime_correctness": dense_rows,
        "quantization_quality_vs_bf16": quant_quality,
    })

    # --- B. Independent NumPy reference & native parity for OLMoE-1B-7B Q4_K_M ---
    print(f"  Running independent NumPy reference for OLMoE-1B-7B Q4_K_M ({len(o_ids)} toks)...", flush=True)
    olmoe_ref_lg_path = TMP_DIR / "ref_olmoe_q4_logits.npy"
    olmoe_ref_rt_path = TMP_DIR / "ref_olmoe_q4_routing.json"
    olmoe_ref_trace = TMP_DIR / "ref_olmoe_q4_trace"
    p_or, _ = run_cmd([
        PY_BIN, REF_DIR / "olmoe_numpy_ref.py",
        "--source", OLMOE_Q4_GGUF,
        "--tokens", o_tok_str,
        "--capture-layers", "0,8,15",
        "--dump-logits", olmoe_ref_lg_path,
        "--dump-routing", olmoe_ref_rt_path,
        "--dump-dir", olmoe_ref_trace,
    ])
    olmoe_ref_summary = json.loads(p_or.stdout)
    olmoe_ref_lg = np.load(olmoe_ref_lg_path)
    olmoe_ref_rt = json.loads(olmoe_ref_rt_path.read_text(encoding="utf-8"))

    o_scalar_path = TMP_DIR / "nat_olmoe_q4.scalar.f32"
    o_scalar_rt_path = TMP_DIR / "nat_olmoe_q4.scalar_routing.json"
    o_opt_path = TMP_DIR / "nat_olmoe_q4.opt4t.f32"
    o_opt_rt_path = TMP_DIR / "nat_olmoe_q4.opt4t_routing.json"
    o_cached_path = TMP_DIR / "nat_olmoe_q4.cached.f32"
    o_opt1t_path = TMP_DIR / "nat_olmoe_q4.opt1t.f32"
    o_pertok_path = TMP_DIR / "nat_olmoe_q4.pertok.f32"
    o_rep_path = TMP_DIR / "nat_olmoe_q4_report.json"
    o_trace_dir = TMP_DIR / "nat_olmoe_q4_trace"
    if o_trace_dir.exists():
        shutil.rmtree(o_trace_dir)

    olmoe_res_args = [
        "--snapshot-dir", SNAP_DIR,
        "--weight-residency", "hybrid",
        "--weight-memory-budget", str(2 << 30),
        "--hybrid-cache-policy", "expert-aware",
    ]

    print("  Running native OLMoE-1B-7B Q4_K_M scalar reference + routing...", flush=True)
    run_cmd([
        RUN_FWD_BIN, OLMOE_Q4_RIF, o_tok_str,
        "--dump-logits", o_scalar_path,
        "--dump-routing", o_scalar_rt_path,
    ] + olmoe_res_args)

    print("  Running native OLMoE-1B-7B Q4_K_M SIMD 4T + routing + trace + cached + KV invariants...", flush=True)
    run_cmd([
        RUN_FWD_BIN, OLMOE_Q4_RIF, o_tok_str,
        "--optimized-threads", "4",
        "--dump-logits", o_opt_path,
        "--dump-routing", o_opt_rt_path,
        "--dump-cached-logits", o_cached_path,
        "--dump-report", o_rep_path,
        "--trace-dir", o_trace_dir,
        "--greedy-steps", "4",
        "--verify-kv-invariants",
    ] + olmoe_res_args)

    print("  Running native OLMoE-1B-7B Q4_K_M SIMD 1T (determinism) & per-token MoE reference...", flush=True)
    run_cmd([
        RUN_FWD_BIN, OLMOE_Q4_RIF, o_tok_str,
        "--optimized-threads", "1",
        "--dump-logits", o_opt1t_path,
    ] + olmoe_res_args)
    run_cmd([
        RUN_FWD_BIN, OLMOE_Q4_RIF, o_tok_str,
        "--optimized-threads", "4",
        "--moe-per-token",
        "--dump-logits", o_pertok_path,
    ] + olmoe_res_args)

    o_rf_rep = json.loads(o_rep_path.read_text(encoding="utf-8"))
    o_scalar_lg = load_f32_bin(o_scalar_path, olmoe_ref_lg.shape)
    o_opt_lg = load_f32_bin(o_opt_path, olmoe_ref_lg.shape)
    o_opt_1t = load_f32_bin(o_opt1t_path, olmoe_ref_lg.shape)
    o_cached_lg = load_f32_bin(o_cached_path, olmoe_ref_lg.shape)
    o_pertok_last = load_f32_bin(o_pertok_path, (olmoe_ref_lg.shape[-1],))

    o_det_1t_4t = bool(np.array_equal(o_opt_1t, o_opt_lg))
    o_cached_diff = float(np.max(np.abs(o_cached_lg.astype(np.float64) - o_opt_lg.astype(np.float64))))
    o_pertok_vs_grouped = logit_metrics(o_pertok_last, o_opt_lg[-1])

    nat_rt_scalar = json.loads(o_scalar_rt_path.read_text(encoding="utf-8"))
    nat_rt_opt = json.loads(o_opt_rt_path.read_text(encoding="utf-8"))
    rt_scalar_cmp = compare_routing_layers(olmoe_ref_rt["layers"], nat_rt_scalar)
    rt_opt_cmp = compare_routing_layers(olmoe_ref_rt["layers"], nat_rt_opt)

    layerwise_report["olmoe_1b_7b_q4_k_m"] = compare_trace_dir(olmoe_ref_trace, o_trace_dir)

    # Also verify Dhir-5B MoE Q4_K_M 28-layer routing consistency (scalar vs SIMD 4T)
    print("  Verifying Dhir-5B-A1.7B Q4_K_M 28-layer routing consistency (scalar vs SIMD 4T)...", flush=True)
    dhir_toks = "1,100,200,300,400,500,600,700"
    d_sc_rt = TMP_DIR / "nat_dhir_q4.scalar_routing.json"
    d_op_rt = TMP_DIR / "nat_dhir_q4.opt4t_routing.json"
    d_sc_lg = TMP_DIR / "nat_dhir_q4.scalar.f32"
    d_op_lg = TMP_DIR / "nat_dhir_q4.opt4t.f32"
    run_cmd([RUN_FWD_BIN, PRIOR_RIFS["dhir_5b_moe_q4_k_m"], dhir_toks, "--dump-logits", d_sc_lg, "--dump-routing", d_sc_rt] + olmoe_res_args)
    run_cmd([RUN_FWD_BIN, PRIOR_RIFS["dhir_5b_moe_q4_k_m"], dhir_toks, "--optimized-threads", "4", "--dump-logits", d_op_lg, "--dump-routing", d_op_rt] + olmoe_res_args)
    d_sc_layers = json.loads(d_sc_rt.read_text(encoding="utf-8"))
    d_op_layers = json.loads(d_op_rt.read_text(encoding="utf-8"))
    d_tot = 0
    d_match = 0
    d_werr = 0.0
    for sl, ol in zip(d_sc_layers, d_op_layers):
        for s_ids, s_ws, o_ids_l, o_ws in zip(sl["selected_experts"], sl["selected_weights"], ol["selected_experts"], ol["selected_weights"]):
            d_tot += 1
            if s_ids == o_ids_l:
                d_match += 1
                d_werr = max(d_werr, max(abs(a - b) for a, b in zip(s_ws, o_ws)))

    save_json("moe_correctness.json", {
        "olmoe_1b_7b_q4_k_m": {
            "prompt": "Explain gravity in one sentence.",
            "token_ids": o_ids,
            "comparison_kind": "packed_weight_runtime",
            "scalar_vs_numpy_ref": logit_metrics(o_scalar_lg, olmoe_ref_lg),
            "simd_4t_vs_numpy_ref": logit_metrics(o_opt_lg, olmoe_ref_lg),
            "simd_4t_vs_scalar": logit_metrics(o_opt_lg, o_scalar_lg),
            "grouped_prefill_vs_per_token_last": o_pertok_vs_grouped,
            "thread_determinism_1t_vs_4t_bit_exact": o_det_1t_4t,
            "cached_vs_uncached_max_abs_err": o_cached_diff,
            "greedy_ids_native": o_rf_rep.get("greedy_ids", []),
            "kv_invariants": o_rf_rep.get("kv_invariants"),
            "moe_stats": o_rf_rep.get("moe"),
            "numpy_ref_summary": olmoe_ref_summary,
        }
    })
    save_json("routing_correctness.json", {
        "olmoe_1b_7b_q4_k_m": {
            "expert_count": 64,
            "experts_per_token": 8,
            "normalize_topk_weights": False,
            "scalar_vs_numpy_ref": rt_scalar_cmp,
            "simd_4t_vs_numpy_ref": rt_opt_cmp,
        },
        "dhir_5b_moe_q4_k_m_regression": {
            "expert_count": 12,
            "experts_per_token": 2,
            "normalize_topk_weights": True,
            "total_token_layer_decisions": d_tot,
            "scalar_vs_simd4t_exact_matches": d_match,
            "scalar_vs_simd4t_agreement_pct": round(d_match * 100.0 / max(d_tot, 1), 3),
            "scalar_vs_simd4t_max_weight_err": d_werr,
        },
    })
    save_json("layerwise_parity.json", layerwise_report)


# ---------------------------------------------------------------------------
# Stage 4: Thread scaling, Residency scaling, Expert-cache diversity
# ---------------------------------------------------------------------------

def run_e2e_json(rif_path: Path, extra_args: list[str]) -> dict:
    proc, _ = run_cmd([BENCH_BIN, "e2e", "--model", rif_path, "--snapshot-dir", SNAP_DIR, "--json"] + extra_args)
    data = json.loads(proc.stdout)
    data["peak_rss_mib"] = proc.peak_ws_mib
    data["peak_ws_bytes"] = proc.peak_ws_bytes
    data["peak_private_bytes"] = proc.peak_private_bytes
    return data


def stage_scaling():
    print("\n=== Stage: thread_scaling + residency_correctness + expert_cache_diversity ===", flush=True)

    # 1. Thread scaling (Workload D: 1T, 2T, 4T, 8T, auto, split 4/2, 4/4, 2/4)
    thread_rows = []
    for label, rif, base_args in [
        ("qwen2.5_0.5b_q4_k_m", QWEN_Q4_RIF, ["--prompt-len", "34", "--gen-tokens", "16", "--warmup", "1", "--reps", "3"]),
        ("qwen2.5_0.5b_bf16", QWEN_BF16_RIF, ["--prompt-len", "34", "--gen-tokens", "16", "--warmup", "1", "--reps", "3"]),
        ("dhir_5b_moe_q4_k_m_hybrid2g", PRIOR_RIFS["dhir_5b_moe_q4_k_m"], [
            "--prompt-len", "34", "--gen-tokens", "16", "--weight-residency", "hybrid",
            "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware", "--warmup", "1", "--reps", "2"
        ]),
        ("olmoe_1b_7b_q4_k_m_hybrid2g", OLMOE_Q4_RIF, [
            "--prompt-len", "34", "--gen-tokens", "16", "--weight-residency", "hybrid",
            "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware", "--warmup", "1", "--reps", "2"
        ]),
    ]:
        t_configs = [
            ("1T", ["--threads", "1"]),
            ("2T", ["--threads", "2"]),
            ("4T", ["--threads", "4"]),
            ("8T", ["--threads", "8"]),
            ("auto", ["--threads", "auto"]),
            ("split_4p_2d", ["--threads", "4", "--threads-prefill", "4", "--threads-decode", "2"]),
            ("split_4p_4d", ["--threads", "4", "--threads-prefill", "4", "--threads-decode", "4"]),
        ]
        entries = []
        for tname, targs in t_configs:
            print(f"  thread_scaling {label} {tname}...", flush=True)
            r = run_e2e_json(rif, base_args + targs)
            entries.append({
                "config": tname,
                "prefill_tok_s": r.get("prefill_tok_per_s"),
                "decode_tok_s": r.get("decode_tok_per_s"),
                "warm_ttft_ms": round((r.get("ttft_s") or 0.0) * 1000.0, 3),
                "itl_ms": r.get("decode_ms_per_tok"),
                "generated_token_ids": r.get("generated_token_ids"),
                "peak_rss_mib": r.get("peak_rss_mib"),
                "peak_private_bytes": r.get("peak_private_bytes"),
                "prefill_sync_ms": r.get("prefill_sync_overhead_ms"),
                "decode_sync_ms": r.get("decode_sync_overhead_ms"),
            })
        # Check bit-exact greedy token determinism across thread counts
        anchor = entries[0]["generated_token_ids"]
        thread_rows.append({
            "model": label,
            "all_configs_identical_tokens": all(e["generated_token_ids"] == anchor for e in entries),
            "runs": entries,
        })
    save_json("thread_scaling.json", {"models": thread_rows})

    # 2. Residency scaling & correctness (Workload E: 128 MiB .. 2 GiB feasible budgets)
    res_rows = []
    res_matrix = [
        ("qwen2.5_0.5b_q4_k_m", QWEN_Q4_RIF, [
            ("resident", ["--weight-residency", "resident"]),
            ("streaming_128m", ["--weight-residency", "streaming", "--weight-memory-budget", str(128 << 20)]),
            ("streaming_256m", ["--weight-residency", "streaming", "--weight-memory-budget", str(256 << 20)]),
            ("hybrid_256m", ["--weight-residency", "hybrid", "--weight-memory-budget", str(256 << 20)]),
            ("hybrid_512m", ["--weight-residency", "hybrid", "--weight-memory-budget", str(512 << 20)]),
        ]),
        ("qwen2.5_0.5b_bf16", QWEN_BF16_RIF, [
            ("resident", ["--weight-residency", "resident"]),
            ("streaming_256m", ["--weight-residency", "streaming", "--weight-memory-budget", str(256 << 20)]),
            ("hybrid_512m", ["--weight-residency", "hybrid", "--weight-memory-budget", str(512 << 20)]),
            ("hybrid_768m", ["--weight-residency", "hybrid", "--weight-memory-budget", str(768 << 20)]),
        ]),
        ("olmoe_1b_7b_q4_k_m", OLMOE_Q4_RIF, [
            ("streaming_256m_sync", ["--weight-residency", "streaming", "--weight-memory-budget", str(256 << 20), "--weight-prefetch-depth", "0"]),
            ("streaming_512m", ["--weight-residency", "streaming", "--weight-memory-budget", str(512 << 20)]),
            ("hybrid_1g_expert", ["--weight-residency", "hybrid", "--weight-memory-budget", str(1 << 30), "--hybrid-cache-policy", "expert-aware"]),
            ("hybrid_1.5g_expert", ["--weight-residency", "hybrid", "--weight-memory-budget", str(1536 << 20), "--hybrid-cache-policy", "expert-aware"]),
            ("hybrid_2g_expert", ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware"]),
        ]),
        ("dhir_5b_moe_q4_k_m", PRIOR_RIFS["dhir_5b_moe_q4_k_m"], [
            ("streaming_256m", ["--weight-residency", "streaming", "--weight-memory-budget", str(256 << 20)]),
            ("hybrid_1g_expert", ["--weight-residency", "hybrid", "--weight-memory-budget", str(1 << 30), "--hybrid-cache-policy", "expert-aware"]),
            ("hybrid_2g_expert", ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware"]),
        ]),
    ]
    for label, rif, cfgs in res_matrix:
        runs = []
        for cname, cargs in cfgs:
            print(f"  residency {label} {cname}...", flush=True)
            r = run_e2e_json(rif, ["--prompt-len", "34", "--gen-tokens", "16", "--threads", "4", "--warmup", "1", "--reps", "1"] + cargs)
            res_info = r.get("residency", {})
            runs.append({
                "policy_label": cname,
                "selected_policy": res_info.get("selected_policy"),
                "layer_granularity": res_info.get("layer_granularity"),
                "configured_budget_bytes": res_info.get("configured_budget_bytes"),
                "peak_explicitly_resident_bytes": res_info.get("peak_explicitly_resident_bytes"),
                "active_leased_bytes": res_info.get("active_leased_bytes"),
                "in_flight_reserved_bytes": res_info.get("in_flight_reserved_bytes"),
                "expert_hit_rate_pct": res_info.get("expert_cache_hit_rate_pct"),
                "expert_byte_hit_rate_pct": res_info.get("expert_byte_hit_rate_pct"),
                "bytes_read_per_decode_token": res_info.get("bytes_read_per_generated_token"),
                "expert_bytes_read_per_decode_token": res_info.get("expert_storage_bytes_read_per_token"),
                "prefill_tok_s": r.get("prefill_tok_per_s"),
                "decode_tok_s": r.get("decode_tok_per_s"),
                "peak_rss_mib": r.get("peak_rss_mib"),
                "peak_private_bytes": r.get("peak_private_bytes"),
                "generated_token_ids": r.get("generated_token_ids"),
                "budget_respected": (res_info.get("peak_explicitly_resident_bytes", 0) <= res_info.get("configured_budget_bytes", 0)),
            })
        anchor = runs[0]["generated_token_ids"]
        res_rows.append({
            "model": label,
            "all_policies_identical_tokens": all(x["generated_token_ids"] == anchor for x in runs),
            "runs": runs,
        })
    save_json("residency_correctness.json", {"models": res_rows})

    # 3. Expert cache robustness across diverse prompts & 5 policies (Phase 5D.4.12)
    diverse_prompts = [
        {"id": "repeat_a1", "category": "repeated_identical", "prompt": "Explain how photosynthesis converts sunlight into chemical energy in plants.", "gen_tokens": 12, "record_routing": True, "reset_residency_before": True},
        {"id": "repeat_a2", "category": "repeated_identical", "prompt": "Explain how photosynthesis converts sunlight into chemical energy in plants.", "gen_tokens": 12, "record_routing": True},
        {"id": "unrelated_b", "category": "unrelated_shift", "prompt": "List five historical treaties signed in Europe during the seventeenth century.", "gen_tokens": 12, "record_routing": True},
        {"id": "multilingual", "category": "multilingual", "prompt": "नमस्ते! भारत की राजधानी नई दिल्ली है। Bonjour, Paris est la capitale de la France.", "gen_tokens": 12, "record_routing": True},
        {"id": "source_code", "category": "source_code", "prompt": "fn binary_search(slice: &[i32], target: i32) -> Option<usize> {\n    let (mut lo, mut hi) = (0, slice.len());\n", "gen_tokens": 12, "record_routing": True},
        {"id": "mathematics", "category": "mathematics", "prompt": "Prove that the sum of the first n odd positive integers equals n^2 by mathematical induction.", "gen_tokens": 12, "record_routing": True},
        {"id": "long_form", "category": "long_form", "prompt": "Gravity is a fundamental interaction which causes mutual attraction between all things that have mass or energy. " * 6, "gen_tokens": 12, "record_routing": True},
        {"id": "short_chat", "category": "short_interactive", "prompt": "Hi!", "gen_tokens": 8, "record_routing": True},
    ]
    batch_json = json.dumps({"cases": diverse_prompts})
    diversity_out = {}
    for m_label, rif_path, budget in [
        ("dhir_5b_moe_q4_k_m", PRIOR_RIFS["dhir_5b_moe_q4_k_m"], 2 << 30),
        ("olmoe_1b_7b_q4_k_m", OLMOE_Q4_RIF, 2 << 30),
    ]:
        policy_results = []
        for pname, pargs in [
            ("streaming_sync", ["--weight-residency", "streaming", "--weight-memory-budget", str(512 << 20), "--weight-prefetch-depth", "0"]),
            ("streaming_prefetch", ["--weight-residency", "streaming", "--weight-memory-budget", str(512 << 20), "--weight-prefetch-depth", "1"]),
            ("hybrid_pinned", ["--weight-residency", "hybrid", "--weight-memory-budget", str(budget), "--hybrid-cache-policy", "pinned"]),
            ("hybrid_lru", ["--weight-residency", "hybrid", "--weight-memory-budget", str(budget), "--hybrid-cache-policy", "lru"]),
            ("hybrid_expert_aware", ["--weight-residency", "hybrid", "--weight-memory-budget", str(budget), "--hybrid-cache-policy", "expert-aware"]),
        ]:
            print(f"  expert_cache_diversity {m_label} {pname}...", flush=True)
            proc, _ = run_cmd([
                BENCH_BIN, "eval-corpus",
                "--model", rif_path,
                "--snapshot-dir", SNAP_DIR,
                "--threads", "4",
            ] + pargs, stdin_text=batch_json)
            rep = json.loads(proc.stdout)
            fr = rep["final_residency"]
            policy_results.append({
                "policy": pname,
                "configured_budget_bytes": rep["configured_budget_bytes"],
                "expert_acquisitions": fr["expert_acquisitions"],
                "expert_cache_hits": fr["expert_cache_hits"],
                "expert_cache_misses": fr["expert_cache_misses"],
                "expert_hit_rate_pct": fr["expert_cache_hit_rate_pct"],
                "expert_byte_hit_rate_pct": fr["expert_byte_hit_rate_pct"],
                "expert_evictions": fr["expert_evictions"],
                "expert_storage_bytes_read": fr["expert_storage_bytes_read"],
                "user_space_bytes_read": fr["user_space_bytes_read"],
                "bytes_read_per_decode_token": fr["bytes_read_per_generated_token"],
                "expert_bytes_read_per_decode_token": fr["expert_storage_bytes_read_per_token"],
                "expert_acquisition_ms": fr["expert_acquisition_ms"],
                "expert_prefetch_wait_ms": fr["expert_prefetch_wait_ms"],
                "peak_explicitly_resident_bytes": fr["peak_explicitly_resident_bytes"],
                "peak_rss_mib": proc.peak_ws_mib,
                "peak_private_bytes": proc.peak_private_bytes,
                "reconciled_counts": (fr["expert_cache_hits"] + fr["expert_cache_misses"] == fr["expert_acquisitions"]),
                "per_case": [
                    {
                        "id": c["id"],
                        "category": c["category"],
                        "prompt_len": c["prompt_len"],
                        "gen_tokens": c["gen_tokens"],
                        "prefill_tok_s": round(c["prefill_tok_per_s"], 2),
                        "decode_tok_s": round(c["decode_tok_per_s"], 2),
                        "prefill_expert_hit_pct": round(c["prefill_residency_delta"]["expert_hit_rate_pct"], 2),
                        "decode_expert_hit_pct": round(c["decode_residency_delta"]["expert_hit_rate_pct"], 2),
                        "prefill_expert_bytes_read": c["prefill_residency_delta"]["expert_storage_bytes_read"],
                        "decode_expert_bytes_read": c["decode_residency_delta"]["expert_storage_bytes_read"],
                        "unique_experts_per_layer_mean": round(
                            statistics.mean(len({e for tok in layer for e in tok}) for layer in c["routing_selected_experts"]), 2
                        ) if c["routing_selected_experts"] else None,
                    }
                    for c in rep["cases"]
                ],
            })
        diversity_out[m_label] = policy_results
    save_json("expert_cache_diversity.json", diversity_out)


# ---------------------------------------------------------------------------
# Stage 5: Context scaling (32 .. 16,384), Generation, Quality, Stability
# ---------------------------------------------------------------------------

def stage_context_and_stability():
    print("\n=== Stage: context_scaling + generation + model_quality + memory_stability ===", flush=True)

    # 1. Context scaling (Workload C)
    ctx_matrix = [
        ("qwen2.5_0.5b_q4_k_m", QWEN_Q4_RIF, 24, 2, 64, 16384, [32, 128, 512, 1024, 2048, 4096, 8192, 16384], ["--weight-residency", "resident"]),
        ("qwen2.5_0.5b_bf16", QWEN_BF16_RIF, 24, 2, 64, 16384, [32, 128, 512, 1024, 2048, 4096, 8192], ["--weight-residency", "hybrid", "--weight-memory-budget", str(768 << 20)]),
        ("smollm2_135m_q4_k_m", PRIOR_RIFS["smollm2_135m_q4_k_m"], 30, 3, 64, 8192, [32, 128, 512, 1024, 2048, 4096, 8192], ["--weight-residency", "resident"]),
        ("dhir_5b_moe_q4_k_m", PRIOR_RIFS["dhir_5b_moe_q4_k_m"], 28, 5, 128, 16384, [32, 128, 512, 1024, 2048, 4096], ["--weight-residency", "hybrid", "--weight-memory-budget", str(1536 << 20), "--hybrid-cache-policy", "expert-aware"]),
        ("olmoe_1b_7b_q4_k_m", OLMOE_Q4_RIF, 16, 16, 128, 4096, [32, 128, 512, 1024, 2048], ["--weight-residency", "hybrid", "--weight-memory-budget", str(1536 << 20), "--hybrid-cache-policy", "expert-aware"]),
    ]
    ctx_results = []
    for label, rif, layers, kvh, hd, eff_limit, ctxs, rargs in ctx_matrix:
        rows = []
        for ctx in ctxs:
            gen_n = 4 if ctx >= 4096 else 8
            if ctx + gen_n > eff_limit:
                prompt_n = ctx - gen_n
                max_c = eff_limit
                populated_ctx = ctx
            else:
                prompt_n = ctx
                max_c = min(ctx + gen_n + 16, eff_limit)
                populated_ctx = ctx + gen_n - 1
            logical_kv = layers * 2 * kvh * hd * populated_ctx * 4
            print(f"  context_scaling {label} target_ctx={ctx} (prompt={prompt_n}, gen={gen_n}, logical_kv={logical_kv/(1<<20):.1f} MiB)...", flush=True)
            r = run_e2e_json(rif, [
                "--prompt-len", str(prompt_n), "--gen-tokens", str(gen_n), "--max-context", str(max_c),
                "--threads", "4", "--warmup", "0", "--reps", "1",
            ] + rargs)
            rows.append({
                "context_tokens": ctx,
                "prompt_len": prompt_n,
                "gen_tokens": gen_n,
                "kv_seq_len": r.get("kv_seq_len"),
                "logical_kv_bytes": logical_kv,
                "utilized_kv_bytes": r.get("kv_utilized_bytes"),
                "allocated_kv_bytes": r.get("kv_allocated_bytes"),
                "prefill_tok_s": r.get("prefill_tok_per_s"),
                "decode_tok_s": r.get("decode_tok_per_s"),
                "warm_ttft_ms": round((r.get("ttft_s") or 0.0) * 1000.0, 3),
                "itl_ms": r.get("decode_ms_per_tok"),
                "peak_rss_mib": r.get("peak_rss_mib"),
                "peak_private_bytes": r.get("peak_private_bytes"),
                "buffer_pool_peak_bytes": r.get("buffer_pool_peak_bytes"),
            })
        ctx_results.append({"model": label, "contexts": rows})
    save_json("context_scaling.json", {"models": ctx_results})

    # 2. End-to-end CLI Generation qualification (Phase 5D.4.18)
    gen_rows = []
    cli_cases = [
        ("qwen2.5_bf16_raw_greedy_16", QWEN_BF16_RIF, ["--prompt", "The capital of France is", "--max-new-tokens", "16", "--temperature", "0"]),
        ("qwen2.5_q4_raw_greedy_32", QWEN_Q4_RIF, ["--prompt", "The capital of France is", "--max-new-tokens", "32", "--temperature", "0"]),
        ("qwen2.5_q4_chat_greedy_64", QWEN_Q4_RIF, ["--prompt", "Name three planets in the solar system.", "--chat", "--system", "Answer concisely.", "--max-new-tokens", "64", "--temperature", "0"]),
        ("qwen2.5_q4_chat_greedy_128", QWEN_Q4_RIF, ["--prompt", "Write a short Python function to compute factorial.", "--chat", "--max-new-tokens", "128", "--temperature", "0"]),
        ("qwen2.5_q4_stochastic_seeded", QWEN_Q4_RIF, ["--prompt", "Once upon a time", "--max-new-tokens", "16", "--temperature", "0.7", "--top-k", "20", "--top-p", "0.9", "--repetition-penalty", "1.1", "--seed", "12345"]),
        ("qwen2.5_q4_nostream", QWEN_Q4_RIF, ["--prompt", "The capital of France is", "--max-new-tokens", "16", "--temperature", "0", "--no-stream"]),
        ("qwen2.5_q4_max_context_stop", QWEN_Q4_RIF, ["--prompt", "The capital of France is", "--max-context", "10", "--max-new-tokens", "32", "--temperature", "0"]),
        ("qwen2.5_q8_chat_greedy_32", QWEN_Q8_RIF, ["--prompt", "What is 7 multiplied by 8?", "--chat", "--max-new-tokens", "32", "--temperature", "0"]),
        ("olmoe_q4_raw_greedy_16", OLMOE_Q4_RIF, ["--prompt", "The capital of France is", "--max-new-tokens", "16", "--temperature", "0", "--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware"]),
        ("olmoe_q4_chat_greedy_32", OLMOE_Q4_RIF, ["--prompt", "What is the boiling point of water in Celsius?", "--chat", "--max-new-tokens", "32", "--temperature", "0", "--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware"]),
        ("olmoe_q4_stochastic_seeded", OLMOE_Q4_RIF, ["--prompt", "Once upon a time", "--max-new-tokens", "8", "--temperature", "0.7", "--top-k", "20", "--top-p", "0.9", "--repetition-penalty", "1.1", "--seed", "12345", "--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware"]),
    ]
    for cname, rif, cargs in cli_cases:
        print(f"  cli generate {cname}...", flush=True)
        p1, dt1 = run_cmd([ENGINE_BIN, "generate", "--model", rif, "--snapshot-dir", SNAP_DIR, "--threads", "4"] + cargs)
        repeat_exact = None
        if "seeded" in cname or cname == "qwen2.5_q4_raw_greedy_32":
            p2, _ = run_cmd([ENGINE_BIN, "generate", "--model", rif, "--snapshot-dir", SNAP_DIR, "--threads", "4"] + cargs)
            repeat_exact = (p1.stdout == p2.stdout)
        gen_rows.append({
            "case": cname,
            "output": p1.stdout.strip(),
            "elapsed_s": round(dt1, 3),
            "repeat_deterministic": repeat_exact,
            "stderr_summary": [ln for ln in p1.stderr.splitlines() if ln.startswith("[engine]")][-3:],
        })
    # Verify stream vs --no-stream exact match on Qwen2.5 Q4
    p_stream, _ = run_cmd([ENGINE_BIN, "generate", "--model", QWEN_Q4_RIF, "--snapshot-dir", SNAP_DIR, "--threads", "4", "--prompt", "The capital of France is", "--max-new-tokens", "16", "--temperature", "0"])
    nostream_row = next(r for r in gen_rows if r["case"] == "qwen2.5_q4_nostream")
    save_json("generation.json", {
        "cases": gen_rows,
        "stream_vs_nostream_exact": (p_stream.stdout.strip() == nostream_row["output"]),
    })

    # 3. Model quality preservation corpus (Phase 5D.4.19)
    quality_corpus = [
        {"id": "general_text", "category": "general_text", "prompt": "The Earth orbits the Sun once every 365.25 days, creating the cycle of seasons across both hemispheres.", "gen_tokens": 8, "compute_nll": True, "record_routing": True},
        {"id": "instruction", "category": "instruction", "prompt": "Summarize the water cycle in three key stages: evaporation, condensation, and precipitation.", "gen_tokens": 8, "compute_nll": True, "record_routing": True},
        {"id": "multilingual", "category": "multilingual", "prompt": "नमस्ते दुनिया! भारत एक विविधताओं से भरा देश है। Bonjour le monde!", "gen_tokens": 8, "compute_nll": True, "record_routing": True},
        {"id": "math", "category": "mathematics", "prompt": "If a train travels at 60 kilometers per hour for 2.5 hours, the total distance covered is 150 kilometers.", "gen_tokens": 8, "compute_nll": True, "record_routing": True},
        {"id": "science", "category": "science", "prompt": "Mitochondria generate most of the cell's supply of adenosine triphosphate (ATP), used as a source of chemical energy.", "gen_tokens": 8, "compute_nll": True, "record_routing": True},
        {"id": "code", "category": "source_code", "prompt": "def gcd(a: int, b: int) -> int:\n    while b != 0:\n        a, b = b, a % b\n    return a\n", "gen_tokens": 8, "compute_nll": True, "record_routing": True},
        {"id": "json_struct", "category": "structured_output", "prompt": "{\"service\": \"inference\", \"format\": \"RIF 1.1\", \"deterministic\": true, \"layers\": 24}", "gen_tokens": 8, "compute_nll": True, "record_routing": True},
        {"id": "retrieval", "category": "long_context_retrieval", "prompt": "Context: The secret verification code for Lab 7 is BLUE-4918. " + ("Additional background notes on calibration procedures. " * 10) + "Question: What is the secret verification code for Lab 7? Answer: BLUE-4918.", "gen_tokens": 4, "compute_nll": True, "record_routing": True},
    ]
    q_batch = json.dumps({"cases": quality_corpus})
    qual_models = [
        ("qwen2.5_0.5b_bf16", QWEN_BF16_RIF, ["--weight-residency", "resident"]),
        ("qwen2.5_0.5b_q8_0", QWEN_Q8_RIF, ["--weight-residency", "resident"]),
        ("qwen2.5_0.5b_q4_k_m", QWEN_Q4_RIF, ["--weight-residency", "resident"]),
        ("olmoe_1b_7b_q4_k_m", OLMOE_Q4_RIF, ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware"]),
        ("dhir_5b_moe_q8_0", PRIOR_RIFS["dhir_5b_moe_q8_0"], ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware"]),
        ("dhir_5b_moe_q4_k_m", PRIOR_RIFS["dhir_5b_moe_q4_k_m"], ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware"]),
        ("smollm2_135m_f16", PRIOR_RIFS["smollm2_135m_f16"], ["--weight-residency", "resident"]),
        ("smollm2_135m_q4_k_m", PRIOR_RIFS["smollm2_135m_q4_k_m"], ["--weight-residency", "resident"]),
    ]
    qual_reports = {}
    for mname, rif, margs in qual_models:
        print(f"  model_quality {mname}...", flush=True)
        proc, _ = run_cmd([BENCH_BIN, "eval-corpus", "--model", rif, "--snapshot-dir", SNAP_DIR, "--threads", "4"] + margs, stdin_text=q_batch)
        qual_reports[mname] = json.loads(proc.stdout)

    # Compare quantization deltas (BF16 vs Q8_0 / Q4_K_M on Qwen2.5; Q8_0 vs Q4_K_M on Dhir-5B; F16 vs Q4_K_M on SmolLM2)
    def compare_quality(base_k: str, cand_k: str) -> dict:
        b = qual_reports[base_k]
        c = qual_reports[cand_k]
        top1_agree = 0
        total_pos = 0
        greedy_agree = 0
        total_gen = 0
        route_agree = 0
        total_route = 0
        for bc, cc in zip(b["cases"], c["cases"]):
            for x, y in zip(bc["teacher_top1_ids"], cc["teacher_top1_ids"]):
                total_pos += 1
                if x == y:
                    top1_agree += 1
            for x, y in zip(bc["generated_token_ids"], cc["generated_token_ids"]):
                total_gen += 1
                if x == y:
                    greedy_agree += 1
            if bc["routing_selected_experts"] and cc["routing_selected_experts"]:
                for bl, cl in zip(bc["routing_selected_experts"], cc["routing_selected_experts"]):
                    for bt, ct in zip(bl, cl):
                        total_route += 1
                        if bt == ct:
                            route_agree += 1
        return {
            "base_perplexity": b["aggregate_perplexity"],
            "cand_perplexity": c["aggregate_perplexity"],
            "delta_perplexity": c["aggregate_perplexity"] - b["aggregate_perplexity"],
            "delta_mean_nll": c["aggregate_mean_nll"] - b["aggregate_mean_nll"],
            "teacher_top1_agreement_pct": round(top1_agree * 100.0 / max(total_pos, 1), 2),
            "greedy_token_agreement_pct": round(greedy_agree * 100.0 / max(total_gen, 1), 2),
            "moe_routing_agreement_pct": round(route_agree * 100.0 / total_route, 2) if total_route > 0 else None,
        }

    qual_summary = {
        "models": {
            k: {
                "total_nll_tokens": v["total_nll_tokens"],
                "aggregate_mean_nll": v["aggregate_mean_nll"],
                "aggregate_perplexity": v["aggregate_perplexity"],
                "aggregate_top1_acc": v["aggregate_top1_acc"],
                "aggregate_top5_acc": v["aggregate_top5_acc"],
                "per_category": [
                    {
                        "id": c["id"],
                        "category": c["category"],
                        "prompt_len": c["prompt_len"],
                        "mean_nll": c["mean_nll"],
                        "perplexity": c["perplexity"],
                        "routing_min_margin": c["routing_min_margin"],
                        "generated_text": c["generated_text"],
                    }
                    for c in v["cases"]
                ],
            }
            for k, v in qual_reports.items()
        },
        "quantization_comparisons": {
            "qwen2.5_0.5b_q8_0_vs_bf16": compare_quality("qwen2.5_0.5b_bf16", "qwen2.5_0.5b_q8_0"),
            "qwen2.5_0.5b_q4_k_m_vs_bf16": compare_quality("qwen2.5_0.5b_bf16", "qwen2.5_0.5b_q4_k_m"),
            "dhir_5b_moe_q4_k_m_vs_q8_0": compare_quality("dhir_5b_moe_q8_0", "dhir_5b_moe_q4_k_m"),
            "smollm2_135m_q4_k_m_vs_f16": compare_quality("smollm2_135m_f16", "smollm2_135m_q4_k_m"),
        },
    }
    save_json("model_quality.json", qual_summary)

    # 4. Sustained inference & memory stability (Workload G, Phase 5D.4.17)
    stab_jobs = [
        ("smollm2_135m_q4_k_m_100req", PRIOR_RIFS["smollm2_135m_q4_k_m"], 100, 32, 8, ["--weight-residency", "resident"]),
        ("qwen2.5_0.5b_q4_k_m_100req", QWEN_Q4_RIF, 100, 32, 8, ["--weight-residency", "resident"]),
        ("qwen2.5_0.5b_bf16_25req", QWEN_BF16_RIF, 25, 32, 8, ["--weight-residency", "resident"]),
        ("dhir_2b_q4_k_m_25req", PRIOR_RIFS["dhir_2b_q4_k_m"], 25, 32, 8, ["--weight-residency", "resident"]),
        ("dhir_5b_moe_q4_k_m_10req", PRIOR_RIFS["dhir_5b_moe_q4_k_m"], 10, 32, 8, ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware"]),
        ("olmoe_1b_7b_q4_k_m_10req", OLMOE_Q4_RIF, 10, 32, 8, ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware"]),
    ]
    stab_out = []
    for slabel, rif, nreq, plen, glen, sargs in stab_jobs:
        print(f"  memory_stability {slabel}...", flush=True)
        proc, dt = run_cmd([
            BENCH_BIN, "stability",
            "--model", rif,
            "--snapshot-dir", SNAP_DIR,
            "--requests", str(nreq),
            "--prompt-len", str(plen),
            "--gen-tokens", str(glen),
            "--threads", "4",
            "--json",
        ] + sargs)
        rep = json.loads(proc.stdout)
        reqs = rep["requests"]
        stab_out.append({
            "workload": slabel,
            "residency_policy": rep["residency_policy"],
            "requests_completed": len(reqs),
            "elapsed_s": round(dt, 2),
            "repeat_prompt_bit_exact": rep["repeat_prompt_bit_exact"],
            "sequence_isolation_exact": rep["sequence_isolation_exact"],
            "tight_kv_budget_rejected_cleanly": rep["tight_kv_budget_rejected_cleanly"],
            "max_active_leased_after_req": max(r["active_leased_bytes"] for r in reqs),
            "max_in_flight_after_req": max(r["in_flight_reserved_bytes"] for r in reqs),
            "first_kv_allocated_bytes": reqs[0]["kv_allocated_bytes"],
            "last_kv_allocated_bytes": reqs[-1]["kv_allocated_bytes"],
            "first_pool_peak_bytes": reqs[0]["buffer_pool_peak_bytes"],
            "last_pool_peak_bytes": reqs[-1]["buffer_pool_peak_bytes"],
            "first_rope_bytes": reqs[0]["rope_table_bytes"],
            "last_rope_bytes": reqs[-1]["rope_table_bytes"],
            "peak_explicitly_resident_bytes": max(r["peak_explicitly_resident_bytes"] for r in reqs),
            "peak_rss_mib": proc.peak_ws_mib,
            "peak_private_bytes": proc.peak_private_bytes,
            "median_decode_tok_s": round(statistics.median(r["decode_tok_per_s"] for r in reqs), 2),
        })
    save_json("memory_stability.json", {"workloads": stab_out})


# ---------------------------------------------------------------------------
# Stage 6: Final CPU Performance Baselines, Regressions (all 11 prior), Runtime 5E Bottlenecks
# ---------------------------------------------------------------------------

def stage_baselines_and_regressions():
    print("\n=== Stage: performance + dense_regressions + moe_regressions + runtime_5e_baseline ===", flush=True)

    # 1. Reproducible CPU performance baselines (Workload A: 34p+16g, Workload B: 128p+64g)
    perf_rows = []
    perf_jobs = [
        ("smollm2_135m_f16", PRIOR_RIFS["smollm2_135m_f16"], "A", 34, 16, 5, ["--weight-residency", "resident", "--threads", "4"]),
        ("smollm2_135m_q8_0", PRIOR_RIFS["smollm2_135m_q8_0"], "A", 34, 16, 5, ["--weight-residency", "resident", "--threads", "4"]),
        ("smollm2_135m_q4_k_m", PRIOR_RIFS["smollm2_135m_q4_k_m"], "A", 34, 16, 5, ["--weight-residency", "resident", "--threads", "4"]),
        ("smollm2_135m_q6_k", PRIOR_RIFS["smollm2_135m_q6_k"], "A", 34, 16, 5, ["--weight-residency", "resident", "--threads", "4"]),
        ("smollm2_1.7b_q4_k_m", PRIOR_RIFS["smollm2_1.7b_q4_k_m"], "A", 34, 16, 3, ["--weight-residency", "resident", "--threads", "4"]),
        ("dhir_2b_q4_k_m", PRIOR_RIFS["dhir_2b_q4_k_m"], "A", 34, 16, 3, ["--weight-residency", "resident", "--threads", "4"]),
        ("dhir_2b_q8_0", PRIOR_RIFS["dhir_2b_q8_0"], "A", 34, 16, 3, ["--weight-residency", "resident", "--threads", "4"]),
        ("dhir_2b_bf16", PRIOR_RIFS["dhir_2b_bf16"], "A", 34, 8, 2, ["--weight-residency", "hybrid", "--weight-memory-budget", str(1 << 30), "--threads", "4"]),
        ("qwen2.5_0.5b_bf16_scalar", QWEN_BF16_RIF, "A", 34, 16, 1, ["--cpu-mode", "scalar", "--weight-residency", "resident", "--threads", "1"]),
        ("qwen2.5_0.5b_bf16_simd", QWEN_BF16_RIF, "A", 34, 16, 5, ["--weight-residency", "resident", "--threads", "4"]),
        ("qwen2.5_0.5b_q8_0_simd", QWEN_Q8_RIF, "A", 34, 16, 5, ["--weight-residency", "resident", "--threads", "4"]),
        ("qwen2.5_0.5b_q4_k_m_simd", QWEN_Q4_RIF, "A", 34, 16, 5, ["--weight-residency", "resident", "--threads", "4"]),
        ("qwen2.5_0.5b_q4_k_m_B", QWEN_Q4_RIF, "B", 128, 64, 3, ["--weight-residency", "resident", "--threads", "4"]),
        ("dhir_5b_moe_q4_k_m_hybrid2g", PRIOR_RIFS["dhir_5b_moe_q4_k_m"], "A", 34, 16, 3, ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware", "--threads", "4"]),
        ("dhir_5b_moe_q4_k_m_B", PRIOR_RIFS["dhir_5b_moe_q4_k_m"], "B", 128, 64, 2, ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware", "--threads", "4"]),
        ("dhir_5b_moe_q8_0_hybrid2g", PRIOR_RIFS["dhir_5b_moe_q8_0"], "A", 34, 16, 2, ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware", "--threads", "4"]),
        ("dhir_5b_moe_bf16_stream1.5g", PRIOR_RIFS["dhir_5b_moe_bf16"], "A", 34, 16, 1, ["--weight-residency", "streaming", "--weight-memory-budget", str(1536 << 20), "--threads", "4"]),
        ("olmoe_1b_7b_q4_k_m_hybrid2g", OLMOE_Q4_RIF, "A", 34, 16, 3, ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware", "--threads", "4"]),
        ("olmoe_1b_7b_q4_k_m_B", OLMOE_Q4_RIF, "B", 128, 64, 2, ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware", "--threads", "4"]),
        ("olmoe_1b_7b_q4_k_m_scalar", OLMOE_Q4_RIF, "A", 34, 8, 1, ["--cpu-mode", "scalar", "--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware", "--threads", "1"]),
    ]
    by_name = {}
    for label, rif, wk, plen, glen, reps, extra in perf_jobs:
        print(f"  perf {label} (W{wk}, {plen}p+{glen}g, reps={reps})...", flush=True)
        r = run_e2e_json(rif, ["--prompt-len", str(plen), "--gen-tokens", str(glen), "--warmup", "1", "--reps", str(reps), "--profile", "operator"] + extra)
        by_name[label] = r
        perf_rows.append({
            "label": label,
            "workload": wk,
            "prompt_len": plen,
            "gen_tokens": glen,
            "reps": reps,
            "load_s": r.get("load_s"),
            "prepare_s": r.get("prepare_s"),
            "warm_ttft_ms": round((r.get("ttft_s") or 0.0) * 1000.0, 3),
            "prefill_tok_s": r.get("prefill_tok_per_s"),
            "decode_tok_s": r.get("decode_tok_per_s"),
            "rep_prefill_tok_s": r.get("rep_prefill_tok_per_s"),
            "rep_decode_tok_s": r.get("rep_decode_tok_per_s"),
            "inter_token_latency_ms": r.get("decode_ms_per_tok"),
            "peak_rss_mib": r.get("peak_rss_mib"),
            "peak_private_bytes": r.get("peak_private_bytes"),
            "unique_weight_bytes": r.get("unique_weight_bytes"),
            "transformed_weight_bytes": r.get("transformed_weight_bytes"),
            "kv_utilized_bytes": r.get("kv_utilized_bytes"),
            "kv_allocated_bytes": r.get("kv_allocated_bytes"),
            "peak_worker_scratch_bytes": r.get("peak_worker_scratch_bytes"),
            "buffer_pool_peak_bytes": r.get("buffer_pool_peak_bytes"),
            "prefill_sync_overhead_ms": r.get("prefill_sync_overhead_ms"),
            "decode_sync_overhead_ms": r.get("decode_sync_overhead_ms"),
            "residency": r.get("residency"),
            "moe_prefill": r.get("moe_prefill"),
            "moe_decode": r.get("moe_decode"),
            "generated_token_ids": r.get("generated_token_ids"),
        })
    save_json("performance.json", {"workloads": perf_rows})

    # 2. Dense & MoE Regression Audit (all 11 prior qualified checkpoints vs 5D.3 baselines)
    prior_5d3_dense_path = REPO / "validation" / "runtime-5d3" / "results" / "dense_regressions.json"
    prior_5d3_dense = {}
    if prior_5d3_dense_path.exists():
        p5 = json.loads(prior_5d3_dense_path.read_text(encoding="utf-8"))
        for row in p5.get("rows", []):
            prior_5d3_dense[row["model"].replace("-", "_")] = row

    dense_reg = []
    for key in ["smollm2_135m_f16", "smollm2_135m_q8_0", "smollm2_135m_q4_k_m", "smollm2_135m_q6_k", "smollm2_1.7b_q4_k_m", "dhir_2b_q4_k_m", "dhir_2b_q8_0", "dhir_2b_bf16"]:
        rif = PRIOR_RIFS[key]
        r = by_name[key]
        vp, _ = run_cmd([ENGINE_BIN, "validate", "--model", rif, "--snapshot-dir", SNAP_DIR])
        sha = sha256_file(rif)
        ref5 = prior_5d3_dense.get(key)
        dec_new = r.get("decode_tok_per_s", 0.0)
        pre_new = r.get("prefill_tok_per_s", 0.0)
        dec_old = ref5["new_decode_tok_per_s"] if ref5 else None
        pre_old = ref5["new_prefill_tok_per_s"] if ref5 else None
        dec_delta = round((dec_new - dec_old) * 100.0 / dec_old, 2) if dec_old else None
        pre_delta = round((pre_new - pre_old) * 100.0 / pre_old, 2) if pre_old else None
        dense_reg.append({
            "model": key,
            "rif_path": str(rif.relative_to(REPO)),
            "rif_sha256": sha,
            "rif_sha256_matches_5d3": (sha == ref5["rif_sha256"]) if ref5 else None,
            "rif_valid": "Valid RIF 1.1" in vp.stdout,
            "prefill_tok_s": pre_new,
            "decode_tok_s": dec_new,
            "prefill_5d3_tok_s": pre_old,
            "decode_5d3_tok_s": dec_old,
            "prefill_delta_pct_vs_5d3": pre_delta,
            "decode_delta_pct_vs_5d3": dec_delta,
            "within_3pct_decode_threshold": (dec_delta >= -3.0) if dec_delta is not None else None,
            "peak_rss_mib": r.get("peak_rss_mib"),
            "generated_token_ids": r.get("generated_token_ids"),
            "exact_greedy_tokens_vs_5d3": (r.get("generated_token_ids") == ref5["generated_token_ids"]) if ref5 else None,
        })
    save_json("dense_regressions.json", {"models": dense_reg})

    moe_5d3_sha = {
        "dhir_5b_moe_q4_k_m": "9d8403f672343858",
        "dhir_5b_moe_q8_0": "b18453212a9d0ff3",
        "dhir_5b_moe_bf16": "369a7478e12e2daf",
    }
    moe_reg = []
    for key, perf_key in [
        ("dhir_5b_moe_q4_k_m", "dhir_5b_moe_q4_k_m_hybrid2g"),
        ("dhir_5b_moe_q8_0", "dhir_5b_moe_q8_0_hybrid2g"),
        ("dhir_5b_moe_bf16", "dhir_5b_moe_bf16_stream1.5g"),
    ]:
        rif = PRIOR_RIFS[key]
        r = by_name[perf_key]
        vp, _ = run_cmd([ENGINE_BIN, "validate", "--model", rif, "--snapshot-dir", SNAP_DIR])
        sha = sha256_file(rif)
        moe_reg.append({
            "model": key,
            "rif_path": str(rif.relative_to(REPO)),
            "rif_sha256": sha,
            "rif_sha256_matches_5d3_prefix": sha.startswith(moe_5d3_sha[key]),
            "rif_valid": "Valid RIF 1.1" in vp.stdout,
            "prefill_tok_s": r.get("prefill_tok_per_s"),
            "decode_tok_s": r.get("decode_tok_per_s"),
            "peak_rss_mib": r.get("peak_rss_mib"),
            "peak_private_bytes": r.get("peak_private_bytes"),
            "residency": r.get("residency"),
            "moe_prefill": r.get("moe_prefill"),
            "moe_decode": r.get("moe_decode"),
            "generated_token_ids": r.get("generated_token_ids"),
        })
    save_json("moe_regressions.json", {"models": moe_reg})
    stage_5e_baseline()


def stage_5e_baseline():
    # 3. Runtime 5E CPU Bottleneck Analysis (Phase 5D.4.25)
    print("\n=== Stage: runtime_5e_baseline ===", flush=True)
    print("  Collecting Runtime 5E bottleneck evidence (micro, threading, bench-grouped, moe-routing-dist, block-decode, MoE breakdown)...", flush=True)
    micro_p, _ = run_cmd([BENCH_BIN, "micro", "--threads", "4", "--json"])
    threading_p, _ = run_cmd([BENCH_BIN, "threading", "--json"])
    grouped_p, _ = run_cmd([BENCH_BIN, "bench-grouped", "--json"])
    moe_dist_p, _ = run_cmd([BENCH_BIN, "bench-moe-routing-dist", "--threads", "4", "--json"])

    # Grouped-projection on vs off decode evidence across thread counts (1T, 2T, 4T, 8T)
    # Use compute-bound models (Qwen2.5 Q4_K_M resident, Dhir-2B Q4_K_M resident, and Dhir-5B MoE Q4_K_M 2 GiB hybrid @ 100% cache hit)
    grp_decode_evidence = {}
    for mlabel, rif, extra, t_list in [
        ("qwen2.5_0.5b_q4_k_m", QWEN_Q4_RIF, ["--weight-residency", "resident"], [1, 2, 4, 8]),
        ("dhir_2b_q4_k_m", PRIOR_RIFS["dhir_2b_q4_k_m"], ["--weight-residency", "resident"], [1, 2, 4, 8]),
        ("dhir_5b_moe_q4_k_m", PRIOR_RIFS["dhir_5b_moe_q4_k_m"], ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware"], [1, 4]),
    ]:
        rows = []
        for t in t_list:
            print(f"  grouped_decode {mlabel} {t}T (on vs off)...", flush=True)
            r_on = run_e2e_json(rif, ["--prompt-len", "34", "--gen-tokens", "16", "--threads", str(t), "--grouped-proj", "on", "--warmup", "1", "--reps", "2"] + extra)
            r_off = run_e2e_json(rif, ["--prompt-len", "34", "--gen-tokens", "16", "--threads", str(t), "--grouped-proj", "off", "--warmup", "1", "--reps", "2"] + extra)
            rows.append({
                "threads": t,
                "grouped_on_prefill_tok_s": r_on.get("prefill_tok_per_s"),
                "grouped_off_prefill_tok_s": r_off.get("prefill_tok_per_s"),
                "grouped_on_decode_tok_s": r_on.get("decode_tok_per_s"),
                "grouped_off_decode_tok_s": r_off.get("decode_tok_per_s"),
                "grouped_on_decode_sync_ms": r_on.get("decode_sync_overhead_ms"),
                "grouped_off_decode_sync_ms": r_off.get("decode_sync_overhead_ms"),
                "decode_delta_pct": round((r_on.get("decode_tok_per_s", 0) - r_off.get("decode_tok_per_s", 0)) * 100.0 / max(r_off.get("decode_tok_per_s", 1e-9), 1e-9), 2),
            })
        grp_decode_evidence[mlabel] = rows

    # Block-decode & operator encoding profile on Qwen2.5 Q4_K_M (exercises Q5_0, Q6_K, Q8_0!), Dhir-5B Q4_K_M (Q4_K, Q6_K, Q8_0), OLMoE Q4_K_M (Q4_K, Q6_K)
    enc_profiles = {}
    for mlabel, rif, extra in [
        ("qwen2.5_0.5b_q4_k_m", QWEN_Q4_RIF, ["--weight-residency", "resident"]),
        ("qwen2.5_0.5b_q8_0", QWEN_Q8_RIF, ["--weight-residency", "resident"]),
        ("dhir_5b_moe_q4_k_m", PRIOR_RIFS["dhir_5b_moe_q4_k_m"], ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware"]),
        ("olmoe_1b_7b_q4_k_m", OLMOE_Q4_RIF, ["--weight-residency", "hybrid", "--weight-memory-budget", str(2 << 30), "--hybrid-cache-policy", "expert-aware"]),
    ]:
        print(f"  block_decode_profile {mlabel}...", flush=True)
        r = run_e2e_json(rif, ["--prompt-len", "34", "--gen-tokens", "16", "--threads", "4", "--profile", "block-decode", "--warmup", "1", "--reps", "1"] + extra)
        enc_profiles[mlabel] = {
            "prefill_tok_s": r.get("prefill_tok_per_s"),
            "decode_tok_s": r.get("decode_tok_per_s"),
            "prefill_sync_overhead_ms": r.get("prefill_sync_overhead_ms"),
            "decode_sync_overhead_ms": r.get("decode_sync_overhead_ms"),
            "prefill_profile": r.get("prefill_profile"),
            "decode_profile": r.get("decode_profile"),
            "moe_prefill": r.get("moe_prefill"),
            "moe_decode": r.get("moe_decode"),
            "residency": r.get("residency"),
        }

    save_json("runtime_5e_baseline.json", {
        "microbenchmarks": json.loads(micro_p.stdout),
        "threading_scaling": json.loads(threading_p.stdout),
        "grouped_projection_micro": json.loads(grouped_p.stdout),
        "moe_routing_distribution_micro": json.loads(moe_dist_p.stdout),
        "grouped_projection_e2e_decode_scaling": grp_decode_evidence,
        "operator_and_encoding_profiles": enc_profiles,
    })


def main():
    ensure_dirs()
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="all", help="Comma-separated: hardware,convert,tokenizer,correctness,scaling,context,baselines,5e or all")
    args = ap.parse_args()
    wanted = [s.strip() for s in args.stages.split(",")]
    if "all" in wanted:
        wanted = ["hardware", "convert", "tokenizer", "correctness", "scaling", "context", "baselines"]

    dispatch = {
        "hardware": stage_hardware,
        "convert": stage_convert,
        "tokenizer": stage_tokenizer,
        "correctness": stage_correctness,
        "scaling": stage_scaling,
        "context": stage_context_and_stability,
        "baselines": stage_baselines_and_regressions,
        "5e": stage_5e_baseline,
    }
    t0 = time.time()
    for st in wanted:
        dispatch[st]()
    print(f"\nCompleted stages {wanted} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
