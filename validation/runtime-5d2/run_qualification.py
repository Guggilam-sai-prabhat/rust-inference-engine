"""Run real Dhir checks using the pinned source and the existing native harnesses."""

import argparse
from collections import Counter
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

from compare_dhir_gguf import upstream

HERE = Path(__file__).resolve().parent
VALIDATION = HERE.parent
sys.dont_write_bytecode = True


def load_helper(name, path):
    spec = importlib.util.spec_from_file_location(name, VALIDATION / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prior = load_helper("dhir_5d1", "runtime-5d1/run_qualification.py")


def run_native(args, executable, *command, payload=None):
    name = (args.bin / executable).with_suffix(".exe" if sys.platform == "win32" else "")
    argv = [str(name.resolve()), *map(str, command), "--snapshot-dir", str(args.snapshot_dir)]
    if payload is not None or sys.platform != "win32":
        run = subprocess.run(argv, input=payload, capture_output=True, check=True)
        return {"stdout": run.stdout.decode(), "stderr": run.stderr.decode()}
    bench = load_helper("dhir_bench", "runtime-5d/run_benchmarks.py")
    result = bench.run_monitored(argv)
    if result["returncode"]:
        raise RuntimeError(result["stderr"] or result["stdout"])
    return result


def tokenizer(args, source, rif):
    from tokenizers import Tokenizer

    reader, _ = upstream(args.upstream)
    model = reader(source)
    fields = model.fields
    assert fields["tokenizer.ggml.pre"].contents() == "dhir"
    tokens = fields["tokenizer.ggml.tokens"].contents()
    types = fields["tokenizer.ggml.token_type"].contents()
    merges = fields["tokenizer.ggml.merges"].contents()
    single_word = set(fields["tokenizer.ggml.single_word_token_ids"].contents())
    bos, eos, eot, pad = (fields[f"tokenizer.ggml.{key}_token_id"].contents()
                          for key in ("bos", "eos", "eot", "padding"))
    assert fields["tokenizer.ggml.add_bos_token"].contents()
    assert not fields["tokenizer.ggml.add_eos_token"].contents()
    assert not fields["tokenizer.ggml.clean_spaces"].contents()
    assert len(set(tokens)) == len(tokens)
    added = [
        {"id": i, "content": token, "single_word": i in single_word, "lstrip": False,
         "rstrip": False, "normalized": False, "special": t == 3}
        for i, (token, t) in enumerate(zip(tokens, types, strict=True)) if t in (3, 4)
    ]
    asset = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
                          "use_regex": False},
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
                    "use_regex": False},
        "post_processor": {"type": "TemplateProcessing", "single": [
            {"SpecialToken": {"id": tokens[bos], "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}},
        ], "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {tokens[bos]: {"id": tokens[bos], "ids": [bos], "tokens": [tokens[bos]]}}},
        "model": {"type": "BPE", "dropout": None, "unk_token": None,
                  "continuing_subword_prefix": None, "end_of_word_suffix": None, "fuse_unk": False,
                  "byte_fallback": False, "ignore_merges": False,
                  "vocab": {token: i for i, token in enumerate(tokens)}, "merges": merges},
    }
    hf_reference = Tokenizer.from_file(str(args.hf / "tokenizer.json"))
    cases = prior.tokenizer_inputs(hf_reference)
    executable = "examples/tokenizer_conformance"
    native = run_native(args, executable, rif, payload=json.dumps(cases).encode())
    native_json = args.scratch / f"{rif.stem}-tokenizer.json"
    native_json.write_text(native["stdout"], encoding="utf8")
    driver = args.bin / executable
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        reference = Path(tmp)
        prior.write_json(reference / "tokenizer.json", asset)
        prior.write_json(reference / "config.json", {
            "bos_token_id": bos, "eos_token_id": [eos, eot], "pad_token_id": pad,
        })
        (reference / "chat_template.jinja").write_bytes(fields["tokenizer.chat_template"].contents().encode())
        source_result = prior.tokenizer_qualification(reference, rif, driver, args.scratch, native_json)
    hf_result = prior.tokenizer_qualification(args.hf, rif, driver, args.scratch, native_json)
    return {"gguf_semantic_reference": source_result, "hf_reference": hf_result,
            "token_types": dict(Counter(types)), "whole_word_tokens": len(single_word)}


def error_stats(expected, actual):
    reference = expected.astype(np.float64).ravel()
    native = actual.astype(np.float64).ravel()
    delta = np.abs(native - reference)
    denom = np.linalg.norm(reference) * np.linalg.norm(native)
    return {
        "max_abs": float(delta.max()), "mean_abs": float(delta.mean()),
        "rmse": float(np.sqrt(np.mean(delta ** 2))),
        "max_rel_floor_1e_3": float((delta / np.maximum(np.abs(reference), 1e-3)).max()),
        "cosine": float(np.dot(reference, native) / denom) if denom else None,
        "nan": int(np.isnan(native).sum()), "inf": int(np.isinf(native).sum()),
    }


def logit_stats(expected, actual):
    result = error_stats(expected, actual)
    order = np.argsort(-expected, axis=-1, kind="stable")[:, :5]
    actual_order = np.argsort(-actual, axis=-1, kind="stable")[:, :5]
    result.update(top1_matches=int(np.count_nonzero(order[:, 0] == actual_order[:, 0])),
                  top5_set_matches=sum(set(a) == set(b) for a, b in zip(order, actual_order, strict=True)),
                  positions=len(order), per_prefix={
                      str(n): {"expected": order[n - 1].tolist(), "actual": actual_order[n - 1].tolist(),
                               "top1_margin": float(expected[n - 1, order[n - 1, 0]] -
                                                    expected[n - 1, order[n - 1, 1]])}
                      for n in (1, 4, 16, 32, 128) if n <= len(order)})
    return result


def reference_comparison(args, rif, available):
    variant = args.variant
    root = args.scratch / f"reference-{variant}"
    trace_index = prior.read_json(root.with_suffix(".json"))
    ids = trace_index["token_ids"]
    expected = np.load(root / "logits.npy")
    native_dir = args.scratch / f"{variant}-{args.mode}"
    native_dir.mkdir(exist_ok=True)
    logits = native_dir / "logits.f32"
    cached = native_dir / "cached.f32"
    command = [rif, ",".join(map(str, ids)), "--dump-logits", logits, "--trace-dir", native_dir]
    if args.mode == "optimized":
        command.extend(["--optimized-threads", args.threads])
    if args.cached:
        command.extend(["--dump-cached-logits", cached])
    native = run_native(args, "examples/run_forward", *command)
    result = {"native": native, "available_physical_bytes": available,
              "token_ids": ids, "layers": {}}
    actual = np.fromfile(logits, dtype="<f4").reshape(expected.shape)
    result["logits"] = logit_stats(expected, actual)
    if args.cached:
        result["cached_vs_uncached"] = logit_stats(actual, np.fromfile(cached, dtype="<f4").reshape(actual.shape))
    scalar = args.scratch / f"{variant}-scalar/logits.f32"
    if args.mode == "optimized" and scalar.is_file():
        result["optimized_vs_scalar"] = logit_stats(np.fromfile(scalar, dtype="<f4").reshape(actual.shape), actual)
    for name in trace_index["captures"]:
        if name == "logits":
            continue
        ref = np.load(root / f"{name}.npy")
        if name.endswith((".probabilities", ".scaled_scores")):
            layer, operation = name.split(".")
            q, k = (np.fromfile(native_dir / f"{layer}.{role}_rope.f32", dtype="<f4").reshape(len(ids), -1, 128)
                    for role in ("query", "key"))
            grouped = np.repeat(k.transpose(1, 2, 0), q.shape[1] // k.shape[1], axis=0)
            scores = (q.transpose(1, 0, 2) @ grouped) * np.float32(128 ** -0.5)
            if operation == "probabilities":
                masked = scores + np.triu(np.full((len(ids), len(ids)), -np.inf, dtype=np.float32), 1)
                scores = np.exp(masked - masked.max(axis=-1, keepdims=True))
                scores /= scores.sum(axis=-1, keepdims=True)
            result["layers"][name] = {"derived_from_native_qk": True, **error_stats(ref, scores)}
        else:
            native = np.fromfile(native_dir / f"{name}.f32", dtype="<f4").reshape(ref.shape)
            result["layers"][name] = error_stats(ref, native)
    return result


def quality(expected, ids):
    bf16 = Path("target/runtime-5d1/reference/logits.npy")
    bf16_index = prior.read_json(VALIDATION / "runtime-5d1/results/reference.json")
    if bf16.is_file() and bf16_index["input_ids"][:len(ids)] == ids:
        dense = np.load(bf16, mmap_mode="r")[:len(ids)]
        metrics = logit_stats(dense, expected)

        def nll(logits):
            logits = logits[:-1].astype(np.float64)
            peaks = logits.max(axis=1)
            selected = logits[np.arange(len(ids) - 1), ids[1:]]
            return float(np.mean(peaks + np.log(np.exp(logits - peaks[:, None]).sum(axis=1)) - selected))

        teacher_forced = {
            kind: {"mean_nll": value, "perplexity": math.exp(value)}
            for kind, value in (("bf16", nll(dense)), ("quantized", nll(expected)))
        }
        return {"source_quantization_vs_bf16": metrics, "teacher_forced_fixed_ids": teacher_forced}
    return {"status": "BLOCKED: reference unavailable"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("tokenizer", "quality", "forward", "bench", "generate"))
    parser.add_argument("--variant", required=True, choices=("Q4_K_M", "Q8_0"))
    parser.add_argument("--scratch", type=Path, default=Path("target/runtime-5d2"))
    parser.add_argument("--snapshot-dir", type=Path)
    parser.add_argument("--rif-dir", type=Path)
    parser.add_argument("--bin", type=Path, default=Path("target/rif-msvc/release"))
    parser.add_argument("--hf", type=Path, default=Path("target/m2b/dhir"))
    parser.add_argument("--upstream", type=Path, default=Path("target/rif-2c2-upstream/gguf"))
    parser.add_argument("--mode", default="optimized", choices=("scalar", "optimized"))
    parser.add_argument("--threads", default="4")
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--prompt-len", type=int, default=34)
    parser.add_argument("--prompt")
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--headroom-mib", type=int, default=384)
    parser.add_argument("--output", type=Path, required=True)
    args, flags = parser.parse_known_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    args.snapshot_dir = args.snapshot_dir or (args.scratch / "snapshots")
    args.snapshot_dir.mkdir(parents=True, exist_ok=True)
    stem = f"Dhir-2B-{args.variant}"
    rif = (args.rif_dir or args.scratch) / f"{stem}.rif"
    source = args.scratch / f"{stem}.gguf"
    if args.stage == "tokenizer":
        result = tokenizer(args, source, rif)
    elif args.stage == "quality":
        root = args.scratch / f"reference-{args.variant}"
        ids = prior.read_json(root.with_suffix(".json"))["token_ids"]
        result = quality(np.load(root / "logits.npy"), ids)
    else:
        if sys.platform == "win32":
            available = prior.hardware(args.scratch)["memory"]["available_physical_bytes"]
        else:
            available = int(re.search(r"^MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text(), re.M)[1]) * 1024
        kv_bytes = (args.prompt_len + args.new_tokens) * 229_376 if args.stage in ("bench", "generate") else 32 * 229_376
        required = rif.stat().st_size + args.headroom_mib * 2**20 + kv_bytes
        if available < required:
            result = {"status": "BLOCKED: insufficient memory", "available_physical_bytes": available,
                      "estimated_required_bytes": required}
        elif args.stage == "forward":
            result = reference_comparison(args, rif, available)
        elif args.stage == "bench":
            prompt = ["--prompt", args.prompt] if args.prompt else ["--prompt-len", args.prompt_len]
            process = run_native(
                args, "examples/bench_cpu_profile", "e2e", "--model", rif, *prompt,
                "--gen-tokens", args.new_tokens, "--threads", args.threads, "--cpu-mode", args.mode,
                "--max-context", args.prompt_len + args.new_tokens + 64, "--warmup", 1, "--reps", args.reps,
                "--json", *flags,
            )
            result = json.loads(process.pop("stdout"))
            result["process_metrics"] = process
            result["available_physical_bytes"] = available
        else:
            run = run_native(args, "engine", "generate", "--model", rif, "--chat",
                             "--prompt", args.prompt or "Explain gravity in one sentence.",
                             "--cpu-mode", args.mode, "--threads", args.threads, "--max-context", 256,
                             "--max-new-tokens", args.new_tokens, *flags)
            result = {"text": run.pop("stdout"), "diagnostics": run.pop("stderr"),
                      "available_physical_bytes": available, "process_metrics": run}
    prior.write_json(args.output, result)


if __name__ == "__main__":
    main()
