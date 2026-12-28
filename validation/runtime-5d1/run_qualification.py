"""Run resource-light Dhir qualification against retained artifacts."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import platform
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
import zlib


HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def file_record(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": digest}


def source_inventory(source, rif):
    """Read headers and hash on disk with bounded memory."""
    files = {}
    tensors = {}
    dtype_counts = Counter()
    elements = 0
    bytes_in_tensors = 0
    for path in sorted(source.iterdir()):
        if not path.is_file():
            continue
        files[path.name] = file_record(path)
        if path.suffix != ".safetensors":
            continue
        with path.open("rb") as stream:
            size, = struct.unpack("<Q", stream.read(8))
            if size > min(100_000_000, path.stat().st_size - 8):
                raise ValueError(f"Invalid Safetensors header size for {path}")
            descriptors = json.loads(stream.read(size))
        descriptors.pop("__metadata__", None)
        for name, tensor in descriptors.items():
            if name in tensors:
                raise ValueError(f"Duplicate source tensor {name}")
            tensors[name] = path.name
            elements += math.prod(tensor["shape"])
            dtype_counts[tensor["dtype"]] += 1
            start, end = tensor["data_offsets"]
            bytes_in_tensors += end - start
    index = source / "model.safetensors.index.json"
    if not tensors or (index.exists() and read_json(index)["weight_map"] != tensors):
        raise ValueError("Source tensor inventory does not match its shard index")
    return {
        "files": files,
        "source_bytes": sum(info["bytes"] for info in files.values()),
        "source_tensor_count": len(tensors),
        "shards": len(set(tensors.values())),
        "unique_source_elements": elements,
        "unique_source_payload_bytes": bytes_in_tensors,
        "tensors_by_dtype": dict(dtype_counts),
        "config": read_json(source / "config.json"),
        "generation_config": read_json(source / "generation_config.json"),
        "retained_rif": file_record(rif),
    }


def tokenizer_cases():
    seeds = read_json(HERE / "prompts/tokenizer-seeds.json")
    prompts = list(seeds["edges"]) + seeds["sentences"]
    for label in seeds["labels"]:
        for sentence in seeds["sentences"]:
            prompts.extend((f"{label}: {sentence}", f"[{label}]\n{sentence}\n",
                            f" \t{sentence}\u00a0— {label}  "))

    def message(role, content):
        return {"role": role, "content": content}

    user = message("user", " \n சென்னை और पुणे के बारे में बताइए। \t")
    chats = [
        [user],
        [message("system", "Use one sentence."), user],
        [message("system", ""), user],
        [user, message("assistant", "They are cities."), message("user", "और बताइए।")],
        [user, message("assistant", ""), message("tool", '{"temperature": 29}')],
    ]
    return {
        "prompts": prompts,
        "chats": [{"messages": messages, "add_generation_prompt": add}
                  for messages in chats for add in (False, True)],
    }


def tokenizer_inputs(reference):
    cases = tokenizer_cases()
    sequences = [[token] for token in range(reference.get_vocab_size())]
    sequences.extend(reference.encode(text, add_special_tokens=False).ids
                     for text in ("😀", "👩🏽‍🔬", "क्‍ष", "\r\n", "<bos>नमस्ते<|end_of_turn|>"))
    cases["decode_sequences"] = sequences
    return cases


def tokenizer_qualification(source, rif, driver, scratch, native_json):
    import jinja2
    import tokenizers

    reference = tokenizers.Tokenizer.from_file(str(source / "tokenizer.json"))
    template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(
        (source / "chat_template.jinja").read_bytes().decode("utf-8")
    )
    cases = tokenizer_inputs(reference)
    sequences = cases["decode_sequences"]
    vocab_size = reference.get_vocab_size()
    started = time.perf_counter()
    if native_json is None:
        scratch.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(
            [str(driver.resolve()), str(rif), "--snapshot-dir", str(scratch)],
            input=json.dumps(cases).encode("utf-8"), capture_output=True, check=False,
        )
        if completed.returncode:
            raise RuntimeError(completed.stderr.decode("utf-8", errors="replace"))
        native = json.loads(completed.stdout)
    else:
        native = read_json(native_json)
    mismatches = []
    comparisons = Counter()

    def compare(field, expected, actual, case, **details):
        comparisons[field] += 1
        if expected != actual:
            mismatches.append({"field": field, "case": case, "expected": expected,
                               "actual": actual, **details})

    for prompt, actual in zip(cases["prompts"], native["prompts"], strict=True):
        ids_with = reference.encode(prompt, add_special_tokens=True).ids
        ids_without = reference.encode(prompt, add_special_tokens=False).ids
        compare("input_echo", prompt, actual["text"], prompt)
        compare("ids_with_special", ids_with, actual["ids_with_special"], prompt)
        compare("ids_without_special", ids_without, actual["ids_without_special"], prompt)
        for field, skip in (("decoded_skip_special", True), ("decoded_with_special", False),
                            ("streamed_skip_special", True)):
            compare(field, reference.decode(ids_with, skip_special_tokens=skip), actual[field],
                    prompt, expected_ids=ids_with, actual_ids=actual["ids_with_special"])

    for chat, actual in zip(cases["chats"], native["chats"], strict=True):
        rendered = template.render(bos_token="<bos>", eos_token="<eos>", tools=None, **chat)
        ids = reference.encode(rendered, add_special_tokens=False).ids
        compare("chat_rendered", rendered, actual["rendered"], chat,
                expected_ids=ids, actual_ids=actual["ids"])
        compare("chat_ids", ids, actual["ids"], chat)

    for ids, actual in zip(sequences, native["decoded"], strict=True):
        with_special = reference.decode(ids, skip_special_tokens=False)
        skip_special = reference.decode(ids, skip_special_tokens=True)
        compare("sequence_decode_with_special", with_special, actual["decoded_with_special"], ids)
        compare("sequence_decode_skip_special", skip_special, actual["decoded_skip_special"], ids)
        compare("sequence_stream_skip_special", skip_special, actual["streamed_skip_special"], ids)

    config = read_json(source / "config.json")
    for field in ("bos_token_id", "pad_token_id", "unk_token_id"):
        compare(field, config.get(field), native[field], "metadata")
    compare("eos_token_ids", config["eos_token_id"], native["eos_token_ids"], "metadata")
    compare("vocab_size", vocab_size, native["vocab_size"], "metadata")
    asset = read_json(source / "tokenizer.json")
    return {
        "status": "FAIL" if mismatches else "PASS",
        "reference": {"tokenizers": tokenizers.__version__, "jinja2": jinja2.__version__},
        "prompts": len(cases["prompts"]),
        "chat_cases": len(cases["chats"]),
        "decode_sequences": len(sequences),
        "tokenizer_metadata": {
            "vocab_size": vocab_size,
            "merge_rules": len(asset["model"]["merges"]),
            "added_tokens": len(asset["added_tokens"]),
            "normalizer": asset["normalizer"],
            "pre_tokenizer": asset["pre_tokenizer"],
            "byte_fallback": asset["model"]["byte_fallback"],
        },
        "comparisons": dict(comparisons),
        "elapsed_seconds": time.perf_counter() - started,
        "mismatches": mismatches,
    }


def hardware(scratch):
    from ctypes import Structure, WinDLL, byref, c_uint32, c_uint64, sizeof
    import os

    class MemoryStatus(Structure):
        _fields_ = [("length", c_uint32), ("load_percent", c_uint32)] + [
            (field, c_uint64) for field in (
                "total_physical_bytes", "available_physical_bytes", "commit_limit_bytes",
                "available_commit_bytes", "total_virtual_bytes", "available_virtual_bytes",
                "available_extended_virtual_bytes",
            )
        ]

    memory = MemoryStatus()
    memory.length = sizeof(memory)
    kernel = WinDLL("kernel32", use_last_error=True)
    if not kernel.GlobalMemoryStatusEx(byref(memory)):
        raise OSError("GlobalMemoryStatusEx failed")
    power = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True)
    return {
        "os": platform.platform(),
        "cpu": platform.processor(),
        "logical_processors": os.cpu_count(),
        "memory": {name: getattr(memory, name) for name, _ in memory._fields_[1:]},
        "disk": shutil.disk_usage(scratch)._asdict(),
        "power_plan": power.stdout.strip() if power.returncode == 0 else None,
    }


def load_helper(name, path):
    module_spec = importlib.util.spec_from_file_location(name, HERE.parent / path)
    reference = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(reference)
    return reference


def tokenizer_fixture(rif, output):
    """Copy the real metadata and tokenizer sections into a small diagnostic RIF."""
    writer = load_helper("rif_fixture", "../conformance/fixtures/rif/generate.py")
    sections = {}
    with rif.open("rb") as stream:
        header = stream.read(32)
        magic, major, minor, count, size, flags, checksum = struct.unpack("<8sHHIQII", header)
        if (magic, major, minor, size, flags) != (b"RIF\0\r\n\x1a\n", 1, 1, rif.stat().st_size, 0):
            raise ValueError("Expected a complete RIF 1.1 artifact")
        if not 3 <= count <= 1024:
            raise ValueError("Invalid RIF directory size")
        directory = stream.read(count * 24)
        if zlib.crc32(directory, zlib.crc32(header[:28])) != checksum:
            raise ValueError("RIF header checksum mismatch")
        for section, _, start, length in struct.iter_unpack("<IIQQ", directory):
            if section in (1, 0x10, 0x11, 0x12):
                if not 32 + len(directory) <= start < size or length > min(16 * 2**20, size - start - 4):
                    raise ValueError(f"Invalid bounds for section {section:#x}")
                stream.seek(start)
                chunk = stream.read(length)
                expected, = struct.unpack("<I", stream.read(4))
                if zlib.crc32(chunk) != expected:
                    raise ValueError(f"Section {section:#x} checksum mismatch")
                sections[section] = chunk
    sections[2], sections[3] = writer.tensor_directory(
        [(1, "tokenizer_fixture_dummy", 1, (1,), bytes(4), 0)]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(writer.artifact(sorted(sections.items())))


def numpy_reference(source, scratch):
    import numpy as np

    if read_json(source / "config.json")["model_type"] != "dhir":
        raise ValueError("The NumPy reference supports the pinned dense Dhir profile only")
    reference = load_helper("reference_forward", "runtime-1/reference_forward.py")
    scratch.mkdir(parents=True, exist_ok=True)
    ids = [2] + [5 + ((i * 7919 + 17) % 130_000) for i in range(127)]
    checkpoints = {}

    def capture(name, value):
        path = scratch / f"{name}.npy"
        np.save(path, value, allow_pickle=False)
        checkpoints[name] = {"shape": list(value.shape), **file_record(path)}

    started = time.perf_counter()
    logits = reference.forward_hf_numpy(source, ids, capture=capture)
    capture("logits", logits)
    prefixes = {}
    for size in (1, 4, 16, 32, 128):
        row = logits[size - 1]
        top5 = np.argsort(-row, kind="stable")[:5]
        prefixes[str(size)] = {"top5_ids": top5.tolist(), "top5_logits": row[top5].tolist()}
    return {
        "reference": "Independent repository NumPy forward",
        "numpy": np.__version__,
        "compute_dtype": "FP32",
        "device": "CPU",
        "attention": "explicit causal grouped-query attention",
        "elapsed_seconds": time.perf_counter() - started,
        "input_ids": ids,
        "prefixes_from_single_causal_forward": prefixes,
        "logit_nan_count": int(np.isnan(logits).sum()),
        "logit_infinity_count": int(np.isinf(logits).sum()),
        "checkpoints": checkpoints,
    }


def smollm_regression(driver, scratch, output):
    bench = load_helper("bench_5d", "runtime-5d/run_benchmarks.py")
    bench.SNAP_DIR = scratch
    scratch.mkdir(parents=True, exist_ok=True)
    results = {}
    for label, rif_name, _ in bench.QUALIFIED_MODELS:
        available = hardware(scratch)["memory"]["available_physical_bytes"]
        # Keep 384 MiB of available RAM beyond the artifact size for engine and OS headroom.
        required = (bench.RIF_DIR / rif_name).stat().st_size + 384 * 2**20
        if available < required:
            results[label] = {"status": "BLOCKED: insufficient memory",
                              "available_physical_bytes": available, "required_bytes": required}
        else:
            results[label] = bench.run_e2e_exe(driver, label, rif_name, prompt=bench.STANDARD_PROMPT,
                                               reps=3 if "1.7b" in label else 5)
        write_json(output, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("hardware", "inventory", "tokenizer", "reference",
                                          "tokenizer-input", "tokenizer-fixture", "smollm-regression"))
    parser.add_argument("--source", type=Path, default=Path("target/m2b/dhir"))
    parser.add_argument("--rif", type=Path, default=Path("target/rif-2c6/dhir.rif"))
    parser.add_argument("--scratch", type=Path, default=Path("target/runtime-5d1/snapshots"))
    parser.add_argument("--driver", type=Path,
                        default=Path("target/rif-msvc/release/examples/tokenizer_conformance.exe"))
    parser.add_argument("--native-json", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "hardware":
        args.scratch.mkdir(parents=True, exist_ok=True)
        result = hardware(args.scratch)
    elif args.stage == "inventory":
        result = source_inventory(args.source, args.rif)
    elif args.stage == "tokenizer":
        result = tokenizer_qualification(args.source, args.rif, args.driver, args.scratch,
                                         args.native_json)
    elif args.stage == "tokenizer-input":
        from tokenizers import Tokenizer

        result = tokenizer_inputs(Tokenizer.from_file(str(args.source / "tokenizer.json")))
    elif args.stage == "tokenizer-fixture":
        tokenizer_fixture(args.rif, args.output)
        return 0
    elif args.stage == "reference":
        result = numpy_reference(args.source, args.scratch)
    else:
        smollm_regression(args.driver, args.scratch, args.output)
        return 0
    write_json(args.output, result)
    return int(result.get("status") == "FAIL")


if __name__ == "__main__":
    raise SystemExit(main())
