"""Independent greedy autoregressive generation verifier against HF Safetensors + NumPy + tokenizers."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer as HfTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "runtime-1"))
import reference_forward as rf  # noqa: E402


def greedy_generate_numpy(
    model_dir: Path,
    prompt: str,
    max_new_tokens: int,
    eos_ids: set[int],
) -> tuple[list[int], list[int], str]:
    tok = HfTokenizer.from_file(str(model_dir / "tokenizer.json"))
    prompt_ids = tok.encode(prompt, add_special_tokens=True).ids
    seq = list(prompt_ids)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        logits = rf.forward_hf_numpy(model_dir, seq)
        next_tok = int(np.argmax(logits[-1]))
        if next_tok in eos_ids:
            break
        seq.append(next_tok)
        generated.append(next_tok)
    text = tok.decode(generated, skip_special_tokens=True)
    return prompt_ids, generated, text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine-exe", type=Path, required=True)
    parser.add_argument("--rif", type=Path, required=True)
    parser.add_argument("--hf-dir", type=Path, required=True)
    parser.add_argument("--prompt", type=str, default="Gravity is a fundamental force that")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    args = parser.parse_args()
    args.snapshot_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    prompt_ids, ref_gen, ref_text = greedy_generate_numpy(
        args.hf_dir, args.prompt, args.max_new_tokens, eos_ids={0}
    )
    ref_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    proc = subprocess.run(
        [
            str(args.engine_exe),
            "generate",
            "--model",
            str(args.rif),
            "--prompt",
            args.prompt,
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--temperature",
            "0.0",
            "--no-stream",
            "--snapshot-dir",
            str(args.snapshot_dir),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    rust_s = time.perf_counter() - t1
    if proc.returncode != 0:
        raise RuntimeError(f"engine generate failed: {proc.stderr.decode('utf-8', 'replace')}")

    rust_text = proc.stdout.decode("utf-8")
    if rust_text.endswith("\r\n"):
        rust_text = rust_text[:-2]
    elif rust_text.endswith("\n") and not ref_text.endswith("\n"):
        rust_text = rust_text[:-1]

    tok = HfTokenizer.from_file(str(args.hf_dir / "tokenizer.json"))
    rust_gen = tok.encode(rust_text, add_special_tokens=False).ids

    print(f"prompt={args.prompt!r} prompt_ids={prompt_ids}")
    print(f"ref_s={ref_s:.3f}s ref_tokens={ref_gen}")
    print(f"ref_text ={ref_text!r}")
    print(f"rust_s={rust_s:.3f}s rust_tokens={rust_gen}")
    print(f"rust_text={rust_text!r}")
    print(proc.stderr.decode("utf-8", "replace").strip())

    if rust_text != ref_text or rust_gen != ref_gen:
        print("[FAIL] Greedy generation mismatch vs independent NumPy/HF reference!")
        sys.exit(1)
    print("[PASS] Deterministic greedy sequence and text match independent NumPy/HF reference 100%!")


if __name__ == "__main__":
    main()
