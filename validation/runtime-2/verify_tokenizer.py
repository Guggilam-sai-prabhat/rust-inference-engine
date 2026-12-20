"""Independent reference conformance check for Runtime 2 native tokenization & chat templates.

Compares the native Rust `engine-tokenizer` (loaded directly from RIF 1.1 artifacts
via `conformance/examples/tokenizer_conformance.rs`) against pinned upstream
Hugging Face `tokenizers` and `jinja2` reading the original source assets.
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

import jinja2
from tokenizers import Tokenizer as HfTokenizer


def read_gguf_chat_template(gguf_path: Path) -> str:
    with gguf_path.open("rb") as f:
        assert f.read(4) == b"GGUF"
        assert struct.unpack("<I", f.read(4))[0] == 3
        _tc, mc = struct.unpack("<QQ", f.read(16))

        def rstr() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8")

        def skip_val(tag: int):
            if tag in (0, 1, 7):
                return f.read(1)
            if tag in (2, 3):
                return f.read(2)
            if tag in (4, 5, 6):
                return f.read(4)
            if tag in (10, 11, 12):
                return f.read(8)
            if tag == 8:
                return rstr()
            if tag == 9:
                et = struct.unpack("<I", f.read(4))[0]
                cnt = struct.unpack("<Q", f.read(8))[0]
                if et in (0, 1, 7):
                    f.read(cnt)
                elif et in (2, 3):
                    f.read(cnt * 2)
                elif et in (4, 5, 6):
                    f.read(cnt * 4)
                elif et in (10, 11, 12):
                    f.read(cnt * 8)
                elif et == 8:
                    for _ in range(cnt):
                        rstr()
                else:
                    for _ in range(cnt):
                        skip_val(et)
                return None
            raise ValueError(f"Unknown GGUF tag {tag}")

        for _ in range(mc):
            k = rstr()
            t = struct.unpack("<I", f.read(4))[0]
            v = skip_val(t)
            if k == "tokenizer.chat_template":
                assert isinstance(v, str)
                return v
    raise RuntimeError(f"tokenizer.chat_template not found in {gguf_path}")


def render_jinja_ref(template_src: str, messages: list[dict], add_generation_prompt: bool, bos_token: str = "", eos_token: str = "") -> str:
    env = jinja2.Environment()

    def raise_exception(msg: str):
        raise RuntimeError(msg)

    env.globals["raise_exception"] = raise_exception
    tmpl = env.from_string(template_src)
    return tmpl.render(
        messages=messages,
        add_generation_prompt=add_generation_prompt,
        bos_token=bos_token,
        eos_token=eos_token,
    )


COMMON_PROMPTS = [
    "Explain gravity in one sentence.",
    "Hello, world! It's 2026-12-20, pi = 3.14159, and we're testing BPE.",
    "   leading spaces and trailing spaces   ",
    "Line 1\nLine 2\n\n\tIndented\r\nCRLF",
    "Digits: 0 12 345 6789 1000000",
    "French & German: C'est déjà l'été — naïve façade & Über!",
    "Hindi: नमस्ते दुनिया! गुरुत्वाकर्षण क्या है?",
    "Tamil: வணக்கம் உலகம்!",
    "Japanese: 重力を簡単に説明してください。",
    "Chinese: 请用简单的话解释万有引力。",
    "Arabic: مرحبا بالعالم! اشرح الجاذبية.",
    "Russian: Привет, мир! Объясни гравитацию.",
    "Emoji: 🚀🌍✨🎉",
    "Code: fn main() { println!(\"hello {}\", 42); }",
]

SMOLLM_SPECIAL_PROMPTS = [
    "<|endoftext|>Hello<|endoftext|>",
    "<|im_start|>user\nExplain gravity.<|im_end|>\n<|im_start|>assistant\n",
]

DHIR_SPECIAL_PROMPTS = [
    "<bos><|user|>Explain gravity.<|end_of_turn|><|assistant|><|nothink|>",
    "sin(x) + cos(y) = single cosine + sqrt(2) + log(10)",
    "x = a + b * c - d / e ^ 2 + √x",
]

CHAT_CASES = [
    {
        "messages": [{"role": "user", "content": "Explain gravity briefly."}],
        "add_generation_prompt": True,
    },
    {
        "messages": [
            {"role": "system", "content": "You are concise and accurate."},
            {"role": "user", "content": "What is 2 + 2?"},
            {"role": "assistant", "content": "4"},
            {"role": "user", "content": "And 4 + 4?"},
        ],
        "add_generation_prompt": True,
    },
    {
        "messages": [{"role": "user", "content": "नमस्ते! Hello 🌍"}],
        "add_generation_prompt": False,
    },
]


def run_rust(exe: Path, rif_path: Path, snapshot_dir: Path, payload: dict) -> dict:
    proc = subprocess.run(
        [str(exe), str(rif_path), "--snapshot-dir", str(snapshot_dir)],
        input=json.dumps(payload).encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Rust tokenizer_conformance failed ({proc.returncode}) on {rif_path}:\n{proc.stderr.decode('utf-8', 'replace')}"
        )
    return json.loads(proc.stdout.decode("utf-8"))


def verify_case(
    name: str,
    exe: Path,
    rif_path: Path,
    hf_tok_path: Path,
    snapshot_dir: Path,
    prompts: list[str],
    chat_template_src: str | None,
    bos_token: str,
    eos_token: str,
) -> None:
    chats = CHAT_CASES if chat_template_src is not None else []
    rust_out = run_rust(exe, rif_path, snapshot_dir, {"prompts": prompts, "chats": chats})
    hf_tok = HfTokenizer.from_file(str(hf_tok_path))

    prompt_mismatches = 0
    for idx, (text, r) in enumerate(zip(prompts, rust_out["prompts"])):
        enc_with = hf_tok.encode(text, add_special_tokens=True).ids
        enc_without = hf_tok.encode(text, add_special_tokens=False).ids
        dec_skip = hf_tok.decode(enc_with, skip_special_tokens=True)
        dec_keep = hf_tok.decode(enc_with, skip_special_tokens=False)

        if r["ids_with_special"] != enc_with:
            print(f"[FAIL] {name} prompt[{idx}] ids_with_special mismatch for {text!r}")
            print(f"  rust: {r['ids_with_special']}")
            print(f"  ref : {enc_with}")
            prompt_mismatches += 1
        if r["ids_without_special"] != enc_without:
            print(f"[FAIL] {name} prompt[{idx}] ids_without_special mismatch for {text!r}")
            print(f"  rust: {r['ids_without_special']}")
            print(f"  ref : {enc_without}")
            prompt_mismatches += 1
        if r["decoded_skip_special"] != dec_skip:
            print(f"[FAIL] {name} prompt[{idx}] decoded_skip_special mismatch for {text!r}")
            print(f"  rust: {r['decoded_skip_special']!r}")
            print(f"  ref : {dec_skip!r}")
            prompt_mismatches += 1
        if r["decoded_with_special"] != dec_keep:
            print(f"[FAIL] {name} prompt[{idx}] decoded_with_special mismatch for {text!r}")
            print(f"  rust: {r['decoded_with_special']!r}")
            print(f"  ref : {dec_keep!r}")
            prompt_mismatches += 1
        if r["streamed_skip_special"] != r["decoded_skip_special"]:
            print(f"[FAIL] {name} prompt[{idx}] stream decoder mismatch for {text!r}")
            print(f"  stream: {r['streamed_skip_special']!r}")
            print(f"  batch : {r['decoded_skip_special']!r}")
            prompt_mismatches += 1

    chat_mismatches = 0
    if chat_template_src is not None:
        for idx, (case, r) in enumerate(zip(chats, rust_out["chats"])):
            ref_rendered = render_jinja_ref(
                chat_template_src,
                case["messages"],
                case["add_generation_prompt"],
                bos_token=bos_token,
                eos_token=eos_token,
            )
            ref_ids = hf_tok.encode(ref_rendered, add_special_tokens=False).ids
            if r["rendered"] != ref_rendered:
                print(f"[FAIL] {name} chat[{idx}] rendered mismatch")
                print(f"  rust: {r['rendered']!r}")
                print(f"  ref : {ref_rendered!r}")
                chat_mismatches += 1
            if r["ids"] != ref_ids:
                print(f"[FAIL] {name} chat[{idx}] token IDs mismatch")
                print(f"  rust: {r['ids']}")
                print(f"  ref : {ref_ids}")
                chat_mismatches += 1

    status = "PASS" if (prompt_mismatches == 0 and chat_mismatches == 0) else "FAIL"
    print(
        f"[{status}] {name}: profile={rust_out['profile']} vocab={rust_out['vocab_size']} "
        f"bos={rust_out['bos_token_id']} eos={rust_out['eos_token_ids']} "
        f"prompts={len(prompts)} (mismatches={prompt_mismatches}) "
        f"chats={len(chats)} (mismatches={chat_mismatches})"
    )
    if prompt_mismatches or chat_mismatches:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    args = parser.parse_args()
    args.snapshot_dir.mkdir(parents=True, exist_ok=True)

    # 1. SmolLM2-135M HF (HFAS v1)
    verify_case(
        name="SmolLM2-135M (HFAS)",
        exe=args.exe,
        rif_path=Path("target/rif-2c6/smol.rif"),
        hf_tok_path=Path("target/m2b/smol/tokenizer.json"),
        snapshot_dir=args.snapshot_dir,
        prompts=COMMON_PROMPTS + SMOLLM_SPECIAL_PROMPTS,
        chat_template_src=None,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
    )

    # 2. SmolLM2-135M-Instruct dense F16 GGUF (GGTK v1 + ChatML)
    gguf_chat = read_gguf_chat_template(
        Path("target/gguf-qualification/SmolLM2-135M-Instruct-f16.gguf")
    )
    verify_case(
        name="SmolLM2-135M-Instruct-f16 (GGTK)",
        exe=args.exe,
        rif_path=Path("target/rif-gguf-measure/f16-smoke.rif"),
        hf_tok_path=Path("target/m2b/smol/tokenizer.json"),
        snapshot_dir=args.snapshot_dir,
        prompts=COMMON_PROMPTS + SMOLLM_SPECIAL_PROMPTS,
        chat_template_src=gguf_chat,
        bos_token="<|im_start|>",
        eos_token="<|im_end|>",
    )

    # 3. Dhir-2B HF (HFAS v1 + chat_template.jinja + single_word added tokens + TemplateProcessing BOS)
    dhir_chat = Path("target/m2b/dhir/chat_template.jinja").read_text(encoding="utf-8")
    verify_case(
        name="Dhir-2B (HFAS)",
        exe=args.exe,
        rif_path=Path("target/rif-2c6/dhir.rif"),
        hf_tok_path=Path("target/m2b/dhir/tokenizer.json"),
        snapshot_dir=args.snapshot_dir,
        prompts=COMMON_PROMPTS + DHIR_SPECIAL_PROMPTS,
        chat_template_src=dhir_chat,
        bos_token="<bos>",
        eos_token="<|end_of_turn|>",
    )


if __name__ == "__main__":
    main()
