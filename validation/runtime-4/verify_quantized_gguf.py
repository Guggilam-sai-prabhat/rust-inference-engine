"""Independent Python/NumPy FP32 reference forward pass directly from a GGUF file.

Uses pinned upstream `gguf-py` (`target/rif-2c2-upstream/gguf`, llama.cpp commit
`e75ee11024befa163cbc0398f9e697e4b32c5f2c` / release b7642) to read and dequantize
weights from the original `.gguf` source independently of Rust and RIF 1.1, then
compares the resulting logits against the native Rust quantized engine (`run_forward`).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


def load_gguf_module(upstream_gguf_dir: Path):
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / "conformance" / "fixtures" / "rif"))
    from generate_v11 import load_decoder  # type: ignore

    quants_mod = load_decoder(upstream_gguf_dir)
    sys.modules["gguf"] = sys.modules["rif_fixture_gguf"]
    sys.modules["gguf.constants"] = sys.modules["rif_fixture_gguf.constants"]
    from rif_fixture_gguf.gguf_reader import GGUFReader  # type: ignore

    return GGUFReader, quants_mod.dequantize


def get_meta(reader, key: str, default=None):
    field = reader.fields.get(key)
    if field is None:
        return default
    val = field.contents()
    return val


def dequantize_tensor_f32(tensor, dequantize_fn) -> np.ndarray:
    # GGUF stores dimensions fastest-to-slowest; numpy view after dequantize has
    # shape reversed to standard C row-major [outer, inner].
    raw = tensor.data
    arr = dequantize_fn(raw, tensor.tensor_type)
    # gguf-py returns array matching reversed GGUF dims [ne[-1], ..., ne[0]]
    expected_shape = tuple(int(d) for d in reversed(tensor.shape))
    return np.asarray(arr, dtype=np.float32).reshape(expected_shape)


def permute_qk_interleaved_to_split_half(w: np.ndarray, n_heads: int, head_dim: int) -> np.ndarray:
    # Inverse of HF->GGUF permutation: [n_heads, head_dim/2, 2, hidden] -> [n_heads, 2, head_dim/2, hidden]
    hidden = w.shape[1]
    return (
        w.reshape(n_heads, head_dim // 2, 2, hidden)
        .transpose(0, 2, 1, 3)
        .reshape(n_heads * head_dim, hidden)
    )


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    variance = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    inv_rms = np.float32(1.0) / np.sqrt(variance + np.float32(eps))
    return (x * inv_rms) * weight


def rope_split_half(x: np.ndarray, theta: float) -> np.ndarray:
    seq_len, _, head_dim = x.shape
    half = head_dim // 2
    idx = np.arange(0, head_dim, 2, dtype=np.float32)
    inv_freq = np.float32(1.0) / (np.float32(theta) ** (idx / np.float32(head_dim)))
    positions = np.arange(seq_len, dtype=np.float32)[:, None]
    angles = positions * inv_freq[None, :]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(np.float32)


def forward_gguf_numpy(gguf_path: Path, upstream_dir: Path, token_ids: list[int]) -> np.ndarray:
    GGUFReader, dequantize_fn = load_gguf_module(upstream_dir)
    reader = GGUFReader(str(gguf_path), mode="r")

    hidden_size = int(get_meta(reader, "llama.embedding_length"))
    num_layers = int(get_meta(reader, "llama.block_count"))
    q_heads = int(get_meta(reader, "llama.attention.head_count"))
    kv_heads = int(get_meta(reader, "llama.attention.head_count_kv", q_heads))
    head_dim = int(get_meta(reader, "llama.attention.key_length", hidden_size // q_heads))
    eps = float(get_meta(reader, "llama.attention.layer_norm_rms_epsilon"))
    theta = float(get_meta(reader, "llama.rope.freq_base", 10_000.0))

    tensors = {t.name: t for t in reader.tensors}
    tied = "output.weight" not in tensors

    emb_table = dequantize_tensor_f32(tensors["token_embd.weight"], dequantize_fn)
    seq_len = len(token_ids)
    hidden = emb_table[np.array(token_ids, dtype=np.int64)].astype(np.float32)
    if not tied:
        del emb_table

    group_size = q_heads // kv_heads
    scale = np.float32(head_dim ** -0.5)
    causal_mask = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)

    for layer in range(num_layers):
        attn_norm_w = dequantize_tensor_f32(tensors[f"blk.{layer}.attn_norm.weight"], dequantize_fn)
        normed = rms_norm(hidden, attn_norm_w, eps)

        q_w = permute_qk_interleaved_to_split_half(
            dequantize_tensor_f32(tensors[f"blk.{layer}.attn_q.weight"], dequantize_fn),
            q_heads,
            head_dim,
        )
        k_w = permute_qk_interleaved_to_split_half(
            dequantize_tensor_f32(tensors[f"blk.{layer}.attn_k.weight"], dequantize_fn),
            kv_heads,
            head_dim,
        )
        v_w = dequantize_tensor_f32(tensors[f"blk.{layer}.attn_v.weight"], dequantize_fn)
        o_w = dequantize_tensor_f32(tensors[f"blk.{layer}.attn_output.weight"], dequantize_fn)

        q = (normed @ q_w.T).reshape(seq_len, q_heads, head_dim)
        k = (normed @ k_w.T).reshape(seq_len, kv_heads, head_dim)
        v = (normed @ v_w.T).reshape(seq_len, kv_heads, head_dim)

        q = rope_split_half(q, theta)
        k = rope_split_half(k, theta)

        q_t = np.transpose(q, (1, 0, 2))
        k_t = np.transpose(k, (1, 0, 2))
        v_t = np.transpose(v, (1, 0, 2))
        if group_size > 1:
            k_t = np.repeat(k_t, group_size, axis=0)
            v_t = np.repeat(v_t, group_size, axis=0)

        scores = (q_t @ np.transpose(k_t, (0, 2, 1))) * scale
        scores = scores + causal_mask[None, :, :]
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        attn_out = np.transpose(probs @ v_t, (1, 0, 2)).reshape(seq_len, q_heads * head_dim)
        hidden = hidden + (attn_out @ o_w.T)

        ffn_norm_w = dequantize_tensor_f32(tensors[f"blk.{layer}.ffn_norm.weight"], dequantize_fn)
        normed = rms_norm(hidden, ffn_norm_w, eps)
        gate_w = dequantize_tensor_f32(tensors[f"blk.{layer}.ffn_gate.weight"], dequantize_fn)
        up_w = dequantize_tensor_f32(tensors[f"blk.{layer}.ffn_up.weight"], dequantize_fn)
        down_w = dequantize_tensor_f32(tensors[f"blk.{layer}.ffn_down.weight"], dequantize_fn)

        gate = normed @ gate_w.T
        up = normed @ up_w.T
        silu = gate / (np.float32(1.0) + np.exp(-gate))
        hidden = hidden + ((silu * up) @ down_w.T)

    out_norm_w = dequantize_tensor_f32(tensors["output_norm.weight"], dequantize_fn)
    hidden = rms_norm(hidden, out_norm_w, eps)
    lm_head_w = emb_table if tied else dequantize_tensor_f32(tensors["output.weight"], dequantize_fn)
    logits = (hidden @ lm_head_w.T).astype(np.float32)
    return logits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--tokens", type=str, required=True)
    parser.add_argument("--rust-logits", type=Path, required=True)
    args = parser.parse_args()

    token_ids = [int(t) for t in args.tokens.split(",") if t]
    t0 = time.perf_counter()
    ref = forward_gguf_numpy(args.gguf, args.upstream, token_ids)
    elapsed = time.perf_counter() - t0

    rust = np.fromfile(args.rust_logits, dtype="<f4").reshape(ref.shape)
    abs_diff = np.abs(rust.astype(np.float64) - ref.astype(np.float64))
    max_abs_idx = int(np.argmax(abs_diff))
    pos, vocab_idx = divmod(max_abs_idx, ref.shape[1])
    max_abs = float(abs_diff.flat[max_abs_idx])

    denom = np.maximum(np.abs(ref.astype(np.float64)), 1e-3)
    max_rel = float(np.max(abs_diff / denom))

    top1_matches = [
        int(np.argmax(rust[p])) == int(np.argmax(ref[p])) for p in range(ref.shape[0])
    ]
    last_top5_ref = np.argsort(ref[-1])[::-1][:5].tolist()
    last_top5_rust = np.argsort(rust[-1])[::-1][:5].tolist()
    # Compute top1-top2 margin at last position to inspect rounding sensitivity.
    last_sorted = np.sort(ref[-1])[::-1]
    margin = float(last_sorted[0] - last_sorted[1])

    print(f"gguf={args.gguf.name} numpy_ref_s={elapsed:.4f} shape={list(ref.shape)}")
    print(
        f"max_abs_err={max_abs:.6e} max_rel_err={max_rel:.6e} "
        f"worst_pos={pos} worst_vocab={vocab_idx} "
        f"rust={rust[pos, vocab_idx]:.6f} ref={ref[pos, vocab_idx]:.6f}"
    )
    print(
        f"top1_match_all={all(top1_matches)} last_top1_margin={margin:.6f} "
        f"last_top5_rust={last_top5_rust} last_top5_ref={last_top5_ref}"
    )


if __name__ == "__main__":
    main()
