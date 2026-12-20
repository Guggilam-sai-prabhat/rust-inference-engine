"""Independent Python/NumPy reference forward pass for Llama and Dhir HF checkpoints.

Reads raw Safetensors files directly (independent of Rust and RIF 1.1), runs a
full FP32 forward pass for a token ID sequence, and compares the resulting
logits against a raw little-endian FP32 logits dump produced by the Rust engine.
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np


def load_safetensors_dir(model_dir: Path) -> tuple[dict, dict[str, tuple[Path, int, int, str, list[int]]]]:
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(index_data["weight_map"].values()))
    else:
        shard_names = ["model.safetensors"]

    tensors: dict[str, tuple[Path, int, int, str, list[int]]] = {}
    for shard_name in shard_names:
        shard_path = model_dir / shard_name
        with shard_path.open("rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len).decode("utf-8"))
            data_start = 8 + header_len
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                start, end = meta["data_offsets"]
                tensors[name] = (
                    shard_path,
                    data_start + start,
                    end - start,
                    meta["dtype"],
                    meta["shape"],
                )
    return config, tensors


def read_tensor_f32(
    tensors: dict[str, tuple[Path, int, int, str, list[int]]],
    name: str,
) -> np.ndarray:
    shard_path, offset, length, dtype, shape = tensors[name]
    with shard_path.open("rb") as f:
        f.seek(offset)
        raw = f.read(length)
    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").copy()
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    elif dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        arr = (u16 << 16).view(np.float32)
    else:
        raise ValueError(f"Unsupported dtype {dtype} for {name}")
    return arr.reshape(shape)


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    variance = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    inv_rms = 1.0 / np.sqrt(variance + np.float32(eps))
    return (x * inv_rms) * weight


def rope_split_half(x: np.ndarray, theta: float) -> np.ndarray:
    # x: [seq_len, heads, head_dim]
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


def forward_hf_numpy(model_dir: Path, token_ids: list[int]) -> np.ndarray:
    config, tensors = load_safetensors_dir(model_dir)
    model_type = config.get("model_type")
    is_dhir = model_type == "dhir" or config.get("architectures") == ["DhirForCausalLM"]

    hidden_size = int(config["hidden_size"])
    num_layers = int(config["num_hidden_layers"])
    q_heads = int(config["num_attention_heads"])
    kv_heads = int(config.get("num_key_value_heads") or (8 if is_dhir else q_heads))
    head_dim = int(config.get("head_dim") or (128 if is_dhir else hidden_size // q_heads))
    eps = float(config.get("rms_norm_eps", 1e-6))
    theta = float(config.get("rope_theta", 1_000_000.0 if is_dhir else 10_000.0))
    tied = bool(config.get("tie_word_embeddings", is_dhir))

    seq_len = len(token_ids)
    emb_table = read_tensor_f32(tensors, "model.embed_tokens.weight")
    hidden = emb_table[np.array(token_ids, dtype=np.int64)].astype(np.float32)
    if not tied:
        del emb_table

    group_size = q_heads // kv_heads
    scale = np.float32(head_dim ** -0.5)
    causal_mask = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)

    for layer in range(num_layers):
        prefix = f"model.layers.{layer}"
        attn_norm_w = read_tensor_f32(tensors, f"{prefix}.input_layernorm.weight")
        normed = rms_norm(hidden, attn_norm_w, eps)

        q_w = read_tensor_f32(tensors, f"{prefix}.self_attn.q_proj.weight")
        k_w = read_tensor_f32(tensors, f"{prefix}.self_attn.k_proj.weight")
        v_w = read_tensor_f32(tensors, f"{prefix}.self_attn.v_proj.weight")
        o_w = read_tensor_f32(tensors, f"{prefix}.self_attn.o_proj.weight")

        q = (normed @ q_w.T).reshape(seq_len, q_heads, head_dim)
        k = (normed @ k_w.T).reshape(seq_len, kv_heads, head_dim)
        v = (normed @ v_w.T).reshape(seq_len, kv_heads, head_dim)

        if is_dhir:
            q_norm_w = read_tensor_f32(tensors, f"{prefix}.self_attn.q_norm.weight")
            k_norm_w = read_tensor_f32(tensors, f"{prefix}.self_attn.k_norm.weight")
            q = rms_norm(q, q_norm_w, eps)
            k = rms_norm(k, k_norm_w, eps)

        q = rope_split_half(q, theta)
        k = rope_split_half(k, theta)

        # Transpose to [heads, seq_len, head_dim]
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

        ffn_norm_w = read_tensor_f32(tensors, f"{prefix}.post_attention_layernorm.weight")
        normed = rms_norm(hidden, ffn_norm_w, eps)
        gate_w = read_tensor_f32(tensors, f"{prefix}.mlp.gate_proj.weight")
        up_w = read_tensor_f32(tensors, f"{prefix}.mlp.up_proj.weight")
        down_w = read_tensor_f32(tensors, f"{prefix}.mlp.down_proj.weight")

        gate = normed @ gate_w.T
        up = normed @ up_w.T
        silu = gate / (np.float32(1.0) + np.exp(-gate))
        hidden = hidden + ((silu * up) @ down_w.T)

    out_norm_w = read_tensor_f32(tensors, "model.norm.weight")
    hidden = rms_norm(hidden, out_norm_w, eps)
    lm_head_w = emb_table if tied else read_tensor_f32(tensors, "lm_head.weight")
    logits = (hidden @ lm_head_w.T).astype(np.float32)
    return logits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("tokens", type=str)
    parser.add_argument("--rust-logits", type=Path, required=True)
    args = parser.parse_args()

    token_ids = [int(t) for t in args.tokens.split(",") if t]
    t0 = time.perf_counter()
    ref = forward_hf_numpy(args.model_dir, token_ids)
    elapsed = time.perf_counter() - t0

    rust = np.fromfile(args.rust_logits, dtype="<f4").reshape(ref.shape)
    abs_diff = np.abs(rust.astype(np.float64) - ref.astype(np.float64))
    max_abs_idx = int(np.argmax(abs_diff))
    pos, vocab_idx = divmod(max_abs_idx, ref.shape[1])
    max_abs = float(abs_diff.flat[max_abs_idx])

    denom = np.maximum(np.abs(ref.astype(np.float64)), 1e-3)
    rel_diff = abs_diff / denom
    max_rel = float(np.max(rel_diff))

    top1_matches = [
        int(np.argmax(rust[p])) == int(np.argmax(ref[p])) for p in range(ref.shape[0])
    ]
    last_top5_ref = np.argsort(ref[-1])[::-1][:5].tolist()
    last_top5_rust = np.argsort(rust[-1])[::-1][:5].tolist()

    print(f"numpy_ref_s={elapsed:.4f} shape={list(ref.shape)}")
    print(
        f"max_abs_err={max_abs:.6e} max_rel_err={max_rel:.6e} "
        f"worst_pos={pos} worst_vocab_idx={vocab_idx} "
        f"rust={rust[pos, vocab_idx]:.6f} ref={ref[pos, vocab_idx]:.6f}"
    )
    print(f"top1_match_all={all(top1_matches)} last_top5_rust={last_top5_rust} last_top5_ref={last_top5_ref}")


if __name__ == "__main__":
    main()
