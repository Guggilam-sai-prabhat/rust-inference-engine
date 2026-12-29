"""Independent bounded-memory FP32 MoE numerical reference (NumPy).

Reads raw official GGUF (via pinned upstream `gguf-py` reader & block decoder)
or raw Safetensors shards directly — completely independent of Rust and RIF 1.1 —
and evaluates the exact official Dhir MoE architecture (`modeling_dhir_moe.py`):
  - Per-head Q/K RMSNorm before split-half RoPE (rope_theta = 10,000,000)
  - Causal Grouped-Query Attention (20Q / 5KV, head_dim = 128)
  - Post-attention RMSNorm -> router linear -> FP32 softmax -> deterministic top-k
    (descending prob, ascending expert_id tie-break) -> top-k renormalization
  - Sparse active-expert SwiGLU execution in strictly ascending expert_id order
  - Weighted expert output aggregation + residual connection
  - Final RMSNorm + row-tiled vocabulary output projection

Peak memory stays bounded (< ~400 MiB even for the 10.19 GiB BF16 checkpoint)
because every weight tensor and every individual expert is loaded/dequantized
on demand and discarded immediately after use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

VALIDATION = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(VALIDATION / "runtime-1")]
from fast_gguf import FastGgufFile  # noqa: E402
from reference_forward import load_safetensors_dir, read_tensor_f32, rms_norm  # noqa: E402


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def rope_split_half_at(x: np.ndarray, theta: float, start_pos: int = 0) -> np.ndarray:
    """Split-half RoPE at absolute positions `[start_pos, start_pos + seq_len)`."""
    seq_len, _, head_dim = x.shape
    half = head_dim // 2
    idx = np.arange(0, head_dim, 2, dtype=np.float32)
    inv_freq = np.float32(1.0) / (np.float32(theta) ** (idx / np.float32(head_dim)))
    positions = np.arange(start_pos, start_pos + seq_len, dtype=np.float32)[:, None]
    angles = positions * inv_freq[None, :]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(np.float32)


def compute_routing_numpy(
    router_logits: np.ndarray,
    top_k: int,
    norm_topk_prob: bool,
) -> dict[str, Any]:
    """Exact FP32 softmax + deterministic top-k (`prob DESC, expert_id ASC`)."""
    seq_len, num_experts = router_logits.shape
    logits = router_logits.astype(np.float32, copy=False)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float32)

    selected_experts: list[list[int]] = []
    selected_weights: list[list[float]] = []
    weight_sums: list[float] = []
    margins: list[float] = []
    expert_token_counts = [0] * num_experts

    for tok in range(seq_len):
        row = probs[tok]
        # Deterministic sort: probability DESC, expert_id ASC.
        order = sorted(range(num_experts), key=lambda e: (-float(row[e]), e))
        chosen = order[:top_k]
        w = [float(row[e]) for e in chosen]
        if norm_topk_prob:
            s = float(np.float32(sum(w)))
            w = [float(np.float32(val) / np.float32(s)) for val in w]
        selected_experts.append(chosen)
        selected_weights.append(w)
        weight_sums.append(float(sum(w)))
        for e in chosen:
            expert_token_counts[e] += 1
        if top_k < num_experts:
            margin = float(row[chosen[-1]]) - float(row[order[top_k]])
        else:
            margin = float("inf")
        margins.append(margin)

    return {
        "router_logits": logits,
        "routing_probs": probs,
        "selected_experts": selected_experts,
        "selected_weights": selected_weights,
        "weight_sums": weight_sums,
        "expert_token_counts": expert_token_counts,
        "topk_margins": margins,
    }


class GgufMoeSource:
    """Bounded-memory GGUF MoE weight reader using FastGgufFile + pinned upstream quants.py."""

    def __init__(self, gguf_path: Path, upstream_dir: Path) -> None:
        self.gguf = FastGgufFile(gguf_path, upstream_dir)
        arch = self.gguf.fields["general.architecture"]
        if arch != "dhirmoe":
            raise ValueError(f"Expected GGUF architecture 'dhirmoe', got {arch!r}")

        def field(suffix: str) -> Any:
            return self.gguf.fields[f"dhirmoe.{suffix}"]

        emb = self.gguf.tensors["token_embd.weight"]
        vocab_size = int(emb.shape[0])
        self.tied = "output.weight" not in self.gguf.tensors
        self.config = {
            "source_kind": "gguf",
            "vocab_size": vocab_size,
            "hidden_size": int(field("embedding_length")),
            "num_hidden_layers": int(field("block_count")),
            "num_attention_heads": int(field("attention.head_count")),
            "num_key_value_heads": int(field("attention.head_count_kv")),
            "head_dim": int(field("attention.key_length")),
            "rms_norm_eps": float(field("attention.layer_norm_rms_epsilon")),
            "rope_theta": float(field("rope.freq_base")),
            "num_experts": int(field("expert_count")),
            "num_experts_per_tok": int(field("expert_used_count")),
            "moe_intermediate_size": int(field("expert_feed_forward_length")),
            "norm_topk_prob": True,
            "tie_word_embeddings": self.tied,
        }

    def read_shared(self, role: str, rows: slice | None = None) -> np.ndarray:
        name = "token_embd.weight" if (role == "output.weight" and self.tied) else role
        t = self.gguf.tensors[name]
        if rows is None:
            raw = self.gguf.read_raw(t.data_offset, t.n_bytes)
            return self.gguf.decode_bytes(raw, t.shape, t.type_name)
        assert len(t.shape) == 2
        begin, end, step = rows.indices(t.shape[0])
        assert step == 1 and end >= begin
        offset = t.data_offset + begin * t.row_bytes
        length = (end - begin) * t.row_bytes
        raw = self.gguf.read_raw(offset, length)
        return self.gguf.decode_bytes(raw, (end - begin, t.shape[1]), t.type_name)

    def read_expert(self, layer: int, expert: int, proj: str) -> np.ndarray:
        gguf_proj = {"gate": "ffn_gate_exps", "up": "ffn_up_exps", "down": "ffn_down_exps"}[proj]
        t = self.gguf.tensors[f"blk.{layer}.{gguf_proj}.weight"]
        assert len(t.shape) == 3 and t.shape[0] == self.config["num_experts"], (
            f"unexpected stacked shape for {t.name}: {t.shape}"
        )
        slice_bytes = t.n_bytes // t.shape[0]
        assert slice_bytes * t.shape[0] == t.n_bytes
        raw = self.gguf.read_raw(t.data_offset + expert * slice_bytes, slice_bytes)
        return self.gguf.decode_bytes(raw, t.shape[1:], t.type_name)


class SafetensorsMoeSource:
    """Bounded-memory Safetensors MoE weight reader (reads 1 tensor/expert at a time)."""

    def __init__(self, model_dir: Path) -> None:
        raw_cfg, tensors = load_safetensors_dir(model_dir)
        self.tensors = tensors
        self.tied = bool(raw_cfg.get("tie_word_embeddings", False))
        self.config = {
            "source_kind": "safetensors",
            "vocab_size": int(raw_cfg["vocab_size"]),
            "hidden_size": int(raw_cfg["hidden_size"]),
            "num_hidden_layers": int(raw_cfg["num_hidden_layers"]),
            "num_attention_heads": int(raw_cfg["num_attention_heads"]),
            "num_key_value_heads": int(raw_cfg["num_key_value_heads"]),
            "head_dim": int(raw_cfg["head_dim"]),
            "rms_norm_eps": float(raw_cfg.get("rms_norm_eps", 1e-6)),
            "rope_theta": float(raw_cfg.get("rope_theta", 10_000_000.0)),
            "num_experts": int(raw_cfg["num_experts"]),
            "num_experts_per_tok": int(raw_cfg["num_experts_per_tok"]),
            "moe_intermediate_size": int(raw_cfg["moe_intermediate_size"]),
            "norm_topk_prob": bool(raw_cfg.get("norm_topk_prob", True)),
            "tie_word_embeddings": self.tied,
        }

    def _map_shared(self, role: str) -> str:
        if role == "token_embd.weight":
            return "model.embed_tokens.weight"
        if role == "output.weight":
            return "model.embed_tokens.weight" if self.tied else "lm_head.weight"
        if role == "output_norm.weight":
            return "model.norm.weight"
        parts = role.split(".")
        assert parts[0] == "blk" and parts[3] == "weight", role
        layer = parts[1]
        sub = {
            "attn_norm": "input_layernorm",
            "attn_q": "self_attn.q_proj",
            "attn_k": "self_attn.k_proj",
            "attn_v": "self_attn.v_proj",
            "attn_q_norm": "self_attn.q_norm",
            "attn_k_norm": "self_attn.k_norm",
            "attn_output": "self_attn.o_proj",
            "ffn_norm": "post_attention_layernorm",
            "ffn_gate_inp": "mlp.gate",
        }[parts[2]]
        return f"model.layers.{layer}.{sub}.weight"

    def read_shared(self, role: str, rows: slice | None = None) -> np.ndarray:
        return read_tensor_f32(self.tensors, self._map_shared(role), rows)

    def read_expert(self, layer: int, expert: int, proj: str) -> np.ndarray:
        hf_proj = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}[proj]
        return read_tensor_f32(self.tensors, f"model.layers.{layer}.mlp.experts.{expert}.{hf_proj}.weight")


def forward_moe_step(
    source: GgufMoeSource | SafetensorsMoeSource,
    token_ids: list[int],
    *,
    start_pos: int = 0,
    kv_cache: list[tuple[np.ndarray, np.ndarray]] | None = None,
    capture: Callable[[str, np.ndarray], None] | None = None,
    routing_traces: list[dict[str, Any]] | None = None,
    last_only: bool = False,
) -> np.ndarray:
    cfg = source.config
    vocab_size = cfg["vocab_size"]
    hidden_size = cfg["hidden_size"]
    num_layers = cfg["num_hidden_layers"]
    q_heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    num_experts = cfg["num_experts"]
    top_k = cfg["num_experts_per_tok"]
    norm_topk_prob = cfg["norm_topk_prob"]

    seq_len = len(token_ids)
    hidden = np.concatenate(
        [source.read_shared("token_embd.weight", slice(tok, tok + 1)) for tok in token_ids],
        axis=0,
    ).astype(np.float32, copy=False)
    if capture is not None:
        capture("embedding", hidden)

    group_size = q_heads // kv_heads
    scale = np.float32(head_dim ** -0.5)
    observed_layers = {0, num_layers // 2, num_layers - 1}

    for layer in range(num_layers):
        record_layer = capture is not None and layer in observed_layers

        def trace(name: str, value: np.ndarray) -> None:
            if record_layer and capture is not None:
                capture(f"layer_{layer}.{name}", value)

        attn_norm_w = source.read_shared(f"blk.{layer}.attn_norm.weight")
        normed = rms_norm(hidden, attn_norm_w, eps)
        trace("input_norm", normed)

        q_w = source.read_shared(f"blk.{layer}.attn_q.weight")
        k_w = source.read_shared(f"blk.{layer}.attn_k.weight")
        v_w = source.read_shared(f"blk.{layer}.attn_v.weight")
        q = (normed @ q_w.T).reshape(seq_len, q_heads, head_dim)
        k = (normed @ k_w.T).reshape(seq_len, kv_heads, head_dim)
        v = (normed @ v_w.T).reshape(seq_len, kv_heads, head_dim)
        del q_w, k_w, v_w
        trace("query_projection", q)
        trace("key_projection", k)
        trace("value_projection", v)

        q_norm_w = source.read_shared(f"blk.{layer}.attn_q_norm.weight")
        k_norm_w = source.read_shared(f"blk.{layer}.attn_k_norm.weight")
        q = rms_norm(q, q_norm_w, eps)
        k = rms_norm(k, k_norm_w, eps)
        del q_norm_w, k_norm_w
        trace("query_norm", q)
        trace("key_norm", k)

        q = rope_split_half_at(q, theta, start_pos=start_pos)
        k = rope_split_half_at(k, theta, start_pos=start_pos)
        trace("query_rope", q)
        trace("key_rope", k)

        q_t = np.transpose(q, (1, 0, 2))  # [q_heads, seq_len, head_dim]
        k_cur = np.transpose(k, (1, 0, 2))  # [kv_heads, seq_len, head_dim]
        v_cur = np.transpose(v, (1, 0, 2))

        if kv_cache is not None:
            if len(kv_cache) <= layer:
                kv_cache.append((k_cur.copy(), v_cur.copy()))
            else:
                k_prev, v_prev = kv_cache[layer]
                k_cur = np.concatenate([k_prev, k_cur], axis=1)
                v_cur = np.concatenate([v_prev, v_cur], axis=1)
                kv_cache[layer] = (k_cur, v_cur)

        total_kv = k_cur.shape[1]
        k_exp = np.repeat(k_cur, group_size, axis=0) if group_size > 1 else k_cur
        v_exp = np.repeat(v_cur, group_size, axis=0) if group_size > 1 else v_cur

        scores = (q_t @ np.transpose(k_exp, (0, 2, 1))) * scale
        q_pos = np.arange(start_pos, start_pos + seq_len)[:, None]
        k_pos = np.arange(total_kv)[None, :]
        mask = np.where(k_pos > q_pos, np.float32(-np.inf), np.float32(0.0))
        scores = scores + mask[None, :, :]
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        attn_out = np.transpose(probs @ v_exp, (1, 0, 2)).reshape(seq_len, q_heads * head_dim)
        trace("attention", attn_out)

        o_w = source.read_shared(f"blk.{layer}.attn_output.weight")
        projected = attn_out @ o_w.T
        del o_w
        trace("attention_projection", projected)
        hidden = hidden + projected
        trace("attention_residual", hidden)

        ffn_norm_w = source.read_shared(f"blk.{layer}.ffn_norm.weight")
        normed_ffn = rms_norm(hidden, ffn_norm_w, eps)
        del ffn_norm_w
        trace("ffn_norm", normed_ffn)

        router_w = source.read_shared(f"blk.{layer}.ffn_gate_inp.weight")
        router_logits = (normed_ffn @ router_w.T).astype(np.float32, copy=False)
        del router_w
        trace("router_logits", router_logits)

        routing = compute_routing_numpy(router_logits, top_k, norm_topk_prob)
        if routing_traces is not None:
            routing_traces.append({
                "layer_index": layer,
                "num_tokens": seq_len,
                "expert_count": num_experts,
                "experts_per_token": top_k,
                "router_logits": routing["router_logits"].ravel().tolist(),
                "routing_probs": routing["routing_probs"].ravel().tolist(),
                "selected_experts": routing["selected_experts"],
                "selected_weights": routing["selected_weights"],
                "weight_sums": routing["weight_sums"],
                "expert_token_counts": routing["expert_token_counts"],
                "topk_margins": routing["topk_margins"],
            })

        # Group active token assignments strictly in ascending expert_id order.
        moe_accum = np.zeros((seq_len, hidden_size), dtype=np.float32)
        for expert_id in range(num_experts):
            tok_indices = []
            tok_weights = []
            for tok in range(seq_len):
                for e_sel, w_sel in zip(
                    routing["selected_experts"][tok], routing["selected_weights"][tok]
                ):
                    if e_sel == expert_id:
                        tok_indices.append(tok)
                        tok_weights.append(w_sel)
            if not tok_indices:
                continue

            exp_in = normed_ffn[tok_indices]
            gate_w = source.read_expert(layer, expert_id, "gate")
            up_w = source.read_expert(layer, expert_id, "up")
            gate = (exp_in @ gate_w.T).astype(np.float32, copy=False)
            up = (exp_in @ up_w.T).astype(np.float32, copy=False)
            del gate_w, up_w
            silu = gate / (np.float32(1.0) + np.exp(-gate))
            activated = (silu * up).astype(np.float32, copy=False)
            down_w = source.read_expert(layer, expert_id, "down")
            exp_out = (activated @ down_w.T).astype(np.float32, copy=False)
            del down_w

            if record_layer and capture is not None:
                capture(f"layer_{layer}.expert_{expert_id}.gate", gate)
                capture(f"layer_{layer}.expert_{expert_id}.up", up)
                capture(f"layer_{layer}.expert_{expert_id}.swiglu", activated)
                capture(f"layer_{layer}.expert_{expert_id}.down", exp_out)

            weights_arr = np.asarray(tok_weights, dtype=np.float32)[:, None]
            moe_accum[tok_indices] = moe_accum[tok_indices] + weights_arr * exp_out

        trace("moe_output", moe_accum)
        hidden = hidden + moe_accum
        trace("output", hidden)

    out_norm_w = source.read_shared("output_norm.weight")
    if last_only:
        hidden_proj = rms_norm(hidden[-1:, :], out_norm_w, eps)
    else:
        hidden_proj = rms_norm(hidden, out_norm_w, eps)
        if capture is not None:
            capture("final_norm", hidden_proj)
    del out_norm_w

    out_rows = hidden_proj.shape[0]
    logits = np.empty((out_rows, vocab_size), dtype=np.float32)
    for begin in range(0, vocab_size, 4096):
        end = min(begin + 4096, vocab_size)
        w_chunk = source.read_shared("output.weight", slice(begin, end))
        logits[:, begin:end] = hidden_proj @ w_chunk.T
        del w_chunk
    return logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="GGUF file or Safetensors directory")
    parser.add_argument("--upstream", type=Path, default=Path("target/rif-2c2-upstream/gguf"))
    parser.add_argument("--tokens", required=True, help="Comma-separated input token IDs")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--greedy", type=int, default=0, help="Number of greedy next tokens to generate")
    parser.add_argument("--capture-tensors", action="store_true", help="Save layer 0/mid/last .npy captures")
    args = parser.parse_args()

    token_ids = [int(t) for t in args.tokens.split(",") if t]
    if args.source.is_dir():
        source: GgufMoeSource | SafetensorsMoeSource = SafetensorsMoeSource(args.source)
    else:
        source = GgufMoeSource(args.source, args.upstream)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    captures: dict[str, dict[str, Any]] = {}

    def capture_fn(name: str, array: np.ndarray) -> None:
        p = args.output_dir / f"{name}.npy"
        np.save(p, array.astype(np.float32, copy=False))
        captures[name] = {"shape": list(array.shape), "sha256": digest_file(p)}

    routing_traces: list[dict[str, Any]] = []
    kv_cache: list[tuple[np.ndarray, np.ndarray]] | None = [] if args.greedy > 0 else None

    t0 = time.perf_counter()
    logits = forward_moe_step(
        source,
        token_ids,
        start_pos=0,
        kv_cache=kv_cache,
        capture=capture_fn if args.capture_tensors else None,
        routing_traces=routing_traces,
        last_only=False,
    )
    forward_s = time.perf_counter() - t0
    capture_fn("logits", logits)

    routing_path = args.output_dir / "routing_trace.json"
    routing_path.write_text(json.dumps(routing_traces, indent=2) + "\n", encoding="utf-8")

    greedy_ids: list[int] = []
    decode_routing: list[dict[str, Any]] = []
    t_greedy = time.perf_counter()
    if args.greedy > 0:
        next_tok = int(np.argmax(logits[-1]))
        greedy_ids.append(next_tok)
        pos = len(token_ids)
        for _ in range(1, args.greedy):
            step_traces: list[dict[str, Any]] = []
            step_logits = forward_moe_step(
                source,
                [next_tok],
                start_pos=pos,
                kv_cache=kv_cache,
                capture=None,
                routing_traces=step_traces,
                last_only=True,
            )
            decode_routing.append({"step": len(greedy_ids), "token_id": next_tok, "layers": step_traces})
            next_tok = int(np.argmax(step_logits[-1]))
            greedy_ids.append(next_tok)
            pos += 1
    greedy_s = time.perf_counter() - t_greedy
    if decode_routing:
        (args.output_dir / "decode_routing_trace.json").write_text(
            json.dumps(decode_routing, indent=2) + "\n", encoding="utf-8"
        )

    last_top5 = np.argsort(-logits[-1], kind="stable")[:5]
    meta = {
        "source": str(args.source),
        "config": source.config,
        "token_ids": token_ids,
        "greedy_ids": greedy_ids,
        "last_pos_top5": [[int(t), float(logits[-1, t])] for t in last_top5],
        "forward_s": forward_s,
        "greedy_s": greedy_s,
        "numpy_version": np.__version__,
        "captures": captures,
        "routing_trace_file": str(routing_path),
    }
    (args.output_dir / "reference.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "forward_s": round(forward_s, 3),
        "greedy_s": round(greedy_s, 3),
        "greedy_ids": greedy_ids,
        "last_pos_top5": meta["last_pos_top5"],
        "captured_tensors": len(captures),
        "routing_layers": len(routing_traces),
    }))


if __name__ == "__main__":
    main()
