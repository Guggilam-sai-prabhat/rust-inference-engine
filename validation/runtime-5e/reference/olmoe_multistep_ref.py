#!/usr/bin/env python3
"""Independent pure-NumPy FP32 multi-step greedy generation reference for OLMoE (GGUF v3).

Closes Runtime 5D.4 outstanding item 6.2 by independently running multi-step
autoregressive greedy generation (prefill + incremental KV-cached decode steps)
directly from `OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` without reusing any Rust
engine code, recording per-step logits (top-5 + full final step), greedy token
IDs, and per-layer routing decisions & top-k boundary margins.
"""

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

REF_5D4_DIR = Path(__file__).resolve().parents[2] / "runtime-5d4" / "reference"
sys.path.insert(0, str(REF_5D4_DIR))

from qwen2_numpy_ref import rms_norm  # noqa: E402
from olmoe_numpy_ref import GgufOlmoeSource  # noqa: E402


def rope_split_half_at(x: np.ndarray, theta: float, start_pos: int) -> np.ndarray:
    """Split-half RoPE for x of shape [seq_len, heads, head_dim] starting at start_pos."""
    seq_len, _heads, head_dim = x.shape
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float64) * 2.0 / head_dim))
    positions = np.arange(start_pos, start_pos + seq_len, dtype=np.float64)
    angles = np.outer(positions, inv_freq)
    cos = np.cos(angles).astype(np.float32)[:, None, :]
    sin = np.sin(angles).astype(np.float32)[:, None, :]
    x0 = x[..., :half]
    x1 = x[..., half:]
    out = np.empty_like(x, dtype=np.float32)
    out[..., :half] = x0 * cos - x1 * sin
    out[..., half:] = x0 * sin + x1 * cos
    return out


class CachedOlmoeRef:
    """Bounded-memory cached pure-NumPy OLMoE reference (caches shared layer weights,
    slices only active top-k experts on demand from GGUF)."""

    def __init__(self, src: GgufOlmoeSource):
        self.src = src
        self.cfg = src.cfg
        self.layers = self.cfg["num_hidden_layers"]
        self.q_heads = self.cfg["num_attention_heads"]
        self.kv_heads = self.cfg["num_key_value_heads"]
        self.hidden = self.cfg["hidden_size"]
        self.head_dim = self.hidden // self.q_heads
        self.eps = self.cfg["rms_norm_eps"]
        self.theta = self.cfg["rope_theta"]
        self.top_k = self.cfg["num_experts_per_tok"]
        self.norm_topk = self.cfg["norm_topk_prob"]
        self.gqa = self.q_heads // self.kv_heads
        self.scale = np.float32(self.head_dim ** -0.5)
        self.kv_cache = [(None, None) for _ in range(self.layers)]
        self.seq_len = 0
        # Load shared non-expert weights once (~300 MiB total) to avoid re-reading 4x.
        self.shared = {}
        for l in range(self.layers):
            for suffix in (
                "attn_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "attn_output.weight",
                "ffn_norm.weight",
                "ffn_gate_inp.weight",
            ):
                name = f"blk.{l}.{suffix}"
                self.shared[name] = src.get(name)
        self.output_norm = src.get("output_norm.weight")
        self.lm_head = src.get("output.weight")

    def step(self, token_ids: list[int]):
        start_pos = self.seq_len
        q_seq = len(token_ids)
        h = self.src.get_embedding_rows(token_ids)
        routing_layers = []

        for l in range(self.layers):
            normed = rms_norm(h, self.shared[f"blk.{l}.attn_norm.weight"], self.eps)
            q_proj = normed @ self.shared[f"blk.{l}.attn_q.weight"].T
            k_proj = normed @ self.shared[f"blk.{l}.attn_k.weight"].T
            v_new = (normed @ self.shared[f"blk.{l}.attn_v.weight"].T).reshape(
                q_seq, self.kv_heads, self.head_dim
            )

            q_normed = rms_norm(
                q_proj, self.shared[f"blk.{l}.attn_q_norm.weight"], self.eps
            ).reshape(q_seq, self.q_heads, self.head_dim)
            k_normed = rms_norm(
                k_proj, self.shared[f"blk.{l}.attn_k_norm.weight"], self.eps
            ).reshape(q_seq, self.kv_heads, self.head_dim)

            q = rope_split_half_at(q_normed, self.theta, start_pos)
            k_new = rope_split_half_at(k_normed, self.theta, start_pos)

            k_prev, v_prev = self.kv_cache[l]
            if k_prev is None:
                k_all, v_all = k_new, v_new
            else:
                k_all = np.concatenate([k_prev, k_new], axis=0)
                v_all = np.concatenate([v_prev, v_new], axis=0)
            self.kv_cache[l] = (k_all, v_all)
            total_len = k_all.shape[0]

            attn = np.empty((q_seq, self.q_heads, self.head_dim), dtype=np.float32)
            for qh in range(self.q_heads):
                kvh = qh // self.gqa
                scores = (q[:, qh, :] @ k_all[:, kvh, :].T) * self.scale
                # Causal mask: query i at abs pos (start_pos + i) attends to 0..=(start_pos + i)
                for i in range(q_seq):
                    abs_p = start_pos + i
                    if abs_p + 1 < total_len:
                        scores[i, abs_p + 1 :] = -np.inf
                scores = scores - np.max(scores, axis=-1, keepdims=True)
                probs = np.exp(scores, dtype=np.float32)
                probs /= np.sum(probs, axis=-1, keepdims=True)
                attn[:, qh, :] = probs @ v_all[:, kvh, :]

            attn_2d = attn.reshape(q_seq, self.q_heads * self.head_dim)
            attn_out = attn_2d @ self.shared[f"blk.{l}.attn_output.weight"].T
            h = h + attn_out

            ffn_in = rms_norm(h, self.shared[f"blk.{l}.ffn_norm.weight"], self.eps)
            router_logits = ffn_in @ self.shared[f"blk.{l}.ffn_gate_inp.weight"].T

            r_max = np.max(router_logits, axis=-1, keepdims=True)
            r_exp = np.exp(router_logits - r_max, dtype=np.float32)
            r_probs = r_exp / np.sum(r_exp, axis=-1, keepdims=True)

            selected_experts = []
            selected_weights = []
            margins = []
            active_map: dict[int, list[tuple[int, float]]] = {}
            for t in range(q_seq):
                row = r_probs[t]
                order = sorted(range(len(row)), key=lambda idx: (-float(row[idx]), idx))
                top_ids = order[: self.top_k]
                top_w = [float(row[idx]) for idx in top_ids]
                margin = float(row[order[self.top_k - 1]] - row[order[self.top_k]])
                if self.norm_topk:
                    s = sum(top_w)
                    top_w = [w / s for w in top_w]
                selected_experts.append(top_ids)
                selected_weights.append(top_w)
                margins.append(margin)
                for eid, w in zip(top_ids, top_w):
                    active_map.setdefault(eid, []).append((t, w))

            routing_layers.append(
                {
                    "layer": l,
                    "selected_experts": selected_experts,
                    "selected_weights": selected_weights,
                    "min_margin": min(margins),
                    "active_expert_count": len(active_map),
                }
            )

            moe_accum = np.zeros((q_seq, self.hidden), dtype=np.float32)
            for eid in sorted(active_map.keys()):
                pairs = active_map[eid]
                tok_idx = [p[0] for p in pairs]
                ws = np.array([p[1] for p in pairs], dtype=np.float32)[:, None]
                x_e = ffn_in[tok_idx]
                w_gate = self.src.get_expert_slice(f"blk.{l}.ffn_gate_exps.weight", eid)
                w_up = self.src.get_expert_slice(f"blk.{l}.ffn_up_exps.weight", eid)
                w_down = self.src.get_expert_slice(f"blk.{l}.ffn_down_exps.weight", eid)
                g = x_e @ w_gate.T
                u = x_e @ w_up.T
                act = (g / (1.0 + np.exp(-g.astype(np.float64)))).astype(np.float32) * u
                out_e = act @ w_down.T
                for row_i, ti in enumerate(tok_idx):
                    moe_accum[ti] += ws[row_i, 0] * out_e[row_i]
            h = h + moe_accum

        self.seq_len += q_seq
        final_norm = rms_norm(h[-1:], self.output_norm, self.eps)
        logits = (final_norm @ self.lm_head.T)[0]
        return logits, routing_layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="OLMoE GGUF file")
    ap.add_argument("--tokens", required=True, help="Comma-separated prompt token IDs")
    ap.add_argument("--steps", type=int, default=4, help="Greedy generation steps")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    src = GgufOlmoeSource(Path(args.source))
    prompt_tokens = [int(x) for x in args.tokens.split(",") if x.strip()]
    ref = CachedOlmoeRef(src)

    generated = []
    step_records = []

    logits, routing = ref.step(prompt_tokens)
    for step_idx in range(args.steps):
        top5 = np.argsort(-logits)[:5].tolist()
        next_tok = int(top5[0])
        margin_12 = float(logits[top5[0]] - logits[top5[1]])
        generated.append(next_tok)
        step_records.append(
            {
                "step": step_idx,
                "next_token": next_tok,
                "top5": [int(x) for x in top5],
                "top5_logits": [float(logits[x]) for x in top5],
                "top1_top2_margin": margin_12,
                "min_router_margin": min(l["min_margin"] for l in routing),
                "routing_layers": routing,
            }
        )
        if step_idx + 1 < args.steps:
            logits, routing = ref.step([next_tok])

    src.close()
    report = {
        "source": str(args.source),
        "prompt_tokens": prompt_tokens,
        "steps": args.steps,
        "generated_tokens": generated,
        "elapsed_s": round(time.time() - t0, 3),
        "step_records": step_records,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "step_records"}, indent=2))


if __name__ == "__main__":
    main()
