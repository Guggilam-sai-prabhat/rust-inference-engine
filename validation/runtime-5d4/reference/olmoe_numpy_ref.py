#!/usr/bin/env python3
"""Independent pure-NumPy FP32 reference implementation for OLMoE (GGUF v3 packed).

Reuses zero Rust engine code: parses GGUF v3 metadata and GGML blocks (F32, F16,
BF16, Q4_K, Q6_K, Q8_0) directly in Python/NumPy, slicing ONLY the active top-k
experts from rank-3 stacked `blk.L.ffn_{gate,up,down}_exps.weight` tensors so peak
RAM remains bounded (<400 MiB). Implements official OLMoE semantics:
- Full-projection Q/K RMSNorm (`[q_width]`/`[kv_width]`) BEFORE head reshape & RoPE
- Split-half (NeoX) RoPE
- Softmax-then-top-k routing with unnormalized top-k weights (`norm_topk_prob = false`)
"""

import argparse
import json
import struct
import time
from pathlib import Path
import numpy as np

from qwen2_numpy_ref import decode_ggml, rms_norm, rope_split_half


class GgufOlmoeSource:
    SCALAR_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    TYPE_BLOCK = {0: (1, 4), 1: (1, 2), 30: (1, 2), 6: (32, 22), 8: (32, 34), 12: (256, 144), 14: (256, 210)}

    def __init__(self, gguf_path: Path):
        self.f = gguf_path.open("rb")
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", self.f.read(24))
        assert magic == b"GGUF" and ver == 3
        self.kv = {}
        for _ in range(nkv):
            k = self._read_str()
            vt = struct.unpack("<I", self.f.read(4))[0]
            self.kv[k] = self._read_val(vt, skip_large=k.startswith("tokenizer."))
        self.tensors = {}
        for _ in range(nt):
            tn = self._read_str()
            nd = struct.unpack("<I", self.f.read(4))[0]
            dims_gguf = struct.unpack(f"<{nd}Q", self.f.read(8 * nd))
            shape = tuple(reversed(dims_gguf))
            tt, off = struct.unpack("<IQ", self.f.read(12))
            self.tensors[tn] = (shape, tt, off)
        align = int(self.kv.get("general.alignment", 32))
        pos = self.f.tell()
        self.data_start = ((pos + align - 1) // align) * align
        h = int(self.kv["olmoe.embedding_length"])
        heads = int(self.kv["olmoe.attention.head_count"])
        kv_heads = int(self.kv.get("olmoe.attention.head_count_kv", heads))
        self.cfg = {
            "hidden_size": h,
            "expert_intermediate_size": int(self.kv.get("olmoe.expert_feed_forward_length", self.kv["olmoe.feed_forward_length"])),
            "num_hidden_layers": int(self.kv["olmoe.block_count"]),
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "num_experts": int(self.kv["olmoe.expert_count"]),
            "num_experts_per_tok": int(self.kv["olmoe.expert_used_count"]),
            "norm_topk_prob": bool(self.kv.get("olmoe.expert_weights_norm", False)),
            "rms_norm_eps": float(self.kv.get("olmoe.attention.layer_norm_rms_epsilon", 1e-5)),
            "rope_theta": float(self.kv.get("olmoe.rope.freq_base", 10000.0)),
            "vocab_size": self.tensors["token_embd.weight"][0][0],
        }

    def close(self):
        self.f.close()

    def _read_str(self) -> str:
        n = struct.unpack("<Q", self.f.read(8))[0]
        return self.f.read(n).decode("utf-8", "replace")

    def _read_val(self, t: int, skip_large: bool = False):
        if t == 8:
            return self._read_str()
        if t in self.SCALAR_FMT:
            fmt = self.SCALAR_FMT[t]
            return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]
        if t == 9:
            et, cnt = struct.unpack("<IQ", self.f.read(12))
            if skip_large and cnt > 32:
                if et == 8:
                    for _ in range(cnt):
                        n = struct.unpack("<Q", self.f.read(8))[0]
                        self.f.seek(n, 1)
                    return None
                if et in self.SCALAR_FMT:
                    self.f.seek(struct.calcsize(self.SCALAR_FMT[et]) * cnt, 1)
                    return None
            return [self._read_val(et, False) for _ in range(cnt)]
        raise ValueError(t)

    def get(self, name: str) -> np.ndarray:
        shape, tt, off = self.tensors[name]
        blk_el, blk_b = self.TYPE_BLOCK[tt]
        nbytes = (int(np.prod(shape)) // blk_el) * blk_b
        self.f.seek(self.data_start + off)
        raw = self.f.read(nbytes)
        return decode_ggml(tt, raw, shape)

    def get_embedding_rows(self, token_ids: list[int]) -> np.ndarray:
        shape, tt, off = self.tensors["token_embd.weight"]
        _, h = shape
        blk_el, blk_b = self.TYPE_BLOCK[tt]
        row_bytes = (h // blk_el) * blk_b
        out = np.empty((len(token_ids), h), dtype=np.float32)
        for i, tid in enumerate(token_ids):
            self.f.seek(self.data_start + off + tid * row_bytes)
            out[i] = decode_ggml(tt, self.f.read(row_bytes), (1, h))[0]
        return out

    def get_expert_slice(self, name: str, expert_id: int) -> np.ndarray:
        shape, tt, off = self.tensors[name]
        e_cnt, rows, cols = shape
        assert 0 <= expert_id < e_cnt
        blk_el, blk_b = self.TYPE_BLOCK[tt]
        slice_bytes = ((rows * cols) // blk_el) * blk_b
        self.f.seek(self.data_start + off + expert_id * slice_bytes)
        raw = self.f.read(slice_bytes)
        return decode_ggml(tt, raw, (rows, cols))


def olmoe_forward(src: GgufOlmoeSource, token_ids: list[int], capture_layers: set[int]):
    cfg = src.cfg
    layers = cfg["num_hidden_layers"]
    q_heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    hidden = cfg["hidden_size"]
    head_dim = hidden // q_heads
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    top_k = cfg["num_experts_per_tok"]
    norm_topk = cfg["norm_topk_prob"]
    seq_len = len(token_ids)
    gqa = q_heads // kv_heads
    scale = np.float32(head_dim ** -0.5)

    captured = {}
    routing_layers = []
    h = src.get_embedding_rows(token_ids)
    captured["embedding"] = h.copy()
    mask = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)

    for l in range(layers):
        rec = l in capture_layers
        normed = rms_norm(h, src.get(f"blk.{l}.attn_norm.weight"), eps)
        if rec:
            captured[f"layer_{l}_input_norm"] = normed.copy()
        q_proj = normed @ src.get(f"blk.{l}.attn_q.weight").T
        k_proj = normed @ src.get(f"blk.{l}.attn_k.weight").T
        v = (normed @ src.get(f"blk.{l}.attn_v.weight").T).reshape(seq_len, kv_heads, head_dim)
        if rec:
            captured[f"layer_{l}_query_projection"] = q_proj.reshape(seq_len, q_heads, head_dim).copy()
            captured[f"layer_{l}_key_projection"] = k_proj.reshape(seq_len, kv_heads, head_dim).copy()
            captured[f"layer_{l}_value_projection"] = v.copy()

        # Full-projection Q/K RMSNorm BEFORE head reshape and split-half RoPE!
        q_normed = rms_norm(q_proj, src.get(f"blk.{l}.attn_q_norm.weight"), eps).reshape(seq_len, q_heads, head_dim)
        k_normed = rms_norm(k_proj, src.get(f"blk.{l}.attn_k_norm.weight"), eps).reshape(seq_len, kv_heads, head_dim)
        if rec:
            captured[f"layer_{l}_query_norm"] = q_normed.copy()
            captured[f"layer_{l}_key_norm"] = k_normed.copy()

        q = rope_split_half(q_normed, theta)
        k = rope_split_half(k_normed, theta)
        if rec:
            captured[f"layer_{l}_query_rope"] = q.copy()
            captured[f"layer_{l}_key_rope"] = k.copy()

        attn = np.empty((seq_len, q_heads, head_dim), dtype=np.float32)
        for qh in range(q_heads):
            kvh = qh // gqa
            scores = (q[:, qh, :] @ k[:, kvh, :].T) * scale + mask
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores, dtype=np.float32)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            attn[:, qh, :] = probs @ v[:, kvh, :]
        attn_2d = attn.reshape(seq_len, q_heads * head_dim)
        if rec:
            captured[f"layer_{l}_attention"] = attn_2d.copy()
        attn_out = attn_2d @ src.get(f"blk.{l}.attn_output.weight").T
        if rec:
            captured[f"layer_{l}_attention_projection"] = attn_out.copy()
        h = h + attn_out
        if rec:
            captured[f"layer_{l}_attention_residual"] = h.copy()

        ffn_in = rms_norm(h, src.get(f"blk.{l}.ffn_norm.weight"), eps)
        if rec:
            captured[f"layer_{l}_ffn_norm"] = ffn_in.copy()

        router_logits = ffn_in @ src.get(f"blk.{l}.ffn_gate_inp.weight").T  # [seq_len, 64]
        if rec:
            captured[f"layer_{l}_router_logits"] = router_logits.copy()

        # Softmax across all 64 experts -> top-8 selection (tie-break: lower expert ID)
        r_max = np.max(router_logits, axis=-1, keepdims=True)
        r_exp = np.exp(router_logits - r_max, dtype=np.float32)
        r_probs = r_exp / np.sum(r_exp, axis=-1, keepdims=True)

        selected_experts = []
        selected_weights = []
        margins = []
        active_map: dict[int, list[tuple[int, float]]] = {}
        for t in range(seq_len):
            row = r_probs[t]
            order = sorted(range(len(row)), key=lambda idx: (-float(row[idx]), idx))
            top_ids = order[:top_k]
            top_w = [float(row[idx]) for idx in top_ids]
            margin = float(row[order[top_k - 1]] - row[order[top_k]])
            if norm_topk:
                s = sum(top_w)
                top_w = [w / s for w in top_w]
            selected_experts.append(top_ids)
            selected_weights.append(top_w)
            margins.append(margin)
            for eid, w in zip(top_ids, top_w):
                active_map.setdefault(eid, []).append((t, w))

        routing_layers.append({
            "layer": l,
            "selected_experts": selected_experts,
            "selected_weights": selected_weights,
            "weight_sums": [sum(ws) for ws in selected_weights],
            "topk_margins": margins,
            "min_margin": min(margins),
            "active_expert_count": len(active_map),
        })

        moe_accum = np.zeros((seq_len, hidden), dtype=np.float32)
        for eid in sorted(active_map.keys()):
            pairs = active_map[eid]
            tok_idx = [p[0] for p in pairs]
            ws = np.array([p[1] for p in pairs], dtype=np.float32)[:, None]
            x_e = ffn_in[tok_idx]
            w_gate = src.get_expert_slice(f"blk.{l}.ffn_gate_exps.weight", eid)
            w_up = src.get_expert_slice(f"blk.{l}.ffn_up_exps.weight", eid)
            w_down = src.get_expert_slice(f"blk.{l}.ffn_down_exps.weight", eid)
            g = x_e @ w_gate.T
            u = x_e @ w_up.T
            act = (g / (1.0 + np.exp(-g.astype(np.float64)))).astype(np.float32) * u
            out_e = act @ w_down.T
            for row_i, ti in enumerate(tok_idx):
                moe_accum[ti] += ws[row_i, 0] * out_e[row_i]
        if rec:
            captured[f"layer_{l}_moe_output"] = moe_accum.copy()
        h = h + moe_accum
        if rec:
            captured[f"layer_{l}_output"] = h.copy()

    final_norm = rms_norm(h, src.get("output_norm.weight"), eps)
    captured["final_norm"] = final_norm.copy()
    lm_head = src.get("output.weight")
    logits = final_norm @ lm_head.T
    return logits, captured, routing_layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="OLMoE GGUF file")
    ap.add_argument("--tokens", required=True, help="Comma-separated token IDs")
    ap.add_argument("--capture-layers", default="0,8,15")
    ap.add_argument("--dump-logits", required=True)
    ap.add_argument("--dump-routing", required=True)
    ap.add_argument("--dump-dir", default=None)
    args = ap.parse_args()

    t0 = time.time()
    src = GgufOlmoeSource(Path(args.source))
    toks = [int(x) for x in args.tokens.split(",") if x.strip()]
    cap_layers = {int(x) for x in args.capture_layers.split(",") if x.strip()}

    logits, captured, routing_layers = olmoe_forward(src, toks, cap_layers)
    np.save(args.dump_logits, logits.astype(np.float32))
    Path(args.dump_routing).write_text(json.dumps({"layers": routing_layers}, indent=2), encoding="utf-8")
    if args.dump_dir:
        d = Path(args.dump_dir)
        d.mkdir(parents=True, exist_ok=True)
        for k, v in captured.items():
            np.save(d / f"{k}.npy", v.astype(np.float32))
    src.close()

    last = logits[-1]
    top5 = np.argsort(-last)[:5].tolist()
    print(json.dumps({
        "source": args.source,
        "tokens": toks,
        "logits_shape": list(logits.shape),
        "top5_last": top5,
        "top5_logits": [float(last[i]) for i in top5],
        "elapsed_s": round(time.time() - t0, 3),
        "min_margin_overall": min(l["min_margin"] for l in routing_layers),
    }, indent=2))


if __name__ == "__main__":
    main()
