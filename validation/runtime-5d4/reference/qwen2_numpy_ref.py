#!/usr/bin/env python3
"""Independent pure-NumPy FP32 reference implementation for Qwen2 (Safetensors BF16 and GGUF packed).

Reuses zero Rust engine code: parses Safetensors headers/BF16 weights and GGUF v3
packed GGML blocks (F32, F16, BF16, Q5_0, Q8_0, Q4_K, Q6_K) directly in Python/NumPy
and executes exact Qwen2 causal Transformer math (pre-RMSNorm, Q/K/V with additive
biases, bias-free O and SwiGLU MLP, split-half RoPE, causal GQA).
"""

import argparse
import json
import math
import struct
import time
from pathlib import Path
import numpy as np


# ---------------------------------------------------------------------------
# Independent GGML block dequantizers (NumPy FP32)
# ---------------------------------------------------------------------------

def bf16_to_f32(raw: bytes, shape) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape).copy()


def f16_to_f32(raw: bytes, shape) -> np.ndarray:
    return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).copy()


def dequant_q8_0(raw: bytes, shape) -> np.ndarray:
    numel = int(np.prod(shape))
    nb = numel // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
    d = arr[:, :2].view(np.float16).astype(np.float32)  # [nb, 1]
    qs = arr[:, 2:].view(np.int8).astype(np.float32)     # [nb, 32]
    return (d * qs).reshape(shape)


def dequant_q5_0(raw: bytes, shape) -> np.ndarray:
    numel = int(np.prod(shape))
    nb = numel // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 22)
    d = arr[:, :2].view(np.float16).astype(np.float32)   # [nb, 1]
    qh = arr[:, 2:6].view(np.uint32).reshape(nb, 1)      # [nb, 1]
    qs = arr[:, 6:22]                                     # [nb, 16]
    lo = (qs & 0x0F).astype(np.int32)
    hi = (qs >> 4).astype(np.int32)
    bits_lo = ((qh >> np.arange(0, 16, dtype=np.uint32)) & 1).astype(np.int32) << 4
    bits_hi = ((qh >> np.arange(16, 32, dtype=np.uint32)) & 1).astype(np.int32) << 4
    out = np.empty((nb, 32), dtype=np.float32)
    out[:, :16] = ((lo | bits_lo) - 16).astype(np.float32) * d
    out[:, 16:] = ((hi | bits_hi) - 16).astype(np.float32) * d
    return out.reshape(shape)


def dequant_q4_k(raw: bytes, shape) -> np.ndarray:
    numel = int(np.prod(shape))
    nb = numel // 256
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 144)
    d = arr[:, 0:2].view(np.float16).astype(np.float32)    # [nb, 1]
    dmin = arr[:, 2:4].view(np.float16).astype(np.float32) # [nb, 1]
    sc = arr[:, 4:16]                                       # [nb, 12]
    qs = arr[:, 16:144]                                     # [nb, 128]
    out = np.empty((nb, 256), dtype=np.float32)
    for j in range(4):
        is0 = 2 * j
        is1 = 2 * j + 1
        if is0 < 4:
            sc0 = (sc[:, is0] & 63).astype(np.float32)[:, None]
            m0 = (sc[:, is0 + 4] & 63).astype(np.float32)[:, None]
        else:
            sc0 = ((sc[:, is0 + 4] & 0x0F) | ((sc[:, is0 - 4] >> 6) << 4)).astype(np.float32)[:, None]
            m0 = ((sc[:, is0 + 4] >> 4) | ((sc[:, is0] >> 6) << 4)).astype(np.float32)[:, None]
        if is1 < 4:
            sc1 = (sc[:, is1] & 63).astype(np.float32)[:, None]
            m1 = (sc[:, is1 + 4] & 63).astype(np.float32)[:, None]
        else:
            sc1 = ((sc[:, is1 + 4] & 0x0F) | ((sc[:, is1 - 4] >> 6) << 4)).astype(np.float32)[:, None]
            m1 = ((sc[:, is1 + 4] >> 4) | ((sc[:, is1] >> 6) << 4)).astype(np.float32)[:, None]
        qchunk = qs[:, j * 32:(j + 1) * 32]
        out[:, j * 64:j * 64 + 32] = (d * sc0) * (qchunk & 0x0F).astype(np.float32) - (dmin * m0)
        out[:, j * 64 + 32:j * 64 + 64] = (d * sc1) * (qchunk >> 4).astype(np.float32) - (dmin * m1)
    return out.reshape(shape)


def dequant_q6_k(raw: bytes, shape) -> np.ndarray:
    numel = int(np.prod(shape))
    nb = numel // 256
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 210)
    ql = arr[:, 0:128]
    qh = arr[:, 128:192]
    scales = arr[:, 192:208].view(np.int8).astype(np.float32)  # [nb, 16]
    d = arr[:, 208:210].view(np.float16).astype(np.float32)    # [nb, 1]
    out = np.empty((nb, 256), dtype=np.float32)
    for n in range(2):
        ql_n = ql[:, n * 64:(n + 1) * 64]
        qh_n = qh[:, n * 32:(n + 1) * 32]
        sc_n = scales[:, n * 8:(n + 1) * 8]
        # Vectorized over l in 0..32
        l = np.arange(32)
        is_idx = l // 16  # 0 for 0..15, 1 for 16..31
        q1 = ((ql_n[:, :32] & 0x0F) | (((qh_n >> 0) & 3) << 4)).astype(np.int32) - 32
        q2 = ((ql_n[:, 32:64] & 0x0F) | (((qh_n >> 2) & 3) << 4)).astype(np.int32) - 32
        q3 = ((ql_n[:, :32] >> 4) | (((qh_n >> 4) & 3) << 4)).astype(np.int32) - 32
        q4 = ((ql_n[:, 32:64] >> 4) | (((qh_n >> 6) & 3) << 4)).astype(np.int32) - 32
        s0 = sc_n[:, is_idx + 0]
        s2 = sc_n[:, is_idx + 2]
        s4 = sc_n[:, is_idx + 4]
        s6 = sc_n[:, is_idx + 6]
        base = n * 128
        out[:, base + 0:base + 32] = d * s0 * q1.astype(np.float32)
        out[:, base + 32:base + 64] = d * s2 * q2.astype(np.float32)
        out[:, base + 64:base + 96] = d * s4 * q3.astype(np.float32)
        out[:, base + 96:base + 128] = d * s6 * q4.astype(np.float32)
    return out.reshape(shape)


def decode_ggml(ggml_type: int, raw: bytes, shape) -> np.ndarray:
    if ggml_type == 0:  # F32
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if ggml_type == 1:  # F16
        return f16_to_f32(raw, shape)
    if ggml_type == 30:  # BF16
        return bf16_to_f32(raw, shape)
    if ggml_type == 6:  # Q5_0
        return dequant_q5_0(raw, shape)
    if ggml_type == 8:  # Q8_0
        return dequant_q8_0(raw, shape)
    if ggml_type == 12:  # Q4_K
        return dequant_q4_k(raw, shape)
    if ggml_type == 14:  # Q6_K
        return dequant_q6_k(raw, shape)
    raise ValueError(f"Unsupported GGML tensor type {ggml_type}")


# ---------------------------------------------------------------------------
# Safetensors & GGUF source readers
# ---------------------------------------------------------------------------

class SafetensorsQwen2Source:
    def __init__(self, model_dir: Path):
        self.cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.path = model_dir / "model.safetensors"
        with self.path.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(hdr_len))
            self.data_start = 8 + hdr_len
        self.f = self.path.open("rb")

    def close(self):
        self.f.close()

    def get(self, name: str) -> np.ndarray:
        if name == "lm_head.weight" and name not in self.header and self.cfg.get("tie_word_embeddings"):
            name = "model.embed_tokens.weight"
        info = self.header[name]
        s, e = info["data_offsets"]
        self.f.seek(self.data_start + s)
        raw = self.f.read(e - s)
        dt = info["dtype"]
        shape = tuple(info["shape"])
        if dt == "BF16":
            return bf16_to_f32(raw, shape)
        if dt == "F16":
            return f16_to_f32(raw, shape)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        raise ValueError(f"Unsupported Safetensors dtype {dt}")


class GgufQwen2Source:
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
        h = int(self.kv["qwen2.embedding_length"])
        heads = int(self.kv["qwen2.attention.head_count"])
        kv_heads = int(self.kv.get("qwen2.attention.head_count_kv", heads))
        self.cfg = {
            "hidden_size": h,
            "intermediate_size": int(self.kv["qwen2.feed_forward_length"]),
            "num_hidden_layers": int(self.kv["qwen2.block_count"]),
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "rms_norm_eps": float(self.kv["qwen2.attention.layer_norm_rms_epsilon"]),
            "rope_theta": float(self.kv.get("qwen2.rope.freq_base", 10000.0)),
            "vocab_size": self.tensors["token_embd.weight"][0][0],
            "tie_word_embeddings": "output.weight" not in self.tensors,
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

    def get_gguf(self, name: str) -> np.ndarray:
        if name == "output.weight" and name not in self.tensors:
            name = "token_embd.weight"
        shape, tt, off = self.tensors[name]
        blk_el, blk_b = self.TYPE_BLOCK[tt]
        nbytes = (int(np.prod(shape)) // blk_el) * blk_b
        self.f.seek(self.data_start + off)
        raw = self.f.read(nbytes)
        return decode_ggml(tt, raw, shape)

    def get(self, hf_name: str) -> np.ndarray:
        if hf_name == "model.embed_tokens.weight":
            return self.get_gguf("token_embd.weight")
        if hf_name == "lm_head.weight":
            return self.get_gguf("output.weight")
        if hf_name == "model.norm.weight":
            return self.get_gguf("output_norm.weight")
        parts = hf_name.split(".")
        assert parts[0] == "model" and parts[1] == "layers"
        l = parts[2]
        rest = ".".join(parts[3:])
        mapping = {
            "input_layernorm.weight": f"blk.{l}.attn_norm.weight",
            "post_attention_layernorm.weight": f"blk.{l}.ffn_norm.weight",
            "self_attn.q_proj.weight": f"blk.{l}.attn_q.weight",
            "self_attn.k_proj.weight": f"blk.{l}.attn_k.weight",
            "self_attn.v_proj.weight": f"blk.{l}.attn_v.weight",
            "self_attn.q_proj.bias": f"blk.{l}.attn_q.bias",
            "self_attn.k_proj.bias": f"blk.{l}.attn_k.bias",
            "self_attn.v_proj.bias": f"blk.{l}.attn_v.bias",
            "self_attn.o_proj.weight": f"blk.{l}.attn_output.weight",
            "mlp.gate_proj.weight": f"blk.{l}.ffn_gate.weight",
            "mlp.up_proj.weight": f"blk.{l}.ffn_up.weight",
            "mlp.down_proj.weight": f"blk.{l}.ffn_down.weight",
        }
        return self.get_gguf(mapping[rest])


# ---------------------------------------------------------------------------
# Qwen2 FP32 forward pass
# ---------------------------------------------------------------------------

def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    return x * (1.0 / np.sqrt(ms + np.float32(eps))) * w


def rope_split_half(x: np.ndarray, theta: float) -> np.ndarray:
    # x: [seq_len, heads, head_dim]
    seq_len, _, head_dim = x.shape
    half = head_dim // 2
    inv_freq = (1.0 / (theta ** (np.arange(0, half, dtype=np.float64) * 2.0 / head_dim))).astype(np.float32)
    pos = np.arange(seq_len, dtype=np.float32)[:, None]
    angles = pos * inv_freq[None, :]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x0 = x[:, :, :half]
    x1 = x[:, :, half:]
    return np.concatenate([x0 * cos - x1 * sin, x0 * sin + x1 * cos], axis=-1).astype(np.float32)


def qwen2_forward(src, token_ids: list[int], capture_layers: set[int]):
    cfg = src.cfg
    layers = int(cfg["num_hidden_layers"])
    q_heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg["num_key_value_heads"])
    hidden = int(cfg["hidden_size"])
    head_dim = hidden // q_heads
    eps = float(cfg["rms_norm_eps"])
    theta = float(cfg["rope_theta"])
    seq_len = len(token_ids)
    gqa = q_heads // kv_heads
    scale = np.float32(head_dim ** -0.5)

    captured = {}
    emb_w = src.get("model.embed_tokens.weight")
    h = emb_w[token_ids].astype(np.float32)
    captured["embedding"] = h.copy()

    mask = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)

    for l in range(layers):
        rec = l in capture_layers
        normed = rms_norm(h, src.get(f"model.layers.{l}.input_layernorm.weight"), eps)
        if rec:
            captured[f"layer_{l}_input_norm"] = normed.copy()
        q = normed @ src.get(f"model.layers.{l}.self_attn.q_proj.weight").T + src.get(f"model.layers.{l}.self_attn.q_proj.bias")
        k = normed @ src.get(f"model.layers.{l}.self_attn.k_proj.weight").T + src.get(f"model.layers.{l}.self_attn.k_proj.bias")
        v = normed @ src.get(f"model.layers.{l}.self_attn.v_proj.weight").T + src.get(f"model.layers.{l}.self_attn.v_proj.bias")
        q = q.reshape(seq_len, q_heads, head_dim)
        k = k.reshape(seq_len, kv_heads, head_dim)
        v = v.reshape(seq_len, kv_heads, head_dim)
        if rec:
            captured[f"layer_{l}_query_projection"] = q.copy()
            captured[f"layer_{l}_key_projection"] = k.copy()
            captured[f"layer_{l}_value_projection"] = v.copy()
        q = rope_split_half(q, theta)
        k = rope_split_half(k, theta)
        if rec:
            captured[f"layer_{l}_query_rope"] = q.copy()
            captured[f"layer_{l}_key_rope"] = k.copy()

        # Causal GQA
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
        attn_out = attn_2d @ src.get(f"model.layers.{l}.self_attn.o_proj.weight").T
        if rec:
            captured[f"layer_{l}_attention_projection"] = attn_out.copy()
        h = h + attn_out
        if rec:
            captured[f"layer_{l}_attention_residual"] = h.copy()

        ffn_in = rms_norm(h, src.get(f"model.layers.{l}.post_attention_layernorm.weight"), eps)
        if rec:
            captured[f"layer_{l}_ffn_norm"] = ffn_in.copy()
        gate = ffn_in @ src.get(f"model.layers.{l}.mlp.gate_proj.weight").T
        up = ffn_in @ src.get(f"model.layers.{l}.mlp.up_proj.weight").T
        swiglu = (gate / (1.0 + np.exp(-gate.astype(np.float64)))).astype(np.float32) * up
        down = swiglu @ src.get(f"model.layers.{l}.mlp.down_proj.weight").T
        h = h + down
        if rec:
            captured[f"layer_{l}_gate"] = gate.copy()
            captured[f"layer_{l}_up"] = up.copy()
            captured[f"layer_{l}_swiglu"] = swiglu.copy()
            captured[f"layer_{l}_down"] = down.copy()
            captured[f"layer_{l}_output"] = h.copy()

    final_norm = rms_norm(h, src.get("model.norm.weight"), eps)
    captured["final_norm"] = final_norm.copy()
    lm_head = src.get("lm_head.weight")
    logits = final_norm @ lm_head.T
    return logits, captured


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="HF Safetensors directory or GGUF file")
    ap.add_argument("--tokens", required=True, help="Comma-separated token IDs")
    ap.add_argument("--capture-layers", default="0,12,23")
    ap.add_argument("--dump-logits", required=True)
    ap.add_argument("--dump-dir", default=None)
    ap.add_argument("--greedy-steps", type=int, default=0)
    ap.add_argument("--verify-qk-against-st", default=None, help="Verify GGUF Q/K layout vs BF16 ST dir")
    args = ap.parse_args()

    t0 = time.time()
    src_path = Path(args.source)
    src = SafetensorsQwen2Source(src_path) if src_path.is_dir() else GgufQwen2Source(src_path)
    toks = [int(x) for x in args.tokens.split(",") if x.strip()]
    cap_layers = {int(x) for x in args.capture_layers.split(",") if x.strip()}

    extra = {}
    if args.verify_qk_against_st and isinstance(src, GgufQwen2Source):
        st = SafetensorsQwen2Source(Path(args.verify_qk_against_st))
        head_dim = src.cfg["hidden_size"] // src.cfg["num_attention_heads"]
        ln_st = st.get("model.layers.0.input_layernorm.weight")
        ln_gg = src.get("model.layers.0.input_layernorm.weight")
        smooth_scale = ln_gg / ln_st
        qk_checks = {}
        for role in ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.q_proj.bias", "self_attn.k_proj.bias"]:
            a = src.get(f"model.layers.0.{role}")
            b = st.get(f"model.layers.0.{role}")
            identity_cos = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b)))
            identity_mae = float(np.mean(np.abs(a - b)))
            # Compare against SmoothQuant-unscaled identity & interleaved-to-split-half permutation on rows for 2D weights
            if a.ndim == 2:
                a_un = a * smooth_scale[None, :]
                unsmoothed_identity_cos = float(np.dot(a_un.ravel(), b.ravel()) / (np.linalg.norm(a_un) * np.linalg.norm(b)))
                unsmoothed_identity_mae = float(np.mean(np.abs(a_un - b)))
                rows, cols = a.shape
                heads = rows // head_dim
                perm = a_un.reshape(heads, head_dim // 2, 2, cols).transpose(0, 2, 1, 3).reshape(rows, cols)
                perm_cos = float(np.dot(perm.ravel(), b.ravel()) / (np.linalg.norm(perm) * np.linalg.norm(b)))
            else:
                unsmoothed_identity_cos = identity_cos
                unsmoothed_identity_mae = identity_mae
                perm_cos = None
            qk_checks[role] = {
                "identity_cos": identity_cos,
                "identity_mae": identity_mae,
                "unsmoothed_identity_cos": unsmoothed_identity_cos,
                "unsmoothed_identity_mae": unsmoothed_identity_mae,
                "interleaved_perm_cos": perm_cos,
            }
        st.close()
        extra["qk_layout_verification"] = qk_checks

    logits, captured = qwen2_forward(src, toks, cap_layers)
    np.save(args.dump_logits, logits.astype(np.float32))
    if args.dump_dir:
        d = Path(args.dump_dir)
        d.mkdir(parents=True, exist_ok=True)
        for k, v in captured.items():
            np.save(d / f"{k}.npy", v.astype(np.float32))

    greedy = []
    if args.greedy_steps > 0:
        seq = list(toks)
        nxt = int(np.argmax(logits[-1]))
        greedy.append(nxt)
        seq.append(nxt)
        for _ in range(1, args.greedy_steps):
            lg, _ = qwen2_forward(src, seq, set())
            nxt = int(np.argmax(lg[-1]))
            greedy.append(nxt)
            seq.append(nxt)

    src.close()
    last = logits[-1]
    top5 = np.argsort(-last)[:5].tolist()
    print(json.dumps({
        "source": str(src_path),
        "tokens": toks,
        "logits_shape": list(logits.shape),
        "top5_last": top5,
        "top5_logits": [float(last[i]) for i in top5],
        "greedy_tokens": greedy,
        "elapsed_s": round(time.time() - t0, 3),
        **extra,
    }, indent=2))


if __name__ == "__main__":
    main()
