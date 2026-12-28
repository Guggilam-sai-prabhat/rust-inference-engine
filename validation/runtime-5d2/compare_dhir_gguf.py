"""Verify Dhir RIF bytes and run an independent FP32 forward from a pinned GGUF."""

import argparse
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np

VALIDATION = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(VALIDATION / stage) for stage in ("gguf-conversion", "runtime-1")]
from compare import ROLES, expected_shapes, upstream, verify
from reference_forward import forward_numpy, load_safetensors_dir, read_tensor_f32

DHIR_ROLES = {**ROLES, "attn_q_norm": "attention.query_norm", "attn_k_norm": "attention.key_norm"}


def field(model, name):
    entry = model.fields[name]
    return entry.parts[entry.data[0]][0].item()


def configuration(model, tied):
    def read(name):
        return field(model, f"dhir.{name}")

    width = read("attention.key_length")
    assert width == read("attention.value_length")
    embedding = next(tensor for tensor in model.tensors if tensor.name == "token_embd.weight")
    vocab = int(embedding.shape[-1])
    assert vocab == len(model.fields["tokenizer.ggml.tokens"].data)
    return {
        "vocab_size": vocab, "hidden_size": read("embedding_length"),
        "intermediate_size": read("feed_forward_length"), "layer_count": read("block_count"),
        "max_position_embeddings": read("context_length"), "tied_embeddings": tied,
        "attention": {
            "query_heads": read("attention.head_count"), "kv_heads": read("attention.head_count_kv"),
            "head_dim": width, "causal": True, "bias": False, "dropout": 0.0,
            "qk_norm": "per_head_rms_before_rope",
        },
        "rope": {"theta": read("rope.freq_base"), "layout": "split_half", "type": "default",
                 "parameters": None},
        "normalization": {"kind": "rms", "epsilon": read("attention.layer_norm_rms_epsilon"),
                          "placement": "pre_sublayer"},
        "mlp": {"kind": "gated", "activation": "silu", "bias": False},
    }


def shapes_for(config):
    shapes = expected_shapes(config)
    for layer in range(config["layer_count"]):
        for role in ("query", "key"):
            shapes[f"layers.{layer}.attention.{role}_norm.weight"] = (config["attention"]["head_dim"],)
    return shapes


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_source(source):
    manifest = json.loads((Path(__file__).parent / "model-manifest.json").read_text(encoding="utf8"))
    expected = manifest["source"]["files"][source.name]
    assert source.stat().st_size == expected["bytes"] and digest(source) == expected["sha256"]
    return expected["sha256"]


def inventory(model):
    return {
        "version": int(field(model, "GGUF.version")),
        "alignment": int(model.alignment),
        "tensor_data_offset": int(model.data_offset),
        "metadata": {
            key: {"types": [t.name for t in entry.types], "count": len(entry.data),
                  "value": entry.contents() if len(entry.data) == 1 and entry.types[0].name != "ARRAY"
                  else None}
            for key, entry in model.fields.items()
            if key != "tokenizer.chat_template"
        },
        "chat_template_sha256": hashlib.sha256(
            model.fields["tokenizer.chat_template"].contents().encode()).hexdigest(),
        "tensors": {
            item.name: {"shape_gguf": item.shape.tolist(), "type": item.tensor_type.name,
                        "offset": int(item.data_offset), "bytes": int(item.n_bytes)}
            for item in model.tensors
        },
    }


def forward(model, decoder, ids, output, greedy_steps):
    configuration_rif = configuration(model, all(t.name != "output.weight" for t in model.tensors))
    attention = configuration_rif["attention"]
    config = {
        "model_type": "dhir", "vocab_size": configuration_rif["vocab_size"],
        "hidden_size": configuration_rif["hidden_size"], "num_hidden_layers": configuration_rif["layer_count"],
        "num_attention_heads": attention["query_heads"], "num_key_value_heads": attention["kv_heads"],
        "head_dim": attention["head_dim"], "rms_norm_eps": configuration_rif["normalization"]["epsilon"],
        "rope_theta": configuration_rif["rope"]["theta"], "tie_word_embeddings": configuration_rif["tied_embeddings"],
    }
    source = {tensor.name: tensor for tensor in model.tensors}
    names = {
        "model.embed_tokens.weight": "token_embd.weight", "lm_head.weight": "output.weight",
        "model.norm.weight": "output_norm.weight",
    }
    suffixes = {
        "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
        "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
        "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm",
        "self_attn.k_norm": "attn_k_norm", "mlp.gate_proj": "ffn_gate",
        "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
    }
    for layer in range(config["num_hidden_layers"]):
        names.update({f"model.layers.{layer}.{hf}.weight": f"blk.{layer}.{gguf}.weight"
                      for hf, gguf in suffixes.items()})

    def read(name, rows=None):
        tensor = source[names[name]]
        data = tensor.data if rows is None else tensor.data[rows]
        if tensor.tensor_type.name in ("F32", "F16"):
            return data.astype(np.float32, copy=False)
        return decoder.dequantize(data, tensor.tensor_type)

    captures = {}
    output.mkdir(parents=True, exist_ok=True)

    def capture(name, array):
        path = output / f"{name}.npy"
        np.save(path, array)
        captures[name] = {"shape": list(array.shape), "sha256": digest(path)}

    started = time.perf_counter()
    logits = forward_numpy(config, read, ids, capture=capture, capture_attention=True)
    capture("logits", logits)
    tokens = list(ids)
    for _ in range(greedy_steps):
        tokens.append(int(np.argmax(logits[-1])))
        if len(tokens) < len(ids) + greedy_steps:
            logits = forward_numpy(config, read, tokens)
    return {"token_ids": ids, "greedy_ids": tokens[len(ids):], "captures": captures,
            "seconds": time.perf_counter() - started, "numpy_version": np.__version__}


def compare_layout(model, decoder, bf16):
    """Check original channel identities against actual GGUF rows."""
    _, tensors = load_safetensors_dir(bf16)
    source = {t.name: t for t in model.tensors}
    cases = []
    for layer in (0, 14, 27):
        for which in ("q", "k"):
            original = f"model.layers.{layer}.self_attn.{which}_proj.weight"
            packed = source[f"blk.{layer}.attn_{which}.weight"]
            width = field(model, "dhir.attention.key_length")
            heads = int(packed.shape[-1]) // width
            unique_channels = [1, 3, width // 2 - 1, width // 2 + 3, width - 2]
            identity_error = []
            interleaved_error = []
            for head in (0, heads // 2, heads - 1):
                start = head * width
                dense = read_tensor_f32(tensors, original, slice(start, start + width))
                block = decoder.dequantize(packed.data[start:start + width], packed.tensor_type)
                for c in unique_channels:
                    alternate = 2 * (c % (width // 2)) + c // (width // 2)
                    identity_error.append(float(np.mean((block[c] - dense[c]) ** 2)))
                    interleaved_error.append(float(np.mean((block[alternate] - dense[c]) ** 2)))
            assert all(a < b for a, b in zip(identity_error, interleaved_error, strict=True)), original
            cases.append({"layer": layer, "projection": which, "heads": [0, heads // 2, heads - 1],
                          "channels": unique_channels, "identity_rmse": float(np.sqrt(np.mean(identity_error))),
                          "llama_reorder_rmse": float(np.sqrt(np.mean(interleaved_error)))})
    norms = 0
    for layer in range(field(model, "dhir.block_count")):
        for which in ("q", "k"):
            raw = source[f"blk.{layer}.attn_{which}_norm.weight"]
            dense = read_tensor_f32(tensors, f"model.layers.{layer}.self_attn.{which}_norm.weight")
            assert np.array_equal(raw.data, dense), raw.name
            norms += 1
    return {"sampled_projection_groups": cases, "exact_qk_norm_tensors": norms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--rif", type=Path)
    parser.add_argument("--rust-decoder", type=Path)
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--bf16-layout", type=Path)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--tokens", type=lambda value: list(map(int, value.split(","))))
    parser.add_argument("--greedy", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions must be enabled")
    result = {"source_sha256": check_source(args.source)}
    if args.rif:
        result.update(verify(args.upstream, args.source, args.rif, args.rust_decoder, architecture="dhir",
                             configuration_version=1, configuration=configuration,
                             shapes_for=shapes_for, roles=DHIR_ROLES, qk_layout="split_half"))
        result["rif_sha256"] = digest(args.rif)
    if args.inventory or args.reference_dir or args.bf16_layout:
        reader, decoder = upstream(args.upstream)
        model = reader(args.source)
        if args.bf16_layout:
            result["bf16_layout_comparison"] = compare_layout(model, decoder, args.bf16_layout)
        if args.inventory:
            result.update(inventory(model))
        if args.reference_dir:
            if not args.tokens:
                parser.error("--reference-dir requires --tokens")
            result.update(forward(model, decoder, args.tokens, args.reference_dir, args.greedy))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
