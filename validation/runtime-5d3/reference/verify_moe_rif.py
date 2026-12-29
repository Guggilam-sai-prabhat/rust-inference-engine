"""Independent bounded-memory artifact verifier for MoE RIF 1.1 artifacts (GGUF & Safetensors).

Streams all RIF sections and source/destination payloads in <= 8 MiB chunks
(peak RAM < 40 MiB even for 10+ GiB checkpoints) while independently checking:
  - RIF 1.1 header, section directory CRC32, 64-byte alignment, section CRC32s,
    canonical sorted descriptor ordering, 64-byte payload alignment, zero gaps.
  - Architecture metadata (`org.rif.dhir_moe` configuration version 1) against
    the source checkpoint metadata.
  - For GGUF (`dhirmoe`): independent stacked `[E, rows, cols]` expert-axis
    slicing coverage (zero overlap, zero omitted bytes, exact expert order,
    valid finite packed scales) and 100% byte-for-byte payload equality across
    all 1,263 canonical RIF tensors, plus sampled independent upstream block
    dequantization checks.
  - For Safetensors (`dhir_moe`): 100% byte-for-byte payload equality across
    all 1,263 canonical tensors read directly from all 4 source shards.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from struct import pack, unpack_from
import subprocess
import sys
import time
from typing import Any, BinaryIO
from zlib import crc32

import numpy as np

VALIDATION = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(VALIDATION / "gguf-conversion"),
    str(VALIDATION / "runtime-1"),
]
from compare import ENCODINGS, align, check_scales, unique_object  # noqa: E402
from fast_gguf import FastGgufFile  # noqa: E402
from reference_forward import load_safetensors_dir  # noqa: E402

CHUNK = 8 * 1024 * 1024


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _check_zero_range(fp: BinaryIO, start: int, end: int, label: str) -> None:
    if end <= start:
        return
    fp.seek(start)
    rem = end - start
    while rem > 0:
        buf = fp.read(min(rem, CHUNK))
        assert len(buf) == min(rem, CHUNK), f"truncated zero range in {label}"
        assert not any(buf), f"non-zero alignment padding in {label}"
        rem -= len(buf)


def _stream_crc32(fp: BinaryIO, start: int, length: int) -> int:
    fp.seek(start)
    crc = 0
    rem = length
    while rem > 0:
        buf = fp.read(min(rem, CHUNK))
        assert len(buf) == min(rem, CHUNK), "truncated section during CRC32"
        crc = crc32(buf, crc)
        rem -= len(buf)
    return crc & 0xFFFF_FFFF


def parse_rif_streaming(rif_path: Path) -> tuple[dict[int, tuple[int, int]], dict[str, Any], dict[str, tuple]]:
    file_len = rif_path.stat().st_size
    with rif_path.open("rb") as fp:
        header = fp.read(32)
        assert unpack_from("<8sHH", header, 0) == (b"RIF\0\r\n\x1a\n", 1, 1)
        count, length, flags, dir_crc = unpack_from("<IQII", header, 12)
        assert length == file_len and flags == 0
        dir_bytes = fp.read(count * 24)
        assert len(dir_bytes) == count * 24
        assert (crc32(dir_bytes, crc32(header[:28])) & 0xFFFF_FFFF) == dir_crc, "section directory checksum"

        end = 32 + count * 24
        sec_ranges: dict[int, tuple[int, int]] = {}
        for entry in range(count):
            sec_id, sflags, offset, slen = unpack_from("<IIQQ", dir_bytes, entry * 24)
            assert sec_id not in sec_ranges and sec_id in (1, 2, 3, 0x10, 0x11, 0x12), f"unexpected section {sec_id:#x}"
            assert sflags == int(sec_id <= 3)
            assert offset == align(end, 64), f"misaligned section {sec_id:#x}"
            _check_zero_range(fp, end, offset, f"section {sec_id:#x} pad")
            content_end = offset + slen
            end = content_end + 4
            assert end <= file_len
            got_crc = _stream_crc32(fp, offset, slen)
            fp.seek(content_end)
            exp_crc, = unpack_from("<I", fp.read(4), 0)
            assert got_crc == exp_crc, f"section {sec_id:#x} checksum mismatch"
            sec_ranges[sec_id] = (offset, slen)
        assert end == file_len and set(sec_ranges) >= {1, 2, 3}

        # Read metadata (sec 1) & tensor directory (sec 2) — tiny.
        m_off, m_len = sec_ranges[1]
        fp.seek(m_off)
        metadata = json.loads(fp.read(m_len), object_pairs_hook=unique_object)

        d_off, d_len = sec_ranges[2]
        fp.seek(d_off)
        dir_data = fp.read(d_len)

        w_off, w_len = sec_ranges[3]
        t_count, = unpack_from("<I", dir_data, 0)
        pos = 4
        records: dict[str, tuple] = {}
        w_end = 0
        for expected_id in range(1, t_count + 1):
            tid, n, rank, kind, dtype, encoding, layout, r16, target, r32, start, size = unpack_from(
                "<IHBBHHHHIIQQ", dir_data, pos
            )
            pos += 40
            shape = unpack_from("<" + "Q" * rank, dir_data, pos)
            pos += 8 * rank
            name = dir_data[pos:pos + n].decode("utf-8")
            pos += n
            assert tid == expected_id and name and name not in records
            assert r16 == r32 == 0 and kind in (0, 1)
            if kind == 0:
                assert start == align(w_end, 64), name
                _check_zero_range(fp, w_off + w_end, w_off + start, f"tensor {name} pad")
                w_end = start + size
            records[name] = (tid, kind, dtype, encoding, layout, target, start, size, shape)
        assert pos == len(dir_data) and w_end == w_len
        assert list(records) == sorted(records)
        return sec_ranges, metadata, records


def expected_moe_shapes(config: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    h = int(config["hidden_size"])
    v = int(config["vocab_size"])
    layers = int(config["layer_count"])
    attn = config["attention"]
    q = int(attn["query_heads"]) * int(attn["head_dim"])
    kv = int(attn["kv_heads"]) * int(attn["head_dim"])
    head_dim = int(attn["head_dim"])
    moe = config["moe"]
    num_experts = int(moe["expert_count"])
    exp_inter = int(moe["expert_intermediate_size"])

    shapes: dict[str, tuple[int, ...]] = {
        "token_embedding.weight": (v, h),
        "output.weight": (v, h),
        "output_norm.weight": (h,),
    }
    for layer in range(layers):
        shapes[f"layers.{layer}.attention_norm.weight"] = (h,)
        shapes[f"layers.{layer}.attention.query.weight"] = (q, h)
        shapes[f"layers.{layer}.attention.key.weight"] = (kv, h)
        shapes[f"layers.{layer}.attention.value.weight"] = (kv, h)
        shapes[f"layers.{layer}.attention.query_norm.weight"] = (head_dim,)
        shapes[f"layers.{layer}.attention.key_norm.weight"] = (head_dim,)
        shapes[f"layers.{layer}.attention.output.weight"] = (h, q)
        shapes[f"layers.{layer}.ffn_norm.weight"] = (h,)
        shapes[f"layers.{layer}.moe.router.weight"] = (num_experts, h)
        for e in range(num_experts):
            shapes[f"layers.{layer}.moe.experts.{e}.gate.weight"] = (exp_inter, h)
            shapes[f"layers.{layer}.moe.experts.{e}.up.weight"] = (exp_inter, h)
            shapes[f"layers.{layer}.moe.experts.{e}.down.weight"] = (h, exp_inter)
    return shapes


def compare_stream_exact(
    src_fp: BinaryIO,
    src_off: int,
    rif_fp: BinaryIO,
    rif_off: int,
    size: int,
    quant: str | None,
    name: str,
) -> None:
    src_fp.seek(src_off)
    rif_fp.seek(rif_off)
    rem = size
    # For quantized scale validation, align chunk to a multiple of block_bytes.
    block_bytes = ENCODINGS[quant][2] if quant and quant in ENCODINGS else 1
    chunk_sz = max(block_bytes, (4 * 1024 * 1024 // block_bytes) * block_bytes)
    while rem > 0:
        n = min(rem, chunk_sz)
        sb = src_fp.read(n)
        ab = rif_fp.read(n)
        assert len(sb) == n and len(ab) == n, f"short read comparing {name}"
        assert sb == ab, f"byte mismatch in {name}"
        if quant and quant in ENCODINGS:
            check_scales(np.frombuffer(ab, dtype=np.uint8), quant, name)
        rem -= n


def verify_gguf_moe(
    gguf_path: Path,
    rif_path: Path,
    upstream_dir: Path,
    rust_decoder: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    gguf = FastGgufFile(gguf_path, upstream_dir)
    decoder = gguf.decoder
    assert gguf.version == 3
    assert gguf.fields["general.architecture"] == "dhirmoe"

    sec_ranges, metadata, records = parse_rif_streaming(rif_path)
    w_off, _ = sec_ranges[3]
    assert metadata["architecture"] == "org.rif.dhir_moe"
    assert metadata["configuration_version"] == 1
    config = metadata["configuration"]

    def field(name: str) -> Any:
        return gguf.fields[f"dhirmoe.{name}"]

    tied = "output.weight" not in gguf.tensors
    emb = gguf.tensors["token_embd.weight"]
    expected_cfg = {
        "vocab_size": int(emb.shape[0]),
        "hidden_size": int(field("embedding_length")),
        "layer_count": int(field("block_count")),
        "max_position_embeddings": int(field("context_length")),
        "tied_embeddings": tied,
        "attention": {
            "query_heads": int(field("attention.head_count")),
            "kv_heads": int(field("attention.head_count_kv")),
            "head_dim": int(field("attention.key_length")),
            "causal": True,
            "bias": False,
            "dropout": 0.0,
            "qk_norm": "per_head_rms_before_rope",
        },
        "rope": {
            "theta": float(field("rope.freq_base")),
            "layout": "split_half",
            "type": "default",
            "parameters": None,
        },
        "normalization": {
            "kind": "rms",
            "epsilon": float(field("attention.layer_norm_rms_epsilon")),
            "placement": "pre_sublayer",
        },
        "moe": {
            "layer_placement": "all_layers",
            "expert_count": int(field("expert_count")),
            "experts_per_token": int(field("expert_used_count")),
            "expert_intermediate_size": int(field("expert_feed_forward_length")),
            "routing": {
                "function": "softmax",
                "selection": "top_k_after_scoring",
                "normalize_topk_weights": True,
                "scale": 1.0,
                "router_bias": False,
            },
            "expert_mlp": {"kind": "gated", "activation": "silu", "bias": False},
            "shared_experts": None,
        },
    }
    assert config == expected_cfg, f"config mismatch:\nactual={config}\nexpected={expected_cfg}"

    shapes = expected_moe_shapes(config)
    assert set(shapes) == set(records), f"tensor set mismatch: diff={set(shapes) ^ set(records)}"

    provenance = metadata["provenance"]["conversion"]["parameters"]
    assert provenance["source_format"] == "gguf-v3-le"
    assert provenance["source_qk_layout"] == "split_half"
    assert provenance["expert_axis_layout"] == "outermost_dim0_contiguous"
    assert set(provenance["tensors"]) == set(records)

    shared_roles = {
        "attn_norm": "attention_norm",
        "attn_q": "attention.query",
        "attn_k": "attention.key",
        "attn_v": "attention.value",
        "attn_q_norm": "attention.query_norm",
        "attn_k_norm": "attention.key_norm",
        "attn_output": "attention.output",
        "ffn_norm": "ffn_norm",
        "ffn_gate_inp": "moe.router",
    }
    stacked_roles = {"ffn_gate_exps": "gate", "ffn_up_exps": "up", "ffn_down_exps": "down"}

    counts: Counter[str] = Counter()
    decoded_values: Counter[str] = Counter()
    stacked_tensors_verified = 0
    expert_slices_verified = 0
    total_verified_bytes = 0
    samples, reference = bytearray(), bytearray()
    num_experts = expected_cfg["moe"]["expert_count"]

    with gguf_path.open("rb") as src_fp, rif_path.open("rb") as rif_fp:
        for tensor in gguf.tensors_list:
            quant = tensor.type_name
            parts = tensor.name.split(".")
            if len(parts) == 4 and parts[0] == "blk" and parts[2] in stacked_roles:
                layer = int(parts[1])
                proj = stacked_roles[parts[2]]
                rev_shape = tensor.shape
                assert len(rev_shape) == 3 and rev_shape[0] == num_experts, tensor.name
                slice_shape = rev_shape[1:]
                assert tensor.n_bytes % num_experts == 0, tensor.name
                slice_bytes = int(tensor.n_bytes // num_experts)

                covered_ranges: list[tuple[int, int]] = []
                for e in range(num_experts):
                    dest = f"layers.{layer}.moe.experts.{e}.{proj}.weight"
                    _, kind, dtype, encoding, layout, target, start, size, shape = records.pop(dest)
                    assert (kind, target, size, shape) == (0, 0, slice_bytes, slice_shape), dest
                    assert shape == shapes[dest], dest
                    if quant in ENCODINGS:
                        assert (dtype, encoding, layout) == (1, ENCODINGS[quant][0], 2), dest
                    else:
                        assert (dtype, encoding, layout) == ({"F32": 1, "F16": 2, "BF16": 3}[quant], 1, 1), dest
                    assert provenance["tensors"][dest] == [tensor.name, int(tensor.ggml_type), f"expert-slice-{e}"]

                    src_start = int(tensor.data_offset) + e * slice_bytes
                    covered_ranges.append((src_start, src_start + slice_bytes))
                    compare_stream_exact(src_fp, src_start, rif_fp, w_off + start, size, quant, dest)
                    total_verified_bytes += size
                    expert_slices_verified += 1
                    counts[f"{quant} expert-slice"] += 1

                    if rust_decoder and quant in ENCODINGS and e in (0, num_experts - 1):
                        _, vals, block_bytes, _ = ENCODINGS[quant]
                        blocks = size // block_bytes
                        qtype = decoder.GGMLQuantizationType[quant]
                        for bidx in sorted({0, blocks // 2, blocks - 1}):
                            src_fp.seek(src_start + bidx * block_bytes)
                            sb = src_fp.read(block_bytes)
                            rif_fp.seek(w_off + start + bidx * block_bytes)
                            ab = rif_fp.read(block_bytes)
                            assert sb == ab
                            reference.extend(
                                decoder.dequantize(np.frombuffer(sb, dtype=np.uint8), qtype).astype("<f4").tobytes()
                            )
                            samples.extend(pack("<H", encoding))
                            samples.extend(ab)
                            decoded_values[quant] += vals

                covered_ranges.sort()
                assert covered_ranges[0][0] == int(tensor.data_offset)
                assert covered_ranges[-1][1] == int(tensor.data_offset) + int(tensor.n_bytes)
                for (a0, a1), (b0, b1) in zip(covered_ranges, covered_ranges[1:]):
                    assert a1 == b0, f"gap or overlap in stacked coverage for {tensor.name}"
                stacked_tensors_verified += 1
            else:
                if tensor.name == "token_embd.weight":
                    dest = "token_embedding.weight"
                elif tensor.name in ("output.weight", "output_norm.weight"):
                    dest = tensor.name
                else:
                    dest = f"layers.{parts[1]}.{shared_roles[parts[2]]}.weight"
                _, kind, dtype, encoding, layout, target, start, size, shape = records.pop(dest)
                assert (kind, target, size, shape) == (0, 0, int(tensor.n_bytes), tensor.shape), dest
                assert shape == shapes[dest], dest
                if quant in ENCODINGS:
                    assert (dtype, encoding, layout) == (1, ENCODINGS[quant][0], 2), dest
                else:
                    assert (dtype, encoding, layout) == ({"F32": 1, "F16": 2, "BF16": 3}[quant], 1, 1), dest
                assert provenance["tensors"][dest] == [tensor.name, int(tensor.ggml_type), "identity"]
                compare_stream_exact(src_fp, int(tensor.data_offset), rif_fp, w_off + start, size, quant, dest)
                total_verified_bytes += size
                counts[f"{quant} identity"] += 1

                if rust_decoder and quant in ENCODINGS:
                    _, vals, block_bytes, _ = ENCODINGS[quant]
                    blocks = size // block_bytes
                    qtype = decoder.GGMLQuantizationType[quant]
                    for bidx in sorted({0, blocks // 2, blocks - 1}):
                        src_fp.seek(int(tensor.data_offset) + bidx * block_bytes)
                        sb = src_fp.read(block_bytes)
                        rif_fp.seek(w_off + start + bidx * block_bytes)
                        ab = rif_fp.read(block_bytes)
                        assert sb == ab
                        reference.extend(
                            decoder.dequantize(np.frombuffer(sb, dtype=np.uint8), qtype).astype("<f4").tobytes()
                        )
                        samples.extend(pack("<H", encoding))
                        samples.extend(ab)
                        decoded_values[quant] += vals

    assert not records, f"unverified RIF tensors remaining: {list(records)[:10]}"

    sample_decode_max_abs = None
    if rust_decoder and samples:
        proc = subprocess.run([str(rust_decoder)], input=bytes(samples), capture_output=True, check=True)
        got = np.frombuffer(proc.stdout, dtype="<f4")
        exp = np.frombuffer(reference, dtype="<f4")
        assert got.shape == exp.shape
        sample_decode_max_abs = float(np.max(np.abs(got.astype(np.float64) - exp.astype(np.float64))))
        assert sample_decode_max_abs <= 1e-6, f"block decode mismatch: {sample_decode_max_abs}"

    gguf.close()
    return {
        "source_kind": "gguf",
        "source_path": str(gguf_path),
        "rif_path": str(rif_path),
        "rif_bytes": rif_path.stat().st_size,
        "rif_sha256": digest_file(rif_path),
        "source_tensors": len(gguf.tensors_list),
        "rif_tensors": len(shapes),
        "stacked_tensors_verified": stacked_tensors_verified,
        "expert_slices_verified": expert_slices_verified,
        "total_verified_payload_bytes": total_verified_bytes,
        "exact_byte_identity": True,
        "stacked_coverage_disjoint_and_complete": True,
        "encoding_counts": dict(counts),
        "sampled_block_decode_values": dict(decoded_values),
        "sampled_block_decode_max_abs": sample_decode_max_abs,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def verify_safetensors_moe(model_dir: Path, rif_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    _, st_tensors = load_safetensors_dir(model_dir)
    sec_ranges, metadata, records = parse_rif_streaming(rif_path)
    w_off, _ = sec_ranges[3]
    assert metadata["architecture"] == "org.rif.dhir_moe"
    assert metadata["configuration_version"] == 1
    config = metadata["configuration"]
    shapes = expected_moe_shapes(config)
    assert set(shapes) == set(records)

    dtype_map = {"F32": 1, "F16": 2, "BF16": 3}
    open_shards: dict[Path, BinaryIO] = {}
    verified_bytes = 0
    counts: Counter[str] = Counter()

    def st_name_for_rif(rif_name: str) -> str:
        if rif_name == "token_embedding.weight":
            return "model.embed_tokens.weight"
        if rif_name == "output.weight":
            return "lm_head.weight"
        if rif_name == "output_norm.weight":
            return "model.norm.weight"
        parts = rif_name.split(".")
        layer = parts[1]
        rest = ".".join(parts[2:-1])
        if rest == "attention_norm":
            return f"model.layers.{layer}.input_layernorm.weight"
        if rest == "ffn_norm":
            return f"model.layers.{layer}.post_attention_layernorm.weight"
        if rest == "moe.router":
            return f"model.layers.{layer}.mlp.gate.weight"
        if rest.startswith("attention."):
            sub = {
                "query": "q_proj",
                "key": "k_proj",
                "value": "v_proj",
                "output": "o_proj",
                "query_norm": "q_norm",
                "key_norm": "k_norm",
            }[parts[3]]
            return f"model.layers.{layer}.self_attn.{sub}.weight"
        if rest.startswith("moe.experts."):
            e = parts[4]
            proj = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}[parts[5]]
            return f"model.layers.{layer}.mlp.experts.{e}.{proj}.weight"
        raise ValueError(f"Unmapped canonical tensor {rif_name}")

    try:
        with rif_path.open("rb") as rif_fp:
            for rif_name, rec in list(records.items()):
                _, kind, dtype, encoding, layout, target, start, size, shape = rec
                src_name = st_name_for_rif(rif_name)
                shard_path, offset, length, st_dtype, st_shape = st_tensors[src_name]
                assert (kind, target, encoding, layout) == (0, 0, 1, 1), rif_name
                assert dtype == dtype_map[st_dtype], rif_name
                assert shape == tuple(st_shape) == shapes[rif_name], rif_name
                assert size == length, rif_name

                fp = open_shards.get(shard_path)
                if fp is None:
                    fp = shard_path.open("rb")
                    open_shards[shard_path] = fp
                compare_stream_exact(fp, offset, rif_fp, w_off + start, size, None, rif_name)
                verified_bytes += size
                counts[st_dtype] += 1
    finally:
        for fp in open_shards.values():
            fp.close()

    return {
        "source_kind": "safetensors",
        "source_path": str(model_dir),
        "rif_path": str(rif_path),
        "rif_bytes": rif_path.stat().st_size,
        "rif_sha256": digest_file(rif_path),
        "source_tensors": len(st_tensors),
        "rif_tensors": len(shapes),
        "total_verified_payload_bytes": verified_bytes,
        "exact_byte_identity": True,
        "dtype_counts": dict(counts),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--rif", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=Path("target/rif-2c2-upstream/gguf"))
    parser.add_argument("--rust-decoder", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.source.is_dir():
        res = verify_safetensors_moe(args.source, args.rif)
    else:
        res = verify_gguf_moe(args.source, args.rif, args.upstream, args.rust_decoder)

    text = json.dumps(res, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
