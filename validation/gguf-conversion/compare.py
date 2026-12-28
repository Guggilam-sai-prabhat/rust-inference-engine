"""Compare a published RIF with the pinned upstream GGUF reader."""
from collections import Counter
from hashlib import sha256
from itertools import pairwise
from math import prod
from pathlib import Path
from struct import pack, unpack_from
import argparse
import json
import subprocess
import sys
from zlib import crc32

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "conformance" / "fixtures" / "rif"))
from generate_v11 import ENCODINGS, load_decoder

READER_SHA256 = "eae238bda2de442d8c255fae52382c468519f9176cce2f2613f6c43f09e4e901"
ROLES = {
    "attn_norm": "attention_norm", "attn_q": "attention.query", "attn_k": "attention.key",
    "attn_v": "attention.value", "attn_output": "attention.output", "ffn_norm": "ffn_norm",
    "ffn_gate": "ffn.gate", "ffn_up": "ffn.up", "ffn_down": "ffn.down",
}


def upstream(directory):
    if sha256((directory / "gguf_reader.py").read_text().encode()).hexdigest() != READER_SHA256:
        raise SystemExit("gguf_reader.py does not match the pinned upstream source")
    decoder = load_decoder(directory)
    sys.modules["gguf"] = sys.modules["rif_fixture_gguf"]
    sys.modules["gguf.constants"] = sys.modules["rif_fixture_gguf.constants"]
    from rif_fixture_gguf.gguf_reader import GGUFReader
    return GGUFReader, decoder


def align(value, alignment):
    return (value + alignment - 1) & -alignment


def sections(rif):
    assert unpack_from("<8sHH", rif, 0) == (b"RIF\0\r\n\x1a\n", 1, 1)
    count, length, flags, crc = unpack_from("<IQII", rif, 12)
    assert length == len(rif) and flags == 0
    end = 32 + count * 24
    assert crc32(rif[32:end], crc32(rif[:28])) == crc, "section directory checksum"
    result = {}
    for entry in range(count):
        section, flags, offset, length = unpack_from("<IIQQ", rif, 32 + entry * 24)
        assert section not in result and section in (1, 2, 3, 0x10)
        assert flags == int(section <= 3)
        assert offset == align(end, 64) and not np.any(rif[end:offset]), "section alignment"
        content_end = offset + length
        end = content_end + 4
        assert end <= len(rif)
        result[section] = rif[offset:content_end]
        assert crc32(result[section]) == unpack_from("<I", rif, content_end)[0], f"section {section} checksum"
    assert end == len(rif) and set(result) >= {1, 2, 3}
    return result


def descriptors(data, weights):
    count, = unpack_from("<I", data)
    position = 4
    result = {}
    end = 0
    for expected_id in range(1, count + 1):
        tid, n, rank, kind, dtype, encoding, layout, reserved16, target, reserved32, start, size = unpack_from(
            "<IHBBHHHHIIQQ", data, position
        )
        position += 40
        shape = unpack_from("<" + "Q" * rank, data, position)
        position += 8 * rank
        name = bytes(data[position:position + n]).decode()
        position += n
        assert tid == expected_id and name and name not in result
        assert reserved16 == reserved32 == 0 and kind in (0, 1)
        if kind == 0:
            assert start == align(end, 64) and not np.any(weights[end:start]), name
            end = start + size
        result[name] = (tid, kind, dtype, encoding, layout, target, start, size, shape)
    assert position == len(data) and end == len(weights)
    assert list(result) == sorted(result)
    return result


def rif_name(source, roles=ROLES):
    if source == "token_embd.weight":
        return "token_embedding.weight"
    if source == "output.weight" or source == "output_norm.weight":
        return source
    prefix, layer, role, weight = source.split(".")
    assert (prefix, weight) == ("blk", "weight"), source
    return f"layers.{layer}.{roles[role]}.weight"


def expected_configuration(gguf, tied):
    def field(name, default=None):
        entry = gguf.fields.get(f"llama.{name}")
        return entry.parts[entry.data[0]][0].item() if entry else default

    hidden = field("embedding_length")
    heads = field("attention.head_count")
    width = field("attention.key_length", hidden // heads)
    embedding = next(tensor for tensor in gguf.tensors if tensor.name == "token_embd.weight")
    vocab = int(embedding.shape[-1])
    assert field("vocab_size", vocab) == vocab
    assert width == field("attention.value_length", hidden // heads) == field("rope.dimension_count", width)
    tokens = gguf.fields.get("tokenizer.ggml.tokens")
    assert tokens is None or len(tokens.data) == vocab
    return {
        "vocab_size": vocab, "hidden_size": hidden, "intermediate_size": field("feed_forward_length"),
        "layer_count": field("block_count"), "max_position_embeddings": field("context_length"),
        "attention": {"query_heads": heads, "kv_heads": field("attention.head_count_kv", heads),
                      "head_dim": width, "causal": True, "bias": False, "dropout": 0.0, "qk_norm": "none"},
        "rope": {"theta": field("rope.freq_base", 10000.0), "layout": "split_half", "type": "default",
                 "parameters": None},
        "normalization": {"kind": "rms", "epsilon": field("attention.layer_norm_rms_epsilon"),
                          "placement": "pre_sublayer"},
        "mlp": {"kind": "gated", "activation": "silu", "bias": False}, "tied_embeddings": tied,
    }


def expected_shapes(config):
    hidden, intermediate, vocab = (config[k] for k in ("hidden_size", "intermediate_size", "vocab_size"))
    attention = config["attention"]
    query = attention["head_dim"] * attention["query_heads"]
    kv = attention["head_dim"] * attention["kv_heads"]
    shapes = {"token_embedding.weight": (vocab, hidden), "output.weight": (vocab, hidden),
              "output_norm.weight": (hidden,)}
    for layer in range(config["layer_count"]):
        roles = {"attention_norm": (hidden,), "attention.query": (query, hidden), "attention.key": (kv, hidden),
                 "attention.value": (kv, hidden), "attention.output": (hidden, query), "ffn_norm": (hidden,),
                 "ffn.gate": (intermediate, hidden), "ffn.up": (intermediate, hidden),
                 "ffn.down": (hidden, intermediate)}
        shapes.update({f"layers.{layer}.{role}.weight": shape for role, shape in roles.items()})
    return shapes


def check_scales(payload, quant, name):
    _, _, block_bytes, offsets = ENCODINGS[quant]
    # Examine the binary16 exponent without converting the quantized values.
    blocks = payload.reshape(-1, block_bytes)
    for start in range(0, len(blocks), (1 << 20) // block_bytes):
        chunk = blocks[start:start + (1 << 20) // block_bytes]
        for offset in offsets:
            assert not np.any((chunk[:, offset + 1] & 0x7c) == 0x7c), f"nonfinite scale in {name}"


def unique_object(pairs):
    result = dict(pairs)
    assert len(result) == len(pairs), "duplicate JSON key"
    return result


def verify(directory, source_path, rif_path, rust_decoder=None, *, architecture="llama",
         configuration_version=2, configuration=expected_configuration, shapes_for=expected_shapes,
         roles=ROLES, qk_layout="interleaved"):
    reader, decoder = upstream(directory)
    gguf = reader(source_path)
    assert unpack_from("<4sI", gguf.data) == (b"GGUF", 3)
    arch = gguf.fields["general.architecture"]
    assert arch.parts[arch.data[0]].tobytes() == architecture.encode("ascii")
    rif = np.memmap(rif_path, dtype=np.uint8, mode="r")
    content = sections(rif)
    records = descriptors(content[2], content[3])
    metadata = json.loads(bytes(content[1]), object_pairs_hook=unique_object)
    assert metadata["architecture"] == f"org.rif.{architecture}"
    assert metadata["configuration_version"] == configuration_version
    config = metadata["configuration"]
    tied = all(t.name != "output.weight" for t in gguf.tensors)
    assert config == configuration(gguf, tied), "normalized configuration"
    shapes = shapes_for(config)
    assert set(shapes) == set(records), "tensor role coverage"
    provenance = metadata["provenance"]["conversion"]["parameters"]
    assert provenance["source_format"] == "gguf-v3-le" and provenance["source_qk_layout"] == qk_layout
    assert provenance["precision"] == "preserved" and set(provenance["tensors"]) == set(records)
    cursor = int(gguf.data_offset)
    alignment = int(gguf.alignment)
    last_info = gguf.tensors[-1].field
    info_end = last_info.offset + sum(part.nbytes for part in last_info.parts)
    assert cursor == align(info_end, alignment) and not np.any(gguf.data[info_end:cursor])
    for tensor in gguf.tensors:
        assert tensor.data_offset == cursor, tensor.name
        assert not np.any(gguf.data[cursor + tensor.n_bytes:align(cursor + tensor.n_bytes, alignment)])
        cursor = align(cursor + tensor.n_bytes, alignment)
    assert cursor == len(gguf.data)
    if tied:
        owner = records["token_embedding.weight"]
        _, kind, dtype, encoding, layout, target, offset, size, shape = records.pop("output.weight")
        assert (kind, target, offset, size) == (1, owner[0], 0, 0)
        assert (dtype, encoding, layout, shape) == (*owner[2:5], owner[-1])
        embedding = next(tensor for tensor in gguf.tensors if tensor.name == "token_embd.weight")
        assert provenance["tensors"]["output.weight"] == [embedding.name, int(embedding.tensor_type), "embedding-alias"]
    width = config["attention"]["head_dim"]
    counts = Counter()
    decoded = Counter()
    rows = 0
    samples, reference = bytearray(), bytearray()
    for tensor in gguf.tensors:
        dest = rif_name(tensor.name, roles)
        _, kind, dtype, encoding, layout, target, start, size, shape = records.pop(dest)
        assert (kind, target, size, shape) == (0, 0, tensor.n_bytes, tuple(reversed(tensor.shape))), dest
        assert shape == shapes[dest], dest
        quant = tensor.tensor_type.name
        if quant in ENCODINGS:
            assert (dtype, encoding, layout) == (1, ENCODINGS[quant][0], 2), dest
        else:
            assert (dtype, encoding, layout) == ({"F32": 1, "F16": 2, "BF16": 3}[quant], 1, 1), dest
        source = gguf.data[tensor.data_offset:tensor.data_offset + size]
        actual = content[3][start:start + size]
        if quant in ENCODINGS:
            check_scales(actual, quant, dest)
        reorder = qk_layout == "interleaved" and tensor.name.endswith((".attn_q.weight", ".attn_k.weight"))
        assert provenance["tensors"][dest] == [tensor.name, int(tensor.tensor_type),
                                                "interleaved-to-split-half" if reorder else "identity"], dest
        if reorder:
            heads = shape[0] // width
            stride = size // shape[0]
            expected = source.reshape(heads, width // 2, 2, stride).swapaxes(1, 2)
            for actual_head, expected_head in zip(actual.reshape(expected.shape), expected, strict=True):
                assert np.array_equal(actual_head, expected_head), dest
            counts[f"{quant} Q/K"] += 1
            rows += shape[0]
        else:
            for position in range(0, size, 1 << 20):
                part = slice(position, position + (1 << 20))
                assert np.array_equal(actual[part], source[part]), dest
            counts[f"{quant} identity"] += 1
        if rust_decoder and quant in ENCODINGS:
            _, values, block_bytes, _ = ENCODINGS[quant]
            blocks = size // block_bytes
            for index in sorted({0, blocks // 2, blocks - 1}):
                dest_row, within = divmod(index * block_bytes, size // shape[0])
                if reorder:
                    source_block = expected[dest_row // width, (dest_row % width) // (width // 2),
                                            dest_row % (width // 2), within:within + block_bytes]
                else:
                    source_block = source[index * block_bytes:(index + 1) * block_bytes]
                reference.extend(decoder.dequantize(source_block, tensor.tensor_type).astype("<f4").tobytes())
                samples.extend(pack("<H", encoding))
                samples.extend(actual[index * block_bytes:(index + 1) * block_bytes])
                decoded[quant] += values
    assert not records, list(records)
    fields = [(name, field.offset) for name, field in gguf.fields.items()]
    first_info = min(tensor.field.offset for tensor in gguf.tensors)
    tokenizer = [gguf.data[a:b].tobytes() for (name, a), (_, b)
                 in pairwise(fields + [("", first_info)]) if name.startswith("tokenizer.")]
    if tokenizer:
        assert bytes(content[0x10]) == pack("<4sHHQ", b"GGTK", 1, 0, len(tokenizer)) + b"".join(tokenizer)
    else:
        assert 0x10 not in content
    if samples:
        result = subprocess.run([rust_decoder], input=samples, capture_output=True, check=True)
        assert result.stdout == reference, "Rust and upstream decoded binary32 differ"
    return {"source_architecture": architecture, "source_tensors": len(gguf.tensors),
            "source_parameters": sum(prod(map(int, t.shape)) for t in gguf.tensors),
            "logical_rif_tensors": len(shapes), "unique_payload_bytes": sum(t.n_bytes for t in gguf.tensors),
            "embedding_alias": tied, "alias_bytes_saved": owner[-2] if tied else 0,
            "tokenizer_entries": len(tokenizer), "reordered_rows": rows,
            "tensor_encodings_by_operation": counts, "decoded_values": decoded}



def main(directory, source_path, rif_path, rust_decoder=None):
    print(json.dumps(verify(directory, source_path, rif_path, rust_decoder), sort_keys=True))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without Python optimization so conformance assertions execute")
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("upstream", "source", "rif"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--rust-decoder", type=Path)
    args = cli.parse_args()
    main(args.upstream, args.source, args.rif, args.rust_decoder)
