"""Make the mixed Llama fixture with the pinned llama.cpp GGUF writer."""

from hashlib import sha256
from importlib import import_module
from pathlib import Path
from struct import unpack_from
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "rif"))
from generate_v11 import ENCODINGS, load_decoder


WRITER_SHA256 = "8f6ebfb145b9fa03b62d4657205fa050c83b96b94288b4361ba53174c698e7e4"


def upstream(directory):
    if sha256((directory / "gguf_writer.py").read_text().encode()).hexdigest() != WRITER_SHA256:
        raise SystemExit("gguf_writer.py does not match the pinned upstream source")
    quants = load_decoder(directory)
    return import_module(f"{quants.__package__}.gguf_writer")


def block_vectors():
    # Independent RIF 1.1 golden vectors used with the upstream reference
    # decoder. Each encoding has 16 nonuniform blocks with finite parameters.
    rif = (ROOT.parent / "rif" / "v11-mixed.rif").read_bytes()
    sections = {key: offset for key, _, offset, _ in [
        unpack_from("<IIQQ", rif, 32 + i * 24) for i in range(3)
    ]}
    pos = sections[2] + 4
    blocks = {}
    by_id = {fields[0]: name for name, fields in ENCODINGS.items()}
    for _ in range(12):
        _, name_len, rank, _, _, encoding, _, _, _, _, offset, length = unpack_from(
            "<IHBBHHHHIIQQ", rif, pos
        )
        pos += 40 + rank * 8 + name_len
        if length and encoding in by_id:
            start = sections[3] + offset
            blocks[by_id[encoding]] = rif[start:start + length]
    return blocks


def tensor_data(kind, shape, blocks):
    if kind in ENCODINGS:
        _, values, size, _ = ENCODINGS[kind]
        rows, columns = shape
        count = columns // values
        src = blocks[kind]
        # A different vector sequence per row tags the permutation. The
        # pattern and expected decoded values are also used by the Rust test.
        selected = [(5 * row + col) % 16 for row in range(rows) for col in range(count)]
        data = b"".join(src[index * size:(index + 1) * size] for index in selected)
        return np.frombuffer(data, dtype=np.uint8).reshape(rows, count * size)
    values = np.arange(np.prod(shape), dtype="<u4").reshape(shape) % 127
    if kind == "BF16":
        return (0x3f80 + values).astype("<u2")
    if kind == "F16":
        return (0x3c00 + values).astype("<u2").view("<f2")
    return (0x3f800000 + values).astype("<u4").view("<f4")


def mixed(writer_module, destination):
    kinds = writer_module.GGMLQuantizationType
    blocks = block_vectors()
    writer = writer_module.GGUFWriter(destination, "llama")
    writer.add_name("mixed conformance fixture")
    writer.add_custom_alignment(64)
    writer.add_quantization_version(2)
    writer.add_uint32("general.file_type", 15)
    for key, value in {
        "embedding_length": 512, "feed_forward_length": 256, "block_count": 2,
        "context_length": 128, "attention.head_count": 4, "attention.head_count_kv": 2,
        "attention.key_length": 8, "attention.value_length": 8,
        "rope.dimension_count": 8, "vocab_size": 3,
    }.items():
        writer.add_uint32(f"llama.{key}", value)
    writer.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_float32("llama.rope.freq_base", 10000)
    writer.add_array("tokenizer.ggml.tokens", ["uno", "β", "三"])
    writer.add_array("tokenizer.ggml.scores", [0.0, 0.25, -1.0])
    writer.add_string("tokenizer.chat_template", "{{ messages }}")
    writer.add_bool("tokenizer.ggml.add_bos_token", True)
    writer.add_uint32("tokenizer.ggml.bos_token_id", 1)
    writer.add_array("tokenizer.test.nested", [[1, 2], [3]])
    roles = [
        ("attn_norm", (512,), "F32", "F16"),
        ("attn_q", (32, 512), "Q4_K", "Q8_0"),
        ("attn_k", (16, 512), "Q6_K", "Q4_1"),
        ("attn_v", (16, 512), "Q4_0", "Q5_1"),
        ("attn_output", (512, 32), "Q5_0", "F16"),
        ("ffn_norm", (512,), "BF16", "BF16"),
        ("ffn_gate", (256, 512), "Q2_K", "Q4_K"),
        ("ffn_up", (256, 512), "Q5_K", "Q8_0"),
        ("ffn_down", (512, 256), "Q3_K", "Q6_K"),
    ]
    tensors = [("output_norm.weight", (512,), "F32")]
    for name, shape, first, second in roles:
        tensors += [(f"blk.1.{name}.weight", shape, second), (f"blk.0.{name}.weight", shape, first)]
    tensors.append(("token_embd.weight", (3, 512), "Q4_K"))
    for name, shape, kind in tensors:
        writer.add_tensor(name, tensor_data(kind, shape, blocks), raw_dtype=kinds[kind])
    finish(writer)


def dense(writer_module, destination):
    writer = writer_module.GGUFWriter(destination, "llama")
    for key, value in {
        "embedding_length": 8, "feed_forward_length": 16, "block_count": 1,
        "context_length": 128, "attention.head_count": 2,
    }.items():
        writer.add_uint32(f"llama.{key}", value)
    writer.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    kinds = writer_module.GGMLQuantizationType
    for name, shape, kind in [
        ("token_embd", (3, 8), "F16"), ("output", (3, 8), "BF16"),
        ("output_norm", (8,), "F32"), ("blk.0.attn_norm", (8,), "F32"),
        ("blk.0.attn_q", (8, 8), "BF16"), ("blk.0.attn_k", (8, 8), "F16"),
        ("blk.0.attn_v", (8, 8), "F32"), ("blk.0.attn_output", (8, 8), "F16"),
        ("blk.0.ffn_norm", (8,), "F32"), ("blk.0.ffn_gate", (16, 8), "F16"),
        ("blk.0.ffn_up", (16, 8), "F16"), ("blk.0.ffn_down", (8, 16), "BF16"),
    ]:
        writer.add_tensor(f"{name}.weight", tensor_data(kind, shape, {}), raw_dtype=kinds[kind])
    finish(writer)


def finish(writer):
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    directory = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT
    writer_module = upstream(Path(sys.argv[1]))
    mixed(writer_module, directory / "llama-mixed.gguf")
    dense(writer_module, directory / "llama-dense.gguf")
