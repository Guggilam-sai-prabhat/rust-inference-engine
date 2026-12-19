"""Build RIF 1.1 golden bytes and decoded vectors from pinned llama.cpp Python."""
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from random import Random
from struct import pack, pack_into
from types import ModuleType
import sys

from generate import artifact, json_bytes, tensor_directory


# llama.cpp e75ee11024befa163cbc0398f9e697e4b32c5f2c, with LF line endings.
PINNED = {
    "constants.py": "73896669b616aa6165eb5185143ea0d1a70ce7881ff617b5d3ae873d2cc21d97",
    "lazy.py": "ce127598101f62fc20b5520e88870188132764bab1693dbd79f0037454ac6248",
    "quants.py": "46461f4f9db2fccaf9364c06566b281af2520fbcc1e01f223a3973aa122adc5b",
}
# (wire ID, values/block, bytes/block, binary16 offsets)
ENCODINGS = {
    "Q4_0": (0x100, 32, 18, (0,)),
    "Q4_1": (0x101, 32, 20, (0, 2)),
    "Q5_0": (0x102, 32, 22, (0,)),
    "Q5_1": (0x103, 32, 24, (0, 2)),
    "Q8_0": (0x104, 32, 34, (0,)),
    "Q2_K": (0x110, 256, 84, (80, 82)),
    "Q3_K": (0x111, 256, 110, (108,)),
    "Q4_K": (0x112, 256, 144, (0, 2)),
    "Q5_K": (0x113, 256, 176, (0, 2)),
    "Q6_K": (0x114, 256, 210, (208,)),
}
HALVES = (
    0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x83FF, 0x0400, 0x8400,
    0x3C00, 0xBC00, 0x3555, 0xB555, 0x7BFF, 0xFBFF, 0x3C01, 0xC101,
)


def load_decoder(gguf_dir):
    for file, expected in PINNED.items():
        contents = (gguf_dir / file).read_text(encoding="utf-8")
        if sha256(contents.encode()).hexdigest() != expected:
            raise SystemExit(f"{file} does not match the pinned upstream source")
    package = ModuleType("rif_fixture_gguf")
    package.__path__ = [str(gguf_dir.resolve())]
    sys.modules[package.__name__] = package
    return import_module(f"{package.__name__}.quants")


def main(gguf_dir):
    import numpy as np

    reference = load_decoder(gguf_dir)
    root = Path(__file__).resolve().parent
    model = {
        "architecture": "org.rif.fixture",
        "configuration_version": 1,
        "configuration": {},
        "provenance": {},
    }
    model = json_bytes(model)
    rng = Random(20385)
    tensors = [
        (20, "tied_q5_k", 1, (2, 8 * 256), b"", 9, 0x113, 2),
        (21, "dense", 2, (3,), pack("<3H", 0x3C00, 0x8000, 0x7E42), 0),
    ]
    decoded = bytearray()
    for tensor_id, (name, (code, values, size, fields)) in enumerate(ENCODINGS.items(), 1):
        payload = bytearray()
        for block_index in range(len(HALVES)):
            block = bytearray(rng.getrandbits(8) for _ in range(size))
            for field_index, offset in enumerate(fields):
                bits = HALVES[(block_index + 5 * field_index) % len(HALVES)]
                pack_into("<H", block, offset, bits)
            payload += block
        shape = (2, 8 * values)
        tensors.append((tensor_id, name.lower(), 1, shape, payload, 0, code, 2))
        blocks = np.frombuffer(payload, dtype=np.uint8).reshape(2, 8 * size)
        quant_type = reference.GGMLQuantizationType[name]
        decoded += reference.dequantize(blocks, quant_type).astype("<f4").tobytes()
    directory, weights = tensor_directory(tensors)
    (root / "v11-mixed.rif").write_bytes(
        artifact([(1, model), (2, directory), (3, weights)])
    )
    (root / "v11-decoded.f32le").write_bytes(decoded)

    block = bytes.fromhex("00 3c 90") + bytes([0x88] * 15)
    directory, weights = tensor_directory([
        (1, "emb", 1, (2, 32), block * 2, 0, 0x100, 2),
        (2, "gain", 1, (2,), pack("<2f", 1.0, 2.0), 0),
        (3, "head", 1, (2, 32), b"", 1, 0x100, 2),
    ])
    (root / "v11-example.rif").write_bytes(
        artifact([(1, model), (2, directory), (3, weights)])
    )
    (root / "v11-reordered.rif").write_bytes(
        artifact([(3, weights), (2, directory), (1, model)])
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python generate_v11.py <pinned llama.cpp gguf-py/gguf directory>")
    main(Path(sys.argv[1]))
