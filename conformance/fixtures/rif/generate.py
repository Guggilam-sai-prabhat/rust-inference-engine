"""Build the checked-in RIF fixtures using only the Python standard library."""

import json
from pathlib import Path
from struct import pack
from zlib import crc32


def pad(offset):
    return bytes(-offset % 64)


def json_bytes(value):
    return json.dumps(value, separators=(",", ":")).encode()


def tensor_directory(tensors):
    records = bytearray(pack("<I", len(tensors)))
    weights = bytearray()
    for tensor_id, name, dtype, shape, data, shared, *storage in tensors:
        encoding, layout = storage or (1, 1)
        name = name.encode()
        offset = length = 0
        if not shared:
            weights += pad(len(weights))
            offset, length = len(weights), len(data)
            weights += data
        records += pack(
            "<IHBBHHHHIIQQ",
            tensor_id, len(name), len(shape), bool(shared), dtype, encoding, layout, 0,
            shared, 0, offset, length,
        )
        records += pack("<" + "Q" * len(shape), *shape) + name
    return bytes(records), bytes(weights)


def artifact(sections):
    directory = bytearray()
    body = bytearray()
    directory_end = 32 + 24 * len(sections)
    for section_id, content in sections:
        body += pad(directory_end + len(body))
        directory += pack(
            "<IIQQ", section_id, int(section_id in (1, 2, 3)),
            directory_end + len(body), len(content),
        )
        body += content + pack("<I", crc32(content))
    prefix = pack("<8sHHIQI", b"RIF\0\r\n\x1a\n", 1, 1, len(sections),
                  directory_end + len(body), 0)
    return prefix + pack("<I", crc32(prefix + directory)) + directory + body


def main():
    root = Path(__file__).resolve().parent
    model = {
        "architecture": "org.rif.fixture",
        "configuration_version": 1,
        "configuration": {"hidden_size": 4, "nested": {"axes": [1, True, None]}},
        "provenance": {
            "source": "synthetic",
            "conversion": {"tool": "fixture", "version": "1", "parameters": {}},
        },
    }
    directory, weights = tensor_directory([
        (6, "tied", 1, (2, 2), b"", 1),
        (1, "fp32", 1, (2, 2), pack("<4I", 0x3f800000, 0x80000000, 0x7fc00042, 0), 0),
        (2, "fp16", 2, (3,), pack("<3H", 0x3c00, 0xc000, 0x7c00), 0),
        (3, "bf16", 3, (2,), pack("<2H", 0x3f80, 0x7fc1), 0),
        (4, "scalar", 1, (), pack("<I", 0x40400000), 0),
        (5, "empty", 3, (2, 0, 5), b"", 0),
        (7, "tied_empty", 3, (2, 0, 5), b"", 5),
    ])
    (root / "v11-dense.rif").write_bytes(artifact([
        (1, json_bytes(model)), (2, directory), (3, weights),
        (0x14, b"opaque\0pack"), (0x80000001, b"example.test\0extra"),
    ]))

    model = {
        "architecture": "test.example.linear",
        "configuration_version": 3,
        "configuration": {"outputs": 2},
        "provenance": {},
    }
    directory, weights = tensor_directory([
        (9, "bias", 5, (2,), pack("<2i", -1, 42), 0),
    ])
    (root / "v11-dense-reordered.rif").write_bytes(artifact([
        (3, weights), (0x10, b""), (1, json_bytes(model)), (2, directory),
    ]))


if __name__ == "__main__":
    main()
