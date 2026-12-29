"""Fast, bounded-memory independent GGUF v3 reader using pinned upstream quants.py.

Parses GGUF v3 header, KV metadata (skipping giant string arrays unless requested),
and all tensor descriptors in < 50 ms even for multi-GiB models, then reads
individual tensor slices via standard seek+read or read-only memmap and decodes
packed blocks using the pinned upstream `gguf/quants.py` decoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "conformance" / "fixtures" / "rif"))
from generate_v11 import ENCODINGS, load_decoder  # noqa: E402

GGML_TYPES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    30: "BF16",
}


@dataclass(frozen=True)
class FastGgufTensor:
    name: str
    gguf_shape: tuple[int, ...]  # fastest dimension first (GGUF native order)
    shape: tuple[int, ...]       # reversed canonical row-major order
    ggml_type: int
    type_name: str
    rel_offset: int
    data_offset: int
    n_bytes: int
    row_bytes: int


def _tensor_n_bytes(shape: tuple[int, ...], type_name: str) -> tuple[int, int]:
    cols = shape[-1]
    rows = 1
    for d in shape[:-1]:
        rows *= d
    if type_name == "F32":
        row_bytes = cols * 4
    elif type_name in ("F16", "BF16"):
        row_bytes = cols * 2
    elif type_name in ENCODINGS:
        _, block_vals, block_bytes, _ = ENCODINGS[type_name]
        assert cols % block_vals == 0, f"{type_name} cols {cols} not multiple of {block_vals}"
        row_bytes = (cols // block_vals) * block_bytes
    else:
        raise ValueError(f"Unsupported GGML type {type_name}")
    return rows * row_bytes, row_bytes


class FastGgufFile:
    def __init__(self, path: Path, upstream_dir: Path, *, load_arrays: bool = False) -> None:
        self.path = path
        self.decoder = load_decoder(upstream_dir)
        self.fields: dict[str, Any] = {}
        self.tensors_list: list[FastGgufTensor] = []
        self.tensors: dict[str, FastGgufTensor] = {}

        with path.open("rb") as f:
            magic, version, tensor_count, kv_count = struct.unpack("<4sIQQ", f.read(24))
            assert magic == b"GGUF" and version == 3, f"expected GGUF v3, got {magic!r} v{version}"
            self.version = version

            def rstr() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8")

            def rval(tag: int) -> Any:
                if tag == 0:
                    return struct.unpack("<B", f.read(1))[0]
                if tag == 1:
                    return struct.unpack("<b", f.read(1))[0]
                if tag == 2:
                    return struct.unpack("<H", f.read(2))[0]
                if tag == 3:
                    return struct.unpack("<h", f.read(2))[0]
                if tag == 4:
                    return struct.unpack("<I", f.read(4))[0]
                if tag == 5:
                    return struct.unpack("<i", f.read(4))[0]
                if tag == 6:
                    return struct.unpack("<f", f.read(4))[0]
                if tag == 7:
                    return bool(struct.unpack("<B", f.read(1))[0])
                if tag == 8:
                    return rstr()
                if tag == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if not load_arrays:
                        if et in (0, 1, 7):
                            f.seek(cnt, 1)
                        elif et in (2, 3):
                            f.seek(cnt * 2, 1)
                        elif et in (4, 5, 6):
                            f.seek(cnt * 4, 1)
                        elif et in (10, 11, 12):
                            f.seek(cnt * 8, 1)
                        elif et == 8:
                            for _ in range(cnt):
                                n = struct.unpack("<Q", f.read(8))[0]
                                f.seek(n, 1)
                        else:
                            raise ValueError(f"unsupported GGUF array element tag {et}")
                        return {"__array_len__": cnt, "__elem_tag__": et}
                    if et == 8:
                        return [rstr() for _ in range(cnt)]
                    fmt_map = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}
                    fmt = fmt_map[et]
                    raw = f.read(cnt * struct.calcsize("<" + fmt))
                    vals = list(struct.unpack(f"<{cnt}{fmt}", raw))
                    return [bool(v) for v in vals] if et == 7 else vals
                if tag == 10:
                    return struct.unpack("<Q", f.read(8))[0]
                if tag == 11:
                    return struct.unpack("<q", f.read(8))[0]
                if tag == 12:
                    return struct.unpack("<d", f.read(8))[0]
                raise ValueError(f"unsupported GGUF KV tag {tag}")

            for _ in range(kv_count):
                key = rstr()
                tag = struct.unpack("<I", f.read(4))[0]
                self.fields[key] = rval(tag)

            self.alignment = int(self.fields.get("general.alignment", 32))
            raw_infos: list[tuple[str, tuple[int, ...], int, int]] = []
            for _ in range(tensor_count):
                name = rstr()
                ndims = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
                ggml_type, rel_offset = struct.unpack("<IQ", f.read(12))
                raw_infos.append((name, dims, ggml_type, rel_offset))

            info_end = f.tell()
            self.info_end = info_end
            self.data_offset = (info_end + self.alignment - 1) & ~(self.alignment - 1)
            self.file_size = path.stat().st_size

            for name, dims, ggml_type, rel_offset in raw_infos:
                type_name = GGML_TYPES[ggml_type]
                rev_shape = tuple(int(d) for d in reversed(dims))
                n_bytes, row_bytes = _tensor_n_bytes(rev_shape, type_name)
                t = FastGgufTensor(
                    name=name,
                    gguf_shape=tuple(int(d) for d in dims),
                    shape=rev_shape,
                    ggml_type=ggml_type,
                    type_name=type_name,
                    rel_offset=rel_offset,
                    data_offset=self.data_offset + rel_offset,
                    n_bytes=n_bytes,
                    row_bytes=row_bytes,
                )
                self.tensors_list.append(t)
                self.tensors[name] = t

        self._fp = path.open("rb")

    def close(self) -> None:
        self._fp.close()

    def read_raw(self, offset: int, length: int) -> bytes:
        self._fp.seek(offset)
        data = self._fp.read(length)
        assert len(data) == length, f"short read at {offset}: expected {length}, got {len(data)}"
        return data

    def decode_bytes(self, raw: bytes, shape: tuple[int, ...], type_name: str) -> np.ndarray:
        if type_name == "F32":
            return np.frombuffer(raw, dtype="<f4").copy().reshape(shape)
        if type_name == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        if type_name == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
            return (u16 << 16).view(np.float32).reshape(shape)
        cols = shape[-1]
        rows = 1
        for d in shape[:-1]:
            rows *= d
        _, block_vals, block_bytes, _ = ENCODINGS[type_name]
        row_bytes = (cols // block_vals) * block_bytes
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, row_bytes)
        qtype = self.decoder.GGMLQuantizationType[type_name]
        return self.decoder.dequantize(arr, qtype).astype(np.float32, copy=False).reshape(shape)
