"""Check a reconversion against its HF source and pre-consolidation artifact."""

import argparse
from contextlib import ExitStack
import json
from mmap import ACCESS_READ, mmap
from pathlib import Path
from struct import unpack_from
from zlib import crc32


def mapped(stack, path):
    file = stack.enter_context(path.open("rb"))
    mapping = stack.enter_context(mmap(file.fileno(), 0, access=ACCESS_READ))
    return stack.enter_context(memoryview(mapping))


def equal_bytes(left, right):
    if len(left) != len(right):
        return False
    chunk = 1 << 20
    return all(
        bytes(left[start:start + chunk]) == bytes(right[start:start + chunk])
        for start in range(0, len(left), chunk)
    )


def compare(source, previous, artifact):
    with ExitStack() as stack:
        old = mapped(stack, previous)
        rif = mapped(stack, artifact)
        with old[32:] as old_body, rif[32:] as new_body:
            assert equal_bytes(old_body, new_body), "RIF directory or sections differ from the baseline"
        assert unpack_from("<8sHH", old) == (b"RIF\0\r\n\x1a\n", 1, 0)
        assert unpack_from("<8sHH", rif) == (b"RIF\0\r\n\x1a\n", 1, 1)
        assert old[12:28] == rif[12:28]
        count, size, flags, crc = unpack_from("<IQII", rif, 12)
        assert len(rif) == size and flags == 0
        directory_end = 32 + 24 * count
        assert crc32(rif[32:directory_end], crc32(rif[:28])) == crc
        sections = {}
        for i in range(count):
            section, _, start, length = unpack_from("<IIQQ", rif, 32 + 24 * i)
            content = stack.enter_context(rif[start:start + length])
            assert crc32(content) == unpack_from("<I", rif, start + length)[0]
            sections[section] = content

        normalized = json.loads(bytes(sections[1]))
        provenance = normalized["provenance"]["conversion"]["parameters"]
        shards = []
        for shard in provenance["shards"]:
            data = mapped(stack, source / shard["path"])
            header_end = 8 + unpack_from("<Q", data)[0]
            header = json.loads(bytes(data[8:header_end]))
            shards.append((data, header_end, header))

        table = sections[2]
        weights = sections[3]
        tensor_count = unpack_from("<I", table)[0]
        records = {}
        cursor = 4
        for _ in range(tensor_count):
            tid, name_len, rank, kind, dtype, encoding, layout, _, owner, _, start, length = (
                unpack_from("<IHBBHHHHIIQQ", table, cursor)
            )
            cursor += 40
            shape = unpack_from("<" + "Q" * rank, table, cursor)
            cursor += 8 * rank
            name = bytes(table[cursor:cursor + name_len]).decode()
            cursor += name_len
            assert (encoding, layout) == (1, 1)
            records[tid] = (name, shape, dtype, owner if kind else tid, start, length)
        assert cursor == len(table)

        checked = 0
        for name, shape, dtype, owner, _, _ in records.values():
            external, shard_index = provenance["tensors"][name]
            data, base, header = shards[shard_index]
            descriptor = header[external]
            assert tuple(descriptor["shape"]) == shape, name
            assert {"F32": 1, "F16": 2, "BF16": 3}[descriptor["dtype"]] == dtype, name
            begin, end = descriptor["data_offsets"]
            _, _, _, _, start, length = records[owner]
            assert length == end - begin, name
            with data[base + begin:base + end] as expected, weights[start:start + length] as actual:
                assert equal_bytes(expected, actual), name
            checked += length
        print(f"{artifact.name}: {tensor_count} logical tensors, {checked} logical bytes, "
              "all sections match the baseline")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("artifact", type=Path)
    compare(**vars(parser.parse_args()))
