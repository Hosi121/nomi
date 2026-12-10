"""Count zero-weight vectors and unrestricted blocks in dense INT8 3x3 filters."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np


def tap_uses(length, stride, pad):
    outputs = (length + 2 * pad - 3) // stride + 1
    return [
        sum(0 <= i * stride + tap - pad < length for i in range(outputs))
        for tap in range(3)
    ]


def count(pack, binary):
    data = pack.read_bytes()
    size = int.from_bytes(data[32:36], "little")
    bank = memoryview(data)[len(data) - size :]
    plan = subprocess.check_output([binary, "inspect", pack, "--ops"], text=True)
    totals = {
        "layers": 0,
        "output_blocks": 0,
        "filter_vectors": 0,
        "zero_vectors": 0,
        "vector_macs": 0,
        "zero_vector_macs": 0,
        "unrestricted_blocks": 0,
        "unrestricted_vector_macs": 0,
    }
    for line in plan.splitlines():
        if (
            not re.match(r"op\[\d+\] Conv ", line)
            or "kernel: [3, 3]" not in line
            or "groups: 1," not in line
        ):
            continue

        dimensions = {
            key: tuple(map(int, values.split(",")))
            for key, values in re.findall(r"\b(hwc|stride|pad): \[([\d, ]+)\]", line)
        }
        spans = {
            key: bank[int(start) : int(start) + int(length)]
            for key, start, length in re.findall(
                r"\b(weights|bias|shifts): Span \{ start: (\d+), len: (\d+)", line
            )
        }
        h, w, channels = dimensions["hwc"]
        sy, sx = dimensions["stride"]
        py, px = dimensions["pad"]
        outputs = len(spans["shifts"])
        if outputs % 16 or channels % 16:
            continue
        weights = np.frombuffer(spans["weights"], dtype=np.int8).reshape(
            outputs // 16, 9, channels, 16
        )
        zeros = (weights == 0).all(axis=3)
        uses = np.outer(tap_uses(h, sy, py), tap_uses(w, sx, px)).ravel()
        totals["layers"] += 1
        totals["output_blocks"] += outputs // 16
        totals["filter_vectors"] += zeros.size
        totals["zero_vectors"] += int(zeros.sum())
        macs_per_block = int(uses.sum()) * channels
        totals["vector_macs"] += macs_per_block * (outputs // 16)
        totals["zero_vector_macs"] += int(uses @ zeros.sum(axis=(0, 2)))
        bias = np.frombuffer(spans["bias"], dtype="<u4")
        if bias.size == (outputs // 16) * 17:
            unrestricted = int((bias.reshape(-1, 17)[:, 16] == 0xFFFFFFFF).sum())
            totals["unrestricted_blocks"] += unrestricted
            totals["unrestricted_vector_macs"] += unrestricted * macs_per_block
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/release/nomi-host"))
    args = parser.parse_args()
    print(json.dumps(count(args.pack, args.binary), indent=2))
