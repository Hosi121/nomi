"""Compare each answer label, spelling and all 3,129 logits with independent PyTorch outputs."""

import argparse
import math
import struct
from pathlib import Path


def records(data):
    if not data.startswith(b"VQAOUT01"):
        return [data]
    if len(data) < 12:
        raise ValueError("missing answer count")
    (count,) = struct.unpack_from("<I", data, 8)
    if count == 0 or count > (len(data) - 12) // (4 * 3131 + 1):
        raise ValueError("invalid answer count")
    at = 12
    out = []
    for _ in range(count):
        if at + 4 > len(data):
            raise ValueError("missing answer length")
        (length,) = struct.unpack_from("<I", data, at)
        at += 4
        if not 4 * 3130 < length <= 4 * 3130 + 1024 or at + length > len(data):
            raise ValueError("invalid answer length")
        out.append(data[at : at + length])
        at += length
    if at != len(data):
        raise ValueError("trailing bytes after answers")
    return out


def compare(expected, actual):
    scores = struct.Struct("<3129f")
    end = 4 + scores.size
    if (
        len(expected) <= end
        or len(expected) != len(actual)
        or expected[:4] != actual[:4]
        or expected[end:] != actual[end:]
    ):
        raise ValueError("answer or output length differs")
    maximum = 0.0
    for i, (ref, value) in enumerate(
        zip(scores.unpack_from(expected, 4), scores.unpack_from(actual, 4))
    ):
        error = abs(ref - value)
        if not math.isfinite(error) or error > 0.001 + 0.00005 * abs(ref):
            raise ValueError(f"score {i}: expected {ref}, got {value}")
        maximum = max(maximum, error)
    return actual[end:].decode(), maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw, result = args.reference.read_bytes(), args.output.read_bytes()
    if raw.startswith(b"VQAOUT01") != result.startswith(b"VQAOUT01"):
        parser.error("expected the same single or batched result format")
    try:
        expected, actual = records(raw), records(result)
        if len(expected) != len(actual):
            raise ValueError("answer count differs")
        for a, b in zip(expected, actual):
            answer, maximum = compare(a, b)
            print(f"{answer!r}, 3129 logits, max_abs={maximum:.8g}")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
