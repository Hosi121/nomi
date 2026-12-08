"""Verify every generated token, decoded answer, and its two highest logits."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

EOS = 49279


def generation(result):
    raw = result.read_bytes()
    magic, count, length = struct.unpack_from("<8sII", raw)
    if (
        magic != b"SMGENER1"
        or not 1 <= count <= 32
        or len(raw) != 16 + 12 * count + length
    ):
        raise ValueError(f"invalid generation file {result}")
    rows = [struct.unpack_from("<Iff", raw, 16 + i * 12) for i in range(count)]
    text = raw[16 + 12 * count :].decode("utf-8", errors="replace")
    return rows, text


def compare(reference, result, atol=5e-4):
    rows, text = generation(result)
    ids = [row[0] for row in rows]
    count = len(ids)
    if len(reference["scores"]) != count:
        raise ValueError(
            f"generated {count} tokens, reference generated {len(reference['scores'])}"
        )
    errors = [
        abs(x - y)
        for row, scores in zip(rows, reference["scores"], strict=True)
        for x, y in zip(row[1:], scores, strict=True)
    ]
    if not all(math.isfinite(e) for e in errors):
        raise ValueError("non-finite logit")
    passed = (
        ids == reference["ids"] and text == reference["text"] and max(errors) <= atol
    )
    return {
        "ids": ids,
        "text": text,
        "eos": ids[-1] == EOS,
        "top2_logit_max_abs": max(errors),
        "atol": atol,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--show", action="store_true", help="print the UTF-8 answer without a reference"
    )
    args = parser.parse_args()
    output = args.output or args.directory / "output.bin"
    if args.show:
        print(generation(output)[1])
        return
    reference = json.loads((args.directory / "reference.json").read_text())
    if "input_sha256" in reference:
        current = hashlib.sha256(
            (args.directory / "input.bin").read_bytes()
        ).hexdigest()
        if current != reference["input_sha256"]:
            raise ValueError("input.bin differs from the reference input")
    result = compare(reference, output)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
