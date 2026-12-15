"""Compare all three mask planes and learned IoU scores per prompt to PyTorch."""
import argparse
import math
import struct
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--atol", default=1e-4, type=float, help="absolute FP32 score tolerance")
    args = p.parse_args()
    data = args.input.read_bytes()
    if data[:8] == b"ESAMRGB1":
        w, h, _, count = struct.unpack_from("<4I", data, 8)
    elif data[:8] in (b"ESAMDEC1", b"ESAMSEQ1"):
        offset = 16 if data[:8] == b"ESAMSEQ1" else 12
        if len(data) < offset + 24 or data[offset:offset + 8] not in (b"ESAMEMB1", b"ESAMEMS1"):
            p.error("invalid image cache")
        count, = struct.unpack_from("<I", data, 8)
        w, h = struct.unpack_from("<2I", data, offset + 8)
    else:
        p.error("expected image+queries or cache+queries input")
    mask_bytes = (w * h + 7) // 8
    stride = 12 + 3 * mask_bytes
    ref, output = args.reference.read_bytes(), args.result.read_bytes()
    if not (len(ref) == len(output) == count * stride):
        p.error("output length differs from input geometry")
    max_diff = 0.
    errors = 0
    for i in range(count):
        start = i * stride
        scores = struct.unpack_from("<3f", output, start)
        other = struct.unpack_from("<3f", ref, start)
        if not all(math.isfinite(v) for v in (*scores, *other)):
            p.error("nonfinite score")
        max_diff = max(max_diff, *(abs(a - b) for a, b in zip(scores, other)))
        for c in range(3):
            pos = start + 12 + c * mask_bytes
            mask = output[pos:pos + mask_bytes]
            expected = ref[pos:pos + mask_bytes]
            diff = sum((a ^ b).bit_count() for a, b in zip(mask, expected))
            errors += diff
            if diff:
                print(f"query={i} candidate={c} differing_bits={diff}")
    print(f"masks={count * 3} pixels={count * 3 * w * h} differing_bits={errors} "
          f"max_score_abs={max_diff:.8g}")
    if errors or max_diff > args.atol:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
