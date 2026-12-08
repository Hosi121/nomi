"""Compare the answer label, text and every answer score with the independent PyTorch output."""

import argparse
import math
import struct
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("reference", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
expected, actual = (path.read_bytes() for path in (args.reference, args.output))
scores = struct.Struct("<3129f")
end = 4 + scores.size
if (
    len(expected) <= end
    or len(expected) != len(actual)
    or expected[:4] != actual[:4]
    or expected[end:] != actual[end:]
):
    raise SystemExit("answer or output length differs")
maximum = 0.0
for i, (ref, value) in enumerate(
    zip(scores.unpack_from(expected, 4), scores.unpack_from(actual, 4))
):
    error = abs(ref - value)
    if not math.isfinite(error) or error > 0.001 + 0.00005 * abs(ref):
        raise SystemExit(f"score {i}: expected {ref}, got {value}")
    maximum = max(maximum, error)
print(f"{actual[end:].decode()!r}, 3129 logits, max_abs={maximum:.8g}")
