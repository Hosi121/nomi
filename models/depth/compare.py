"""Compare every FP32 source-resolution depth pixel against the independent reference."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--output", type=Path, help="raw little-endian FP32 output from host or target"
    )
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    args = parser.parse_args()
    with (args.directory / "input.bin").open("rb") as src:
        magic, w, h, nw, nh = struct.unpack("<8s4I", src.read(24))
    if magic != b"NDRGB001":
        raise ValueError("invalid depth input header")

    def load(path):
        if path.stat().st_size != h * w * 4:
            raise ValueError(f"{path} must contain exactly {w * h} float32 pixels")
        return np.fromfile(path, dtype="<f4").reshape(h, w)

    ref = load(args.directory / "reference.bin")
    actual = load(args.output or args.directory / "output.bin")
    if not (np.isfinite(ref).all() and np.isfinite(actual).all()):
        raise ValueError("nonfinite depth")
    delta = actual.astype(np.float64) - ref
    ok = np.allclose(actual, ref, atol=args.atol, rtol=args.rtol)
    print(
        json.dumps(
            {
                "shape_hw": [h, w],
                "network_hw": [nh, nw],
                "reference_range": [float(ref.min()), float(ref.max())],
                "max_abs_error": float(np.abs(delta).max()),
                "mean_abs_error": float(np.abs(delta).mean()),
                "rmse": float(np.sqrt((delta**2).mean())),
                "atol": args.atol,
                "rtol": args.rtol,
                "passed": bool(ok),
            },
            indent=2,
        )
    )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
