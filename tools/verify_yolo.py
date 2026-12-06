"""Compare the six YOLO11n FP32 heads to ONNX Runtime.

Usage: python3 tools/verify_yolo.py MODEL.onnx [--binary target/release/nomi-host]
Requires numpy and onnxruntime. Weights and test outputs stay outside Git.
"""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnxruntime as ort

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", type=Path)
parser.add_argument("--binary", type=Path, default=Path("target/release/nomi-host"))
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--compact", dest="compiler", action="store_const", const="compile-small",
                  help="test the row-tiled compact plan")
mode.add_argument("--stream", dest="compiler", action="store_const", const="compile-stream",
                  help="test the plan that reads input rows on demand")
parser.set_defaults(compiler="compile")
parser.add_argument("--input", type=Path, help="little-endian CHW FP32 tensor (default: seeded random input)")
args = parser.parse_args()

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
session = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
image, = session.get_inputs()
if args.input is None:
    sample = np.random.default_rng(42).random(image.shape, dtype=np.float32)
else:
    size = int(np.prod(image.shape)) * 4
    if args.input.stat().st_size != size:
        parser.error(f"expected {size} bytes for input shape {image.shape}")
    sample = np.fromfile(args.input, dtype="<f4").reshape(image.shape)
expected = session.run(None, {image.name: sample})

with tempfile.TemporaryDirectory(prefix="nomi-verify-") as temp:
    root = Path(temp)
    pack, src, dst = [root / x for x in ("model.nomi", "input.f32", "output.f32")]
    subprocess.run([args.binary, args.compiler, args.model, pack], check=True)
    sample.astype("<f4", copy=False).tofile(src)
    subprocess.run([args.binary, "run", pack, src, dst], check=True)
    got = np.fromfile(dst, dtype="<f4")
    assert got.size == sum(y.size for y in expected)
    start = 0
    for info, ref in zip(session.get_outputs(), expected):
        part = got[start:start + ref.size].reshape(ref.shape)
        err = np.abs(part - ref)
        print(f"{info.name:8s} max_abs={err.max():.6g} mean_abs={err.mean():.6g}")
        np.testing.assert_allclose(part, ref, rtol=1e-5, atol=1e-4)
        start += ref.size
