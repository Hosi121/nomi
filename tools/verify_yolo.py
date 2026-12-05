"""Compare the six YOLO11n FP32 heads to ONNX Runtime on a deterministic input.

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
parser.add_argument("--compact", action="store_true", help="test the row-tiled compact plan")
args = parser.parse_args()

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
session = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
image, = session.get_inputs()
sample = np.random.default_rng(42).random(image.shape, dtype=np.float32)
expected = session.run(None, {image.name: sample})

with tempfile.TemporaryDirectory(prefix="nomi-verify-") as temp:
    root = Path(temp)
    pack, src, dst = [root / x for x in ("model.nomi", "input.f32", "output.f32")]
    subprocess.run([args.binary, "compile-small" if args.compact else "compile", args.model, pack], check=True)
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
