"""Make ordered FP32 references for the four RGB888 clips in the ESP window benchmark."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("host", type=Path)
parser.add_argument("onnx", type=Path)
parser.add_argument("pack", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
options = ort.SessionOptions()
options.intra_op_num_threads = 2
model = ort.InferenceSession(str(args.onnx), options, providers=["CPUExecutionProvider"])
p = np.arange(224 * 224).reshape(1, 1, 224, 224)
c = np.arange(3).reshape(3, 1, 1, 1)
references = []
with TemporaryDirectory() as tmp:
    src, dst = (Path(tmp) / name for name in ("input.f32", "output.f32"))
    for start in range(4):
        t = np.arange(start, start + 16).reshape(1, 16, 1, 1)
        rgb = (p * 37 + t * 53 + (t % 7) * (p % 71) + c * 17) % 251
        clip = (rgb.astype("<f4") / 250)[None]
        clip.tofile(src)
        subprocess.run([args.host, "run", args.pack, src, dst], check=True)
        expected = model.run(None, {model.get_inputs()[0].name: clip})[0]
        ordered = np.fromfile(dst, dtype="<f4").reshape(expected.shape)
        np.testing.assert_allclose(ordered, expected, atol=1e-5, rtol=1e-5)
        raw = ordered.tobytes()
        print(f"start={start} max_abs_onnx={np.abs(ordered - expected).max():.8g} sha256={hashlib.sha256(raw).hexdigest()}")
        references.append(raw)
args.output.write_bytes(b"".join(references))
