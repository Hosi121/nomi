"""Write ONNX Runtime's FP32 outputs for the deterministic ESP-IDF test image."""
import argparse
import numpy as np
import onnxruntime as ort

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model")
parser.add_argument("output")
args = parser.parse_args()
options = ort.SessionOptions()
options.intra_op_num_threads = 1
session = ort.InferenceSession(args.model, options, providers=["CPUExecutionProvider"])
image, = session.get_inputs()
assert image.shape[:2] == [1, 3] and image.shape[2] == image.shape[3] and image.shape[2] % 32 == 0
values = (np.arange(np.prod(image.shape), dtype=np.uint32) * 37 % 251).astype(np.float32) / np.float32(250)
heads = session.run(None, {image.name: values.reshape(image.shape)})
np.concatenate([x.ravel() for x in heads]).astype("<f4", copy=False).tofile(args.output)
