"""Export the trained UCF24 YOWOv2-Nano video stem and an independent PyTorch reference."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch
from torch import nn

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
with args.checkpoint.open("rb") as source:
    digest = hashlib.file_digest(source, "sha256").hexdigest()
if digest != (
    "d78de29481c5feef22e143350d810efaa4bf097619b672794295df35d6cf4f9c"
):
    parser.error("expected the official 16-frame yowo_v2_nano_ucf24.pth checkpoint")
with torch.serialization.safe_globals([argparse.Namespace]):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
conv = nn.Conv3d(3, 24, 3, (1, 2, 2), 1, bias=False).eval()
bn = nn.BatchNorm3d(24).eval()
for module, index in [(conv, 0), (bn, 1)]:
    prefix = f"backbone_3d.backbone.conv1.{index}."
    module.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
folded = torch.nn.utils.fuse_conv_bn_eval(conv, bn)
initializers = [
    numpy_helper.from_array(v.detach().numpy(), name)
    for v, name in [(folded.weight, "weight"), (folded.bias, "bias")]
]
nodes = [
    helper.make_node("Conv", ["clip", "weight", "bias"], ["conv"], kernel_shape=[3]*3,
                     strides=[1, 2, 2], pads=[1]*6),
    helper.make_node("Relu", ["conv"], ["relu"]),
    helper.make_node("MaxPool", ["relu"], ["pool"], kernel_shape=[3]*3, strides=[2]*3, pads=[1]*6),
]


def tensor(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


shape = [1, 3, 16, 224, 224]
graph = helper.make_graph(nodes, "yowov2_nano_stem", [tensor("clip", shape)],
                          [tensor("pool", [1, 24, 8, 56, 56])], initializer=initializers)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
args.out.mkdir(parents=True, exist_ok=True)
onnx.save(onnx.shape_inference.infer_shapes(model), args.out / "stem.onnx")
# Match the standard ESP-IDF FP32 example's input generator.
clip = ((np.arange(np.prod(shape)) * 37 % 251).astype("<f4") / 250).reshape(shape)
clip.tofile(args.out / "clip.f32")
with torch.inference_mode():
    torch.set_num_threads(2)
    out = nn.MaxPool3d(3, 2, 1)(torch.relu(bn(conv(torch.from_numpy(clip)))))
    out.numpy().astype("<f4").tofile(args.out / "pytorch.f32")
