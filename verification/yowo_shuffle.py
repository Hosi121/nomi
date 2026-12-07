"""Export the final trained YOWOv2-Nano 3D ShuffleNet block and its FP32 reference."""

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
with args.checkpoint.open("rb") as f:
    if (
        hashlib.file_digest(f, "sha256").hexdigest()
        != "d78de29481c5feef22e143350d810efaa4bf097619b672794295df35d6cf4f9c"
    ):
        parser.error("expected yowo_v2_nano_ucf24.pth (16 frames)")
with torch.serialization.safe_globals([argparse.Namespace]):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]

# features.15 is the last stride-one block. The 16-frame clip has reached T=1.
shape = [1, 464, 1, 7, 7]
channels = shape[1] // 2
torch.set_num_threads(2)
clip = (np.arange(np.prod(shape)) * 37 % 251).astype("<f4").reshape(shape) / 250
branches = torch.from_numpy(clip).chunk(2, dim=1)
right = branches[1]
initializers = []
nodes = []


def constant(name, array):
    initializers.append(numpy_helper.from_array(np.asarray(array), name))
    return name


def op(kind, inputs, outputs, **attrs):
    nodes.append(helper.make_node(kind, inputs, outputs, name=outputs[0], **attrs))


op(
    "Split",
    ["input", constant("halves", [channels, channels])],
    ["left", "right"],
    axis=1,
)
src = "right"
with torch.inference_mode():
    for index, name, kernel in [(0, "pw1", 1), (3, "depthwise", 3), (5, "pw2", 1)]:
        groups = channels if kernel == 3 else 1
        conv = nn.Conv3d(
            channels, channels, kernel, padding=kernel // 2, groups=groups, bias=False
        ).eval()
        norm = nn.BatchNorm3d(channels).eval()
        for module, i in [(conv, index), (norm, index + 1)]:
            prefix = f"backbone_3d.backbone.features.15.banch2.{i}."
            module.load_state_dict(
                {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
            )
        right = norm(conv(right))
        folded = torch.nn.utils.fuse_conv_bn_eval(conv, norm)
        op(
            "Conv",
            [
                src,
                constant(name + ".w", folded.weight.numpy()),
                constant(name + ".b", folded.bias.numpy()),
            ],
            [name],
            kernel_shape=[kernel] * 3,
            pads=[kernel // 2] * 6,
            strides=[1] * 3,
            group=groups,
        )
        src = name
        if kernel == 1:
            right = right.relu()
            src = name + ".relu"
            op("Relu", [name], [src])
    joined = torch.cat((branches[0], right), dim=1)
    expected = joined.reshape(1, 2, channels, *shape[2:]).transpose(1, 2).reshape(shape)

op("Concat", ["left", src], ["joined"], axis=1)
op(
    "Reshape",
    ["joined", constant("groups_shape", [1, 2, channels, *shape[2:]])],
    ["groups"],
)
op("Transpose", ["groups"], ["interleaved"], perm=[0, 2, 1, 3, 4, 5])
op("Reshape", ["interleaved", constant("output_shape", shape)], ["output"])
graph = helper.make_graph(
    nodes,
    "YOWOv2-Nano features.15",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
    [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
    initializers,
)
model = helper.make_model(
    graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
)
args.out.mkdir(parents=True, exist_ok=True)
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, args.out / "block.onnx")
clip.tofile(args.out / "input.f32")
expected.numpy().astype("<f4").tofile(args.out / "pytorch.f32")
