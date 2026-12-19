"""Export the trained YOWOv2-Nano 3D backbone, stem or individual ShuffleNet blocks."""

import argparse
import hashlib
from pathlib import Path
import runpy

import numpy as np
import onnx
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("upstream", type=Path, help="pinned upstream shufflnetv2.py")
parser.add_argument("checkpoint", type=Path, help="16-frame yowo_v2_nano_ucf24.pth")
parser.add_argument("out", type=Path)
scope = parser.add_mutually_exclusive_group()
scope.add_argument("--first", type=int, choices=[12, 13, 15], default=12)
scope.add_argument("--first-block", action="store_true", help="isolate features[0] after the video stem")
scope.add_argument("--stem", action="store_true", help="export conv1 through maxpool to stem.onnx and clip.f32")
scope.add_argument("--backbone", action="store_true", help="run the upstream forward on a 16-frame clip")
parser.add_argument(
    "--fold-bn", action="store_true",
    help="fold Conv3d and BatchNorm3d in PyTorch to reproduce the original stem or final block",
)
args = parser.parse_args()

for path, digest in [
    (args.upstream, "0213e3abd2c7394196cd9368be209cc90ecda167e26d12098e0071ab7b656320"),
    (args.checkpoint, "d78de29481c5feef22e143350d810efaa4bf097619b672794295df35d6cf4f9c"),
]:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            parser.error(f"unexpected SHA-256 for {path}")

torch.set_num_threads(2)
net = runpy.run_path(str(args.upstream))["ShuffleNetV2"]().eval()
with torch.serialization.safe_globals([argparse.Namespace]):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
prefix = "backbone_3d.backbone."
net.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
# Slicing Sequential constructs a new container. Set eval on that container too.
if args.backbone or args.stem:
    stage = torch.nn.Sequential(net.conv1, net.maxpool).eval() if args.stem else net
    shape = (1, 3, 16, 224, 224)
elif args.first_block:
    stage = net.features[0]
    shape = (1, 24, 8, 56, 56)
else:
    stage = net.features[args.first:].eval()
    shape = (1, 232, 2, 14, 14) if args.first == 12 else (1, 464, 1, 7, 7)
x = ((np.arange(np.prod(shape)) * 37 % 251).astype("<f4") / 250).reshape(shape)
args.out.mkdir(parents=True, exist_ok=True)
dest = args.out / ("stem.onnx" if args.stem else "block.onnx")
with torch.inference_mode():
    tensor = torch.from_numpy(x)
    expected = stage(tensor)
    if args.fold_bn:
        # The ONNX exporter's folding rounds some weights differently.
        # Keep the reference above on the original unfused network.
        for block in list(stage.modules()):
            if isinstance(block, torch.nn.Sequential):
                for i in range(1, len(block)):
                    conv, bn = block[i - 1], block[i]
                    if isinstance(conv, torch.nn.Conv3d) and isinstance(bn, torch.nn.BatchNorm3d):
                        block[i - 1] = torch.nn.utils.fuse_conv_bn_eval(conv, bn)
                        block[i] = torch.nn.Identity()
    torch.onnx.export(
        stage, (tensor,), str(dest), opset_version=13, dynamo=False,
        input_names=["clip" if args.stem else "input"], output_names=["pool" if args.stem else "output"],
    )
model = onnx.shape_inference.infer_shapes(onnx.load(dest), strict_mode=True, data_prop=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, dest)
x.tofile(args.out / ("clip.f32" if args.stem else "input.f32"))
expected.numpy().astype("<f4").tofile(args.out / "pytorch.f32")
