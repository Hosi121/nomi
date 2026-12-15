"""Export the official FastSAM-s network and prepare a PyTorch point-mask reference."""

import argparse
import hashlib
import struct
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from ultralytics import FastSAM
from ultralytics.nn.modules import SPPF, Bottleneck, C2f, Concat, Conv
from ultralytics.utils import ops

CHECKPOINT_SHA256 = "c9f78716a81c7aff0d608ccc73e1b82ab3aaad86005049f6a92106a0be6d0844"
# In each record: opcode, input A, input B, and five opcode-specific arguments.
CONV, ADD, CAT, HALF, POOL, NEAREST, SHUFFLE = range(1, 8)


class Graph:
    def __init__(self, native=None):
        self.native = native
        self.ops = []
        self.weights = bytearray()

    def op(self, code, a, b=0, *args):
        fields = [code, a, b, *args]
        self.ops.append(struct.pack("<8I", *fields, *([0] * (8 - len(fields)))))
        return len(self.ops)  # tensor zero is RGB normalized to planar float32

    def weights_and_conv(self, a, weight, bias, stride, silu, source=None):
        count, _, k, kw = weight.shape
        assert k == kw and k in (1, 3)
        offset = len(self.weights)
        self.weights.extend(bias.detach().numpy().astype("<f4").tobytes())
        fused = weight.detach().numpy().astype("<f4", copy=False)
        storage = 0
        payload = fused
        if self.native is not None:
            if source is None:
                half = fused.astype("<f2")
                if np.array_equal(half.astype("<f4").view("<u4"), fused.view("<u4")):
                    storage, payload = 1, half
            else:
                half, scale = source
                scale4d = scale[:, None, None, None]
                restored = half.astype("<f4") * scale4d
                # Diagonal GEMM can produce +0 when multiplication produces -0.
                # Choose the half-word's sign once, keeping the device loop branch-free.
                flip = (
                    (restored == 0)
                    & (fused == 0)
                    & (np.signbit(restored) != np.signbit(fused))
                )
                half.view("<u2")[flip] ^= 0x8000
                restored = half.astype("<f4") * scale4d
                if np.array_equal(restored.view("<u4"), fused.view("<u4")):
                    self.weights.extend(scale.tobytes())
                    storage, payload = 2, half
        self.weights.extend(payload.tobytes())
        return self.op(CONV, a, storage, count, k, stride, silu, offset)

    def concat(self, inputs):
        a, *rest = inputs
        for b in rest:
            a = self.op(CAT, a, b)
        return a

    def layer(self, layer, a):
        if isinstance(layer, (Conv, nn.Conv2d)):
            silu = isinstance(layer, Conv)
            if silu:
                assert isinstance(layer.act, nn.SiLU) and not hasattr(layer, "bn")
            conv = layer.conv if silu else layer
            assert conv.groups == 1 and conv.dilation == (1, 1)
            assert conv.padding == (conv.kernel_size[0] // 2,) * 2
            assert conv.stride[0] == conv.stride[1] and conv.bias is not None
            return self.weights_and_conv(
                a,
                conv.weight,
                conv.bias,
                conv.stride[0],
                silu,
                self.native.get(id(layer)) if self.native is not None else None,
            )
        if isinstance(layer, nn.ConvTranspose2d):
            # With no overlap each 2x2 output tile is four independent 1x1 filters.
            assert layer.kernel_size == layer.stride == (2, 2)
            assert layer.padding == layer.output_padding == (0, 0)
            assert layer.groups == 1 and layer.dilation == (1, 1)
            weight = layer.weight.permute(1, 2, 3, 0).reshape(
                -1, layer.in_channels, 1, 1
            )
            z = self.weights_and_conv(
                a, weight, layer.bias.repeat_interleave(4), 1, False
            )
            return self.op(SHUFFLE, z)
        if isinstance(layer, nn.Sequential):
            for submodule in layer:
                a = self.layer(submodule, a)
            return a
        if isinstance(layer, C2f):
            z = self.layer(layer.cv1, a)
            branches = [self.op(HALF, z, 0, i) for i in (0, 1)]
            for block in layer.m:
                branches.append(self.layer(block, branches[-1]))
            return self.layer(layer.cv2, self.concat(branches))
        if isinstance(layer, Bottleneck):
            b = self.layer(layer.cv2, self.layer(layer.cv1, a))
            return self.op(ADD, a, b) if layer.add else b
        if isinstance(layer, SPPF):
            assert (
                layer.m.kernel_size == 5
                and layer.m.stride == 1
                and layer.m.padding == 2
            )
            branches = [self.layer(layer.cv1, a)]
            for _ in range(3):
                branches.append(self.op(POOL, branches[-1]))
            return self.layer(layer.cv2, self.concat(branches))
        if isinstance(layer, nn.Upsample):
            assert layer.mode == "nearest" and layer.scale_factor == 2
            return self.op(NEAREST, a)
        if isinstance(layer, Concat):
            assert layer.d == 1
            return self.concat(a)
        raise ValueError(f"unsupported FastSAM layer {layer}")

    def pack(self, net, side, output):
        a = 0
        features = []
        for layer in net.model[:-1]:
            inputs = (
                a if layer.f == -1 else [a if i == -1 else features[i] for i in layer.f]
            )
            a = self.layer(layer, inputs)
            features.append(a)
        head = net.model[-1]
        assert head.reg_max == 16 and head.nc == 1 and head.nm == 32
        assert head.stride.tolist() == [8.0, 16.0, 32.0]
        # DFL's fixed 0..15 expectation is calculated by the Rust postprocessor.
        assert torch.equal(head.dfl.conv.weight.flatten(), torch.arange(16))
        pyramid = [features[i] for i in head.f]
        a = pyramid[0]
        for layer in [
            head.proto.cv1,
            head.proto.upsample,
            head.proto.cv2,
            head.proto.cv3,
        ]:
            a = self.layer(layer, a)
        outputs = [a]
        for i, feature in enumerate(pyramid):
            for layers in [head.cv2, head.cv3, head.cv4]:
                outputs.append(self.layer(layers[i], feature))

        with output.open("wb") as file:
            file.write(b"NOMISAM1" if self.native is None else b"NOMISAM2")
            file.write(struct.pack("<12I", side, len(self.ops), *outputs))
            file.writelines(self.ops)
            file.write(self.weights)


@torch.inference_mode()
def reference_masks(net, rgb):
    """All proposals in the same priority order as a single point request."""
    pred, (_, _, proto) = net(torch.from_numpy(rgb).permute(2, 0, 1)[None] / 255.0)
    detections = ops.non_max_suppression(pred, 0.25, 0.7, nc=1)[0]
    if not len(detections):
        return []
    return ops.process_mask(
        proto[0], detections[:, 6:], detections[:, :4], rgb.shape[:2], upsample=True
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--side", type=int, choices=range(32, 641, 32), default=64)
    parser.add_argument(
        "--point",
        type=int,
        nargs=2,
        action="append",
        metavar=("X", "Y"),
        help="one independent foreground prompt; repeat for multiple masks",
    )
    parser.add_argument(
        "--input-only",
        action="store_true",
        help="write just the input and reference for an existing, resolution-independent pack",
    )
    parser.add_argument(
        "--storage",
        choices=("fp32", "checkpoint"),
        default="checkpoint",
        help="checkpoint stores exactly reconstructible filters in binary16",
    )
    args = parser.parse_args()
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        parser.error("checkpoint must be the official FastSAM-s.pt v8.3.0 release")
    points = args.point or [[12, 34]]
    if not all(0 <= coord < args.side for point in points for coord in point):
        parser.error("point coordinates must be in the resized RGB image")
    torch.set_num_threads(2)
    net = FastSAM(str(args.checkpoint)).model.cpu().float().eval()
    bgr = cv2.imread(str(args.image))
    if bgr is None:
        parser.error("could not decode image")
    rgb = cv2.resize(bgr, (args.side, args.side), interpolation=cv2.INTER_AREA)[
        :, :, ::-1
    ].copy()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "input.bin").open("wb") as file:
        if len(points) == 1:
            file.write(b"SAMRGB01" + struct.pack("<I", args.side))
        else:
            file.write(b"SAMRGB02" + struct.pack("<2I", args.side, len(points)))
        for point in points:
            file.write(struct.pack("<2I", *point))
        file.write(rgb.tobytes())
    masks = reference_masks(net, rgb)
    empty = np.zeros((args.side, args.side), np.uint8)
    with (args.output / "reference.bin").open("wb") as file:
        for x, y in points:
            matches = [mask for mask in masks if mask[y, x]]
            selected = matches[0].numpy().astype(np.uint8) if matches else empty
            file.write(selected.tobytes())
            print(
                f"point=({x},{y}) matches={len(matches)} foreground={int(selected.sum())} "
                f"mask_sha256={hashlib.sha256(selected.tobytes()).hexdigest()}"
            )
    if not args.input_only:
        native = None
        if args.storage == "checkpoint":
            native = {}
            for layer in net.modules():
                if isinstance(layer, Conv) and hasattr(layer, "bn"):
                    bn = layer.bn
                    scale = bn.weight / torch.sqrt(bn.eps + bn.running_var)
                    native[id(layer)] = (
                        layer.conv.weight.detach().numpy().astype("<f2"),
                        scale.detach().numpy().astype("<f4", copy=False),
                    )
        Graph(native).pack(
            net.fuse(verbose=False), args.side, args.output / "model.bin"
        )
    print(f"side={args.side} proposals_after_nms={len(masks)}")


if __name__ == "__main__":
    main()
