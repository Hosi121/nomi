"""Prepare the FP32 model, RGB input and independent Transformers reference."""

import argparse
import hashlib
import os
import pathlib
import struct
import tempfile
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from transformers import DepthAnythingForDepthEstimation

REPO = "depth-anything/Depth-Anything-V2-Small-hf"
REV = "5426e4f0f36572d16453bbda7a8389317b1bef99"
PACK_SHA256 = "fb3da3c4fcf49940a0e86a740a991556b91075421078453c39516183f54eaa9c"
CHECKSUMS = {
    "model.safetensors": "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
    "config.json": "c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75",
}


def digest(path):
    with open(path, "rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def checkpoint(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, sha in CHECKSUMS.items():
        path = directory / name
        if path.is_file() and digest(path) == sha:
            continue
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            tmp = pathlib.Path(temp) / name
            urllib.request.urlretrieve(
                f"https://huggingface.co/{REPO}/resolve/{REV}/{name}", tmp
            )
            if digest(tmp) != sha:
                raise ValueError(f"checkpoint checksum mismatch for {name}")
            os.replace(tmp, path)


def convert(path, checkpoint_path):
    with safe_open(checkpoint_path, framework="np") as state, path.open("wb") as output:
        output.write(b"NDPTH001")

        def tensor(name):
            state.get_tensor(name).astype("<f4", copy=False).tofile(output)

        def affine(name, bias=True):
            if bias:
                tensor(name + ".bias")
            tensor(name + ".weight")

        affine("backbone.embeddings.patch_embeddings.projection")
        tensor("backbone.embeddings.cls_token")
        tensor("backbone.embeddings.position_embeddings")
        affine("backbone.layernorm")
        for i in range(12):
            prefix = f"backbone.encoder.layer.{i}."
            affine(prefix + "norm1")
            for name in ("query", "key", "value"):
                affine(prefix + "attention.attention." + name)
            affine(prefix + "attention.output.dense")
            tensor(prefix + "layer_scale1.lambda1")
            affine(prefix + "norm2")
            affine(prefix + "mlp.fc1")
            affine(prefix + "mlp.fc2")
            tensor(prefix + "layer_scale2.lambda1")

        for i, factor in enumerate((4, 2, 1, 0.5)):
            prefix = f"neck.reassemble_stage.layers.{i}."
            affine(prefix + "projection")
            if factor > 1:
                # stride == kernel with no overlap. Each (out, dy, dx) is one
                # affine projection, followed by a spatial permutation on-chip.
                bias = state.get_tensor(prefix + "resize.bias")
                np.repeat(bias, factor * factor).astype("<f4").tofile(output)
                weight = state.get_tensor(prefix + "resize.weight")
                weight.transpose(1, 2, 3, 0).astype("<f4", copy=False).tofile(output)
            elif factor < 1:
                affine(prefix + "resize")
            affine(f"neck.convs.{i}", bias=False)

        for i in range(4):
            prefix = f"neck.fusion_stage.layers.{i}."
            for unit in [2] if i == 0 else [1, 2]:
                for conv in (1, 2):
                    affine(prefix + f"residual_layer{unit}.convolution{conv}")
            affine(prefix + "projection")
        for conv in (1, 2, 3):
            affine(f"head.conv{conv}")


def reference(out, checkpoint_dir, image_path, source_size, net_size):
    if image_path:
        image = Image.open(image_path).convert("RGB")
    else:
        from skimage.data import astronaut

        image = Image.fromarray(astronaut())
    rgb = np.array(image.resize(source_size, Image.Resampling.LANCZOS))
    with (out / "input.bin").open("wb") as dst:
        dst.write(struct.pack("<8s4I", b"NDRGB001", *source_size, *net_size))
        dst.write(rgb.tobytes())
    model = DepthAnythingForDepthEstimation.from_pretrained(checkpoint_dir).eval()
    source = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255
    x = F.interpolate(source, size=net_size[::-1], mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    with torch.inference_mode():
        pred = model(pixel_values=(x - mean) / std).predicted_depth
        depth = F.interpolate(
            pred[:, None], size=source_size[::-1], mode="bicubic", align_corners=False
        )
    np.asarray(depth[0, 0], dtype="<f4").tofile(out / "reference.bin")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dir", type=pathlib.Path, default=pathlib.Path("target/depth")
    )
    parser.add_argument(
        "--image",
        type=pathlib.Path,
        help="defaults to the scikit-image astronaut photograph",
    )
    parser.add_argument(
        "--source-size", nargs=2, type=int, default=(63, 42), metavar=("W", "H")
    )
    parser.add_argument(
        "--net-size", nargs=2, type=int, default=(42, 28), metavar=("W", "H")
    )
    parser.add_argument(
        "--model-dir",
        type=pathlib.Path,
        help="share the verified checkpoint and model.bin with fixtures in another directory",
    )
    args = parser.parse_args()
    w, h = args.net_size
    if any(x < 14 or x > 140 or x % 14 for x in (w, h)) or (w // 14) * (h // 14) > 70:
        parser.error(
            "network dimensions must be multiples of 14 up to 140, with at most 70 patches"
        )
    if min(args.source_size) <= 0 or max(args.source_size) > 512:
        parser.error("source dimensions must be in 1..512")
    args.dir.mkdir(parents=True, exist_ok=True)
    model_dir = (args.model_dir or args.dir).resolve()
    checkpoint_dir = model_dir / "hf"
    checkpoint(checkpoint_dir)
    pack = model_dir / "model.bin"
    if not pack.exists() or digest(pack) != PACK_SHA256:
        with tempfile.TemporaryDirectory(dir=model_dir) as temp:
            tmp = pathlib.Path(temp) / "model.bin"
            convert(tmp, checkpoint_dir / "model.safetensors")
            if digest(tmp) != PACK_SHA256:
                raise ValueError("converted FP32 pack checksum mismatch")
            os.replace(tmp, pack)
    link = args.dir / "model.bin"
    if args.dir.resolve() != model_dir:
        if not link.exists():
            link.symlink_to(os.path.relpath(pack, args.dir))
        elif not link.samefile(pack):
            parser.error(f"{link} already exists and points to another model")
    torch.set_num_threads(2)
    reference(
        args.dir,
        checkpoint_dir,
        args.image,
        tuple(args.source_size),
        tuple(args.net_size),
    )
    print(f"{REPO}@{REV}  {args.dir / 'model.bin'}  {digest(args.dir / 'model.bin')}")


if __name__ == "__main__":
    main()
