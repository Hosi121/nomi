"""Pack the pretrained EfficientSAM multimask path and run the independent upstream reference."""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

# Both archives come from yformer/EfficientSAM at d525f622e6f640acf5a0fc37c7ca1f243da5bde0.
CHECKPOINTS = {
    "dff858b19600a46461cbb7de98f796b23a7a888d9f5e34c0b033f7d6eb9e4e6a": (192, b"EFFSAMT1"),
    "339376940b92351ae26dd1162e2305a1cc6f5cde735105e91286251abd9a6b65": (384, b"EFFSAMS1"),
}
# Coordinates in a 160x90 view of the upstream two-dogs example.
EXAMPLE = [[[78, 50, 1], [82, 59, 1]], [[92, 57, 1], [78, 52, 0]], [[85, 35, 2], [115, 86, 3]]]


class Pack:
    def __init__(self, model, file):
        self.params = dict(model.state_dict())
        self.file = file

    def tensor(self, x):
        assert x.dtype == torch.float32
        self.file.write(x.detach().cpu().numpy().astype("<f4", copy=False).tobytes())

    def param(self, name):
        self.tensor(self.params.pop(name))

    def affine(self, name, bias=True):
        if bias:
            self.param(name + ".bias")
        self.param(name + ".weight")

    def norm(self, name):
        self.param(name + ".weight")
        self.param(name + ".bias")

    def encoder(self):
        e = "image_encoder."
        self.affine(e + "patch_embed.proj")
        self.tensor(self.params.pop(e + "pos_embed")[0, 1:])  # pretrained 14x14, drop unused class position
        for i in range(12):
            b = e + f"blocks.{i}."
            self.norm(b + "norm1")
            self.affine(b + "attn.qkv")
            self.affine(b + "attn.proj")
            self.norm(b + "norm2")
            self.affine(b + "mlp.fc1")
            self.affine(b + "mlp.fc2")
        self.affine(e + "neck.0", False)
        self.norm(e + "neck.1")
        self.affine(e + "neck.2", False)
        self.norm(e + "neck.3")

    def attention(self, name):
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"]:
            self.affine(name + "." + proj)

    def mlp(self, name, hidden_layers):
        for i in range(hidden_layers):
            self.affine(name + f".layers.{i}.0")
        self.affine(name + ".fc")

    def decoder(self):
        self.param("prompt_encoder.pe_layer.positional_encoding_gaussian_matrix")
        for token in ["invalid_points", "point_embeddings", "bbox_top_left_embeddings", "bbox_bottom_right_embeddings"]:
            self.param(f"prompt_encoder.{token}.weight")
        d = "mask_decoder."
        self.param(d + "iou_token.weight")
        self.param(d + "mask_tokens.weight")
        for i in range(2):
            b = d + f"transformer.layers.{i}."
            self.attention(b + "self_attn")
            self.norm(b + "norm1")
            self.attention(b + "cross_attn_token_to_image")
            self.norm(b + "norm2")
            self.mlp(b + "mlp", 1)
            self.norm(b + "norm3")
            self.attention(b + "cross_attn_image_to_token")
            self.norm(b + "norm4")
        self.attention(d + "transformer.final_attn_token_to_image")
        self.norm(d + "transformer.norm_final_attn")
        for i in range(2):
            name = d + f"final_output_upscaling_layers.{i}."
            # 2x2 transpose convolution with stride 2 has four disjoint output phases.
            self.tensor(self.params.pop(name + "0.bias").repeat_interleave(4))
            self.tensor(self.params.pop(name + "0.weight").permute(1, 2, 3, 0))
            if i == 0:
                self.norm(name + "1")
        for i in range(1, 4):
            self.mlp(d + f"output_hypernetworks_mlps.{i}", 2)
        self.mlp(d + "iou_prediction_head", 2)
        # Upstream multimask_output=True discards mask zero *after* decoding. Its
        # token participates in attention, but its final hypernetwork cannot affect output.
        assert len(self.params) == 6 and all(x.startswith(d + "output_hypernetworks_mlps.0.") for x in self.params)


def write_model(model, path, magic):
    with path.open("wb") as file:
        file.write(magic + bytes(8))
        pack = Pack(model, file)
        pack.encoder()
        decoder_at = file.tell()
        pack.decoder()
        size = file.tell()
        file.seek(8)
        file.write(struct.pack("<2I", decoder_at, size))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path, help="checkout containing the upstream efficient_sam Python package")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("image", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--side", type=int, default=256, choices=range(64, 1025, 16), metavar="N")
    p.add_argument("--size", nargs=2, type=int, default=[160, 90], metavar=("W", "H"))
    p.add_argument("--queries", help='JSON list of queries, each a list of [x,y,label] triples')
    p.add_argument("--input-only", action="store_true")
    args = p.parse_args()
    with args.checkpoint.open("rb") as checkpoint:
        variant = CHECKPOINTS.get(hashlib.file_digest(checkpoint, "sha256").hexdigest())
    if variant is None:
        p.error("expected the pinned EfficientSAM-Ti or EfficientSAM-S checkpoint")
    width, magic = variant
    pack = args.out / "model.bin"
    if pack.exists():
        with pack.open("rb") as existing:
            if existing.read(8) != magic:
                p.error("this directory contains a different model pack")
    sys.path.insert(0, str(args.upstream.resolve()))
    from efficient_sam.efficient_sam import build_efficient_sam
    torch.set_num_threads(3)
    model = build_efficient_sam(width, width // 64, str(args.checkpoint)).eval()
    side = args.side
    model.image_encoder.img_size = side
    model.image_encoder.image_embedding_size = side // 16
    model.prompt_encoder.input_image_size = (side, side)
    model.prompt_encoder.image_embedding_size = (side // 16,) * 2
    w, h = args.size
    if min(w, h) < 1 or w * h > 1024 * 1024:
        p.error("expected 1 to 1,048,576 source pixels")
    qs = json.loads(args.queries) if args.queries else EXAMPLE
    if not qs or any(not 1 <= len(q) <= 6 for q in qs):
        p.error("expected at least one query with 1 to 6 prompt entries per query")
    for q in qs:
        for x, y, label in q:
            if not (0 <= x < w and 0 <= y < h and label in (0, 1, 2, 3)):
                p.error("invalid prompt coordinate or label")
    bgr = cv2.imread(str(args.image))
    if bgr is None:
        p.error("could not decode image")
    rgb = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.input_only:
        write_model(model, pack, magic)
    with (args.out / "input.bin").open("wb") as file:
        file.write(b"ESAMRGB1" + struct.pack("<4I", w, h, side, len(qs)))
        file.write(rgb.tobytes())
        for q in qs:
            file.write(struct.pack("<I", len(q)))
            for x, y, label in q:
                file.write(struct.pack("<ffi", x, y, label))
    # Use the unmodified numerical operations from upstream. The model's four image/grid
    # dimensions above are the only resolution changes. Decode each query independently.
    pixels = torch.from_numpy(rgb).permute(2, 0, 1)[None] / 255.
    with (args.out / "reference.bin").open("wb") as file:
        for q in qs:
            pts = torch.tensor([[[[x, y] for x, y, _ in q]]], dtype=torch.float32)
            labels = torch.tensor([[[label for _, _, label in q]]])
            masks, scores = model(pixels, pts, labels)
            values = scores[0, 0].numpy().astype("<f4")
            binary = (masks[0, 0].numpy() >= 0).reshape(3, -1)
            file.write(values.tobytes())
            file.write(np.packbits(binary, axis=1, bitorder="little").tobytes())
            print(f"query={q} scores={values.tolist()} foreground={binary.sum(axis=1).tolist()}")


if __name__ == "__main__":
    main()
