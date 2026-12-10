"""Prepare the pinned INT8 ImageNet classifier and input banks for both ESP-IDF verifiers."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

from PIL import Image

from int8_inputs import input_bytes


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("chip", choices=["p4", "s3"])
parser.add_argument("upstream", type=Path, help="ESP-DL checkout at the revision in espdl_catalog.json")
parser.add_argument("output", type=Path)
parser.add_argument("--binary", type=Path, default=Path("target/release/nomi-host"))
args = parser.parse_args()
catalog = Path(__file__).resolve().parents[1] / "tests/fixtures/espdl_catalog.json"
model_path = f"models/imagenet_cls/models/{args.chip}/imagenet_cls_mobilenetv2_s8_v1.espdl"
record = next(row for row in json.loads(catalog.read_text())["models"] if row["path"] == model_path)
model = args.upstream / model_path
photo = args.upstream / "examples/mobilenetv2_cls/main/cat.jpg"
if hashlib.sha256(model.read_bytes()).hexdigest() != record["model_sha256"]:
    parser.error("unexpected MobileNetV2 model")
if hashlib.sha256(photo.read_bytes()).hexdigest() != "71a56b94233940cfc942457f3413ed248b847db4110eced52768852d87320508":
    parser.error("unexpected cat photograph")

# Both pinned 224x224 NHWC inputs have exponent -6. Use one RGB image and
# compute the channel normalization offline, outside either inference timer.
with Image.open(photo) as image:
    rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR).tobytes()
lut = []
for mean, std in zip((123.675, 116.28, 103.53), (58.395, 57.12, 57.375)):
    channel = []
    for i in range(256):
        scaled = (i - mean) * 64 / std
        quantized = round(scaled) if args.chip == "p4" else math.floor(scaled + 0.5)
        channel.append(max(-128, min(127, quantized)) & 255)
    lut.append(channel)
prepared = bytes(lut[i % 3][value] for i, value in enumerate(rgb))
args.output.mkdir(parents=True, exist_ok=True)
pack = args.output / "model.q8"
subprocess.run([args.binary, "compile-espdl", args.chip, model, pack], check=True)
outputs = []
for pattern in range(5):
    values = prepared if pattern == 4 else input_bytes(pattern, len(prepared))
    src, dest = args.output / "input.i8", args.output / "output.i8"
    src.write_bytes(values)
    subprocess.run([args.binary, "run-quant", pack, src, dest], check=True)
    result = dest.read_bytes()
    if len(result) != record["output_bytes"]:
        raise ValueError("unexpected classifier output length")
    if pattern == 0 and hashlib.sha256(result).hexdigest() != record["output_sha256"]:
        raise ValueError("catalog input differs from the archived ESP-DL reference")
    outputs.append(result)
(args.output / "photo.bin").write_bytes(outputs[4] + prepared)
(args.output / "official.bin").write_bytes(b"".join(outputs) + prepared)
