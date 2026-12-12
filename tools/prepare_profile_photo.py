"""Create one reproducible NHWC INT8 or INT16 input for verify_profile.py run --input.

The recipes refer to the models in tests/fixtures/espdl_catalog.json. They
provide identical input bytes to both runtimes. The timings exclude decoding
and resizing, and do not test equivalence to an on-device JPEG decoder.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

from verify_espdl_catalog import CATALOG


def example(path, upstream, bus):
    """Example asset and optional Pillow crop for a pinned catalog path."""
    family = path.parts[1]
    if family in ("coco_pose", "coco_seg", "coco_detect", "ltdetrv2", "yolo26", "pp_ocr_v6"):
        if not bus:
            raise ValueError(f"--bus is required for {path.name}")
        return bus, (630, 432, 749, 456) if "_rec_" in path.stem else None
    examples = upstream / "examples"
    if family == "imagenet_cls":
        return examples / "mobilenetv2_cls/main/cat.jpg", None
    if family == "hand_gesture_recognition":
        return examples / "hand_gesture_recognition/gestures/gesture.jpg", (74, 282, 211, 419)
    if family == "person_reid":
        return examples / "person_reid/persons/hrx1.jpg", None
    if family == "human_face_recognition" or "_mnp_" in path.stem:
        return examples / "human_face_recognition/faces/bill1.jpg", (65, 20, 245, 200)
    return examples / family / "main" / (family.removesuffix("_detect") + ".jpg"), None


def recipe(model):
    """Use the pinned export's input exponent and the example's RGB convention."""
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    path = next(
        (Path(row["path"]) for row in json.loads(CATALOG.read_text())["models"] if row["model_sha256"] == digest),
        None,
    )
    if path is None:
        raise ValueError("unknown model SHA-256, supply a raw input to verify_profile.py instead")
    chip, family, name = path.parent.name, path.parts[1], path.stem
    if family == "imagenet_cls":
        return chip, "imagenet", 224, -6
    if family == "hand_gesture_recognition":
        return chip, "imagenet", 128, -5
    if family == "person_reid":
        return chip, "imagenet", (96, 192), -5
    if family == "ltdetrv2":
        return chip, "imagenet", int(name.split("_")[-1]), -5
    if family == "human_face_recognition":
        return chip, "face", 112, -6
    if name == "human_face_detect_msr_s8_v1":
        return chip, "bgr", (160, 120), 1
    if name == "human_face_detect_mnp_s8_v1":
        return chip, "bgr", 48, 1
    if family == "pp_ocr_v6":
        if "_det_" in name:
            return chip, "text-detect", 736, -5
        wide = "_s16" in name
        return chip, "text16" if wide else "text8", (640 if "_w640" in name else 320, 48), -14 if wide else -7
    if family == "pedestrian_detect":
        return chip, "rgb", 224, 1
    if name.startswith("espdet_pico_"):
        side = int(name.split("_")[2])
        exponent = -7 if family == "cat_detect" and side == 416 and chip == "p4" else -6
        return chip, "letterbox", side, exponent
    if family in {"coco_detect", "coco_pose", "coco_seg", "yolo26"}:
        side = 320 if "_320_" in name else 512 if "_512_" in name else 640
        exponent = -7 if (family == "coco_pose" and (chip == "s3" or name.endswith("_v2"))) else -6
        return chip, "letterbox", side, exponent
    raise ValueError(f"no photo recipe for {path.name}, supply a raw input to verify_profile.py instead")


def prepare(image, chip, mode, side, exponent):
    import numpy as np
    from PIL import Image

    rgb = image.convert("RGB")
    width, height = side if isinstance(side, tuple) else (side, side)
    bilinear = Image.Resampling.BILINEAR
    if mode == "letterbox":
        from letterbox import letterbox

        chw, _ = letterbox(np.asarray(rgb), side)
        scaled = chw[0].transpose(1, 2, 0) * 2**-exponent
    elif mode in ("text8", "text16"):
        # A cropped line is left-aligned. Pad after normalization.
        used = min(width, math.ceil(rgb.width * height / rgb.height))
        pixels = np.asarray(rgb.resize((used, height), bilinear), dtype=np.float64)
        scaled = np.zeros((height, width, 3))
        scaled[:, :used] = (pixels[:, :, ::-1] / 127.5 - 1) * 2**-exponent
    else:
        if mode == "text-detect":
            scale = min(width / rgb.width, height / rgb.height)
            used = tuple(max(1, int(d * scale + 0.5)) for d in rgb.size)
            values = np.full((height, width, 3), 127.0)
            values[: used[1], : used[0]] = np.asarray(rgb.resize(used, bilinear))[:, :, ::-1]
        else:
            values = np.asarray(rgb.resize((width, height), bilinear), dtype=np.float64)
        if mode in ("imagenet", "text-detect"):
            values = (values - (123.675, 116.28, 103.53)) / (58.395, 57.12, 57.375)
        elif mode == "bgr":
            values = values[:, :, ::-1]
        elif mode == "face":
            values = values[:, :, ::-1] / 127.5 - 1
        scaled = values * 2**-exponent
    rounded = np.rint(scaled) if chip == "p4" else np.floor(scaled + 0.5)
    if mode == "text16":
        return rounded.clip(-32768, 32767).astype("<i2").tobytes()
    return rounded.clip(-128, 127).astype(np.int8).tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("photo", type=Path, help="RGB photograph or pre-cropped region")
    parser.add_argument("output", type=Path, help="new raw .i8 or .i16 file")
    parser.add_argument(
        "--crop",
        nargs=4,
        type=int,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="optional region, right and bottom are exclusive",
    )
    args = parser.parse_args()
    try:
        from PIL import Image

        spec = recipe(args.model)
        with Image.open(args.photo) as image:
            if args.crop:
                x, y, right, bottom = args.crop
                if not (0 <= x < right <= image.width and 0 <= y < bottom <= image.height):
                    raise ValueError("crop must be a nonempty region inside the photograph")
            data = prepare(image.crop(args.crop) if args.crop else image, *spec)
        with args.output.open("xb") as out:
            out.write(data)
        print(f"{spec[0]} {spec[1]} {len(data)} B {hashlib.sha256(data).hexdigest()}  {args.output}")
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
