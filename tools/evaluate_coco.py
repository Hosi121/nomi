"""Evaluate the Rust YOLO CLI and an independent FP32 ONNX pipeline on COCO val2017.

Both use bilinear letterboxing, threshold 0.25, class-agnostic IoU 0.7 and top 10.
Requires numpy, Pillow, onnxruntime and pycocotools. Inputs are official COCO files.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

import numpy as np
import onnxruntime as ort
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def letterbox(rgb, side):
    h, w = rgb.shape[:2]
    long = max(h, w)
    nw, nh = [max(1, (d * side + long // 2) // long) for d in (w, h)]
    left, top = (side - nw) // 2, (side - nh) // 2

    def grid(src, dst):
        pos = ((np.arange(dst, dtype=np.float32) + .5) * np.float32(src / dst) - .5).clip(0, src - 1)
        low = pos.astype(int)
        return low, (low + 1).clip(max=src - 1), (pos - low).astype(np.float32)

    y0, y1, dy = grid(h, nh)
    x0, x1, dx = grid(w, nw)
    dx = dx[None, :, None]
    dy = dy[:, None, None]
    upper = rgb[y0[:, None], x0] * (1 - dx) + rgb[y0[:, None], x1] * dx
    lower = rgb[y1[:, None], x0] * (1 - dx) + rgb[y1[:, None], x1] * dx
    canvas = np.full((side, side, 3), 114, np.float32)
    canvas[top:top + nh, left:left + nw] = upper * (1 - dy) + lower * dy
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None] / 255), (w, h, nw, nh, left, top)


def reference_detections(heads, transform):
    w, h, nw, nh, left, top = transform
    boxes, categories, scores = [], [], []
    for stride, reg, conf in zip((8, 16, 32), heads[::2], heads[1::2]):
        conf = conf[0]
        best = conf.argmax(axis=0)
        logits = conf.max(axis=0)
        ys, xs = np.nonzero(logits > np.log(.25 / .75))
        if not len(xs):
            continue
        dist = reg[0].reshape(4, 16, *best.shape)[:, :, ys, xs]
        p = np.exp(dist - dist.max(1, keepdims=True))
        l, t, r, b = (p * np.arange(16, dtype=np.float32)[None, :, None]).sum(1) / p.sum(1)
        cx, cy = xs.astype(np.float32) + .5, ys.astype(np.float32) + .5
        xyxy = np.stack(((cx-l)*stride, (cy-t)*stride, (cx+r)*stride, (cy+b)*stride), axis=1)
        xyxy[:, ::2] = (xyxy[:, ::2] - left) * np.float32(w / nw)
        xyxy[:, 1::2] = (xyxy[:, 1::2] - top) * np.float32(h / nh)
        boxes.extend(xyxy.astype(np.int32))
        categories.extend(best[ys, xs])
        scores.extend(1 / (1 + np.exp(-logits[ys, xs])))
    if not boxes:
        return []
    boxes = np.array(boxes)
    area = np.prod((boxes[:, 2:] - boxes[:, :2] + 1).clip(min=0), axis=1)
    order = np.argsort(-np.array(scores), kind="stable")
    out = []
    while len(order) and len(out) < 10:
        i, other = order[0], order[1:]
        b = boxes[i].clip(min=0, max=[w-1,h-1,w-1,h-1])
        out.append((int(categories[i]), float(scores[i]), *b.tolist()))
        size = (np.minimum(boxes[i, 2:],boxes[other, 2:]) - np.maximum(boxes[i, :2],boxes[other, :2]) + 1).clip(min=0)
        inter = size.prod(axis=1)
        order = other[inter / (area[i] + area[other] - inter) <= .7]
    return out


def coco_rows(rows, cats, image):
    return [{"image_id": image, "category_id": cats[c], "score": score,
             "bbox": [x1, y1, x2-x1+1, y2-y1+1]} for c, score, x1, y1, x2, y2 in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("onnx", "pack", "annotations", "images", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--binary", default=Path("target/release/nomi-host"), type=Path)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    coco = COCO(str(args.annotations))
    ids = sorted(coco.getImgIds())[:args.limit]
    cats = sorted(coco.getCatIds())
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.onnx), options, providers=["CPUExecutionProvider"])
    (image,) = session.get_inputs()
    _, channels, height, side = image.shape
    if channels != 3 or height != side or side <= 0 or side % 32:
        raise ValueError(f"expected square RGB input, got {image.shape}")
    signature = {}
    for path in (args.onnx, args.pack, args.binary, args.annotations, Path(__file__)):
        with path.open("rb") as f:
            signature[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    header = args.output / "signature.json"
    cache = args.output / "detections.jsonl"
    if header.exists() and json.loads(header.read_text()) != signature:
        raise SystemExit("Inputs or executable changed; use a fresh output directory.")
    header.write_text(json.dumps(signature, indent=2))
    saved = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            item = json.loads(line)
            saved[item["image"]] = item
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(args.images) as images, cache.open("a") as f:
        raw = Path(tmp) / "image.rgb"
        for index, image_id in enumerate(ids):
            if image_id in saved:
                continue
            info = coco.imgs[image_id]
            rgb = np.asarray(Image.open(io.BytesIO(images.read("val2017/" + info["file_name"]))).convert("RGB"))
            h, w = rgb.shape[:2]
            tensor, transform = letterbox(rgb, side)
            ref = reference_detections(session.run(None, {image.name:tensor}), transform)
            rgb.tofile(raw)
            proc = subprocess.run([args.binary, "detect", args.pack, str(w), str(h), raw], check=True, capture_output=True, text=True)
            rows = [(int(c),float(s),*map(int,b)) for c,s,*b in (line.split() for line in proc.stdout.splitlines())]
            item = {"image":image_id, "nomi":coco_rows(rows,cats,image_id), "onnx":coco_rows(ref,cats,image_id)}
            print(json.dumps(item), file=f, flush=True)
            saved[image_id] = item
            if (index+1) % 100 == 0:
                print(f"{index+1}/{len(ids)}", flush=True)
    for name in ("nomi", "onnx"):
        detections = [r for i in ids for r in saved[i][name]]
        if not detections:
            print(f"{name}: no detections")
            continue
        print(name, flush=True)
        evaluator = COCOeval(coco, coco.loadRes(detections), "bbox")
        evaluator.params.imgIds = ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        (args.output / (name + "-stats.json")).write_text(json.dumps(evaluator.stats.tolist()))


if __name__ == "__main__":
    main()
