"""Encode a FastSAM image, query saved masks, or verify every possible click."""

import argparse
import hashlib
import struct
from pathlib import Path


def checked_side(header):
    if len(header) < 12:
        raise ValueError("incomplete FastSAM header")
    side = struct.unpack_from("<I", header, 8)[0]
    if not 32 <= side <= 640 or side % 32:
        raise ValueError("invalid FastSAM image size")
    return side


def encode(data):
    side = checked_side(data)
    if data[:8] == b"SAMRGB01":
        start = 20
    elif data[:8] == b"SAMRGB02" and len(data) >= 16:
        count = struct.unpack_from("<I", data, 12)[0]
        if not count:
            raise ValueError("empty point list")
        start = 16 + 8 * count
    else:
        raise ValueError("expected a SAMRGB01 or SAMRGB02 input")
    if len(data) != start + 3 * side * side:
        raise ValueError("wrong RGB payload size")
    return b"SAMENC01" + data[8:12] + data[start:]


def inspect_cache(data):
    side = checked_side(data)
    if data[:8] != b"SAMMSK01" or len(data) < 20:
        raise ValueError("expected a FastSAM cache.bin")
    count, key = struct.unpack_from("<II", data, 12)
    start = 20 + 8 * count
    if count > 300 or len(data) < start:
        raise ValueError("wrong FastSAM mask count")
    size = 0
    for x, y, width, height in struct.iter_unpack("<4H", data[20:start]):
        if not width or not height or x + width > side // 8 or y + height > side:
            raise ValueError("invalid FastSAM crop")
        size += width * height
    if len(data) != start + size:
        raise ValueError("wrong FastSAM cache size")
    checksum = 0x811C9DC5
    for part in (data[:16], memoryview(data)[20:]):
        for value in part:
            checksum = (checksum ^ value) * 0x01000193 & 0xFFFFFFFF
    if checksum != key:
        raise ValueError("FastSAM cache checksum mismatch")
    return side, count, key


def decode(data, points):
    side, _, key = inspect_cache(data)
    if not points or any(not 0 <= v < side for point in points for v in point):
        raise ValueError("supply at least one point within the image")
    return struct.pack("<8sIII", b"SAMDEC01", side, len(points), key) + b"".join(
        struct.pack("<II", x, y) for x, y in points
    )


def unpack(data, side, count):
    import numpy as np

    offset = 20 + 8 * count
    for x, y, w, h in struct.iter_unpack("<4H", data[20:offset]):
        src = np.frombuffer(data, np.uint8, count=w * h, offset=offset).reshape(h, w)
        offset += w * h
        mask = np.zeros((side, side), dtype=bool)
        mask[y : y + h, 8 * x : 8 * (x + w)] = np.unpackbits(
            src, axis=1, bitorder="little"
        )
        yield mask


def check_masks(data, reference):
    """Compare complete responses without generating side**4 output bytes."""
    import numpy as np

    side, count, _ = inspect_cache(data)
    # Intern complete masks by their exact bytes. A difference anywhere in
    # a mask changes its identity, including at pixels hidden by other masks.
    ids = {}

    def owners(masks):
        # Zero is a miss. The first proposal covering a point wins.
        selected = np.zeros((side, side), dtype=np.uint16)
        for values in masks:
            mask = np.asarray(values, dtype=bool)
            if mask.shape != selected.shape:
                raise ValueError("mask and cache geometry differ")
            new = (selected == 0) & mask
            if new.any():
                bits = np.packbits(mask).tobytes()
                selected[new] = ids.setdefault(bits, len(ids) + 1)
        return selected

    wrong = owners(unpack(data, side, count)) != owners(reference)
    if wrong.any():
        y, x = np.argwhere(wrong)[0]
        raise ValueError(
            f"{wrong.sum()} differing point responses, first at x={x} y={y}"
        )
    return side * side, count


def verify(cache, rgb_request, checkpoint):
    import numpy as np
    import torch
    from prepare import CHECKPOINT_SHA256, reference_masks
    from ultralytics import FastSAM

    side, _, _ = inspect_cache(cache)
    image = encode(rgb_request)
    if checked_side(image) != side:
        raise ValueError("RGB and cache geometry differ")
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("expected the official FastSAM-s.pt v8.3.0 checkpoint")
    torch.set_num_threads(2)
    model = FastSAM(str(checkpoint)).model.cpu().float().eval()
    rgb = np.frombuffer(image, np.uint8, offset=12).reshape(side, side, 3).copy()
    clicks, masks = check_masks(cache, reference_masks(model, rgb))
    print(f"side={side} masks={masks} clicks={clicks} differing_responses=0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    enc = commands.add_parser("encode", help="remove all points from an RGB request")
    enc.add_argument("rgb", type=Path)
    enc.add_argument("output", type=Path)
    dec = commands.add_parser(
        "decode", help="bind new points to a saved prediction cache"
    )
    dec.add_argument("cache", type=Path)
    dec.add_argument("output", type=Path)
    dec.add_argument(
        "--point", nargs=2, type=int, metavar=("X", "Y"), action="append", required=True
    )
    check = commands.add_parser(
        "verify", help="check all clicks against the PyTorch checkpoint"
    )
    check.add_argument("cache", type=Path)
    check.add_argument("rgb", type=Path, help="original SAMRGB01 or SAMRGB02 input")
    check.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "verify":
            verify(args.cache.read_bytes(), args.rgb.read_bytes(), args.checkpoint)
            return
        if args.mode == "encode":
            data = encode(args.rgb.read_bytes())
        else:
            if args.cache.resolve() == args.output.resolve():
                raise ValueError("the point request and cache need separate files")
            data = decode(args.cache.read_bytes(), args.point)
        args.output.write_bytes(data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
