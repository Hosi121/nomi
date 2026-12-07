"""Build a small bank of real activation tiles, filters and exact i32 reference sums."""

import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("chip", choices=["s3", "p4"])
parser.add_argument("extract", type=Path)
parser.add_argument(
    "classifier", type=Path, help="prepare_mobilenet_bench.py output directory"
)
parser.add_argument(
    "detector", type=Path, help="verify_int8.py --bench-photo output directory"
)
parser.add_argument("output", type=Path)
mode = parser.add_mutually_exclusive_group()
mode.add_argument(
    "--sweep",
    action="store_true",
    help="vary shared-zero channels in the 96→576 projection",
)
mode.add_argument(
    "--blocked",
    action="store_true",
    help="pack transformed filters in eight-output blocks",
)
args = parser.parse_args()
chip = args.chip
records = json.loads(
    (
        Path(__file__).resolve().parents[1] / "mobilenetv2_kernel_results.json"
    ).read_text()
)
bank = bytearray()
# 2G has integer entries. Undo its factor of four after both inverse transforms.
G2 = np.array([[2, 0, 0], [1, 1, 1], [1, -1, 1], [0, 0, 2]], dtype=np.int64)


def append_case(index, variant, pixels, weight):
    n, _, _, ci = pixels.shape
    kh, _, _, co = weight.shape
    assert ci % 16 == co % 16 == 0
    # Each row contains one horizontal pair (pointwise) or the entire 4x4 patch.
    if kh == 1:
        pixels = pixels[:, 0, :, :]
        reference = pixels.astype(np.int64) @ weight[0, 0]
        abs_bound = max(
            np.abs((x[:, None] * weight[0, 0]).cumsum(axis=0)).max()
            for x in pixels.reshape(-1, ci)
        )
        transformed = b""
    else:
        reference_rows, bounds = [], []
        for y, x in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            patch = pixels[:, y : y + 3, x : x + 3].astype(np.int64)
            reference_rows.append(np.einsum("nyxc,yxco->no", patch, weight))
            # The direct kernel resets its accumulator at each filter row.
            bounds.append(
                max(
                    np.abs(
                        (sample[ky, :, :, None] * weight[ky])
                        .reshape(-1, co)
                        .cumsum(axis=0)
                    ).max()
                    for sample in patch
                    for ky in range(3)
                )
            )
        reference = np.stack(reference_rows, axis=1)
        abs_bound = np.stack(bounds)
        filt = np.einsum("ay,yxco,bx->aboc", G2, weight, G2)
        assert np.max(np.abs(filt)) <= 1152
        if args.blocked:
            filt = filt.reshape(4, 4, co // 8, 8, ci).swapaxes(-1, -2)
        transformed = filt.astype("<i2").tobytes()
    assert np.max(abs_bound) < 524288, (index, abs_bound)
    blocked = weight.reshape(kh, kh, ci, co // 16, 16).transpose(3, 0, 1, 2, 4)
    bank.extend(struct.pack("<8I", kh, ci, co, n, index, variant, 0, int(args.blocked)))
    for data in (
        pixels.astype("i1").tobytes(),
        blocked.astype("i1").tobytes(),
        transformed,
        reference.astype("<i4").tobytes(),
    ):
        bank.extend(data)
    assert len(bank) % 16 == 0


with tempfile.TemporaryDirectory() as scratch:
    out = Path(scratch)
    for name, pack, inp, ops in [
        (
            "mobilenetv2_224",
            args.classifier / "model.q8",
            args.classifier / "input.i8",
            [3, 40, 65 if chip == "s3" else 64],
        ),
        (
            "yolo11n_320",
            args.detector / f"{chip}.q8",
            args.detector / f"{chip}-input-p4.i8",
            [106, 122],
        ),
    ]:
        if args.blocked and name == "mobilenetv2_224":
            continue
        if args.sweep:
            if name != "mobilenetv2_224":
                continue
            ops = [40]
        row = records["models"][name][chip]
        for source, key in [(pack, "nomi_pack_sha256"), (inp, "photo_input_sha256")]:
            assert hashlib.sha256(source.read_bytes()).hexdigest() == row[key]
        lines = subprocess.check_output(
            [args.extract, pack, inp, out, *map(str, ops)], text=True
        )
        assert (
            hashlib.sha256((out / "output.i8").read_bytes()).hexdigest()
            == row["pattern_output_sha256"][4]
        )
        for line in lines.splitlines():
            index, h, w, ci, co, kh = map(int, line.split())
            activation = np.fromfile(out / f"{index}.x", dtype="i1").reshape(h, w, ci)
            weight = np.fromfile(out / f"{index}.w", dtype="i1").reshape(
                co // 16, kh, kh, ci, 16
            )
            weight = (
                weight.transpose(1, 2, 3, 0, 4).reshape(kh, kh, ci, co).astype(np.int64)
            )
            side = 2 if kh == 1 else 4
            # Sample a regular grid from top-left to bottom-right. For 3x3 include
            # boundary outputs using the original convolution's one-pixel padding.
            if kh == 3:
                activation = np.pad(activation, ((1, 1), (1, 1), (0, 0)))
            ys = np.linspace(0, activation.shape[0] - side, 3, dtype=int)
            xs = np.linspace(0, activation.shape[1] - side, 4, dtype=int)
            pixels = np.stack(
                [activation[y : y + side, x : x + side] for y in ys for x in xs]
            )
            if args.sweep:
                assert ci == 96 and co == 576
                dense = np.where(pixels < 0, -3, 3)
                for zeros in (0, 24, 48, 72, 84, 90, 96):
                    masked = dense.copy()
                    for tile, pair in enumerate(masked):
                        slots = (37 * np.arange(ci) + 11 * tile) % ci
                        pair[..., slots < zeros] = 0
                    append_case(index, zeros, masked, weight)
                continue
            append_case(index, 0, pixels, weight)
            if name.startswith("mobile") and ci == 96:
                append_case(index, 1, np.zeros_like(pixels), weight)
                append_case(index, 2, np.where(pixels < 0, -3, 3), weight)
args.output.write_bytes(bank)
