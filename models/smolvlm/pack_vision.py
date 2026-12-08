"""Reorder a verified NSMOL001 archive for contiguous SigLIP hidden-channel reads."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path

DIM = 768
HIDDEN = 3072
BAND = 256
ROW_ARCHIVE_SHA256 = "14c794a7db4084c3a6215b13e3007d10b395b06953d6bd17ab3aa382682232fc"
BAND_ARCHIVE_SHA256 = "b6d1669668bf32d38090b9e89128afb11a5cccbfcea94a0b131a910bfd1061f0"


def write_down(stream, weights):
    """Write little-endian BF16 [out, hidden] as [hidden block, out, lane]."""
    raw = memoryview(weights).cast("B")
    if len(raw) != 2 * DIM * HIDDEN:
        raise ValueError("unexpected SigLIP down-projection shape")
    for first in range(0, HIDDEN, BAND):
        for row in range(DIM):
            start = 2 * (row * HIDDEN + first)
            stream.write(raw[start : start + 2 * BAND])


def convert(source, destination):
    if source.resolve() == destination.resolve():
        raise ValueError("choose a separate destination for the converted archive")
    with source.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != ROW_ARCHIVE_SHA256:
            raise ValueError("expected the pinned NSMOL001 archive")
        src.seek(0)
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            result = Path(tmp) / "model.bin"
            with result.open("wb") as dst:
                dst.write(b"NSMOL002")
                src.seek(8)
                dst.write(src.read(16))
                # Embedding convolution and learned positional grid.
                dst.write(src.read(2 * (DIM + DIM * 3 * 16 * 16 + 1024 * DIM)))
                # Two layer norms, four attention projections, FC1 and FC2 bias.
                prefix = 4 * DIM + 4 * (DIM + DIM * DIM) + HIDDEN * (1 + DIM) + DIM
                for _ in range(12):
                    dst.write(src.read(2 * prefix))
                    write_down(dst, src.read(2 * DIM * HIDDEN))
                shutil.copyfileobj(src, dst, 1024 * 1024)
            with result.open("rb") as check:
                if (
                    hashlib.file_digest(check, "sha256").hexdigest()
                    != BAND_ARCHIVE_SHA256
                ):
                    raise ValueError("converted archive digest mismatch")
            result.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source, args.destination)
