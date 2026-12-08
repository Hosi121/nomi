"""Losslessly compact a SmolVLM archive, including its BF16 language-model weights."""

import argparse
import hashlib
import struct
import tempfile
from pathlib import Path

import numpy as np
from pack_vision import BAND_ARCHIVE_SHA256, ROW_ARCHIVE_SHA256

COMPACT_SHA256 = {
    ROW_ARCHIVE_SHA256: "bde860dbe6e757650fa93208c6b664c152d30a4460dda99219c19adcefe4e563",
    BAND_ARCHIVE_SHA256: "5726b88ea7df92a3205eb15b4fcacd4c2c20d1342886a1be76290f0ecb644382",
}

MAGIC = b"NOMIBF01"
BLOCK = 64
PAGE = 16384


def encode(data):
    # The lower byte of each word stays intact. A nibble records sign and
    # distance from the block's minimum absolute high byte. Wide blocks stay raw.
    words = np.frombuffer(data.ljust(PAGE, b"\0"), dtype="<u2").reshape(-1, BLOCK)
    high = words >> 8
    magnitude = high & 127
    base = np.minimum(magnitude.min(axis=1), 120)
    delta = magnitude - base[:, None]
    fits = delta.max(axis=1) < 8
    nibbles = ((high >> 4) & 8) | delta
    pairs = nibbles[:, ::2] | (nibbles[:, 1::2] << 4)
    packed = np.concatenate((words & 255, pairs), axis=1).astype("u1")
    headers = np.where(fits, base, 255).astype("u1")
    return b"".join(
        [
            headers.tobytes(),
            *(
                packed[i].tobytes() if use else words[i].tobytes()
                for i, use in enumerate(fits)
            ),
        ]
    )


def compact(source, destination):
    if source.resolve() == destination.resolve():
        raise ValueError("choose a separate destination for the packed archive")
    with source.open("rb") as src:
        expected = hashlib.file_digest(src, "sha256").hexdigest()
        if expected not in (BAND_ARCHIVE_SHA256, ROW_ARCHIVE_SHA256):
            raise ValueError("expected a verified SmolVLM archive")
        length = src.seek(0, 2)
        src.seek(0)
        pages = (length + PAGE - 1) // PAGE
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            temp = Path(tmp) / "model.bin"
            with temp.open("wb") as out:
                out.write(struct.pack("<8sQ", MAGIC, length))
                offsets = [0]
                out.seek(4 * (pages + 1), 1)
                while chunk := src.read(PAGE):
                    page = encode(chunk)
                    out.write(page)
                    offsets.append(offsets[-1] + len(page))
                out.seek(16)
                out.write(np.asarray(offsets, dtype="<u4").tobytes())
            with temp.open("rb") as check:
                if (
                    hashlib.file_digest(check, "sha256").hexdigest()
                    != COMPACT_SHA256[expected]
                ):
                    raise ValueError("packed archive digest mismatch")
            temp.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    compact(args.source, args.destination)
