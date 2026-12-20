"""Repack binary16 Whisper weights with six-bit intervals and ten-bit offsets."""

import argparse
import struct
from pathlib import Path

import numpy as np

D = 384
TILE = 128
TABLE = b"decoder.token_embedding.intervals"
EMBED = b"decoder.token_embedding.weight"
ENTRY = struct.Struct("<64sII")


def archive(data, magic):
    if len(data) < 12:
        raise ValueError("missing archive header")
    version, n = struct.unpack_from("<8sI", data)
    if version != magic or not 0 < n <= 512:
        raise ValueError("unexpected archive")
    at = 12 + n * ENTRY.size
    if at > len(data):
        raise ValueError("truncated directory")
    records = {}
    for label, start, size in ENTRY.iter_unpack(data[12:at]):
        name = label.split(b"\0")[0]
        if not name or len(name) >= 64 or name in records or start != at:
            raise ValueError("invalid directory")
        at += size
        records[name] = memoryview(data)[start:at]
    if at != len(data) or EMBED not in records:
        raise ValueError("incomplete archive")
    return records


def original(data):
    n, tail = divmod(len(data), 2 * D)
    if tail or not n:
        raise ValueError("invalid embedding")
    hi, lo = np.split(np.frombuffer(data, "u1"), 2)
    bits = lo.astype("<u2").reshape(n, D)
    for start in range(0, n, TILE):
        part = hi[start * D : (start + TILE) * D].reshape(D, -1)
        bits[start : start + TILE] |= part.T.astype("<u2") << 8
    return bits


def intervals(bits):
    # Partition the absolute binary16 encodings into 32 contiguous
    # intervals. With a ten-bit remainder no interval can exceed 1024
    # codes. Minimize the total width of the enclosing real intervals.
    mag = bits & 0x7FFF
    if mag.max() >= 0x4000:
        raise ValueError("requires all magnitudes below two")
    grid = 32
    count = np.bincount(mag.ravel() // grid, minlength=32)
    n = len(count)
    prefix = np.r_[0, np.cumsum(count)]
    x = (np.arange(n + 1, dtype="<u2") * grid).view("<f2").astype(np.float64)
    total = np.full((33, n + 1), np.inf)
    total[0, 0] = 0.0
    best = np.zeros((33, n + 1), np.int32)
    for k in range(1, 33):
        for end in range(k, min(n, k * 1024 // grid) + 1):
            start = max(k - 1, end - 1024 // grid)
            left = slice(start, end)
            cost = total[k - 1, left] + (prefix[end] - prefix[left]) * (
                x[end] - x[left]
            )
            j = cost.argmin()
            total[k, end] = cost[j]
            best[k, end] = j + start
    edges = [n]
    for k in range(32, 0, -1):
        edges.append(best[k, edges[-1]])
    return np.asarray(edges[::-1], dtype="<u2") * grid


def encode(bits, edges):
    mag = bits & 0x7FFF
    index = (np.searchsorted(edges, mag, side="right") - 1).astype("<u2")
    remainder = mag - edges[index]
    prefix = index | ((bits >> 15) << 5)
    # Pack groups of four consecutive features into three bytes, then
    # transpose each 128-row block to stream all its independent sums.
    high = bytearray()
    for i in range(0, len(bits), TILE):
        g = prefix[i : i + TILE].reshape(-1, D // 4, 4).transpose(1, 0, 2).astype("<u4")
        word = g[:, :, 0] | (g[:, :, 1] << 6) | (g[:, :, 2] << 12) | (g[:, :, 3] << 18)
        high.extend(
            np.ascontiguousarray(word, dtype="<u4")
            .view("u1")
            .reshape(-1, 4)[:, :3]
            .tobytes()
        )
    r = remainder.reshape(-1, 4)
    low = np.empty((len(r), 5), dtype="u1")
    low[:, :4] = r
    low[:, 4] = (
        (r[:, 0] >> 8)
        | ((r[:, 1] >> 8) << 2)
        | ((r[:, 2] >> 8) << 4)
        | ((r[:, 3] >> 8) << 6)
    )
    return bytes(high) + low.tobytes()


def verify(source, packed):
    old = archive(source, b"NWHISP03")
    new = archive(packed, b"NWHISP04")
    if set(old) | {TABLE} != set(new) or TABLE in old:
        raise ValueError("archive members differ")
    for name in old:
        if name != EMBED and old[name] != new[name]:
            raise ValueError("non-embedding weights changed")
    edges = np.frombuffer(new[TABLE], "<u2").astype(np.int32)
    if (
        len(edges) != 33
        or edges[0]
        or edges[-1] > 0x4000
        or not np.all((np.diff(edges) > 0) & (np.diff(edges) <= 1024))
    ):
        raise ValueError("invalid intervals")
    bits = original(old[EMBED])
    if len(new[EMBED]) != bits.nbytes:
        raise ValueError("unexpected size")
    count = bits.size * 3 // 4
    v = np.frombuffer(new[EMBED], "u1")
    hi = v[:count].reshape(-1, 3)
    lo = v[count:].reshape(len(bits), D // 4, 5)
    for i in range(0, len(bits), TILE):
        chunk = (
            hi[i * (D // 4) : (i + TILE) * (D // 4)]
            .reshape(D // 4, -1, 3)
            .transpose(1, 0, 2)
        )
        word = sum(chunk[:, :, b].astype("<u4") << (8 * b) for b in range(3))
        for j in range(4):
            code = (word >> (j * 6)) & 63
            rem = lo[i : i + TILE, :, j].astype("<u2") + (
                ((lo[i : i + TILE, :, 4] >> (2 * j)) & 3).astype("<u2") << 8
            )
            decoded = edges[code & 31] + rem
            if np.any(decoded >= edges[(code & 31) + 1]):
                raise ValueError("residual out of range")
            raw = decoded | ((code >> 5) << 15)
            if not np.array_equal(raw, bits[i : i + TILE, j::4]):
                raise ValueError("changed binary16 value")
    return bits.size


def convert(source):
    records = archive(source, b"NWHISP03")
    if TABLE in records or len(records) >= 512:
        raise ValueError("cannot append intervals")
    bits = original(records[EMBED])
    edges = intervals(bits)
    records[EMBED] = encode(bits, edges)
    records[TABLE] = edges.tobytes()
    header = bytearray(struct.pack("<8sI", b"NWHISP04", len(records)))
    at = 12 + len(records) * ENTRY.size
    for name, data in records.items():
        header.extend(ENTRY.pack(name, at, len(data)))
        at += len(data)
    return bytes(header) + b"".join(records.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("packed", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    source = args.original.read_bytes()
    packed = args.packed.read_bytes() if args.verify else convert(source)
    compared = verify(source, packed)
    if not args.verify:
        with args.packed.open("xb") as writer:
            writer.write(packed)
    print(
        args.packed.name,
        f"{compared:,} binary16 values exact, {len(packed) - len(source):+d} bytes",
    )
