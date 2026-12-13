"""Read isolated NOMIQ801 constants for independent checks and comparisons."""

import hashlib
import math
import struct

from inference_profile import ATTENTION, describe, integer, require


def operator_bank(pack):
    # The host emits a single output and a 16-byte-aligned parameter bank.
    require(len(pack) >= 52 and pack[:8] == b"NOMIQ801", "expected a NOMIQ801 operator pack")
    outputs, ops_size, bank_size = struct.unpack_from("<III", pack, 24)
    offset = (52 + ops_size + 15) & ~15
    require(outputs == 1 and offset + bank_size == len(pack), "invalid parameter bank")
    return memoryview(pack)[offset:]


def signed_lut(pack, span):
    """All 256 output bytes in input order -128..127, independent of bank layout."""
    start, size = span["start"], span["len"]
    bank = operator_bank(pack)
    require(integer(start) and integer(size), "invalid INT8 lookup descriptor")
    if size == start == 0:
        return bytes(128) + bytes(range(128))
    if size == 256:
        require(start + size <= len(bank), "truncated compact INT8 table")
        return bytes(bank[start : start + size])
    require(size == 1021 and (start & ~3) + 1024 <= len(bank), "invalid INT8 word bank")
    return bytes(bank[start + 4 * (x & 255)] for x in range(-128, 128))


def lookup_digest(op, pack):
    """Cover every lookup result and all associated projection constants."""
    name, _, attrs = describe(op)
    if name == "Lut":
        return hashlib.sha256(signed_lut(pack, attrs["table"])).hexdigest()
    if name not in ("Conv", "AlignedConv", "JoinedPointwise") or not attrs.get("lut"):
        return None
    result = hashlib.sha256(signed_lut(pack, attrs["lut"]))
    bank = operator_bank(pack)
    for key in ("weights", "bias", "shifts"):
        start, size = (attrs[key][k] for k in ("start", "len"))
        require(integer(start) and integer(size, 1) and start + size <= len(bank), f"invalid lookup {key} span")
        result.update(struct.pack("<I", size))
        result.update(bank[start : start + size])
    return result.hexdigest()


def attention_layout(op, pack, arena):
    """Restore private K/V permutations, retaining every other byte of the snapshot."""
    name, _, attrs = describe(op)
    if name not in ATTENTION:
        return None
    heads, width, wide = (attrs[k] for k in ("heads", "width", "wide"))
    require(integer(heads, 1) and integer(width, 1) and width <= 64 and type(wide) is bool, "invalid head")
    pitch = width * (2 if wide else 1)
    spans = attrs["qkv"]
    length = attrs["dst"]["len"]
    require(
        len(spans) == 3 and integer(length, 1) and length % (heads * pitch) == 0
        and all(integer(s["start"]) and s["len"] == length and s["start"] + length <= len(arena) for s in spans),
        "invalid attention spans",
    )
    tokens = length // (heads * pitch)
    q, k, v = (s["start"] for s in spans)
    raw = memoryview(arena)
    rows = arena
    if name != "Attention":
        require(pitch % 16 == 0 and min(abs(v - q), abs(v - k)) >= length, "invalid private V layout")
        rows = bytearray(arena)
        # Each head stores a stream per 16-byte value vector.
        for base in range(v, v + length, pitch * tokens):
            for channel in range(pitch):
                src = base + (channel // 16) * tokens * 16 + channel % 16
                rows[base + channel : base + tokens * pitch : pitch] = raw[src : src + tokens * 16 : 16]
    if name == "BlockedKeyValueAttention":
        require(not wide and abs(k - q) >= length, "invalid private K layout")
        # The last incomplete group stays in token order, separately for each head.
        for base in range(k, k + length, pitch * tokens):
            for start in range(base, base + (tokens // 16) * 16 * pitch, 16 * pitch):
                for lane in range(16):
                    dst = start + lane * pitch
                    rows[dst : dst + pitch] = raw[start + lane : start + 16 * pitch : 16]
    return {
        "layout": name,
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "rows_sha256": hashlib.sha256(rows).hexdigest(),
        "bank_sha256": hashlib.sha256(operator_bank(pack)).hexdigest(),
    }


def convolution_digest(op, pack, rounding=None):
    """Hash INT8 filters, bias records and shifts, independent of padding and bank offsets."""
    name, _, attrs = describe(op)
    if name not in ("Conv", "AlignedConv") or attrs["groups"] != 1 or attrs["lut"] is not None:
        return None
    bank = operator_bank(pack)
    taps = math.prod(attrs["kernel"]) * attrs["hwc"][-1]
    channels = attrs["shifts"]["len"]
    require(integer(taps, 1) and integer(channels, 1), "invalid filter dimensions")
    padded = name == "AlignedConv"
    pitch = (taps + 15) & ~15 if padded else taps
    count = (channels + 15) & ~15 if padded else channels

    def read(key, size):
        span = attrs[key]
        start = span["start"]
        require(integer(start) and span["len"] == size and start + size <= len(bank), f"invalid {key} span")
        return bank[start : start + size]

    weights = read("weights", count * pitch)
    # Both layouts store one group of up to sixteen filters at a time.
    # Only AlignedConv fills missing channels and trailing taps with zeros.
    result = hashlib.sha256(struct.pack("<II", taps, channels))
    for first in range(0, channels, 16):
        lanes = min(16, channels - first)
        stride = 16 if padded else lanes
        block = weights[first * pitch : (first + stride) * pitch]
        if lanes == stride:
            result.update(block[: taps * lanes])
        else:
            for start in range(0, taps * stride, stride):
                result.update(block[start : start + lanes])
                require(not any(block[start + lanes : start + stride]), "nonzero channel padding")
        require(not any(block[taps * stride :]), "nonzero tap padding")
    bias_bytes = channels * 4
    if attrs["bias"]["len"] != bias_bytes:
        # S3 can append one energy limit word to each 16-channel bias
        # block. Include the limit in the digest since it selects the
        # accumulator path. Other layouts still require plain i32 bias.
        require(
            rounding == "HalfUp" and not padded and channels % 16 == 0
            and attrs["kernel"] in ([1, 1], [3, 3]),
            "invalid bias span",
        )
        bias_bytes += channels // 16 * 4
    result.update(read("bias", bias_bytes))
    result.update(read("shifts", channels))
    return result.hexdigest()
