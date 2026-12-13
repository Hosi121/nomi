"""Read isolated NOMIQ801 constants for independent checks and comparisons."""

import hashlib
import math
import struct

from inference_profile import describe, integer, require


def operator_bank(pack):
    # The host emits a single output and a 16-byte-aligned parameter bank.
    require(len(pack) >= 52 and pack[:8] == b"NOMIQ801", "expected a NOMIQ801 operator pack")
    outputs, ops_size, bank_size = struct.unpack_from("<III", pack, 24)
    offset = (52 + ops_size + 15) & ~15
    require(outputs == 1 and offset + bank_size == len(pack), "invalid parameter bank")
    return memoryview(pack)[offset:]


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
