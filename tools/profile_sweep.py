"""Independent integer checks for a whole signed sample domain at an isolated operator."""

import math
import struct

from inference_profile import describe, require
from profile_pack import operator_bank, signed_lut


def round_shift(x, shift, mode):
    if shift <= 0:
        return x << -shift
    step = 1 << shift
    lo, rem = divmod(x, step)
    return lo + int(2 * rem > step or (2 * rem == step and (mode == "HalfUp" or lo % 2 == 1)))


def halfwords(pack, span):
    bank = operator_bank(pack)
    start, size = span["start"], span["len"]
    require(0 <= start <= len(bank) - size and size % 2 == 0, "invalid lookup bounds")
    return struct.unpack_from(f"<{size // 2}h", bank, start)


def lookup_table(pack, span):
    intervals = span["len"] // 2 - 1
    require(0 < intervals <= 65536 and intervals & (intervals - 1) == 0, "invalid lookup intervals")
    return halfwords(pack, span)


def checked_source(source, dst, size):
    start, end = source["start"], source["start"] + source["len"]
    require(0 <= start < end <= size, "invalid input extent")
    require(0 <= dst["start"] <= size - dst["len"], "invalid output extent")
    require(end <= dst["start"] or dst["start"] + dst["len"] <= start, "overlapping sweep input and output")
    return start, end


def rotary_data(attrs, mode, pack, snapshot, *, packed=False):
    """Cover every signed INT8 pair once across the model's actual position table."""
    start, end = checked_source(attrs["src"], attrs["dst"], len(snapshot))
    width, shift = attrs["width"], attrs["shift"]
    require(width > 0 and width % 2 == 0 and -128 <= shift <= 127, "invalid rotary geometry")
    require(not packed or width == 64, "invalid packed key width")
    half = width // 2
    cos, sin = (halfwords(pack, attrs[key]) for key in ("cos", "sin"))
    count = end - start
    require(
        count == attrs["dst"]["len"]
        and len(cos) == len(sin) > 0
        and len(cos) % half == 0
        and count % (2 * len(cos)) == 0,
        "inconsistent rotary tables",
    )
    require(count >= 2 * 65536, "need 65536 INT8 pairs to cover the signed domain")
    tokens = len(cos) // half
    data = bytearray(snapshot)
    expected = bytearray(count)
    for i in range(count // 2):
        a, b = (i >> 8) % 256 - 128, i % 256 - 128
        j = i % len(cos)
        left = i // half * width + i % half
        data[start + left] = a & 255
        data[start + left + half] = b & 255
        real = a * cos[j] - b * sin[j]
        imag = a * sin[j] + b * cos[j]
        for value, pos in ((real, left), (imag, left + half)):
            if packed:
                head, within = divmod(pos, tokens * width)
                block, offset = divmod(within, 16 * width)
                if block < tokens // 16:
                    row, channel = divmod(offset, width)
                    pos = (head * tokens + block * 16) * width + channel * 16 + row
            expected[pos] = min(127, max(-128, round_shift(value, shift, mode))) & 255
    info = {
        "op": "Transformer.RotaryKeys" if packed else "Transformer.Rotary",
        "domain": 65536,
        "samples": count // 2,
        "input_width": 1,
        "output_width": 1,
        "row_width": width,
        "tokens": tokens,
    }
    return info, bytes(data), bytes(expected)


def prelu_data(attrs, mode, pack, snapshot):
    """Exercise all signed inputs at every actual slope, with distinct adjacent lanes."""
    start, end = checked_source(attrs["src"], attrs["dst"], len(snapshot))
    bank = operator_bank(pack)
    offset, channels = (attrs["alpha"][k] for k in ("start", "len"))
    require(channels > 0 and 0 <= offset <= len(bank) - channels, "invalid PReLU slopes")
    positive, negative = attrs["positive"], attrs["negative"]
    require(-31 <= positive <= 31 and -31 <= negative <= 31, "invalid PReLU shifts")
    count = end - start
    require(count == attrs["dst"]["len"] and count % channels == 0, "inconsistent PReLU dimensions")
    require(count >= 256 * channels, "need 256 pixels to exercise every PReLU channel")
    slopes = bank[offset : offset + channels].cast("b")
    inputs, outputs = bytearray(), bytearray()
    for row in range(256):
        for channel, slope in enumerate(slopes):
            x = (row + channel) % 256 - 128
            y = round_shift(x, positive, mode) if x >= 0 else round_shift(x * slope, negative, mode)
            inputs.append(x & 255)
            outputs.append(min(127, max(-128, y)) & 255)
    copies = (count + len(inputs) - 1) // len(inputs)
    info = {"op": "PRelu", "domain": 256, "samples": count, "channels": channels, "input_width": 1, "output_width": 1}
    values = snapshot[:start] + (inputs * copies)[:count] + snapshot[end:]
    return info, values, bytes((outputs * copies)[:count])


def sweep_data(op, mode, pack, snapshot):
    """Replace only the selected source. Compute every expected result using unbounded Python integers."""
    name, _, attrs = describe(op)
    require(mode in ("HalfEven", "HalfUp"), "unknown rounding mode")
    if name in ("Transformer.Rotary", "Transformer.RotaryKeys"):
        return rotary_data(attrs, mode, pack, snapshot, packed=name.endswith("Keys"))
    if name == "PRelu":
        return prelu_data(attrs, mode, pack, snapshot)
    iw = ow = 2
    if name == "Wide.Requant":
        iw, ow = 1 + attrs["input16"], 1 + attrs["output16"]
        source = attrs["src"]

        def apply(x):
            return round_shift(x, attrs["shift"], mode)

    elif name == "Wide.Binary" and attrs["kind"] == "Mul" and attrs["right"] == {"Tensor": attrs["left"]}:
        source = attrs["left"]
        # JSON encodes the shortest round-trip decimal for a Rust f32.
        factor = struct.unpack("<f", struct.pack("<f", attrs["factor"]))[0]
        mantissa, exponent = math.frexp(factor)
        require(mantissa == 0.5, "square sweep requires a positive power-of-two scale")

        def apply(x):
            return round_shift(x * x, 1 - exponent, mode)

    elif name == "Tensor.Clip":
        source = attrs["src"]
        low, high = attrs["low"], attrs["high"]
        require(
            type(low) is int and type(high) is int and -32768 <= low <= high <= 32767, "invalid clip bounds"
        )

        def apply(x):
            return min(high, max(low, x))

    elif name == "Lut":
        iw = ow = 1
        source = attrs["src"]
        table = struct.unpack("256b", signed_lut(pack, attrs["table"]))

        def apply(x):
            return table[x + 128]

    elif name == "Wide.Lookup":
        source = attrs["src"]
        table = lookup_table(pack, attrs["table"])
        shift = 16 - ((len(table) - 1).bit_length() - 1)

        def apply(x):
            return table[round_shift(x + 32768, shift, mode)]

    else:
        raise ValueError(
            "sweep supports Lut, PRelu, Transformer.Rotary, Transformer.RotaryKeys, Tensor.Clip, Wide.Requant, Wide.Lookup "
            "and a Wide.Binary square with identical operands"
        )

    count, partial = divmod(source["len"], iw)
    dst = attrs["dst"]
    start, end = checked_source(source, dst, len(snapshot))
    length = 1 << (iw * 8)
    require(not partial and count * ow == dst["len"], "inconsistent operator widths")
    require(count >= length, f"operator holds {count} samples, need {length} to cover the signed domain")
    domain = range(-length // 2, length // 2)
    bound = 1 << (ow * 8 - 1)
    inputs = b"".join(x.to_bytes(iw, "little", signed=True) for x in domain)
    outputs = b"".join(
        max(-bound, min(apply(x), bound - 1)).to_bytes(ow, "little", signed=True) for x in domain
    )
    copies = (count + length - 1) // length
    values = snapshot[:start] + (inputs * copies)[: end - start] + snapshot[end:]
    info = {"op": name, "domain": length, "samples": count, "input_width": iw, "output_width": ow}
    return info, values, (outputs * copies)[: dst["len"]]


def check_sweep(info, expected, actual):
    require(len(expected) == len(actual), f"expected {len(expected)} output bytes, got {len(actual)}")
    if expected == actual:
        return
    width, n = info["output_width"], info["domain"]
    first = next(i for i, (a, b) in enumerate(zip(expected, actual, strict=True)) if a != b) // width
    offset = first * width
    want = int.from_bytes(expected[offset : offset + width], "little", signed=True)
    got = int.from_bytes(actual[offset : offset + width], "little", signed=True)
    if info["op"] == "PRelu":
        row, channel = divmod(first, info["channels"])
        x = (row + channel) % n - n // 2
        raise ValueError(f"pixel {row} channel {channel} with x={x} expected {want}, host returned {got}")
    if info["op"] in ("Transformer.Rotary", "Transformer.RotaryKeys"):
        row, column = divmod(first, info["row_width"])
        if info["op"] == "Transformer.RotaryKeys":
            head, within = divmod(first, info["tokens"] * info["row_width"])
            block, offset = divmod(within, 16 * info["row_width"])
            if block < info["tokens"] // 16:
                column, lane = divmod(offset, 16)
                row = head * info["tokens"] + block * 16 + lane
        half = info["row_width"] // 2
        pair = (row * half + column % half) % n
        raise ValueError(
            f"row {row} column {column} with pair ({pair // 256 - 128}, {pair % 256 - 128}) "
            f"expected {want}, host returned {got}"
        )
    raise ValueError(f"sample {first} with x={first % n - n // 2} expected {want}, host returned {got}")
