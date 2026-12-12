"""Independent integer checks for a whole signed sample domain at an isolated operator."""

import math
import struct

from inference_profile import describe, require


def round_shift(x, shift, mode):
    if shift <= 0:
        return x << -shift
    step = 1 << shift
    lo, rem = divmod(x, step)
    return lo + int(2 * rem > step or (2 * rem == step and (mode == "HalfUp" or lo % 2 == 1)))


def lookup_table(pack, span):
    # The isolated NOMIQ801 pack has one output and ends in the unchanged parameter bank.
    require(len(pack) >= 52 and pack[:8] == b"NOMIQ801", "expected a NOMIQ801 operator pack")
    outputs, ops_size, bank_size = struct.unpack_from("<III", pack, 24)
    require(outputs == 1 and ((52 + ops_size + 15) & ~15) + bank_size == len(pack), "invalid parameter bank")
    start, size = span["start"], span["len"]
    require(0 <= start <= bank_size - size and size % 2 == 0, "invalid lookup bounds")
    intervals = size // 2 - 1
    require(0 < intervals <= 65536 and intervals & (intervals - 1) == 0, "invalid lookup intervals")
    return struct.unpack_from(f"<{intervals + 1}h", pack, len(pack) - bank_size + start)


def sweep_data(op, mode, pack, snapshot):
    """Replace only the selected source. Compute every expected result using unbounded Python integers."""
    name, _, attrs = describe(op)
    require(mode in ("HalfEven", "HalfUp"), "unknown rounding mode")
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
        require(type(low) is int and type(high) is int and -32768 <= low <= high <= 32767, "invalid clip bounds")

        def apply(x):
            return min(high, max(low, x))

    elif name == "Wide.Lookup":
        source = attrs["src"]
        table = lookup_table(pack, attrs["table"])
        shift = 16 - ((len(table) - 1).bit_length() - 1)

        def apply(x):
            return table[round_shift(x + 32768, shift, mode)]

    else:
        raise ValueError(
            "sweep supports Tensor.Clip, Wide.Requant, Wide.Lookup and a Wide.Binary square with identical operands"
        )

    count, partial = divmod(source["len"], iw)
    start, end = source["start"], source["start"] + source["len"]
    dst = attrs["dst"]
    length = 1 << (iw * 8)
    require(not partial and count * ow == dst["len"], "inconsistent operator widths")
    require(0 <= start < end <= len(snapshot), "invalid input extent")
    require(0 <= dst["start"] <= len(snapshot) - dst["len"], "invalid output extent")
    require(end <= dst["start"] or dst["start"] + dst["len"] <= start, "overlapping sweep input and output")
    require(count >= length, f"operator holds {count} samples, need {length} to cover the signed domain")
    domain = range(-length // 2, length // 2)
    bound = 1 << (ow * 8 - 1)
    inputs = b"".join(x.to_bytes(iw, "little", signed=True) for x in domain)
    outputs = b"".join(max(-bound, min(apply(x), bound - 1)).to_bytes(ow, "little", signed=True) for x in domain)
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
    raise ValueError(f"sample {first} with x={first % n - n // 2} expected {want}, host returned {got}")
