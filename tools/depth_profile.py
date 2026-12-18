"""Logical work for the 12-layer DINOv2-S/14 encoder and the DPT head.

Dense MAC counts are shape-based normalizers. They exclude bias, activation,
normalization, interpolation and padding overhead from tiled execution.
"""

import hashlib
import struct


def geometry(report, path):
    if report["model"] != "depth":
        raise ValueError("--depth-input expects a Depth request")
    sizes = report["bytes"]
    if sizes["model.bin"] not in (98_847_436, 98_847_440):
        raise ValueError("expected a Depth Anything V2 Small FP32 archive size")
    with path.open("rb") as stream:
        header = stream.read(24)
        if len(header) != 24 or header[:8] != b"NDRGB001":
            raise ValueError("expected an original NDRGB001 input")
        sw, sh, w, h = struct.unpack_from("<4I", header, 8)
        if (
            not (1 <= sw <= 4096 and 1 <= sh <= 4096)
            or any(n % 14 or not 14 <= n <= 518 for n in (w, h))
            or 24 + sw * sh * 3 != sizes["input.bin"]
            or sw * sh * 4 != sizes["output.bin"]
            or path.stat().st_size != sizes["input.bin"]
        ):
            raise ValueError("invalid Depth geometry or output size")
        digest = hashlib.sha256(header)
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        if digest.hexdigest() != report["sha256"]["input.bin"]:
            raise ValueError("Depth input disagrees with capture")
    return sw, sh, w, h


def counts(w, h):
    x, y = w // 14, h // 14
    patches = x * y
    tokens = patches + 1
    dim = 384
    # The coarse stride-2 projection rounds each axis up independently.
    coarse = ((x + 1) // 2) * ((y + 1) // 2)
    areas = [16 * patches, 4 * patches, patches, coarse]
    channels = [48, 96, 192, 384]
    taps = patches * dim * sum(channels)
    taps += patches * (48**2 * 16 + 96**2 * 4) + coarse * 384**2 * 9
    taps += sum(c * 64 * 9 * a for c, a in zip(channels, areas, strict=True))
    # Two residual convolutions on the coarsest grid, four on each skip.
    fusion = 64**2 * 9 * (2 * coarse + 4 * sum(areas[:3]))
    fusion += 64**2 * (sum(areas[:3]) + 64 * patches)
    output = 64 * 32 * 9 * (64 * patches) + (32**2 * 9 + 32) * w * h
    return {
        "embedding": patches * 3 * 14**2 * dim,
        "projection": 12 * 4 * tokens * dim**2,
        "attention": 12 * 2 * tokens**2 * dim,
        "feed_forward": 12 * 8 * tokens * dim**2,
        "decoder": taps + fusion + output,
    }


def costs(sample, work, *, combine):
    phases = sample.get("stages", {})
    groups = {
        "embedding": ["embedding"],
        "projection": ["projection"],
        "attention": ["attention"],
        "feed_forward": ["feed_forward"],
        "decoder": ["depth_head"],
    }
    if "skip" in phases:
        groups["decoder"].append("skip")
    if combine:
        # Legacy runs charged the skip captures to the preceding FFN.
        groups["ffn+decoder"] = groups.pop("feed_forward") + groups.pop("decoder")
    results = {}
    for name, names in groups.items():
        if any(s not in phases for s in names):
            raise ValueError(f"missing Depth phase in {name}")
        macs = (
            work["feed_forward"] + work["decoder"]
            if name == "ffn+decoder"
            else work[name]
        )
        wall = sum(phases[s]["elapsed_us"] for s in names)
        io = sum(phases[s]["read_us"] + phases[s]["write_us"] for s in names)
        if wall <= io:
            raise ValueError(f"no time outside I/O in {name}")
        results[name] = (macs, wall, wall - io)
    return results


def display(shape, sample, baseline):
    sw, sh, w, h = shape
    tokens = (w // 14) * (h // 14) + 1
    work = counts(w, h)
    total = sum(work.values())
    combine = any(s and "skip" not in s.get("stages", {}) for s in (sample, baseline))
    rows = costs(sample, work, combine=combine)
    old = costs(baseline, work, combine=combine) if baseline else {}
    print(
        f"Depth RGB {sw}x{sh}, network {w}x{h}, {tokens} tokens, {total:,} nominal MACs"
    )
    print(f"Whole request {total / sample['elapsed_us']:.2f} nominal MMAC/s")
    if combine:
        print(
            "Grouping FFN with the decoder because a boot lacks a separate skip phase"
        )
    print(
        "Phase               GMAC    Share    Outside ms   MMAC/s outside"
        + ("   Change outside ms" if old else "")
    )
    for name, (macs, _, time) in rows.items():
        change = f" {(time - old[name][2]) / 1000:>19,.2f}" if old else ""
        print(
            f"{name:<17} {macs / 1e9:>6.3f} {macs / total:>8.1%} "
            f"{time / 1000:>13,.2f} {macs / time:>16.2f}{change}"
        )
