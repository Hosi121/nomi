"""Join RGB, encoding and replay captures only for the same image and prompts."""

import hashlib
import statistics
import struct


def match(report, name, data):
    if (
        report["bytes"].get(name) != len(data)
        or report["sha256"].get(name) != hashlib.sha256(data).hexdigest()
    ):
        raise ValueError(f"image reuse does not match captured {name}")


def fastsam(rgb, cache):
    side = int.from_bytes(rgb[8:12], "little")
    first = 12 if rgb[:8] == b"SAMRGB01" else 16
    count = 1 if first == 12 else int.from_bytes(rgb[12:16], "little")
    at = first + 8 * count
    if (
        rgb[:8] not in (b"SAMRGB01", b"SAMRGB02")
        or not 32 <= side <= 640
        or side % 32
        or not count
        or len(rgb) != at + 3 * side * side
        or len(cache) < 20
        or cache[:8] != b"SAMMSK01"
        or cache[8:12] != rgb[8:12]
    ):
        raise ValueError("expected a FastSAM RGB request and its saved masks")
    encoder = b"SAMENC01" + rgb[8:12] + rgb[at:]
    request = b"SAMDEC01" + rgb[8:12] + struct.pack("<I", count) + cache[16:20]
    return encoder, request + rgb[first:at], count, count * side * side


def efficient_sam(rgb, cache):
    if len(rgb) < 24 or rgb[:8] != b"ESAMRGB1":
        raise ValueError("expected an EfficientSAM RGB request")
    width, height, side, count = struct.unpack_from("<4I", rgb, 8)
    end = 24 + 3 * width * height
    if (
        not 0 < width * height <= 1 << 20
        or not 64 <= side <= 1024
        or side % 16
        or not count
        or len(rgb) < end + 16 * count
        or cache[:8] not in (b"ESAMEMB1", b"ESAMEMS1")
        or cache[8:20] != rgb[8:20]
        or len(cache) != 24 + (side // 16) ** 2 * 256 * 4
    ):
        raise ValueError("expected a matching EfficientSAM embedding and prompt list")
    encoder = b"ESAMENC1" + rgb[8:20] + bytes(4) + rgb[24:end]
    request = b"ESAMDEC1" + rgb[20:24] + cache + rgb[end:]
    stride = 12 + 3 * ((width * height + 7) // 8)
    return encoder, request, count, count * stride


def verify(direct, encoded, replay, rgb, cache):
    """Reconstruct both derived inputs from the original and a verified encoder output."""
    keys = (
        "model",
        "chip",
        "firmware_sha256",
        "sdkconfig_sha256",
        "emulator_sha256",
        "options",
    )
    for key in keys:
        if (
            not direct.get(key)
            or direct[key] != encoded.get(key)
            or direct[key] != replay.get(key)
        ):
            raise ValueError(f"image reuse needs identical {key}")
    for key in ("bytes", "sha256"):
        model = direct[key]["model.bin"]
        if model != encoded[key]["model.bin"] or model != replay[key]["model.bin"]:
            raise ValueError("different model.bin in image reuse captures")
        if direct[key]["output.bin"] != replay[key]["output.bin"]:
            raise ValueError("replay masks differ from direct RGB output")
    match(direct, "input.bin", rgb)
    match(encoded, "output.bin", cache)
    sam = replay["model"] == "sam"
    for source in (direct, encoded, replay):
        if ("cache.bin" in source["sha256"]) != (source is replay and sam):
            raise ValueError("unexpected or missing cache.bin")
    if sam:
        encoder, request, count, size = fastsam(rgb, cache)
        match(replay, "cache.bin", cache)
        for sample in replay["samples"]:
            files = {item["file"]: item for item in sample.get("files", [])}
            if (
                sample["model_read"]
                or files.get(0, {}).get("read_bytes") != 0
                or files.get(8, {}).get("read_bytes") != len(cache)
            ):
                raise ValueError(
                    "expected zero model traffic and a complete mask cache read"
                )
    elif replay["model"] == "promptsam":
        encoder, request, count, size = efficient_sam(rgb, cache)
    else:
        raise ValueError("image reuse supports sam and promptsam")
    match(encoded, "input.bin", encoder)
    match(replay, "input.bin", request)
    if replay["bytes"]["output.bin"] != size:
        raise ValueError("mask output size disagrees with the original prompt count")
    return count


def estimate(direct, encoded, replay, count, cores):
    """Compare repeated, equally sized requests, including cache creation once."""
    rows = []
    for source in (direct, encoded, replay):
        runs = [r for r in source["samples"] if r["cores"] == cores]
        if not runs:
            raise ValueError(f"missing {cores}-core image reuse samples")
        rows.append(
            {
                "boots": len(runs),
                "median_us": statistics.median(r["elapsed_us"] for r in runs),
                "peak_bytes": max(r["peak_rust_heap"] for r in runs),
                "model_read": statistics.median(r["model_read"] for r in runs),
            }
        )
    rgb, save, load = (r["median_us"] for r in rows)
    saving = rgb - load
    return {
        "rows": rows,
        "cache_bytes": encoded["bytes"]["output.bin"],
        "prompts": count,
        "first_us": save + load,
        "payback": int(save // saving) + 1 if saving > 0 else None,
    }
