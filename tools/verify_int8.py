"""Compile the pinned Espressif YOLO11n 320 S8 export and check every output byte."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess

# Goldens from ESP-DL 1fedcc4a, computed independently on its target emulator.
GOLD = {
    "s3": ("69a2125826430a46dca7edeb9193324da12758be7bcfa34d862ce31f34152986",
           "94699dc1f7a3b5cf195ffc21b7431852269a6708e22cfe203b197cc3172de226"),
    "p4": ("383b67556c491b7f5ded02f1f9542d512f454f6339cbd12528048f0ce64977a6",
           "208d4a39e8288325c8c37bcd435374561d2131c28c0e6f83356fe7a727ab2bf3"),
}
# Each list follows CONFIG_NOMI_INT8_TEST_PATTERN. The additional outputs
# were compared byte-for-byte against the same ESP-DL commit on both ISAs.
EXTRA = {
    "s3": (
        "a1286427ecff14d2833fe328123a16c4e53f790e4f1c799c4e592849f588973c",
        "67972b31e009457709533bf4ca2ec8a1953c3ae2265d83c0efc273a1bf52da49",
        "b1e2032b5de10472277e6315065f636ca6dd2ecc3939da854a3cda3664247c43",
    ),
    "p4": (
        "2264ede5f362a2751006121191fa0c287fdf2af021e51f90fc21f95460c19f17",
        "1f221db010a8a4ed9fea3097836a92ac9e16bd4424dd2f35b05c83288729fc74",
        "a0df71cba37d8f37b889112b9ac79b034e44f09c3fbe820c9388d65bf7ba5a12",
    ),
}


def input_bytes(pattern, size):
    if pattern == 0:
        return bytes(i * 37 % 65 for i in range(size))
    if pattern == 2:
        return bytes(127 if i // 33 % 2 else 128 for i in range(size))
    if pattern == 3:
        return bytes(size)
    state = 0x6d2b79f5
    out = bytearray(size)
    for i in range(size):
        state ^= (state << 13) & 0xffffffff
        state ^= state >> 17
        state ^= (state << 5) & 0xffffffff
        out[i] = ((state >> 24) - 128) & 255
    return out


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("chip", choices=GOLD)
parser.add_argument("model", type=Path)
parser.add_argument("output", type=Path, help="Directory for plan, input, and verified reference")
parser.add_argument("--binary", type=Path, default=Path("target/release/nomi-host"))
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--small", action="store_true", help="Use the row-tiled INT8 plan")
mode.add_argument("--stream", action="store_true", help="Read NHWC input bands on demand")
parser.add_argument("--pattern", type=int, choices=range(4), default=0, help="0 original, 1 signed random, 2 extrema, 3 zeros")
parser.add_argument("--bench-photo", type=Path, metavar="BUS.JPG", help="Prepare the five-input ESP-DL bank and the timed Nomi photo reference")
args = parser.parse_args()
src, expected = GOLD[args.chip]
if sha256(args.model.read_bytes()).hexdigest() != src:
    parser.error("Model hash differs from the pinned export")
args.output.mkdir(parents=True, exist_ok=True)
suffix = "-stream" if args.stream else "-small" if args.small else ""
pack = args.output / f"{args.chip}{suffix}.q8"
subprocess.run([args.binary, f"compile-espdl{suffix}", args.chip, args.model, pack], check=True)


def check(pattern, values, digest):
    suffix = f"-p{pattern}" if pattern else ""
    raw = args.output / f"{args.chip}-input{suffix}.i8" if args.bench_photo else args.output / f"input{suffix}.i8"
    actual = args.output / f"{args.chip}{suffix}-verified.i8"
    raw.write_bytes(values)
    subprocess.run([args.binary, "run-i8", pack, raw, actual], check=True)
    data = actual.read_bytes()
    if len(data) != 302400 or sha256(data).hexdigest() != digest:
        raise SystemExit("Output differs from ESP-DL")
    print(f"{args.chip}: matched {len(data)} output bytes, sha256={digest}")
    return data


digests = [expected, *EXTRA[args.chip]]
if args.bench_photo:
    import json
    import numpy as np
    from PIL import Image
    from letterbox import letterbox

    record = Path(__file__).resolve().parents[1] / "verification/kernel_results.json"
    reference = json.loads(record.read_text())["int8"]
    with Image.open(args.bench_photo) as image:
        rgb = np.asarray(image.convert("RGB"))
    if sha256(rgb.tobytes()).hexdigest() != reference["photo_rgb_sha256"]:
        parser.error("decoded image differs from the pinned bus photograph")
    chw, _ = letterbox(rgb, 320)
    scaled = chw[0].transpose(1, 2, 0) * 64
    photo = (np.rint(scaled) if args.chip == "p4" else np.floor(scaled + .5)).clip(-128, 127).astype(np.int8).tobytes()
    outputs = [check(i, input_bytes(i, 320 * 320 * 3), digest) for i, digest in enumerate(digests)]
    outputs.append(check(4, photo, reference["chips"][args.chip]["official_output_sha256"][4]))
    (args.output / f"{args.chip}-photo.bin").write_bytes(outputs[4] + photo)
    (args.output / f"{args.chip}-official.bin").write_bytes(b"".join(outputs) + photo)
else:
    check(args.pattern, input_bytes(args.pattern, 320 * 320 * 3), digests[args.pattern])
