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
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("chip", choices=GOLD)
parser.add_argument("model", type=Path)
parser.add_argument("output", type=Path, help="Directory for plan, input, and verified reference")
parser.add_argument("--binary", type=Path, default=Path("target/release/nomi-host"))
args = parser.parse_args()
src, expected = GOLD[args.chip]
if sha256(args.model.read_bytes()).hexdigest() != src:
    parser.error("Model hash differs from the pinned export")
args.output.mkdir(parents=True, exist_ok=True)
pack = args.output / (args.chip + ".q8")
raw = args.output / "input.i8"
actual = args.output / (args.chip + "-verified.i8")
raw.write_bytes(bytes(i * 37 % 65 for i in range(320 * 320 * 3)))
subprocess.run([args.binary, "compile-espdl", args.chip, args.model, pack], check=True)
subprocess.run([args.binary, "run-i8", pack, raw, actual], check=True)
data = actual.read_bytes()
if len(data) != 302400 or sha256(data).hexdigest() != expected:
    raise SystemExit("Output differs from ESP-DL")
print(f"{args.chip}: matched {len(data)} output bytes, sha256={expected}")
