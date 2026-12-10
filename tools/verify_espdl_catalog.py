"""Verify the pinned ESP-DL model catalog with nomi-host and optional target firmware."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "tests/fixtures/espdl_catalog.json"


def execute(*args):
    return subprocess.run(args, check=True, text=True, capture_output=True).stdout


def emulated(source, image, emu, chip, reference, work, timeout):
    firmware = work / "merged-binary.bin"
    shutil.copyfile(image, firmware)
    with firmware.open("r+b") as file:
        if file.seek(0, 2) > 0x310000:
            raise ValueError("use a merged catalog verification image without an embedded model")
        file.seek(0x310000)
        if not reference:
            file.write(struct.pack("<I12x", source.stat().st_size))
        with source.open("rb") as model:
            shutil.copyfileobj(model, file)
    log = execute(sys.executable, ROOT / "tools/check_qemu.py", work, "--chip", "esp32" + chip,
                  "--esp-emu", emu, "--psram-mib", "8" if chip == "s3" else "32",
                  "--marker", "nomi: catalog bytes=", "--timeout", str(timeout))
    match = re.search(r"catalog bytes=(\d+) hash=([0-9a-f]{64})", log)
    if not match:
        raise ValueError("missing firmware digest")
    return int(match[1]), match[2]


def verify(row, args, work):
    filename = row["path"]
    chip = Path(filename).parent.name
    model = args.upstream / filename
    if hashlib.sha256(model.read_bytes()).hexdigest() != row["model_sha256"]:
        raise ValueError("source model differs from pinned revision")
    expected = row["output_bytes"], row["output_sha256"]
    if args.reference_image and emulated(model, args.reference_image, args.esp_emu, chip, True, work, args.timeout) != expected:
        raise ValueError("official output differs from catalog")
    pack = work / "model.q8"
    supported = row["native"] and args.plan in row["host_plans"]
    if not supported and not args.try_pending:
        return "pending"
    command = "compile-espdl" if args.plan == "full" else "compile-espdl-" + args.plan
    execute(args.host, command, chip, model, pack)
    with pack.open("rb") as file:
        header = file.read(40)
    start, count, descriptor = struct.unpack_from("<III", header, 12)
    flags = struct.unpack_from("<I", header, 36)[0]
    if args.plan == "stream":
        if count != 0:
            raise ValueError("streamed input unexpectedly occupies the arena")
        count = start
    width = row["input_element_bytes"]
    encoded_width = 1 + (descriptor >> 16) if flags & 8 else 1
    if width != encoded_width:
        raise ValueError("input element type differs from ESP-DL")
    if count == 0 or count % width:
        raise ValueError("invalid input span")
    block = b"".join((i * 37 % 65).to_bytes(width, "little") for i in range(65))
    inp, out = work / "input.bin", work / "output.bin"
    inp.write_bytes((block * (1 + count // len(block)))[:count])
    execute(args.host, "run-quant", pack, inp, out)
    if (out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest()) != expected:
        raise ValueError("host output differs from ESP-DL")
    if args.nomi_image and emulated(pack, args.nomi_image, args.esp_emu, chip, False, work, args.timeout) != expected:
        raise ValueError("target output differs from ESP-DL")
    return "pass"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help="ESP-DL source tree at the revision in the catalog")
    parser.add_argument("--host", type=Path, default=ROOT / "target/release/nomi-host")
    parser.add_argument("--chip", choices=["s3", "p4"])
    parser.add_argument("--filter", default="", help="substring in the model path")
    parser.add_argument("--plan", choices=["full", "small", "stream"], default="full")
    parser.add_argument("--try-pending", action="store_true", help="also require pending models to pass")
    parser.add_argument("--esp-emu", default="esp-emu")
    parser.add_argument("--timeout", type=int, default=1800, help="wall-clock seconds per firmware run")
    parser.add_argument("--reference-image", type=Path, help="merged official catalog verification firmware")
    parser.add_argument("--nomi-image", type=Path, help="merged Nomi catalog verification firmware")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if (args.nomi_image or args.reference_image) and not args.chip:
        parser.error("choose --chip when supplying chip-specific firmware")
    if args.nomi_image and args.plan == "stream":
        parser.error("use --plan stream without --nomi-image for host verification")
    catalog = json.loads(CATALOG.read_text())
    paths = {p.relative_to(args.upstream).as_posix() for chip in ("s3", "p4")
             for p in args.upstream.glob(f"models/*/models/{chip}/*.espdl")}
    if paths != {row["path"] for row in catalog["models"]}:
        parser.error(f"model inventory differs from ESP-DL {catalog['revision']}")
    rows = [row for row in catalog["models"] if args.filter in row["path"] and
            (not args.chip or Path(row["path"]).parent.name == args.chip)]
    if not rows:
        parser.error("no models selected")
    failed = 0
    pending = 0
    with tempfile.TemporaryDirectory(prefix="nomi-catalog-") as directory:
        for row in rows:
            try:
                status = verify(row, args, Path(directory))
                pending += status == "pending"
            except (OSError, ValueError, subprocess.CalledProcessError) as e:
                failed += 1
                status = "FAIL " + (getattr(e, "stderr", None) or str(e)).strip()
            print(f"{row['path']}  {status}", flush=True)
    print(f"{len(rows) - failed - pending} passed, {pending} pending, {failed} failed")
    return int(failed != 0)


if __name__ == "__main__":
    sys.exit(main())
