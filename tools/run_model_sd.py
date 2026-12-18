"""Run one pretrained model on a private, disposable SD image and extract its output."""

import argparse
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from profile_storage import disposable_card


def stop(signum, _frame):
    raise SystemExit(128 + signum)


signal.signal(signal.SIGTERM, stop)

p = argparse.ArgumentParser(description=__doc__)
p.add_argument(
    "model", choices=("sam", "depth", "attention", "whisper", "vilt", "promptsam", "smolvlm")
)
p.add_argument("directory", type=Path, help="contains model.bin and input.bin")
p.add_argument("chip", choices=("esp32s3", "esp32p4"))
p.add_argument("build", type=Path, help="ESP-IDF build containing merged-binary.bin")
p.add_argument(
    "--cores",
    type=int,
    choices=(1, 2),
    default=1,
    help="dispatch independent planes to one or two cores",
)
p.add_argument("--esp-emu", default="esp-emu")
p.add_argument("--timeout", type=int, default=14400, help="wall seconds")
args = p.parse_args()
directory = args.directory.resolve()
result_name = args.chip if args.cores == 1 else f"{args.chip}-2c"
firmware = (args.build / "merged-binary.bin").resolve(strict=True)
files = [directory / name for name in ("model.bin", "input.bin")]
if (directory / "cache.bin").is_file():
    files.append(directory / "cache.bin")
# The card needs empty clusters for transient Q/K/V and for FatFS metadata.
mib = 1 << 20
needed = sum(path.stat().st_size for path in files) + 32 * mib
size = 1 << (needed - 1).bit_length()
with (
    tempfile.TemporaryDirectory(prefix=f".{args.chip}-", dir=directory) as temp,
    disposable_card(temp, size) as card,
):
    work = Path(temp)
    subprocess.run(["mkfs.fat", "-n", "NOMI", str(card)], check=True)
    (work / "model.txt").write_text(args.model + "\n", encoding="ascii")
    (work / "cores.txt").write_text(str(args.cores) + "\n", encoding="ascii")
    for path in [*files, work / "model.txt", work / "cores.txt"]:
        subprocess.run(
            ["mcopy", "-i", str(card), str(path), f"::{path.name.upper()}"], check=True
        )
    shutil.copyfile(firmware, work / "merged-binary.bin")
    monitor = subprocess.Popen(
        [
            sys.executable,
            str(Path(__file__).with_name("check_qemu.py")),
            str(work),
            "--chip",
            args.chip,
            "--psram-mib",
            "8" if args.chip == "esp32s3" else "32",
            "--esp-emu",
            args.esp_emu,
            "--sd-writable",
            str(card),
            "--timeout",
            str(args.timeout),
            "--marker",
            "nomi: model output ready",
            "--fail-on-reset",
            "--reject-marker",
            "task_wdt:",
        ]
    )
    try:
        if monitor.wait() != 0:
            raise SystemExit("model verification failed")

    finally:
        if monitor.poll() is None:
            # Let check_qemu reap the emulator before deleting its card.
            monitor.terminate()
            monitor.wait()
        if (work / "verification.log").exists():
            os.replace(work / "verification.log", directory / f"{result_name}.log")
    # Only replace a previous successful output after the entire file was extracted.
    result = work / "result.bin"
    subprocess.run(["mcopy", "-i", str(card), "::OUTPUT.BIN", str(result)], check=True)
    result.replace(directory / f"{result_name}.bin")
