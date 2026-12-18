"""Replay an SD request for PC samples, keeping traced boots out of timing medians."""

import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench_model_sd import digest, sample_from
from inference_profile import digest as is_digest
from inference_profile import integer, require
from profile_pc import ranked_functions, write_csv
from profile_storage import model_card, publish_folder


def histogram(stream):
    # ESP-EMU 1.5.0 writes one event per line. Long runs can produce
    # millions of task switches. Retain only the emulator's PC histogram.
    events = []
    end = b""
    for line in stream:
        if b'"esp_emu_pc_histogram"' in line:
            events.append(line)
        if line.strip():
            end = line
    require(
        end.strip() == b"]" and len(events) == 1, "incomplete or ambiguous PC trace"
    )
    return [json.loads(events[0].rstrip().removesuffix(b","))]


def trace(cmd, work, log, timeout):
    def run(target, **kwargs):
        with log.open("xb") as output:
            try:
                subprocess.run(
                    [*cmd, "--trace", target],
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    check=True,
                    **kwargs,
                )
            except subprocess.TimeoutExpired as exc:
                raise ValueError("SD PC replay timed out") from exc

    if sys.platform == "linux" and Path("/proc/self/fd").is_dir():
        # Drain while the emulator writes. Closing our writer on every
        # exit lets the reader finish even if the guest fails to boot.
        read, write = os.pipe()
        with os.fdopen(read, "rb") as stream, ThreadPoolExecutor(1) as pool:
            with os.fdopen(write, "wb"):
                result = pool.submit(histogram, stream)
                run(f"/proc/self/fd/{write}", pass_fds=(write,))
            return result.result()
    path = work / "trace.json"
    run(path)
    with path.open("rb") as stream:
        return histogram(stream)


def record(folder, info, reference, elf_hash, period):
    require(integer(period, 1), "expected a positive PC period")
    require(is_digest(elf_hash), "invalid application ELF hash")
    cores = reference["cores"]
    sample = sample_from(folder / "guest", info, cores, 0)
    log = (folder / "guest.log").read_text()
    require(
        log.count("application ELF #1 is its build") == 1, "unconfirmed application ELF"
    )
    require(
        "Illegal instruction" not in log and "Stack canary watchpoint" not in log,
        "PC replay failed",
    )
    for key in (
        "manifest_sha256",
        "model_read",
        "input_read",
        "output_written",
        "parallel_jobs",
    ):
        require(
            sample[key] == reference[key], f"PC replay differs from timed boot in {key}"
        )
    return {
        "format": "nomi-sd-pc-v1",
        "period_ticks": period,
        "elf_sha256": elf_hash,
        "sample": sample,
        "histogram_sha256": digest(folder / "histogram.json"),
        "csv_sha256": digest(folder / "pc.csv"),
    }


def recheck(folder, info, reference, elf_hash=None, period=None):
    saved = json.loads((folder / "pc.json").read_text())
    actual = record(
        folder,
        info,
        reference,
        saved["elf_sha256"] if elf_hash is None else elf_hash,
        saved["period_ticks"] if period is None else period,
    )
    require(saved == actual, f"changed SD PC evidence in {folder}")
    rows = ranked_functions(json.loads((folder / "histogram.json").read_text()))
    return saved["period_ticks"], rows


def sample_boot(args, info, work, emulator, reference):
    cores = reference["cores"]
    folder = args.capture / f"pc-{cores}c"
    elf = args.pc_elf.resolve(strict=True)
    elf_hash = digest(elf)
    period = args.pc_period or 97
    if folder.exists():
        recheck(folder, info, reference, elf_hash, period)
        return
    firmware = work / "merged-binary.bin"
    with tempfile.TemporaryDirectory(dir=args.capture) as temp:
        private = Path(temp)
        dest = private / "result"
        dest.mkdir()
        with model_card(private, work, args.model, cores) as card:
            cmd = [
                emulator,
                "--chip",
                args.chip,
                "--psram-size",
                "8M" if args.chip == "esp32s3" else "32M",
                "--firmware",
                firmware,
                "--sd",
                card,
                "--elf",
                elf,
                "--trace-pc-period",
                str(period),
                "--exit-on",
                "model output ready",
            ]
            events = trace(cmd, private, dest / "guest.log", args.timeout)
            subprocess.run(
                ["mcopy", "-i", card, "::OUTPUT.BIN", dest / "guest.bin"], check=True
            )
        require(digest(elf) == elf_hash, "application ELF changed during PC replay")
        require(
            digest(emulator) == info["emulator_sha256"],
            "emulator changed during PC replay",
        )
        require(
            digest(firmware) == info["firmware_sha256"],
            "firmware changed during PC replay",
        )
        for name, sha in info["sha256"].items():
            require(
                digest(args.fixture / name) == sha, f"{name} changed during PC replay"
            )
        (dest / "histogram.json").write_text(json.dumps(events) + "\n")
        write_csv(dest / "pc.csv", ranked_functions(events))
        data = record(dest, info, reference, elf_hash, period)
        (dest / "pc.json").write_text(json.dumps(data, indent=2) + "\n")
        publish_folder(dest, folder)
