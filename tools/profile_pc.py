"""Sample PCs in a separate ESP-EMU replay of an already verified operator."""

import csv
import hashlib
import json
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

from inference_profile import integer, parse_uart, require, validate


def display_names(rows):
    """Keep raw symbols for objdump, even when GNU c++filt can shorten Rust names."""
    raw = [row["symbol"] for row in rows]
    program = shutil.which("c++filt")
    if program and any(name.startswith("_R") for name in raw):
        try:
            result = subprocess.run(
                [program, "-i", "-s", "rust"],
                input="\n".join(raw) + "\n",
                text=True,
                capture_output=True,
                timeout=5,
                check=False,
            )
            names = result.stdout.splitlines()
            if result.returncode == 0 and len(names) == len(raw):
                return names
        except (OSError, subprocess.TimeoutExpired):
            pass
    return raw


def sampled_functions(events):
    """Sum only the entries actually exported by ESP-EMU, without estimating cycles."""
    require(
        isinstance(events, list) and all(isinstance(e, dict) for e in events),
        "invalid trace events",
    )
    histograms = [e for e in events if e.get("name") == "esp_emu_pc_histogram"]
    require(len(histograms) == 1, "expected one ESP-EMU PC histogram")
    samples = histograms[0]["args"]["samples"]
    require(
        isinstance(samples, list) and samples,
        "no PC samples, decrease --pc-period or increase --rounds",
    )
    seen = set()
    groups = defaultdict(list)
    for row in samples:
        require(isinstance(row, dict), "invalid PC sample")
        pc, count = row["pc"], row["n"]
        require(
            isinstance(pc, str) and re.fullmatch(r"0x[0-9a-fA-F]{1,8}", pc),
            "invalid PC",
        )
        require(
            int(pc, 16) not in seen and integer(count, 1),
            "duplicate PC or invalid sample count",
        )
        seen.add(int(pc, 16))
        name = row.get("fn") or pc
        require(isinstance(name, str), "invalid function name")
        groups[pc if name == "<unknown>" else name].append((count, pc))
    rows = []
    for name, hits in groups.items():
        count, pc = max(hits)
        rows.append(
            {
                "symbol": name,
                "retained_samples": sum(n for n, _ in hits),
                "retained_pcs": len(hits),
                "peak_pc": pc,
                "peak_samples": count,
            }
        )
    return sorted(rows, key=lambda r: (-r["retained_samples"], r["symbol"]))


def ranked_functions(events):
    rows = sampled_functions(events)
    for row, name in zip(rows, display_names(rows), strict=True):
        row["function"] = name
    return rows


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample_operator(args, work, report):
    # The temporary merged image still contains the exact verified request.
    # Let ESP-EMU finish writing its trace on --exit-on, unlike the fast
    # path that terminates the process on receipt of the UART marker.
    executable = shutil.which(args.esp_emu)
    require(
        executable
        and hashlib.sha256(Path(executable).read_bytes()).hexdigest()
        == report["emulator_sha256"],
        "emulator changed before PC sampling",
    )
    elf = work / "app.elf"
    elf_hash = hashlib.sha256(elf.read_bytes())
    image = work / "merged-binary.bin"
    trace = work / "pc-trace.json"
    period = args.pc_period or 3
    psram = report["nomi"]["target"]["psram_bytes"] // 1024**2
    cmd = [
        executable,
        "--chip",
        "esp32" + args.chip,
        "--psram-size",
        f"{psram}M",
        "--firmware",
        image,
        "--exit-on",
        "profile done",
        "--elf",
        elf,
        "--trace",
        trace,
        "--trace-pc-period",
        str(period),
    ]
    log = args.output / "pc.log"
    try:
        with log.open("xb") as file:
            proc = subprocess.run(
                cmd,
                stdout=file,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
                check=False,
            )
    except subprocess.TimeoutExpired as error:
        raise ValueError(f"PC sampling timed out, see {log}") from error
    require(proc.returncode == 0 and trace.is_file(), f"PC sampling failed, see {log}")
    recorded = log.read_text(errors="replace")
    require(
        recorded.count("application ELF #1 is its build") == 1,
        f"unconfirmed application ELF, see {log}",
    )
    require(
        len(re.findall(r"^rst:", recorded, re.MULTILINE)) <= 1
        and not any(
            s in recorded
            for s in (
                "Illegal instruction",
                "abort() was called",
                "panic'ed",
                "Stack canary watchpoint",
                "register dump:",
                "Guru Meditation",
            )
        ),
        f"PC replay crashed or restarted, see {log}",
    )
    engine = parse_uart(recorded)
    engine["firmware_sha256"] = report["nomi"]["firmware_sha256"]
    require(engine["target"] == report["nomi"]["target"], "PC replay target changed")
    # Check all sample digests and operator probes. Do not use these times
    # for the report, including when an emulator version adds trace overhead.
    validate({**report, "nomi": engine})
    rows = ranked_functions(json.loads(trace.read_text()))
    shutil.move(trace, args.output / trace.name)
    write_csv(args.output / "pc.csv", rows)
    metadata = {
        "format": "nomi-pc-samples-v1",
        "period_ticks": period,
        "elf_sha256": elf_hash.hexdigest(),
        "emulator_sha256": report["emulator_sha256"],
        "firmware_sha256": engine["firmware_sha256"],
        "pack_sha256": report["pack_sha256"],
        "input_sha256": report["input_sha256"],
        "operator": report["isolated"]["index"],
        "cores": report["cores"][0],
    }
    (args.output / "pc.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        f"PC samples | separate replay every {period} trace ticks | retained PCs only, includes startup and idle"
    )
    for i, row in enumerate(rows):
        if i < 8 or "nomi" in row["function"]:
            print(
                f"  {row['retained_samples']:8d}  {row['peak_pc']}  {row['function']}"
            )
