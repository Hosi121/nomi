"""Time SD language model generation and require exact logits on every ESP-EMU boot."""

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median

from bench_model_sd import counters, digest
from profile_storage import publish_record

PSRAM_MIB = {"esp32s3": 8, "esp32p4": 32}
VARIANTS = ("baseline", "candidate")
METRICS = ("first_us", "decode_us", "inference_us")
NO_SAVINGS = (0, 0, 0)
FORMAT = "nomi-llm-profile-v1"
FAULT = re.compile(r"task_wdt:|Guru Meditation|LLM FAIL|panic'ed|abort\(\) was called")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def config(path):
    values = {}
    for line in path.read_text().splitlines():
        if line.startswith("CONFIG_"):
            key, value = line.split("=", 1)
            require(key not in values, f"duplicate SDK option {key}")
            values[key] = value
    return values


def configuration(folder):
    configs = [config(folder / name / "sdkconfig") for name in VARIANTS]
    modes = [c.pop("CONFIG_NOMI_DUAL_CORE", "n") for c in configs]
    require(configs[0] == configs[1], "SDK settings differ beyond CONFIG_NOMI_DUAL_CORE")
    require(all(v in ("y", "n") for v in modes), "invalid dual-core setting")
    settings = configs[0]
    chip = settings["CONFIG_IDF_TARGET"].strip('"')
    require(chip in PSRAM_MIB, "unsupported target")
    count = int(settings["CONFIG_NOMI_GENERATE_TOKENS"])
    require(count >= 2, "configure at least two generation steps to measure decode")
    return {
        "chip": chip,
        "cpu_mhz": int(settings["CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ"]),
        "psram_mhz": int(settings["CONFIG_SPIRAM_SPEED"]),
        "tokens": count,
        "resident_limit": int(settings["CONFIG_NOMI_SD_WEIGHT_CACHE_MIB"]) << 20,
        "dual": dict(zip(VARIANTS, (v == "y" for v in modes))),
    }


def read_uart(log):
    text = log.read_text(errors="replace")
    require(not FAULT.search(text), f"{log}: firmware fault")
    require(len(re.findall(r"(?m)^rst:", text)) <= 1, f"{log}: repeated boot")
    return text


def sample(log, settings, variant):
    text = read_uart(log)

    def one(pattern):
        matches = re.findall(pattern, text)
        require(len(matches) == 1, f"{log}: missing or repeated {pattern}")
        return matches[0]

    def record(tag, keys):
        data = counters(one(r"nomi: " + re.escape(tag) + r"(.*)"))
        require(all(data.get(k, -1) >= 0 for k in keys.split()), f"{log}: invalid {tag}")
        return data

    chip = settings["chip"]
    require(one(r"Starting emulation \(chip=(\w+),") == chip, f"{log}: wrong chip")
    require("read-only" in one(r"SD card: (.*)"), f"{log}: expected a read-only SD card")
    hz = int(one(r"cpu_start: cpu freq: (\d+) Hz"))
    ram = int(one(r"esp_psram: Speed: (\d+)MHz"))
    require(hz == settings["cpu_mhz"] * 1_000_000 and ram == settings["psram_mhz"], f"{log}: clock mismatch")
    revision = one(r"boot: chip revision: (\S+)")
    start = record("LLM start ", "model arena io prefill setup_us")
    heap = record("heap since boot: ", "internal_total internal_min_free psram_total psram_min_free")
    require(heap["psram_total"] == PSRAM_MIB[chip] << 20, f"{log}: unexpected PSRAM size")
    limits = {}
    for name in ("internal", "psram"):
        used = heap[name + "_total"] - heap[name + "_min_free"]
        require(used >= 0, f"{log}: invalid heap high water mark")
        limits[name + "_upper_bytes"] = used
    result = record("LLM PASS ", "tokens logits status mismatches bit_differences")
    count = settings["tokens"]
    require(
        result["tokens"] == count and result["logits"] > 0 and result["logits"] % count == 0,
        f"{log}: expected complete LOGITS.F32 verification on the SD card",
    )
    require(
        result["status"] == result["mismatches"] == result["bit_differences"] == 0,
        f"{log}: generation failed or logits differ",
    )
    worker = {}
    if settings["dual"][variant]:
        worker = record("weight pipeline ", "jobs free_stack")
        require(worker["jobs"] > 0, f"{log}: no overlapping jobs")
    else:
        require("nomi: weight pipeline " not in text, f"{log}: unexpected worker")
    limit = settings["resident_limit"]
    resident = 0
    if limit:
        resident = record("resident weight ", "bytes")["bytes"]
        require(resident == min(limit, start["model"]), f"{log}: weight cache unavailable")
    else:
        require("nomi: resident weight " not in text, f"{log}: unexpected cache")
    steps = [counters(line) for line in re.findall(r"nomi: (step=.*)", text)]
    require(len(steps) == count, f"{log}: incomplete generation")
    previous = start["setup_us"]
    for i, s in enumerate(steps):
        keys = "token model_bytes reads elapsed_us read_us yield_us other_us request_us"
        require(
            s.get("step") == i and all(s.get(k, -1) >= 0 for k in keys.split()),
            f"{log}: invalid or out-of-order step {i}",
        )
        require(
            s["token"] < result["logits"] // count
            and s["elapsed_us"] > 0
            and s["elapsed_us"] == s["read_us"] + s["yield_us"] + s["other_us"]
            and previous + s["elapsed_us"] <= s["request_us"],
            f"{log}: inconsistent step {i}",
        )
        previous = s["request_us"]
    # Each callback checks the preceding logits on the card. The elapsed
    # counters exclude these checks. The request clock includes them.
    return {
        "revision": revision,
        "start": start,
        "resident_bytes": resident,
        "logits": result["logits"],
        "steps": steps,
        "first_us": steps[0]["request_us"],
        "decode_us": median(s["elapsed_us"] for s in steps[1:]),
        "inference_us": sum(s["elapsed_us"] for s in steps),
        "read_us": sum(s["read_us"] for s in steps),
        "yield_us": sum(s["yield_us"] for s in steps),
        **limits,
        **worker,
    }


def check_workload(samples, savings=NO_SAVINGS):
    require(
        len(savings) == 3 and all(type(n) is int and n >= 0 for n in savings),
        "expected three nonnegative byte counts",
    )
    reference = None
    for name, boot in samples:
        # Only the specified byte differences are allowed, on every boot.
        # No decode-step traffic or token can change.
        reads, scratch, arena = savings if name == "candidate" else NO_SAVINGS
        start = boot["start"]
        identity = (
            boot["revision"],
            boot["logits"],
            boot["resident_bytes"],
            (start["model"], start["arena"] + arena, start["io"], start["prefill"] + scratch),
            [
                (s["token"], s["model_bytes"] + (reads if i == 0 else 0))
                for i, s in enumerate(boot["steps"])
            ],
        )
        if reference is None:
            reference = identity
        require(identity == reference, "board revision, memory, token IDs or weight traffic differ")


def compare(groups, savings=NO_SAVINGS):
    check_workload(((name, boot) for name in VARIANTS for boot in groups[name]), savings)
    result = {}
    for key in METRICS:
        before, after = [median(boot[key] for boot in groups[name]) for name in VARIANTS]
        result[key] = {
            "baseline": before,
            "candidate": after,
            "speedup": before / after,
            "change_pct": (after / before - 1) * 100,
        }
    return result


def boot_id(folder, name, number):
    return folder / name / f"boot-{number}"


def identity(folder, card, emulator, rounds):
    pins = {
        f"{name}/{file}": digest(folder / name / file)
        for name in VARIANTS
        for file in ("merged-binary.bin", "sdkconfig")
    }
    return {
        "format": FORMAT,
        "sd_sha256": digest(card),
        "emulator_sha256": digest(emulator),
        "rounds": rounds,
        "files": pins,
        "settings": configuration(folder),
    }


def boot_record(folder, name, number, manifest):
    boot = boot_id(folder, name, number)
    log = boot / "verification.log"
    data = sample(log, manifest["settings"], name)
    return {
        "variant": name,
        "boot": number,
        "manifest_sha256": digest(folder / "manifest.json"),
        "uart_sha256": digest(log),
        "sample": data,
    }


def replay_boot(folder, name, number, manifest):
    boot = boot_id(folder, name, number)
    saved = json.loads((boot / "boot.json").read_text())
    record = boot_record(folder, name, number, manifest)
    require(saved == record, f"{boot}: evidence changed")
    return record


def read_manifest(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    require(
        manifest["format"] == FORMAT and type(manifest["rounds"]) is int and manifest["rounds"] > 0,
        "invalid profile manifest",
    )
    for field in ("sd_sha256", "emulator_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", manifest[field]), f"invalid {field}")
    require(manifest["settings"] == configuration(folder), "SDK settings changed")
    for name in VARIANTS:
        for file in ("merged-binary.bin", "sdkconfig"):
            require(
                digest(folder / name / file) == manifest["files"][f"{name}/{file}"],
                f"{name}: firmware or SDK configuration changed",
            )
    return manifest


def audit(folder, savings=NO_SAVINGS):
    manifest = read_manifest(folder)
    groups = {
        name: [replay_boot(folder, name, i, manifest)["sample"] for i in range(1, manifest["rounds"] + 1)]
        for name in VARIANTS
    }
    report = {"manifest": manifest, "runs": groups, "medians": compare(groups, savings)}
    if any(savings):
        report["expected_savings_bytes"] = list(savings)
    return report


def checked_summary(folder, savings=None):
    saved = json.loads((folder / "summary.json").read_text())
    require(isinstance(saved, dict), "invalid summary")
    if savings is None:
        savings = saved.get("expected_savings_bytes", NO_SAVINGS)
        require(isinstance(savings, (tuple, list)), "invalid saved byte counts")
    report = audit(folder, savings)
    require(saved == report, "summary changed")
    return report


def compare_captures(earlier, later, savings=NO_SAVINGS):
    """Compare endpoints of two complete captures, keeping each manifest intact."""
    before, after = checked_summary(earlier), checked_summary(later)
    left, right = before["manifest"], after["manifest"]
    for key in ("sd_sha256", "emulator_sha256", "rounds"):
        require(left[key] == right[key], f"captures differ in {key}")
    require(
        left["files"]["baseline/sdkconfig"] == right["files"]["candidate/sdkconfig"],
        "selected boots use different SDK configurations",
    )
    groups = {"baseline": before["runs"]["baseline"], "candidate": after["runs"]["candidate"]}
    report = {
        "runs": groups,
        "medians": compare(groups, savings),
        "firmware": {
            name: manifest["files"][f"{name}/merged-binary.bin"]
            for name, manifest in zip(VARIANTS, (left, right))
        },
    }
    if any(savings):
        report["expected_savings_bytes"] = list(savings)
    return report


def step_breakdown(runs):
    """Average additive counters over boots, separately for first and later tokens."""
    for phase, span in (("first step", slice(1)), ("decode/token", slice(1, None))):
        steps = [step for boot in runs for step in boot["steps"][span]]
        totals = {
            key: sum(step[key] for step in steps)
            for key in ("model_bytes", "reads", "elapsed_us", "read_us", "yield_us", "other_us")
        }
        yield phase, {
            **{key: total / len(steps) for key, total in totals.items()},
            "read_pct": 100 * totals["read_us"] / totals["elapsed_us"],
        }


def display_breakdown(groups):
    print("Step means excluding setup and logit checks. Storage reads can overlap worker compute.")
    for name, runs in groups.items():
        psram = max(boot["psram_upper_bytes"] for boot in runs)
        print(f"{name}  resident {runs[0]['resident_bytes']:,} B  PSRAM peak <= {psram:,} B")
        for phase, row in step_breakdown(runs):
            print(
                f"  {phase:12}  {row['elapsed_us'] / 1e6:.6f} s"
                f"  read {row['read_us'] / 1e6:.6f} s ({row['read_pct']:.1f}%)"
                f"  yield {row['yield_us'] / 1e6:.6f} s  other {row['other_us'] / 1e6:.6f} s"
                f"  {row['model_bytes']:,.1f} B in {row['reads']:,.1f} reads"
            )


def display(report, args):
    if "firmware" in report:
        print("Separate captures, compared firmware SHA-256")
        for name, sha in report["firmware"].items():
            print(f"{name}  {sha}")
    if "expected_savings_bytes" in report:
        reads, scratch, arena = report["expected_savings_bytes"]
        print(f"Verified savings per boot, first-step reads {reads:,} B, "
              f"prompt scratch {scratch:,} B, decoder arena {arena:,} B")
    for name, runs in report["runs"].items():
        r = runs[0]
        used = max(boot["internal_upper_bytes"] for boot in runs)
        stack = min((b["free_stack"] for b in runs if "free_stack" in b), default=None)
        print(
            f"{name}  {len(runs)} boots  {r['logits']} exact logits/boot  internal peak {used} B"
            + (f"  worker stack free >= {stack} B" if stack is not None else "")
        )
        require(stack is None or stack >= args.min_worker_stack_bytes, f"{name}: worker stack below limit")
    for key, row in report["medians"].items():
        delta = row["candidate"] - row["baseline"]
        # Even token counts can give half-microsecond medians. Show the
        # difference explicitly when a strict gate can reject a printed 0.00%.
        detail = f" ({delta:+,} us)" if delta and abs(row["change_pct"]) < 0.005 else ""
        print(
            f"{key[:-3]}  {row['baseline'] / 1e6:.6f} -> {row['candidate'] / 1e6:.6f} s"
            f"  {row['speedup']:.3f}x  {row['change_pct']:+.2f}%{detail}"
        )
    if args.breakdown:
        display_breakdown(report["runs"])
    if args.csv:
        with args.csv.open("x", newline="") as file:
            writer = None
            for name, boots in report["runs"].items():
                for i, boot in enumerate(boots, 1):
                    for step in boot["steps"]:
                        row = dict(variant=name, boot=i, **step)
                        if writer is None:
                            writer = csv.DictWriter(file, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
    if args.max_regression_pct is not None:
        for key, result in report["medians"].items():
            require(result["change_pct"] <= args.max_regression_pct, f"{key}: regression exceeds limit")


def verified_prefix(source, manifest, savings=NO_SAVINGS):
    """Reuse only complete, consecutive boots from an interrupted capture."""
    if source is None:
        return {}
    require(read_manifest(source) == manifest, "different capture inputs")
    return completed_boots(source, manifest, savings)


def completed_boots(source, manifest, savings=NO_SAVINGS):
    records = {}
    missing = False
    for i in range(1, manifest["rounds"] + 1):
        for name in VARIANTS:
            boot = boot_id(source, name, i)
            if (boot / "boot.json").exists():
                require(not missing, f"{boot}: gap before completed boot")
                records[name, i] = replay_boot(source, name, i, manifest)
            else:
                missing = True
                log = boot / "verification.log"
                if log.is_file() and "nomi: LLM PASS" in read_uart(log):
                    # Do not silently retry a completed but inexact result.
                    sample(log, manifest["settings"], name)
    check_workload(((key[0], record["sample"]) for key, record in records.items()), savings)
    if (source / "summary.json").exists():
        checked_summary(source, savings)
    return records


def progress(folder, savings=NO_SAVINGS):
    """Report individual verified boots without publishing a partial comparison."""
    manifest = read_manifest(folder)
    records = completed_boots(folder, manifest, savings)
    total = len(VARIANTS) * manifest["rounds"]
    print(f"{folder}  {len(records)}/{total} verified boots")
    for (name, i), record in records.items():
        boot = record["sample"]
        times = "  ".join(f"{key[:-3]} {boot[key] / 1e6:.6f} s" for key in METRICS)
        print(f"  {name} {i}  {boot['logits']} exact logits  {times}")


def capture(args):
    folder = args.folder
    exe = shutil.which(args.esp_emu)
    require(exe is not None, f"cannot find {args.esp_emu}")
    emulator = Path(exe).resolve()
    card = args.sd.resolve(strict=True)
    folder.mkdir(parents=True, exist_ok=False)
    for name in VARIANTS:
        dest = folder / name
        dest.mkdir()
        build = getattr(args, name)
        for file in ("merged-binary.bin", "sdkconfig"):
            shutil.copyfile(build / file, dest / file)
    manifest = identity(folder, card, emulator, args.rounds)
    records = verified_prefix(args.resume_from, manifest, args.expect_saved_bytes)
    publish_record(folder / "manifest.json", json.dumps(manifest, indent=2))
    chip = manifest["settings"]["chip"]
    for i in range(1, args.rounds + 1):
        for name in VARIANTS:
            boot = boot_id(folder, name, i)
            boot.mkdir()
            (boot / "merged-binary.bin").symlink_to("../merged-binary.bin")
            if (name, i) in records:
                old = boot_id(args.resume_from, name, i)
                shutil.copyfile(old / "verification.log", boot / "verification.log")
                record = boot_record(folder, name, i, manifest)
                require(record == records[name, i], f"{old}: evidence changed during copy")
                publish_record(boot / "boot.json", json.dumps(record, indent=2))
                print(f"reused verified {name} boot {i}", file=sys.stderr)
                continue
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("check_qemu.py")),
                    str(boot),
                    "--esp-emu",
                    str(emulator),
                    "--chip",
                    chip,
                    "--psram-mib",
                    str(PSRAM_MIB[chip]),
                    "--sd",
                    str(card),
                    "--timeout",
                    str(args.timeout),
                    "--marker",
                    "nomi: LLM PASS",
                    "--fail-on-reset",
                    "--reject-marker",
                    "task_wdt:",
                ],
                check=True,
            )
            record = boot_record(folder, name, i, manifest)
            publish_record(boot / "boot.json", json.dumps(record, indent=2))
    require(manifest == identity(folder, card, emulator, args.rounds), "capture inputs changed")
    report = audit(folder, args.expect_saved_bytes)
    publish_record(folder / "summary.json", json.dumps(report, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run", help="compare two directories built with idf.py merge-bin")
    run.add_argument("baseline", type=Path)
    run.add_argument("candidate", type=Path)
    run.add_argument("--sd", type=Path, required=True, help="read-only card image including LOGITS.F32")
    run.add_argument("--esp-emu", default="esp-emu")
    run.add_argument("--rounds", type=int, default=3)
    run.add_argument("--timeout", type=int, default=14400, help="wall seconds per boot")
    run.add_argument("--resume-from", type=Path, help="reuse the verified prefix of an earlier capture")
    recheck = commands.add_parser("recheck", help="reconstruct the comparison from saved UART logs")
    recheck.add_argument(
        "--baseline-from", type=Path, metavar="EARLIER",
        help="compare the baseline in EARLIER to this candidate after auditing both complete captures",
    )
    status = commands.add_parser("progress", help="verify finished boots while a capture is running")
    status.add_argument("folders", type=Path, nargs="+")
    for parser in (run, recheck, status):
        parser.add_argument(
            "--expect-saved-bytes", type=int, nargs=3, default=NO_SAVINGS,
            metavar=("FIRST_READS", "PREFILL", "ARENA"),
            help="exact reductions in first-step weight bytes, prompt scratch and decoder arena",
        )
    for parser in (run, recheck):
        parser.add_argument("folder", type=Path)
        parser.add_argument("--csv", type=Path, help="new file for each boot's individual steps")
        parser.add_argument("--breakdown", action="store_true",
                            help="show mean storage, yield and remaining time per first and later token")
        parser.add_argument("--min-worker-stack-bytes", type=int, default=512)
        parser.add_argument("--max-regression-pct", type=float, help="limit for each latency median")
    args = p.parse_args()
    try:
        require(min(args.expect_saved_bytes) >= 0, "byte savings must be nonnegative")
        if args.action == "progress":
            for folder in args.folders:
                progress(folder, args.expect_saved_bytes)
            return
        if args.min_worker_stack_bytes < 0 or (
            args.max_regression_pct is not None
            and (not math.isfinite(args.max_regression_pct) or args.max_regression_pct < 0)
        ):
            p.error("limits must be finite and nonnegative")
        if args.action == "run":
            require(args.rounds > 0 and args.timeout > 0, "rounds and timeout must be positive")
            report = capture(args)
        elif args.baseline_from:
            report = compare_captures(args.baseline_from, args.folder, args.expect_saved_bytes)
        else:
            report = checked_summary(args.folder, args.expect_saved_bytes)
        display(report, args)
    except (KeyError, OSError, TypeError, ValueError, subprocess.CalledProcessError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
