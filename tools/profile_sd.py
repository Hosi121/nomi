"""Rank the work outside SD callbacks in a saved bench_model_sd.py report."""

import argparse
import json
import statistics
from pathlib import Path


def representative(report, cores):
    samples = [sample for sample in report["samples"] if sample["cores"] == cores]
    if not samples:
        raise ValueError(f"no {cores}-core samples in the report")
    elapsed = [sample["elapsed_us"] for sample in samples]
    if min(elapsed) <= 0:
        raise ValueError("expected positive inference times")
    median = statistics.median(elapsed)
    # With an even sample count the median need not describe an actual boot.
    sample = min(samples, key=lambda s: abs(s["elapsed_us"] - median))
    return sample, median, len(samples)


def speedup(total, part):
    if not 0 <= part <= total:
        raise ValueError("component time exceeds the inference interval")
    return total / (total - part / 2)


def compare_inputs(before, after):
    for key in ["model", "chip"]:
        if before[key] != after[key]:
            raise ValueError(f"baseline uses a different {key}")
    for name in ["input.bin", "output.bin"]:
        if before["sha256"][name] != after["sha256"][name]:
            raise ValueError(f"baseline differs in {name}")
    if before["sha256"].get("cache.bin") != after["sha256"].get("cache.bin"):
        raise ValueError("baseline differs in cache.bin")


def display(report, cores, baseline):
    sample, median, count = representative(report, cores)
    total = sample["elapsed_us"]
    print(f"{report['model']} on {report['chip']}, {cores} cores")
    print(f"Median {median / 1e6:.3f} s across {count} boots")
    if baseline:
        other, old_median, _ = representative(baseline, cores)
        print(
            f"Measured change {old_median / 1e6:.3f} -> {median / 1e6:.3f} s, "
            f"{old_median / median:.3f}x speedup"
        )
        if baseline["sha256"]["model.bin"] != report["sha256"]["model.bin"]:
            print("Model archives have different SHA-256 digests.")
        print(
            f"Model bytes read {other['model_read']:,} -> {sample['model_read']:,} B, "
            f"peak Rust heap {other['peak_rust_heap']:,} -> {sample['peak_rust_heap']:,} B"
        )
    print(f"Profile from round {sample['round']}, elapsed {total / 1e6:.3f} s")
    if "files" in sample:
        io = sum(f["read_us"] + f["write_us"] for f in sample["files"])
        print(
            f"All timed file callbacks {io / 1e6:.3f} s ({io / total:.1%}), "
            f"2x faster callbacks would give {speedup(total, io):.3f}x overall"
        )
    stages = sample.get("stages", {})
    if not stages:
        print("Enable NOMI_MODEL_IO_PROFILE to collect named phase timings.")
        return

    rows = []
    covered = 0
    for name, stage in stages.items():
        wall = stage["elapsed_us"]
        io = stage["read_us"] + stage["write_us"]
        if not 0 <= io <= wall:
            raise ValueError(f"inconsistent I/O time in phase {name}")
        rows.append((wall - io, name, wall, io))
        covered += wall
    if covered > total:
        raise ValueError("named phases exceed the inference interval")
    print(
        "Phase                      Wall ms    File ms   Outside ms   Overall at 2x outside"
    )
    for outside, name, wall, io in sorted(rows, key=lambda r: -r[0]):
        print(
            f"{name:<24} {wall / 1000:9.2f} {io / 1000:10.2f} {outside / 1000:12.2f} "
            f"{speedup(total, outside):19.3f}x"
        )
    print(f"Time outside named phases {(total - covered) / 1000:.2f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--baseline", type=Path, help="compare matching inputs and output"
    )
    parser.add_argument("--cores", type=int, choices=(1, 2))
    args = parser.parse_args()
    try:
        report = json.loads(args.report.read_text())
        baseline = json.loads(args.baseline.read_text()) if args.baseline else None
        if baseline:
            compare_inputs(baseline, report)
        modes = sorted({s["cores"] for s in report["samples"]})
        if not modes:
            raise ValueError("report has no samples")
        for mode in [args.cores] if args.cores else modes:
            display(report, mode, baseline)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
