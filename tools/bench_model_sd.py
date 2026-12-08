"""Compare one and two cores on an SD fixture and verify every output against the host."""

import argparse
import hashlib
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def counters(line):
    return {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", line)}


def measurement(log, name, cores):
    lines = log.splitlines()
    result = next((s for s in lines if f"nomi: model={name} rc=" in s), "")
    dispatch = next((s for s in lines if "nomi: cores=" in s), "")
    counts = counters(result)
    if (
        counts.get("rc") != 0
        or counters(dispatch).get("cores") != cores
        or not any("nomi: model output ready" in s for s in lines)
    ):
        raise ValueError("incomplete inference or unexpected worker configuration")
    del counts["rc"]
    counts["parallel_jobs"] = counters(dispatch)["parallel_jobs"]
    profile = [counters(s) for s in lines if "nomi: file=" in s]
    if profile:
        counts["files"] = profile
    stages = {
        re.search(r"nomi: phase=(\S+)", s)[1]: counters(s)
        for s in lines
        if "nomi: phase=" in s
    }
    if stages:
        counts["stages"] = stages
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument(
        "fixture", type=Path, help="contains model.bin, input.bin and host output.bin"
    )
    p.add_argument("chip", choices=("esp32s3", "esp32p4"))
    p.add_argument("build", type=Path, help="contains merged-binary.bin")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--cores", type=int, choices=(1, 2), nargs="+", default=[1, 2])
    p.add_argument(
        "--timeout", type=int, default=14400, help="per inference, wall seconds"
    )
    p.add_argument("--esp-emu", default="esp-emu")
    args = p.parse_args()
    if args.rounds < 1 or len(set(args.cores)) != len(args.cores) or args.timeout <= 0:
        p.error("choose positive --rounds and --timeout and distinct --cores")
    fixture = args.fixture.resolve()
    expected = fixture / "output.bin"
    inputs = ["model.bin", "input.bin"]
    if (fixture / "cache.bin").is_file():
        inputs.append("cache.bin")
    files = [*inputs, "output.bin"]
    report = {
        "model": args.model,
        "chip": args.chip,
        "bytes": {f: (fixture / f).stat().st_size for f in files},
        "sha256": {f: digest(fixture / f) for f in files},
        "samples": [],
    }
    with tempfile.TemporaryDirectory(prefix=".nomi-bench-", dir=fixture) as temp:
        work = Path(temp)
        for name in inputs:
            (work / name).symlink_to(fixture / name)
        fw = work / "merged-binary.bin"
        shutil.copyfile(args.build / fw.name, fw)
        report["firmware_sha256"] = digest(fw)
        for round_index in range(args.rounds):
            for cores in args.cores[:: 1 if round_index % 2 == 0 else -1]:
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).with_name("run_model_sd.py")),
                        args.model,
                        str(work),
                        args.chip,
                        str(work),
                        "--cores",
                        str(cores),
                        "--timeout",
                        str(args.timeout),
                        "--esp-emu",
                        args.esp_emu,
                    ],
                    check=True,
                    stdout=sys.stderr,
                )
                base = args.chip if cores == 1 else f"{args.chip}-2c"
                output = work / f"{base}.bin"
                if digest(output) != report["sha256"]["output.bin"]:
                    raise ValueError(f"{base} output disagrees with {expected}")
                sample = measurement(
                    (work / f"{base}.log").read_text(), args.model, cores
                )
                if sample["output_written"] < output.stat().st_size:
                    raise ValueError("output length exceeds reported writes")
                report["samples"].append(
                    {"round": round_index + 1, "cores": cores, **sample}
                )
    report["median_elapsed_us"] = {
        str(c): statistics.median(
            s["elapsed_us"] for s in report["samples"] if s["cores"] == c
        )
        for c in args.cores
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
