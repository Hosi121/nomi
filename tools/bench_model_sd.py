"""Compare SD firmware or core counts and verify every boot against the host."""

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

from profile_storage import publish_folder, publish_record


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def counters(line):
    pairs = re.findall(r"(\w+)=(-?\d+)(?=\s|$)", line)
    values = {key: int(value) for key, value in pairs}
    if len(pairs) != len(values):
        raise ValueError("duplicate counter in SD log")
    return values


STREAM_COUNTERS = (
    "stream_buffer",
    "stream_bytes",
    "stream_calls",
    "stream_us",
    "stream_max_us",
)


STAGED_COUNTERS = (
    "staged_calls",
    "staged_bytes",
    "staged_prefix",
    "staged_us",
    "staged_max_us",
)


def _check_staged_reads(f):
    # The worker consumes the previous tile. The calling task owns this
    # read, which is disjoint from the separate model stream.
    calls, total, peak = f["staged_calls"], f["staged_us"], f["staged_max_us"]
    if (
        not 0 < calls <= f["staged_prefix"] <= f["staged_bytes"]
        or calls + f.get("stream_calls", 0) > f["calls"]
        or f["staged_bytes"] + f.get("stream_bytes", 0) > f["read_bytes"]
        or total + f.get("stream_us", 0) > f["read_us"]
        or not peak <= total <= peak * calls
    ):
        raise ValueError("invalid staged read counters")


def _check_model_stream(f):
    calls, total, peak = f["stream_calls"], f["stream_us"], f["stream_max_us"]
    if (
        f["file"] != 0
        or bool(f["stream_buffer"]) != bool(calls)
        or bool(f["stream_bytes"]) != bool(calls)
        or not calls <= f["stream_bytes"] <= f["read_bytes"]
        or calls > f.get("calls", calls)
        or not peak <= total <= f["read_us"]
        or peak * calls < total
    ):
        raise ValueError("invalid model stream counters")


PHASE_IO = ("read_bytes", "write_bytes", "model_bytes", "model_us")


def _check_phase_io(stages, files):
    # The runner enters "input" before opening the archive. File zero is
    # already included in phase reads. Require exact coverage on new logs.
    for name, phase in stages.items():
        if (
            phase["model_bytes"] > phase["read_bytes"]
            or phase["model_us"] > phase["read_us"]
        ):
            raise ValueError(f"model reads exceed phase reads in {name}")
    for field, source in (
        ("model_bytes", "read_bytes"),
        ("model_us", "read_us"),
        ("read_bytes", "read_bytes"),
        ("write_bytes", "write_bytes"),
        ("read_us", "read_us"),
        ("write_us", "write_us"),
    ):
        total = sum(
            f[source] for f in files if not field.startswith("model_") or f["file"] == 0
        )
        if sum(p[field] for p in stages.values()) != total:
            raise ValueError(f"phase totals disagree with files for {field}")


def validate_sample(sample):
    """Check the nested intervals and byte counters, including non-median boots."""

    def require(values, keys):
        if not isinstance(values, dict) or any(
            type(values.get(k)) is not int or values[k] < 0 for k in keys.split()
        ):
            raise ValueError(f"missing or invalid SD counters in {keys}")

    require(
        sample,
        "elapsed_us peak_rust_heap model_read input_read output_written parallel_jobs",
    )
    total = sample["elapsed_us"]
    if total == 0:
        raise ValueError("expected a positive inference time")
    files = sample.get("files", [])
    if not isinstance(files, list):
        raise TypeError("expected a list of file counters")
    traffic = {}
    for f in files:
        require(f, "file read_bytes write_bytes read_us write_us")
        for key in ("calls", "seeks", "written_extent"):
            if key in f:
                require(f, key)
        if "written_extent" in f and bool(f["written_extent"]) != bool(f["write_bytes"]):
            raise ValueError("file write extent disagrees with write traffic")
        if "calls" in f and f.get("seeks", 0) > f["calls"]:
            raise ValueError("file seeks exceed file calls")
        if any(k in f for k in STREAM_COUNTERS):
            require(f, " ".join(STREAM_COUNTERS))
            _check_model_stream(f)
        if any(k in f for k in STAGED_COUNTERS):
            require(f, "calls " + " ".join(STAGED_COUNTERS))
            _check_staged_reads(f)
        if f["file"] in traffic:
            raise ValueError("duplicate file counters")
        traffic[f["file"]] = f
    if files:
        for index, field, summary in (
            (0, "read_bytes", "model_read"),
            (1, "read_bytes", "input_read"),
            (2, "write_bytes", "output_written"),
        ):
            if traffic.get(index, {}).get(field) != sample[summary]:
                raise ValueError(f"file counters disagree with {summary}")
    stages = sample.get("stages", {})
    if not isinstance(stages, dict):
        raise TypeError("expected named SD phases")
    for name, phase in stages.items():
        require(phase, "elapsed_us read_us write_us visits")
        if (
            not name
            or not phase["visits"]
            or phase["read_us"] + phase["write_us"] > phase["elapsed_us"]
        ):
            raise ValueError(f"inconsistent counters in phase {name}")
    if any(key in p for p in stages.values() for key in PHASE_IO):
        for phase in stages.values():
            require(phase, " ".join(PHASE_IO))
        _check_phase_io(stages, files)
    if any("peak_rust_heap" in p for p in stages.values()):
        for phase in stages.values():
            require(phase, "peak_rust_heap")
        if max(p["peak_rust_heap"] for p in stages.values()) != sample["peak_rust_heap"]:
            raise ValueError("phase heap peaks disagree with the inference peak")
    covered = sum(p["elapsed_us"] for p in stages.values())
    if covered > total:
        raise ValueError("named phases exceed the inference interval")
    io = sum(f["read_us"] + f["write_us"] for f in files)
    if io > total:
        raise ValueError("file callbacks exceed the inference interval")
    for kind in ("read_us", "write_us"):
        if sum(p[kind] for p in stages.values()) > sum(f[kind] for f in files):
            raise ValueError(f"phases exceed total {kind}")
    covered_io = sum(p["read_us"] + p["write_us"] for p in stages.values())
    if io - covered_io > total - covered:
        raise ValueError("unattributed file callbacks exceed time outside named phases")


def measurement(log, name, cores):
    lines = re.sub(r"\x1b\[[\d;]*m", "", log).splitlines()
    booted = False
    for number, line in enumerate(lines, 1):
        reset = line.lstrip().startswith("rst:")
        if "task_wdt:" in line:
            raise ValueError(f"task watchdog invalidates SD timing at UART line {number}")
        if (reset and booted) or any(
            fault in line for fault in ("Guru Meditation", "panic'ed", "abort() was called", "register dump:")
        ):
            raise ValueError(f"crash or restart at UART line {number}")
        booted |= reset or "nomi:" in line

    def one(marker):
        hits = [i for i, line in enumerate(lines) if marker in line]
        if len(hits) != 1:
            raise ValueError(f"expected a single {marker} record")
        return hits[0]

    start = one("nomi: starting model=")
    result = one("nomi: model=")
    dispatch = one("nomi: cores=")
    counts = counters(lines[result])
    workers = counters(lines[dispatch])
    if (
        not start < dispatch < result < one("nomi: model output ready")
        or not lines[start].rstrip().endswith(f"nomi: starting model={name}")
        or f"nomi: model={name} rc=" not in lines[result]
        or counts.get("rc") != 0
        or workers.get("cores") != cores
    ):
        raise ValueError("incomplete inference or unexpected worker configuration")
    del counts["rc"]
    counts["parallel_jobs"] = workers.get("parallel_jobs")
    for index, line in enumerate(lines):
        if "nomi: phase=" in line and not start < index < dispatch:
            raise ValueError("phase outside the SD profile")
        if "nomi: file=" in line and not dispatch < index < result:
            raise ValueError("file counters outside the SD profile")
    profile = [counters(s) for s in lines if "nomi: file=" in s]
    if profile:
        counts["files"] = profile
    stages = {}
    for line in lines:
        if "nomi: phase=" in line:
            phase = line.split("nomi: phase=", 1)[1].partition(" ")[0]
            if phase in stages:
                raise ValueError(f"duplicate phase {phase}")
            stages[phase] = counters(line)
            if line.count("peak_rust_heap=") != int("peak_rust_heap" in stages[phase]):
                raise ValueError(f"malformed heap counter in phase {phase}")
    if stages:
        counts["stages"] = stages
    validate_sample(counts)
    return counts


def sample_from(base, info, cores, number):
    output = base.with_suffix(".bin")
    if (
        output.stat().st_size != info["bytes"]["output.bin"]
        or digest(output) != info["sha256"]["output.bin"]
    ):
        raise ValueError(f"{base} output disagrees with host")
    uart = base.with_suffix(".log")
    counts = measurement(uart.read_text(), info["model"], cores)
    if counts["output_written"] < output.stat().st_size:
        raise ValueError("output length exceeds reported writes")
    return {
        "round": number,
        "cores": cores,
        "manifest_sha256": fingerprint(info),
        "uart_sha256": digest(uart),
        **counts,
    }


def fingerprint(info):
    return hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()


def schedule(info):
    cores = info["cores"]
    if (
        type(info["rounds"]) is not int
        or info["rounds"] <= 0
        or not (
            isinstance(cores, list)
            and cores
            and all(type(c) is int and c in (1, 2) for c in cores)
            and len(set(cores)) == len(cores)
        )
    ):
        raise ValueError("invalid round count or core list")
    for r in range(info["rounds"]):
        for count in cores[:: 1 if r % 2 == 0 else -1]:
            yield r + 1, count


def completed(info, samples):
    timings = {
        str(c): statistics.median(s["elapsed_us"] for s in samples if s["cores"] == c)
        for c in info["cores"]
    }
    return {**info, "samples": samples, "median_elapsed_us": timings}


def replay(folder, info, cores, number):
    sample = sample_from(folder / "guest", info, cores, number)
    if sample != json.loads((folder / "sample.json").read_text()):
        raise ValueError(f"changed SD capture in {folder}")
    return sample


def read_manifest(path):
    info = json.loads((path / "manifest.json").read_text())
    if not isinstance(info, dict) or info.get("format") != "nomi-sd-profile-v1":
        raise ValueError("unknown SD capture format")
    return info


def load_capture(path):
    """Recompute every boot from its UART and the actual output file."""
    info = read_manifest(path)
    samples = [replay(path / f"round-{r}-{c}c", info, c, r) for r, c in schedule(info)]
    return completed(info, samples)


def save_boot(folder, base, sample):
    # Publish only complete boots. A cancelled copy cannot be reused.
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        partial = Path(tmp) / "boot"
        partial.mkdir()
        for ext in (".log", ".bin"):
            shutil.copyfile(base.with_suffix(ext), partial / ("guest" + ext))
        (partial / "sample.json").write_text(json.dumps(sample, indent=2) + "\n")
        publish_folder(partial, folder)


def save_failure(folder, base, info, number, cores, error):
    """Keep diagnostics outside the set of resumable boots."""
    failed = Path(tempfile.mkdtemp(dir=folder.parent, prefix=f"failed-{folder.name}-"))
    record = {
        "format": "nomi-sd-failure-v1",
        "manifest_sha256": fingerprint(info),
        "round": number,
        "cores": cores,
        "error": type(error).__name__,
        "reason": str(error),
        "sha256": {},
    }
    if isinstance(error, subprocess.CalledProcessError):
        record["returncode"] = error.returncode
        if error.stderr:
            (failed / "runner.log").write_bytes(error.stderr)
            print(error.stderr.decode(errors="replace"), file=sys.stderr, end="")
    for ext in (".log", ".bin"):
        path = base.with_suffix(ext)
        if path.is_file():
            shutil.copyfile(path, failed / ("guest" + ext))
    for path in failed.iterdir():
        record["sha256"][path.name] = digest(path)
    publish_record(failed / "failure.json", json.dumps(record, indent=2) + "\n")
    print(f"failed SD boot saved in {failed}", file=sys.stderr)


def run_boot(args, info, work, emulator, number, cores, base):
    child = subprocess.run(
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
            emulator,
        ],
        check=True,
        stdout=sys.stderr,
        stderr=subprocess.PIPE if args.capture else None,
    )
    if child.stderr:
        print(child.stderr.decode(errors="replace"), file=sys.stderr, end="")
    if (
        digest(emulator) != info["emulator_sha256"]
        or digest(work / "merged-binary.bin") != info["firmware_sha256"]
    ):
        raise ValueError("emulator or firmware changed during inference")
    # Each side may link its own model. The expected output is always the
    # host reference in the common fixture, never the freshly produced file.
    if any(
        digest((args.fixture if f == "output.bin" else work) / f) != sha
        for f, sha in info["sha256"].items()
    ):
        raise ValueError("fixture changed during inference")
    return sample_from(base, info, cores, number)


def settings(build):
    config = build / "sdkconfig"
    cache = build / "CMakeCache.txt"
    options = {}
    if cache.is_file():
        for line in cache.read_text().splitlines():
            key, _, value = line.partition("=")
            key = key.partition(":")[0]
            if key.startswith("NOMI_MODEL"):
                options[key] = value
            if key == "SDKCONFIG" and value:
                config = build / value
                if not config.is_file():
                    # An adjacent sdkconfig may belong to a different build.
                    print(
                        f"warning: {cache} points to missing SDKCONFIG {config}. "
                        "Without its hash this run cannot be used for paired comparisons.",
                        file=sys.stderr,
                    )
    return {
        "sdkconfig_sha256": digest(config) if config.is_file() else None,
        "options": options,
    }


def collect_boot(args, info, work, emulator, number, cores, capture):
    if capture:
        folder = capture / f"round-{number}-{cores}c"
        if folder.exists():
            sample = replay(folder, info, cores, number)
            print(f"reused verified {folder.name}", file=sys.stderr)
            return sample
        failures = sum(1 for _ in capture.glob(f"failed-{folder.name}-*"))
        if failures:
            print(
                f"retrying {folder.name} after {failures} failed boot(s)",
                file=sys.stderr,
            )
    base = work / (args.chip if cores == 1 else f"{args.chip}-2c")
    # run_model_sd preserves an older output if the next boot fails.
    # This scratch directory may contain a previous round on that core.
    for ext in (".log", ".bin"):
        base.with_suffix(ext).unlink(missing_ok=True)
    try:
        sample = run_boot(args, info, work, emulator, number, cores, base)
    except (
        OSError,
        ValueError,
        subprocess.CalledProcessError,
        KeyboardInterrupt,
    ) as exc:
        if capture:
            try:
                save_failure(folder, base, info, number, cores, exc)
            except OSError as save_error:
                print(
                    f"cannot save failed SD boot ({save_error})", file=sys.stderr
                )
        raise
    if capture:
        save_boot(folder, base, sample)
    return sample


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
    p.add_argument(
        "--pc-elf", type=Path,
        help="after verified timings replay once per core setting with this application ELF",
    )
    p.add_argument("--pc-period", type=int, help="positive PC sampling period in trace ticks (default 97)")
    p.add_argument(
        "--capture",
        type=Path,
        help="retain logs and outputs, isolating failed boots and reusing verified ones",
    )
    p.add_argument(
        "--baseline-build", type=Path,
        help="boot this build before the candidate for each sample, saving both under --capture",
    )
    p.add_argument(
        "--baseline-model", type=Path, metavar="FILE",
        help="alternate with this model.bin, keeping the fixture input, cache and reference fixed",
    )
    args = p.parse_args()
    if args.baseline_model:
        if not args.capture or not args.baseline_model.is_file():
            p.error("--baseline-model needs an existing file and --capture")
        args.baseline_build = args.baseline_build or args.build
    if args.baseline_build and not args.capture:
        p.error("--baseline-build needs --capture")
    if args.pc_elf and (not args.capture or not args.pc_elf.is_file()):
        p.error("--pc-elf needs an application ELF file and --capture")
    if args.pc_period is not None and (not args.pc_elf or args.pc_period <= 0):
        p.error("--pc-period needs --pc-elf and a positive tick count")
    if args.rounds < 1 or len(set(args.cores)) != len(args.cores) or args.timeout <= 0:
        p.error("choose positive --rounds and --timeout and distinct --cores")
    fixture = args.fixture = args.fixture.resolve()
    emulator = shutil.which(args.esp_emu)
    if not emulator:
        p.error(f"emulator not found: {args.esp_emu}")
    emulator = Path(emulator).resolve()
    inputs = ["model.bin", "input.bin"]
    if (fixture / "cache.bin").is_file():
        inputs.append("cache.bin")
    files = [*inputs, "output.bin"]
    config = settings(args.build)
    info = {
        "format": "nomi-sd-profile-v1",
        "model": args.model,
        "chip": args.chip,
        "rounds": args.rounds,
        "cores": args.cores,
        "emulator_sha256": digest(emulator),
        **config,
        "bytes": {f: (fixture / f).stat().st_size for f in files},
        "sha256": {f: digest(fixture / f) for f in files},
    }
    builds = {"candidate": args.build}
    if args.baseline_build:
        if not config["sdkconfig_sha256"] or settings(args.baseline_build) != config:
            p.error("paired builds need the same sdkconfig and NOMI_MODEL settings")
        builds = {"baseline": args.baseline_build, **builds}
    with tempfile.TemporaryDirectory(prefix=".nomi-bench-", dir=fixture) as temp:
        variants = {}
        for label, build in builds.items():
            work = Path(temp) / label
            work.mkdir()
            record = info.copy()
            model = fixture / "model.bin"
            if label == "baseline" and args.baseline_model:
                model = args.baseline_model.resolve()
                record["bytes"] = {**info["bytes"], "model.bin": model.stat().st_size}
                record["sha256"] = {**info["sha256"], "model.bin": digest(model)}
            for name in inputs:
                (work / name).symlink_to(model if name == "model.bin" else fixture / name)
            fw = work / "merged-binary.bin"
            shutil.copyfile(build / fw.name, fw)
            variants[label] = {**record, "firmware_sha256": digest(fw)}
        captures = {}
        for label, record in variants.items():
            capture = args.capture
            if args.baseline_build:
                # Bind each side to its partner, including on resume.
                capture = capture / label
                record["paired_firmware"] = {
                    side: v["firmware_sha256"] for side, v in variants.items()
                }
                if args.baseline_model:
                    record["paired_models"] = {
                        side: {key: v[key]["model.bin"] for key in ("bytes", "sha256")}
                        for side, v in variants.items()
                    }
            captures[label] = capture
            if capture:
                manifest = capture / "manifest.json"
                if capture.exists():
                    if not manifest.is_file() or json.loads(manifest.read_text()) != record:
                        p.error("capture does not match this run, choose a fresh directory")
                else:
                    capture.mkdir(parents=True)
                    publish_record(manifest, json.dumps(record, indent=2) + "\n")
        samples = []
        for index, (number, cores) in enumerate(schedule(info), 1):
            for label, record in variants.items():
                sample = collect_boot(
                    args, record, Path(temp) / label, emulator, number, cores, captures[label]
                )
                if label == "candidate":
                    samples.append(sample)
                prefix = f"{label} " if args.baseline_build else ""
                print(
                    f"{prefix}verified {index}/{args.rounds * len(args.cores)} "
                    f"round-{number}-{cores}c {sample['elapsed_us'] / 1e6:.6f} s "
                    f"heap {sample['peak_rust_heap']:,} B",
                    file=sys.stderr,
                )
        info = variants["candidate"]
        work = Path(temp) / "candidate"
        args.capture = captures["candidate"]
        if args.pc_elf:
            from profile_sd_pc import sample_boot

            for cores in args.cores:
                reference = next(s for s in samples if s["cores"] == cores)
                sample_boot(args, info, work, emulator, reference)
                print(f"verified separate PC replay in pc-{cores}c", file=sys.stderr)
    print(json.dumps(completed(info, samples), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (
        KeyError,
        OSError,
        TypeError,
        ValueError,
        subprocess.CalledProcessError,
    ) as exc:
        sys.exit(f"bench_model_sd.py: {exc}")
