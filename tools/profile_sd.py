"""Compare guest time, named phases and file I/O in verified SD runs."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from itertools import combinations
from pathlib import Path

import attention_plan
import depth_profile
import image_reuse
import profile_latency
import whisper_profile
from bench_model_sd import (
    PHASE_IO,
    STAGED_COUNTERS,
    STREAM_COUNTERS,
    completed,
    fingerprint,
    load_capture,
    read_manifest,
    replay,
    schedule,
    validate_sample,
)


def capture_paths(path):
    """A paired root binds both raw captures to the same schedule and firmware roles."""
    sides = {"baseline": path / "baseline", "candidate": path / "candidate"}
    if (path / "manifest.json").is_file() or not any(p.is_dir() for p in sides.values()):
        return [path]
    records = {side: read_manifest(p) for side, p in sides.items()}
    pins = {side: record.pop("firmware_sha256") for side, record in records.items()}
    if not all(re.fullmatch("[0-9a-f]{64}", pin) for pin in pins.values()):
        raise ValueError("invalid paired firmware digest")
    if any(record.get("paired_firmware") != pins for record in records.values()):
        raise ValueError("paired firmware does not match baseline and candidate")
    if any("paired_models" in record for record in records.values()):
        # Only the two pinned model archives may differ. Leave the input,
        # reference, cache, build settings and complete schedule intact.
        models = {
            side: {key: record[key].pop("model.bin") for key in ("bytes", "sha256")}
            for side, record in records.items()
        }
        if any(record.get("paired_models") != models for record in records.values()):
            raise ValueError("paired model archives do not match baseline and candidate")
    if fingerprint(records["baseline"]) != fingerprint(records["candidate"]):
        raise ValueError("paired capture manifests disagree")
    return list(sides.values())


def load(path):
    report = load_capture(path) if path.is_dir() else json.loads(path.read_text())
    for key in ("model.bin", "input.bin", "output.bin", "cache.bin"):
        if (
            key == "cache.bin"
            and key not in report["sha256"]
            and key not in report["bytes"]
        ):
            continue
        size = report["bytes"][key]
        if (
            type(size) is not int
            or size < 0
            or not re.fullmatch("[0-9a-f]{64}", report["sha256"][key])
        ):
            raise ValueError(f"invalid size or digest for {key}")
    samples = report["samples"]
    if not isinstance(samples, list) or not samples:
        raise ValueError("report has no samples")
    seen = set()
    for sample in samples:
        validate_sample(sample)
        pair = sample["round"], sample["cores"]
        if (
            type(pair[0]) is not int
            or pair[0] < 1
            or type(pair[1]) is not int
            or pair[1] not in (1, 2)
            or pair in seen
        ):
            raise ValueError("duplicate or invalid round and core count")
        seen.add(pair)
        if sample["output_written"] < report["bytes"]["output.bin"]:
            raise ValueError("output length exceeds reported writes")
    if "format" in report:
        if report["format"] != "nomi-sd-profile-v1":
            raise ValueError("unknown SD report format")
        info = {
            k: v for k, v in report.items() if k not in ("samples", "median_elapsed_us")
        }
        pin = fingerprint(info)
        if any(s.get("manifest_sha256") != pin for s in samples):
            raise ValueError("sample metadata disagrees with the manifest")
        if (
            len(samples) != info["rounds"] * len(info["cores"])
            or set(schedule(info)) != seen
        ):
            raise ValueError("report does not cover every requested boot")
        if completed(info, samples) != report:
            raise ValueError("reported medians disagree with samples")
    elif any("manifest_sha256" in s for s in samples):
        raise ValueError("missing SD report format")
    return report


def representative(report, cores):
    samples = [s for s in report["samples"] if s["cores"] == cores]
    if not samples:
        raise ValueError(f"no {cores}-core samples in the report")
    median = statistics.median(s["elapsed_us"] for s in samples)
    # Keep a complete boot so the phase and callback times remain additive.
    sample = min(samples, key=lambda s: abs(s["elapsed_us"] - median))
    return sample, median, len(samples)


def classifier_queries(report):
    """NWHQRY01 stores one mask flag and 384 FP32 values per output ID."""
    if report.get("model") != "whisper":
        return None
    features = report.get("options", {}).get("NOMI_MODELS", "")
    if "nomi-whisper/classifier-bench" not in re.split(r"[,\s]+", features):
        return None
    size = report["bytes"]["input.bin"]
    count, tail = divmod(size - 8, 1 + 384 * 4)
    if tail or not 1 <= count <= 224 or report["bytes"].get("output.bin") != count * 4:
        return None
    # A classifier-enabled build can also run normal speech. It probes
    # the magic once, then rereads the whole input only for PCM.
    runs = report.get("samples", [])
    if not any(run.get("input_read") == size for run in runs):
        return None
    if not all(run.get("input_read") == size for run in runs):
        raise ValueError("inconsistent Whisper classifier reads across boots")
    return count


def whisper_audio(report, elapsed_us):
    """The SD runner consumes headerless, mono, 16 kHz PCM16 before padding."""
    if report.get("model") != "whisper" or classifier_queries(report):
        return None
    rate = 16_000
    samples, partial = divmod(report["bytes"]["input.bin"], 2)
    if partial or not 1 <= samples <= 30 * rate:
        raise ValueError(
            "expected 1 to 480,000 mono PCM16 samples in Whisper input.bin"
        )
    seconds = samples / rate
    return {"samples": samples, "seconds": seconds, "rtf": elapsed_us / 1e6 / seconds}


def speedup(total, part):
    if not 0 <= part <= total:
        raise ValueError("component time exceeds the inference interval")
    return total / (total - part / 2)


def interactive_budgets(before, after, paths):
    """Authenticate the original requests. Only the four-byte RAM budget may differ."""
    for key in ("firmware_sha256", "emulator_sha256", "sdkconfig_sha256"):
        if not before.get(key) or before[key] != after.get(key):
            raise ValueError(f"interactive comparison needs identical {key}")
    requests = []
    budgets = []
    for report, path in zip((before, after), paths, strict=True):
        data = path.read_bytes()
        if (
            report["model"] != "promptsam"
            or len(data) != report["bytes"]["input.bin"]
            or hashlib.sha256(data).hexdigest() != report["sha256"]["input.bin"]
            or data[:8] != b"ESAMSEQ1"
            or data[16:24] not in (b"ESAMEMB1", b"ESAMEMS1")
        ):
            raise ValueError("expected the original interactive EfficientSAM input.bin")
        count = int.from_bytes(data[8:12], "little")
        if count < 2:
            raise ValueError("need at least two prompts to compare reuse")
        for sample in report["samples"]:
            stages = sample.get("stages", {})
            if (
                stages.get("first_query", {}).get("visits") != 1
                or stages.get("next_query", {}).get("visits") != count - 1
            ):
                raise ValueError("incomplete query timing counters")
        requests.append((data[:12], data[16:]))
        budgets.append(int.from_bytes(data[12:16], "little"))
    if requests[0] != requests[1]:
        raise ValueError("interactive requests differ outside the reuse budget")
    return budgets


def compare_inputs(before, after, allow_model_change=False, prompt_inputs=None):
    for key in ("model", "chip", "emulator_sha256", "sdkconfig_sha256", "options"):
        if before.get(key) != after.get(key):
            raise ValueError(f"baseline uses a different {key}")
    if classifier_queries(before) != classifier_queries(after):
        raise ValueError("baseline uses a different Whisper classifier workload")
    budgets = None
    if prompt_inputs is not None:
        if allow_model_change:
            raise ValueError("reuse comparisons require the original model")
        budgets = interactive_budgets(before, after, prompt_inputs)
    for key in ("sha256", "bytes"):
        for name in ("input.bin", "output.bin", "cache.bin"):
            if budgets and name == "input.bin":
                continue
            if before[key].get(name) != after[key].get(name):
                raise ValueError(f"baseline differs in {name}")
    if any(
        before[k]["model.bin"] != after[k]["model.bin"] for k in ("sha256", "bytes")
    ):
        if not allow_model_change:
            raise ValueError(
                "model.bin differs, use --allow-model-change for a repacked archive"
            )
        print(
            "Warning: model archives differ. Only the request and reference output match."
        )
    if not after.get("emulator_sha256") or not after.get("sdkconfig_sha256"):
        print("Warning: emulator or SDK configuration identity unavailable.")
    return budgets


def query_times(report, cores):
    """Median across boots of the first response and of each boot's mean follow-up."""
    runs = [s["stages"] for s in report["samples"] if s["cores"] == cores]
    return {
        name: statistics.median(
            run[name]["elapsed_us"] / run[name]["visits"] for run in runs
        )
        for name in ("first_query", "next_query")
    }


def paired_timings(report, baseline, cores):
    """Candidate minus baseline in the same round. None denotes the whole boot."""
    def boots(source):
        return {s["round"]: s for s in source["samples"] if s["cores"] == cores}

    current, old = boots(report), boots(baseline)
    if not current or current.keys() != old.keys():
        raise ValueError(f"no matching schedule for {cores} cores")
    changes = {None: []}
    for number, after in current.items():
        before = old[number]
        changes[None].append(after["elapsed_us"] - before["elapsed_us"])
        a, b = after.get("stages", {}), before.get("stages", {})
        for name in a.keys() | b.keys():
            values = changes.setdefault(name, [])
            if name in a and name in b:
                values.append(a[name]["elapsed_us"] - b[name]["elapsed_us"])
    return {
        name: {
            "paired_rounds": len(values),
            "paired_faster": sum(delta < 0 for delta in values),
            "paired_min_us": min(values, default=None),
            "paired_median_us": statistics.median(values) if values else None,
            "paired_max_us": max(values, default=None),
        }
        for name, values in changes.items()
    }


def phase_rows(sample, other, paired=None):
    current = sample.get("stages", {})
    old = other.get("stages", {}) if other else {}
    for name in dict.fromkeys([*current, *old]):
        row = {
            "cores": sample["cores"],
            "phase": name,
            "round": sample["round"],
            "baseline_round": other["round"] if other else None,
        }
        for phases, prefix in ((current, ""), (old, "baseline_")):
            phase = phases.get(name)
            wall = phase["elapsed_us"] if phase else None
            io = phase["read_us"] + phase["write_us"] if phase else None
            row[prefix + "wall_us"] = wall
            row[prefix + "file_us"] = io
            row[prefix + "outside_us"] = wall - io if phase else None
            row[prefix + "peak_rust_heap"] = phase.get("peak_rust_heap") if phase else None
            for key in PHASE_IO:
                row[prefix + key] = phase.get(key) if phase else None
        for key in ("wall_us", "file_us", "outside_us", "peak_rust_heap", *PHASE_IO):
            row["delta_" + key] = (
                row[key] - row["baseline_" + key]
                if row[key] is not None and row["baseline_" + key] is not None
                else None
            )
        if paired:
            row.update(paired[name])
        yield row


def staged_model_peak(report, mode):
    peaks = []
    for s in report["samples"]:
        if s["cores"] != mode:
            continue
        model = next((f for f in s.get("files", []) if f["file"] == 0), {})
        if "staged_max_us" not in model:
            raise ValueError(f"missing staged model reads for {mode} cores in round {s['round']}")
        peaks.append((model["staged_max_us"], s["round"]))
    return max(peaks)


def file_rows(sample, other):
    """Match by file ID. Older logs may omit calls, seeks or write extents."""
    current = {f["file"]: f for f in sample.get("files", [])}
    old = {f["file"]: f for f in other.get("files", [])} if other else {}
    for index in sorted(current.keys() | old.keys()):
        row = {
            "cores": sample["cores"],
            "file": index,
            "round": sample["round"],
            "baseline_round": other["round"] if other else None,
        }
        for key in (
            "read_bytes", "write_bytes", "written_extent", "read_us", "write_us", "calls", "seeks",
            *STREAM_COUNTERS, *STAGED_COUNTERS,
        ):
            after = current.get(index, {}).get(key)
            before = old.get(index, {}).get(key)
            row[key] = after
            row["baseline_" + key] = before
            row["delta_" + key] = (
                after - before if after is not None and before is not None else None
            )
        yield row


def export_csv(path, rows, kind):
    if not rows:
        raise ValueError(f"no {kind} to export")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scratch_traffic(report, cores):
    """Read plus write bytes in temporary files on the busiest selected boot."""
    peak = None
    for run in report["samples"]:
        if run["cores"] != cores:
            continue
        if not run.get("files"):
            raise ValueError("a scratch I/O limit requires per-file counters on every boot")
        if any(f["file"] > 8 for f in run["files"]):
            raise ValueError("unknown SD file ID for scratch I/O accounting")
        traffic = sum(
            f["read_bytes"] + f["write_bytes"]
            for f in run["files"]
            if 3 <= f["file"] < 8
        )
        if peak is None or traffic > peak[0]:
            peak = (traffic, run["round"])
    if peak is None:
        raise ValueError(f"no {cores}-core samples in the report")
    return peak


def scratch_choices(report, cores):
    """Whole temporary files, priced by their largest observed end offset.

    Only the representative boot supplies elapsed times. Do not combine
    savings from different boots or infer capacity from cumulative traffic.
    """
    sample = representative(report, cores)[0]
    sizes = {}
    for run in report["samples"]:
        if run["cores"] != cores:
            continue
        if not run.get("files"):
            return None
        for f in run["files"]:
            index = f["file"]
            if 3 <= index < 8:
                if "written_extent" not in f:
                    return None
                sizes[index] = max(sizes.get(index, 0), f["written_extent"])
    times = {
        f["file"]: f["read_us"] + f["write_us"]
        for f in sample["files"]
        if sizes.get(f["file"])
    }
    # At most five temporary files. Keep a point only if all cheaper
    # combinations account for less I/O time, breaking ties by file ID.
    candidates = []
    for n in range(len(times) + 1):
        for ids in combinations(sorted(times), n):
            size = sum(sizes[i] for i in ids)
            time = sum(times[i] for i in ids)
            candidates.append((size, -time, ids))
    choices = []
    for size, negative_time, ids in sorted(candidates):
        if not choices or -negative_time > choices[-1]["file_us"]:
            choices.append({"bytes": size, "file_us": -negative_time, "files": ids})
    return choices


def display_scratch(report, cores, budget):
    options = scratch_choices(report, cores)
    if options is None:
        raise ValueError("scratch analysis needs file profiles with written_extent")
    choice = next(row for row in reversed(options) if row["bytes"] <= budget)
    names = ", ".join(f"TMP{i}" for i in choice["files"]) or "none"
    print(
        f"Scratch candidates {names} | observed capacity {choice['bytes']:,} / {budget:,} B "
        f"| measured file callbacks {choice['file_us'] / 1000:.3f} ms "
        "(upper bound on savings before RAM copies)"
    )


def overview(report, cores):
    """Keep the median, a complete representative boot and the observed range distinct."""
    sample, middle, _ = representative(report, cores)
    runs = [s for s in report["samples"] if s["cores"] == cores]
    fields = ("round", "elapsed_us", "peak_rust_heap", "parallel_jobs", "model_read")
    summary = {
        "median_us": middle,
        "round": sample["round"],
        "files": sample.get("files", []),
        "scratch": scratch_choices(report, cores),
        "boots": [{k: r[k] for k in fields} for r in runs],
    }
    if audio := whisper_audio(report, middle):
        summary["audio"] = audio
    elif queries := classifier_queries(report):
        summary["classifier_queries"] = queries
    return summary


def export_html(
    path, report, baseline, modes, raw, raw_baseline, budgets=None, session=None, pairs=None,
    predictions=None,
):
    def identity(source, checked):
        return {
            "checked": checked,
            "firmware": source.get("firmware_sha256"),
            "emulator": source.get("emulator_sha256"),
            "sdkconfig": source.get("sdkconfig_sha256"),
            "files": {
                name: source["sha256"][name]
                for name in ("model.bin", "input.bin", "output.bin", "cache.bin")
                if name in source["sha256"]
            },
        }

    data = {
        "model": report["model"],
        "chip": report["chip"],
        "current": identity(report, raw),
        "baseline": identity(baseline, raw_baseline) if baseline else None,
        "profiles": [],
    }
    if session:
        direct, encoded, count = session
        data["direct"] = identity(direct, True)
        data["encoded"] = identity(encoded, True)
    for cores in modes:
        sample = representative(report, cores)[0]
        other = representative(baseline, cores)[0] if baseline else None
        paired = pairs.get(cores) if pairs else None
        phases = list(phase_rows(sample, other, paired))
        for row in phases:
            row["visits"] = sample.get("stages", {}).get(row["phase"], {}).get("visits")
        data["profiles"].append(
            {
                "cores": cores,
                "current": overview(report, cores),
                "baseline": overview(baseline, cores) if baseline else None,
                "phases": phases,
            }
        )
        if paired:
            data["profiles"][-1]["paired"] = paired[None]
        if predictions is not None:
            for key, boot in (("current", sample), ("baseline", other)):
                if boot:
                    data["profiles"][-1][key]["whisper"] = whisper_profile.breakdown(predictions, boot)
        if budgets:
            data["profiles"][-1]["reuse"] = [
                {"bytes": size, **query_times(source, cores)}
                for source, size in zip((baseline, report), budgets, strict=True)
            ]
        if session:
            data["profiles"][-1]["image"] = image_reuse.estimate(
                direct, encoded, report, count, cores
            )
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(template.replace("{{DATA}}", text.replace("<", "\\u003c")))


def display(report, cores, baseline, paired=None):
    sample, median, count = representative(report, cores)
    total = sample["elapsed_us"]
    print(f"{report['model']} on {report['chip']}, {cores} cores")
    print(f"Median {median / 1e6:.3f} s across {count} boot{'s' if count != 1 else ''}")
    other = None
    change = None
    if baseline:
        other, old_median, n = representative(baseline, cores)
        change = (median - old_median) * 100 / old_median
        print(
            f"Measured change {old_median / 1e6:.3f} -> {median / 1e6:.3f} s, "
            f"{old_median / median:.3f}x speedup ({change:+.3f}%)"
        )
        if paired:
            boot = paired[None]
            print(
                f"Faster in {boot['paired_faster']}/{boot['paired_rounds']} paired rounds, "
                f"candidate minus baseline (min/median/max) "
                f"{boot['paired_min_us']:+,}/{boot['paired_median_us']:+,}/"
                f"{boot['paired_max_us']:+,} us"
            )
        print(
            f"Baseline profile from round {other['round']} of {n}, "
            f"elapsed {other['elapsed_us'] / 1e6:.3f} s"
        )
        print(
            f"Model bytes read {other['model_read']:,} -> {sample['model_read']:,} B, "
            f"peak Rust heap {other['peak_rust_heap']:,} -> {sample['peak_rust_heap']:,} B"
        )
    if audio := whisper_audio(report, median):
        before = (
            f"{whisper_audio(baseline, old_median)['rtf']:.3f} -> " if baseline else ""
        )
        print(
            f"Audio {audio['seconds']:.7f} s ({audio['samples']:,} samples at 16 kHz), "
            f"30 s encoder window, RTF {before}{audio['rtf']:.3f} (median time / audio duration)"
        )
    elif queries := classifier_queries(report):
        print(
            f"Whisper vocabulary only, {queries} queries, "
            f"{median / queries / 1000:.3f} ms/query including setup"
        )
    print(f"Profile from round {sample['round']}, elapsed {total / 1e6:.3f} s")
    if "files" in sample:
        io = sum(f["read_us"] + f["write_us"] for f in sample["files"])
        print(
            f"All timed file callbacks {io / 1e6:.3f} s ({io / total:.1%}), "
            f"2x callbacks with no overlapping compute would give {speedup(total, io):.3f}x overall"
        )
        for file in sample["files"]:
            if "staged_calls" in file:
                print(
                    f"Staged reads within file {file['file']}, {file['staged_calls']:,} calls, "
                    f"{file['staged_bytes']:,} B ({file['staged_prefix']:,} B requested prefix), "
                    f"{file['staged_us'] / 1e6:.3f} s, "
                    f"{file['staged_max_us'] / 1000:.3f} ms max"
                )
            if "stream_buffer" not in file:
                continue
            if not file["stream_buffer"]:
                print(
                    "The sequential model stream was unavailable. Used ordinary reads."
                )
                continue
            count = file["stream_calls"]
            print(
                f"Sequential model reads within file 0, {file['stream_buffer']:,} B DMA buffer, "
                f"{file['stream_bytes']:,} B in {count:,} calls, "
                f"{file['stream_us'] / 1e6:.3f} s total, "
                f"{file['stream_us'] / count / 1000:.3f} ms mean, "
                f"{file['stream_max_us'] / 1000:.3f} ms max"
            )
    rows = sorted(phase_rows(sample, other, paired), key=lambda r: -(r["outside_us"] or 0))
    if not rows:
        print("Enable NOMI_MODEL_IO_PROFILE to collect named phase timings.")
        return rows, change
    header = "Phase                      Wall ms    File ms   Outside ms   Overall at 2x outside"
    heap = any(r["peak_rust_heap"] is not None for r in rows)
    compare_heap = any(r["delta_peak_rust_heap"] is not None for r in rows)
    if heap:
        header += "       Peak B"
    if compare_heap:
        header += "      Δpeak B"
    if other:
        header += "    Δwall ms    Δfile ms  Δoutside ms"
    print(header)
    for row in rows:
        name = row["phase"]
        wall, io, outside = row["wall_us"], row["file_us"], row["outside_us"]
        if wall is None:
            print(f"{name:<24} absent in current boot")
            continue
        text = (
            f"{name:<24} {wall / 1000:9.2f} {io / 1000:10.2f} {outside / 1000:12.2f} "
            f"{speedup(total, outside):19.3f}x"
        )
        if heap:
            text += f"{row['peak_rust_heap']:13,}"
        if compare_heap:
            delta = row["delta_peak_rust_heap"]
            text += f"{delta:+13,}" if delta is not None else f"{'-':>13}"
        if other:
            if row["delta_wall_us"] is None:
                text += "   absent in baseline"
            else:
                text += (
                    f"{row['delta_wall_us'] / 1000:+12.2f}"
                    f"{row['delta_file_us'] / 1000:+12.2f}"
                    f"{row['delta_outside_us'] / 1000:+13.2f}"
                )
        print(text)
    covered = sum(r["wall_us"] or 0 for r in rows)
    print(f"Time outside named phases {(total - covered) / 1000:.2f} ms")
    return rows, change


def load_session(paths, replay, cores):
    direct_path, encoded_path, input_path = paths
    direct = load(direct_path)
    encoded = load(encoded_path)
    boot = encoded["samples"][0]
    output = encoded_path / f"round-{boot['round']}-{boot['cores']}c" / "guest.bin"
    count = image_reuse.verify(
        direct, encoded, replay, input_path.read_bytes(), output.read_bytes()
    )
    for source in (direct, encoded):
        if not cores and set(source["cores"]) != set(replay["cores"]):
            raise ValueError("core sets differ, choose a shared --cores value")
    return direct, encoded, count


def display_session(result):
    print(
        f"Same image and {result['prompts']} prompts, saved state {result['cache_bytes']:,} B"
    )
    for name, row in zip(
        ("Direct RGB", "Create cache", "Replay"), result["rows"], strict=True
    ):
        print(
            f"{name:12} {row['median_us'] / 1000:10.3f} ms | "
            f"{row['boots']} boot{'s' if row['boots'] != 1 else ''} | "
            f"peak heap {row['peak_bytes']:,} B | median model read {row['model_read']:,} B"
        )
    payback = result["payback"]
    note = f"faster from request {payback}" if payback else "no payback"
    print(
        f"Estimated from medians, create plus first replay {result['first_us'] / 1000:.3f} ms, {note}"
    )


def allocation_warnings(path, sample):
    """Recover optional allocator diagnostics without changing the v1 boot format."""
    boot = path / f"round-{sample['round']}-{sample['cores']}c"
    raw = (boot / "guest.log").read_bytes()
    if hashlib.sha256(raw).hexdigest() != sample["uart_sha256"]:
        raise ValueError(f"changed UART in {boot}")
    marker = "nomi: allocation_failed"
    if marker.encode() not in raw:
        return 0
    failures = 0
    for line in re.sub(r"\x1b\[[\d;]*m", "", raw.decode()).splitlines():
        if marker not in line:
            continue
        match = re.fullmatch(
            r" phase=(\S+) bytes=(\d+) align=(\d+) free_psram=(\d+) largest_psram=(\d+)",
            line.partition(marker)[2].rstrip(),
        )
        if not match:
            raise ValueError(f"malformed allocation diagnostic in {boot}")
        phase, size, alignment, free, largest = match.groups()
        print(
            f"  {boot}  allocation failed in {phase}, {int(size):,} B at alignment {alignment}, "
            f"free PSRAM {int(free):,} B, largest block {int(largest):,} B"
        )
        failures += 1
    return failures


def progress(path):
    """List committed boots, without building a benchmark from a partial run."""
    info = read_manifest(path)
    order = list(schedule(info))
    samples = []
    for number, cores in order:
        folder = path / f"round-{number}-{cores}c"
        if folder.exists():
            samples.append(replay(folder, info, cores, number))
    failed = sum(1 for _ in path.glob("failed-round-*"))
    print(
        f"{path}  {info['model']} on {info['chip']}  "
        f"{len(samples)}/{len(order)} verified  {failed} failed attempts"
    )
    for sample in samples:
        audio = whisper_audio({**info, "samples": [sample]}, sample["elapsed_us"])
        note = (
            f"  audio {audio['seconds']:.7f} s  RTF {audio['rtf']:.3f}" if audio else ""
        )
        print(
            f"  round-{sample['round']}-{sample['cores']}c  "
            f"{sample['elapsed_us'] / 1e6:.6f} s  "
            f"heap {sample['peak_rust_heap']:,} B  "
            f"output {info['bytes']['output.bin']:,} B{note}"
        )
        allocation_warnings(path, sample)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "report", type=Path, nargs="+", help="benchmark JSON, raw capture or paired capture root"
    )
    parser.add_argument(
        "--progress", action="store_true",
        help="recheck saved boots in one or more capture directories, including incomplete runs",
    )
    parser.add_argument("--baseline", type=Path, help="compare matching requests")
    parser.add_argument(
        "--prompt-inputs",
        nargs=2,
        type=Path,
        metavar=("BEFORE", "AFTER"),
        help="verify two original ESAMSEQ1 input.bin files and compare reuse budgets",
    )
    parser.add_argument(
        "--image-reuse",
        nargs=3,
        type=Path,
        metavar=("DIRECT", "ENCODER", "RGB_INPUT"),
        help="verify saved-image replay against raw RGB and encoder captures plus the original input.bin",
    )
    parser.add_argument("--cores", type=int, choices=(1, 2))
    parser.add_argument(
        "--pc-top", type=int, help="recheck a separate PC replay and show its N most sampled functions"
    )
    parser.add_argument(
        "--depth-input", type=Path, metavar="INPUT_BIN",
        help="check the Depth input and compare nominal MACs with guest phase time",
    )
    parser.add_argument(
        "--whisper-work", action="store_true",
        help="check Whisper PCM or decoder replay captures and report MACs and time per prediction",
    )
    parser.add_argument(
        "--require-whisper-kv-check", action="store_true",
        help="require bitwise verification of all reloaded Whisper audio K/V planes on every boot",
    )
    parser.add_argument(
        "--fp32-rates", type=Path, metavar="LOG",
        help="estimate dense work from a tests/fp32 rate log with --depth-input or --whisper-work",
    )
    parser.add_argument(
        "--scratch-bytes", type=int,
        help="rank temporary files by timed I/O within this extra RAM budget",
    )
    parser.add_argument(
        "--max-scratch-io-bytes", type=int,
        help="check total TMP3 to TMP7 read and write traffic in every selected boot",
    )
    parser.add_argument(
        "--max-staged-model-read-us", type=int,
        help="bound the longest staged model.bin read in every selected boot (S3)",
    )
    parser.add_argument(
        "--max-model-read-bytes", type=int,
        help="limit model.bin bytes read including repeated reads in every selected boot",
    )
    parser.add_argument(
        "--attention-plans", type=Path, metavar="JSON",
        help="select a layout per core count from an attention capture and save the grid",
    )
    parser.add_argument(
        "--max-attention-scratch-bytes", type=int, metavar="BYTES",
        help="limit --attention-plans to tiles within this scratch allocation",
    )
    parser.add_argument(
        "--attention-within-pct", type=float, metavar="PCT",
        help="pick the smallest exact plan within PCT of the fastest fitting median (default 0)",
    )
    parser.add_argument(
        "--html",
        type=Path,
        help="export an offline interactive phase and file I/O report",
    )
    parser.add_argument(
        "--csv", type=Path, help="export phase times and differences in microseconds"
    )
    parser.add_argument(
        "--files-csv", type=Path,
        help="export per-file bytes, times, calls, seeks and differences for representative boots",
    )
    parser.add_argument(
        "--max-regression-pct",
        type=float,
        help="limit slowdown vs --baseline, or per kernel vs the reference in a raw depth-replay capture",
    )
    parser.add_argument(
        "--allow-model-change",
        action="store_true",
        help="compare repacked archives with the same request and host output",
    )
    parser.add_argument(
        "--max-median-us",
        type=int,
        help="limit median guest latency and estimate the phase speedups needed to meet it",
    )
    parser.add_argument(
        "--max-heap-bytes",
        type=int,
        help="check peak live Rust heap in every selected boot",
    )
    parser.add_argument(
        "--reject-allocation-failures",
        action="store_true",
        help="reject allocator warnings in any selected profiled UART, including recovered retries",
    )
    args = parser.parse_args()
    if args.progress:
        if any(
            value != parser.get_default(name)
            for name, value in vars(args).items()
            if name not in ("report", "progress")
        ):
            parser.error("--progress only accepts capture directories")
        try:
            for path in args.report:
                for capture in capture_paths(path):
                    progress(capture)
        except (KeyError, OSError, ValueError, TypeError) as exc:
            parser.exit(1, f"{parser.prog}: {exc}\n")
        return
    if len(args.report) != 1:
        parser.error("choose one report or use --progress")
    try:
        paths = capture_paths(args.report[0])
    except (KeyError, OSError, ValueError, TypeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    args.report = paths[-1]
    if len(paths) == 2:
        if args.baseline or args.prompt_inputs:
            parser.error("a paired capture already specifies the comparison and inputs")
        args.baseline = paths[0]
    if args.pc_top is not None and (not args.report.is_dir() or args.pc_top <= 0):
        parser.error("--pc-top needs a capture directory and a positive count")
    if args.require_whisper_kv_check:
        args.whisper_work = True
    if args.whisper_work:
        if args.depth_input:
            parser.error("--whisper-work and --depth-input select different models")
        if not args.report.is_dir() or (args.baseline and not args.baseline.is_dir()):
            parser.error("--whisper-work needs raw capture directories")
    if args.fp32_rates and not (args.depth_input or args.whisper_work):
        parser.error("--fp32-rates needs --depth-input or --whisper-work")
    if args.scratch_bytes is not None and args.scratch_bytes < 0:
        parser.error("expected a nonnegative scratch budget")
    if args.max_staged_model_read_us is not None and args.max_staged_model_read_us < 0:
        parser.error("expected a nonnegative staged model read limit")
    if args.max_model_read_bytes is not None and args.max_model_read_bytes < 0:
        parser.error("expected a nonnegative model read budget")
    if args.max_scratch_io_bytes is not None and args.max_scratch_io_bytes < 0:
        parser.error("expected a nonnegative scratch I/O limit")
    if args.attention_plans and not args.report.is_dir():
        parser.error("--attention-plans needs the raw attention capture directory")
    if args.attention_within_pct is not None and not args.attention_plans:
        parser.error("--attention-within-pct needs --attention-plans")
    if args.max_attention_scratch_bytes is not None and (
        not args.attention_plans or args.max_attention_scratch_bytes < 0
    ):
        parser.error("an attention budget needs --attention-plans and a nonnegative byte count")
    if args.max_heap_bytes is not None and args.max_heap_bytes < 0:
        parser.error("expected a nonnegative heap limit")
    if args.reject_allocation_failures and not args.report.is_dir():
        parser.error("--reject-allocation-failures needs a raw capture directory")
    if args.max_median_us is not None and args.max_median_us <= 0:
        parser.error("expected a positive median budget in microseconds")
    if args.allow_model_change and not args.baseline:
        parser.error("--allow-model-change needs --baseline")
    if args.prompt_inputs and not args.baseline:
        parser.error("--prompt-inputs needs --baseline")
    if args.image_reuse:
        if args.baseline:
            parser.error(
                "--image-reuse uses direct, encoder and replay captures together"
            )
        if not all(p.is_dir() for p in [args.report, *args.image_reuse[:2]]):
            parser.error("--image-reuse needs three raw capture directories")
    limit = args.max_regression_pct
    if limit is not None and (not math.isfinite(limit) or limit < 0):
        parser.error("a regression limit needs a finite nonnegative percentage")
    try:
        report = load(args.report)
        replay = report["model"] == "depth-replay"
        if (
            limit is not None
            and not args.baseline
            and not (replay and args.report.is_dir())
        ):
            parser.error(
                "a regression limit needs --baseline or a raw depth-replay capture"
            )
        baseline = load(args.baseline) if args.baseline else None
        verification = whisper_profile.verify_ffn(report)
        checked_audio = whisper_profile.verify_audio(report)
        if args.require_whisper_kv_check and not checked_audio:
            raise ValueError("expected Whisper audio K/V verification on every boot")
        if baseline and checked_audio != whisper_profile.verify_audio(baseline):
            raise ValueError("cannot compare different Whisper audio verification modes")
        if baseline and verification != whisper_profile.verify_ffn(baseline):
            raise ValueError("cannot compare Whisper verification with ordinary inference")
        if verification:
            print("Whisper verification build. Elapsed time includes a second FFN and bitwise comparisons.")
        session = (
            load_session(args.image_reuse, report, args.cores)
            if args.image_reuse
            else None
        )
        work = None
        predictions = None
        if args.depth_input:
            work = depth_profile.display, depth_profile.geometry(report, args.depth_input)
        elif args.whisper_work:
            predictions = whisper_profile.predictions(report, args.report)
            if (
                baseline
                and whisper_profile.predictions(baseline, args.baseline) != predictions
            ):
                raise ValueError("Whisper prediction counts differ")
            work = whisper_profile.display, predictions
        modes = {s["cores"] for s in report["samples"]}
        budgets = None
        if baseline:
            budgets = compare_inputs(
                baseline, report, args.allow_model_change, args.prompt_inputs
            )
            if not args.cores and modes != {s["cores"] for s in baseline["samples"]}:
                raise ValueError("core sets differ, choose a shared --cores value")
        rows = []
        files = []
        plans = []
        failures = []
        pairs = {}
        selected = [args.cores] if args.cores else sorted(modes)
        for mode in selected:
            if len(paths) == 2:
                pairs[mode] = paired_timings(report, baseline, mode)
            phases, change = display(report, mode, baseline, pairs.get(mode))
            if args.files_csv:
                sample = representative(report, mode)[0]
                other = representative(baseline, mode)[0] if baseline else None
                if not sample.get("files") or (other and not other.get("files")):
                    raise ValueError(f"missing per-file counters for {mode} cores")
                files.extend(file_rows(sample, other))
            if args.max_staged_model_read_us is not None:
                peak, boot = staged_model_peak(report, mode)
                print(f"Longest staged model.bin read {peak:,} us in round {boot}")
                if peak > args.max_staged_model_read_us:
                    failures.append(
                        f"{mode} cores staged model.bin read took {peak} us "
                        f"in round {boot} (limit {args.max_staged_model_read_us} us)"
                    )
            if args.max_model_read_bytes is not None:
                busiest = max(
                    (s for s in report["samples"] if s["cores"] == mode),
                    key=lambda s: s["model_read"],
                )
                traffic, boot = busiest["model_read"], busiest["round"]
                print(f"Maximum model.bin read traffic {traffic:,} B in round {boot}")
                if traffic > args.max_model_read_bytes:
                    failures.append(
                        f"{mode} cores read {traffic} B from model.bin "
                        f"in round {boot} (limit {args.max_model_read_bytes} B)"
                    )
            if args.max_median_us is not None and (
                failure := profile_latency.display(report, mode, args.max_median_us)
            ):
                failures.append(failure)
            if replay:
                pairs = depth_profile.replay_pairs(report, mode)
                print("Depth replay phase medians, reference -> candidate (same boots)")
                for name, (before, after) in pairs.items():
                    delta = (after - before) * 100 / before
                    print(
                        f"{name:<14} {before / 1000:.3f} -> {after / 1000:.3f} ms, "
                        f"{before / after:.3f}x speedup ({delta:+.3f}%)"
                    )
                    if limit is not None and not baseline and delta > limit:
                        failures.append(
                            f"{mode} cores {name} slowed by {delta:.3f}% (limit {limit:g}%)"
                        )
            if args.pc_top:
                from profile_sd_pc import recheck

                period, functions = recheck(
                    args.report / f"pc-{mode}c", read_manifest(args.report), representative(report, mode)[0]
                )
                print(
                    f"Separate PC replay every {period} ticks, retained samples only "
                    "(includes startup and idle)"
                )
                print("Samples     Peak PC  Function")
                for row in functions[: args.pc_top]:
                    print(f"{row['retained_samples']:7d}  {row['peak_pc']:>10}  {row['function']}")
            if work:
                show_work, dimensions = work
                show_work(
                    dimensions,
                    representative(report, mode)[0],
                    representative(baseline, mode)[0] if baseline else None,
                    depth_profile.control_rates(args.fp32_rates, report["chip"], mode)
                    if args.fp32_rates
                    else None,
                )
            if args.scratch_bytes is not None:
                display_scratch(report, mode, args.scratch_bytes)
            if args.max_scratch_io_bytes is not None:
                traffic, boot = scratch_traffic(report, mode)
                print(f"Maximum temporary SD traffic {traffic:,} B in round {boot}")
                if traffic > args.max_scratch_io_bytes:
                    failures.append(
                        f"{mode} cores transferred {traffic} B through temporary files "
                        f"in round {boot} (limit {args.max_scratch_io_bytes} B)"
                    )
            if args.attention_plans:
                plan = attention_plan.select(
                    report, mode, args.max_attention_scratch_bytes, args.attention_within_pct or 0.0
                )
                attention_plan.display(plan)
                plans.append(plan)
            if session:
                direct, encoded, count = session
                display_session(
                    image_reuse.estimate(direct, encoded, report, count, mode)
                )
            if budgets:
                print("Matched prompts and model, median of per-boot response times")
                for source, size in zip((baseline, report), budgets, strict=True):
                    times = query_times(source, mode)
                    print(
                        f"Reuse budget {size:,} B | first {times['first_query'] / 1000:.3f} ms | "
                        f"mean follow-up {times['next_query'] / 1000:.3f} ms"
                    )
            rows.extend(phases)
            captures = [(report, args.report)]
            if session:
                captures.extend(zip(session[:2], args.image_reuse[:2], strict=True))
            boots = []
            for src, path in captures:
                for sample in src["samples"]:
                    if sample["cores"] != mode:
                        continue
                    boots.append((src["model"], sample))
                    if args.reject_allocation_failures and not sample.get("files"):
                        raise ValueError("allocation checks require NOMI_MODEL_IO_PROFILE")
                    count = allocation_warnings(path, sample) if path.is_dir() else 0
                    if count and args.reject_allocation_failures:
                        failures.append(
                            f"{mode} cores, {src['model']} round {sample['round']} "
                            f"recorded {count} allocation warning{'s' if count != 1 else ''}"
                        )
            model, largest = max(boots, key=lambda pair: pair[1]["peak_rust_heap"])
            peak = largest["peak_rust_heap"]
            print(f"Maximum live Rust heap across boots {peak:,} B")
            names = [
                k for k, v in largest.get("stages", {}).items() if v.get("peak_rust_heap") == peak
            ]
            if names:
                print(f"Reached in round {largest['round']} during {', '.join(names)} ({model})")
            if args.max_heap_bytes is not None and peak > args.max_heap_bytes:
                failures.append(
                    f"{mode} cores need {peak} B of Rust heap (limit {args.max_heap_bytes} B)"
                )
            if limit is not None and change is not None and change > limit:
                failures.append(
                    f"{mode} cores slowed by {change:.3f}% (limit {limit:g}%)"
                )
        if args.csv:
            export_csv(args.csv, rows, "named phases")
        if args.files_csv:
            export_csv(args.files_csv, files, "per-file counters")
        if args.html:
            export_html(
                args.html,
                report,
                baseline,
                selected,
                args.report.is_dir(),
                bool(args.baseline and args.baseline.is_dir()),
                budgets,
                session,
                pairs,
                predictions=predictions,
            )
        if failures:
            raise ValueError(", ".join(failures))
        if args.attention_plans:
            result = {
                "format": "nomi-attention-plan-v1",
                "sha256": report["sha256"],
                "firmware_sha256": report["firmware_sha256"],
                "emulator_sha256": report["emulator_sha256"],
                "manifest_sha256": report["samples"][0]["manifest_sha256"],
                "plans": plans,
            }
            with args.attention_plans.open("x") as stream:
                json.dump(result, stream, indent=2)
                stream.write("\n")
    except (KeyError, OSError, ValueError, TypeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
