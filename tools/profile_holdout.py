"""Recheck a fixed set of unseen ESP-DL workloads from UART-backed profile captures."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from espdl_compat import PATTERNS, pinned_source
from inference_profile import digest, durations, load, reference_us, require
from int8_inputs import pattern_bytes
from prepare_profile_holdout import SPEC, file_sha
from verify_profile import sha

PINS = SPEC.with_name("espdl_holdout_exports.json")
TARGETS = {
    "s3": {"revision": 0, "cpu_mhz": 160, "psram_mhz": 40, "psram_bytes": 8 << 20},
    "p4": {"revision": 301, "cpu_mhz": 400, "psram_mhz": 200, "psram_bytes": 32 << 20},
}
BYTE_CODES = {sha(bytes([x])): x for x in range(128)}


def fixtures():
    spec = json.loads(SPEC.read_text())
    pins = json.loads(PINS.read_text())
    names = {Path(row["file"]).stem for row in spec["models"]}
    require(
        pins["format"] == 1
        and pins["spec_sha256"] == file_sha(SPEC)
        and len(names) == len(spec["models"]) == 10
        and set(pins["probes"]) == {"high", "low"}
        and all(set(pins[c]) == names for c in TARGETS),
        "holdout inventory changed",
    )
    for chip in TARGETS:
        for row in spec["models"]:
            entry = pins[chip][Path(row["file"]).stem]
            require(
                len(entry["bytes"]) == row["outputs"]
                and set(entry["output_sha256"]) == set(PATTERNS)
                and all(digest(d) for d in entry["output_sha256"].values())
                and (digest(entry.get("original")) or entry.get("transform") == "static-choice"),
                "invalid holdout outputs",
            )
    return spec, pins


def export_record(root, chip, name, row, model_sha, spec):
    path = root / chip / (name + ".espdl")
    record = json.loads(path.with_suffix(".json").read_text())
    raw = path.read_bytes()
    require(
        record["file"] == row["file"]
        and record["chip"] == chip
        and record["model_sha256"] == model_sha == sha(raw)
        and record["source_sha256"] == row["sha256"]
        and record["spec_sha256"] == file_sha(SPEC)
        and record["outputs"] == row["outputs"]
        and record["versions"]["esp-ppq"] == spec["quantizer"].split("==")[1],
        f"{path}: export provenance differs",
    )
    return record, raw


def check_exports(original, compatible, spec, pins):
    """Optionally verify the local conversion artifacts as well as the pinned captures."""
    for chip in TARGETS:
        for row in spec["models"]:
            name = Path(row["file"]).stem
            entry = pins[chip][name]
            if "original" in entry:
                record, raw = export_record(original, chip, name, row, entry["original"], spec)
                pinned_source(record, raw, spec)
            if compatible is None or "compatible" not in entry:
                continue
            meta, _ = export_record(compatible, chip, name, row, entry["compatible"], spec)
            require(meta["transform"] == entry["transform"] and meta["changes"], f"{name}: missing rewrite")
            if meta["transform"] == "static-choice":
                audit = meta["fp32"]
                require(
                    digest(meta["intermediate_sha256"])
                    and digest(meta["static_onnx_sha256"])
                    and audit["samples"] == spec["calibration_steps"] + 2
                    and 0 <= audit["different"] <= audit["samples"]
                    and math.isfinite(audit["max_abs"])
                    and audit["max_abs"] >= 0
                    and all(audit["probes"][p]["input_sha256"] == code for p, code in pins["probes"].items())
                    and 0 <= audit["probes"]["low"]["gate"] < 0.5 <= audit["probes"]["high"]["gate"] <= 1,
                    f"{name}: invalid FP32 audit",
                )
            else:
                require(
                    meta["parent_sha256"] == entry["original"]
                    and meta["parent_outputs"] == entry["output_sha256"]
                    and digest(meta["host_sha256"]),
                    f"{name}: rewrite lacks agreement with original",
                )


def branch(report, label):
    """Read both scores and every selection intermediate from the independent replays."""
    actual = report["nomi"]["probes"]["2"][-7:]
    require(len(actual) == 7, "incomplete choice replay")
    a, b = [BYTE_CODES.get(x["sha256"]) for x in actual[:2]]
    require(a is not None and b is not None and a != b and (a >= 64) == (label == "high"), "ambiguous choice")
    inv = 64 if a < 64 else 0
    tail = [inv, -b, a - b, a - b if inv else 0, a if inv else b]
    ref = report["espdl"]
    require(
        ref["modules"][-7:] == ["Sigmoid", "Split", "HardSigmoid", "Mul", "Add", "Mul", "Add"],
        "unexpected choice modules",
    )

    def results(values):
        return [{"bytes": len(v), "sha256": sha(bytes(x & 255 for x in v))} for v in values]

    require(
        actual == results([[x] for x in [a, b, *tail]])
        and ref["probes"]["2"][-7:] == results([[a, b], [a, b], *[[x] for x in tail]])
        and actual[-1]["sha256"] == report["output_sha256"],
        "choice intermediate or output mismatch",
    )


def check_sample(report, chip, name, source, entry, pins, pattern):
    target = {**TARGETS[chip], "chip": chip, "idf": "v5.5.2", "flash": "dio/80m", "tick_hz": 100, "opt": "perf"}
    require(
        report["chip"] == chip
        and report["model"] == name + ".espdl"
        and report["emulator"] == "1.5.0"
        and report["emulator_sha256"] == pins["emulator_sha256"]
        and report["cores"] == [2]
        and report["checks"] == ["host", "ESP-DL flash"]
        and report["nomi"]["target"] == report["espdl"]["target"] == target
        and "op_sha256" in report
        and "placement" in report,
        "unexpected target, core count or missing parity evidence",
    )
    graph = report["graph"]
    size = math.prod(source["shape"])
    require(
        graph["input_bytes"] == size
        and graph["input_element_bytes"] == 1
        and graph["rounding"] == ("HalfUp" if chip == "s3" else "HalfEven")
        and [o["bytes"] for o in graph["outputs"]] == entry["bytes"]
        and all(o["element_bytes"] == 1 for o in graph["outputs"]),
        "input or outputs differ from pinned W8A8 layout",
    )
    if report["model_sha256"] == entry.get("original"):
        route = "original"
    else:
        require(report["model_sha256"] == entry.get("compatible"), "unrecognized model or conversion")
        route = entry["transform"]
    if pattern in PATTERNS:
        require(
            report["input_sha256"] == sha(pattern_bytes(pattern, size, 1))
            and report["output_sha256"] == entry["output_sha256"][pattern],
            "pattern or expected output changed",
        )
    else:
        require(route == "static-choice" and report["input_sha256"] == pins["probes"][pattern], "wrong branch input")
        branch(report, pattern)
    return route


def remember(seen, key, value):
    require(seen.setdefault(key, value) == value, f"{key} changed across captures")


def failed_case(folder, chip, entry, pattern):
    failure = json.loads((folder / "failure.json").read_text())
    report = failure["capture"]
    require(
        report["chip"] == chip
        and report["model_sha256"] in (entry.get("original"), entry.get("compatible"))
        and digest(report["model_sha256"])
        and not (folder / "report.json").exists(),
        "stale or contradictory failure capture",
    )
    arena = report["graph"]["arena_bytes"]
    if failure["stage"] == "nomi" and arena > TARGETS[chip]["psram_bytes"]:
        log = (folder / "nomi.log").read_text()
        require(f"cannot allocate {arena} arena bytes" in log, "missing memory failure evidence")
        return f"{pattern} arena {arena} B exceeds PSRAM"
    return f"{pattern} failed at {failure['stage']}"


def assess(root, chip, source, pins, seen, min_rounds):
    name = Path(source["file"]).stem
    directory = root / chip / name
    entry = pins[chip][name]
    patterns = list(PATTERNS)
    if entry.get("transform") == "static-choice":
        patterns += list(pins["probes"])
    reports, missing, errors = {}, [], []
    route = ""
    for pattern in patterns:
        folder = directory / pattern
        if (folder / "failure.json").exists():
            errors.append(failed_case(folder, chip, entry, pattern))
            continue
        if not (folder / "report.json").is_file():
            missing.append(pattern)
            continue
        r = load(folder)
        route = check_sample(r, chip, name, source, entry, pins, pattern)
        require(r["rounds"] >= min_rounds, f"{pattern}: too few timed samples")
        remember(seen, "host_sha256", r["host_sha256"])
        for engine in ("nomi", "espdl"):
            remember(seen, (chip, engine), r[engine]["firmware_sha256"])
        remember(seen, (chip, name), (r["model_sha256"], r["pack_sha256"], r["plan"], r["rounds"], r["graph"]))
        reports[pattern] = r
    result = {
        "chip": chip,
        "model": name,
        "status": "failed" if errors else "pending" if missing else "extra" if route == "static-choice" else "pass",
        "conversion": route,
        "inputs": len(reports),
        "required": len(patterns),
        "plan": "",
        "rounds": "",
        "arena_bytes": "",
        "output_bytes": sum(entry["bytes"]),
        "nomi_us": "",
        "espdl_us": "",
        "speedup": "",
        "detail": ", ".join(errors or missing),
    }
    if errors or missing:
        return result
    fixed = reports["fixed"]
    elapsed = median(durations(fixed, 2))
    ref = reference_us(fixed, 2)
    result.update(
        plan=fixed["plan"],
        rounds=fixed["rounds"],
        arena_bytes=fixed["graph"]["arena_bytes"],
        nomi_us=elapsed,
        espdl_us=ref,
        speedup=round(ref / elapsed, 4),
    )
    return result


def summarize(root, spec, pins, min_rounds=1):
    require(root.is_dir(), "need a capture directory")
    seen, rows = {}, []
    for chip in TARGETS:
        for source in spec["models"]:
            try:
                rows.append(assess(root, chip, source, pins, seen, min_rounds))
            except (KeyError, OSError, TypeError, ValueError) as exc:
                raise ValueError(f"{chip}/{source['file']}: {exc}") from exc
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="CHIP/MODEL/PATTERN directories from verify_profile.py run")
    parser.add_argument("--original", type=Path, help="Also hash all original CHIP/MODEL.espdl exports and sidecars")
    parser.add_argument("--compatible", type=Path, help="Also check all derivative exports against their parents")
    parser.add_argument("--min-rounds", type=int, default=1)
    parser.add_argument("--require-per-chip", type=int, choices=range(11), default=0)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.min_rounds < 1 or (args.compatible and not args.original):
        parser.error("use positive rounds and supply --original when checking --compatible")
    try:
        spec, pins = fixtures()
        if args.original:
            check_exports(args.original, args.compatible, spec, pins)
        rows = summarize(args.directory, spec, pins, args.min_rounds)
        if args.csv:
            with args.csv.open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
        print("2 cores, fixed input, clean median in us. Static choice is outside the pass count.")
        print("chip model         status   inputs  conversion         Nomi   ESP-DL   ratio   missing or failed")
        for r in rows:
            print(
                f"{r['chip']:4} {r['model']:13} {r['status']:8} {r['inputs']}/{r['required']}     "
                f"{r['conversion']:15} {r['nomi_us']:8} {r['espdl_us']:8} {r['speedup']:7}   {r['detail']}".rstrip()
            )
        below = []
        for chip in TARGETS:
            selected = [r for r in rows if r["chip"] == chip]
            passed = Counter(r["conversion"] for r in selected if r["status"] == "pass")
            count = passed.total()
            print(
                f"{chip}  {count}/{len(selected)} passed  {passed['original']} original  "
                f"{count - passed['original']} rewritten  {sum(r['status'] == 'extra' for r in selected)} experimental"
            )
            if count < args.require_per_chip:
                below.append(chip)
        require(not below, f"below {args.require_per_chip}/10 on {', '.join(below)}")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
