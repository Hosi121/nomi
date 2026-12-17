"""Audit a complete input matrix and weight each pinned model once per chip."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean, geometric_mean, median

from inference_profile import (
    comparable,
    describe,
    durations,
    group_deltas,
    load,
    mac_rate,
    operator_samples,
    profile,
    reference_us,
    require,
    same_plan,
    samples,
    shape,
    stack_free,
    staged,
)
from int8_inputs import pattern_bytes
from verify_espdl_catalog import CATALOG

PATTERNS = ("fixed", "random", "edges", "zeros")


@lru_cache(maxsize=128)
def pattern_hashes(size, width):
    return {hashlib.sha256(pattern_bytes(p, size, width)).hexdigest(): p for p in PATTERNS}


def real_inputs(fixtures):
    """Index by export and raw tensor, independent of the captured filename or plan."""
    inputs = defaultdict(dict)

    def put(row, key, name):
        pins = inputs[row["model_sha256"]]
        require(row[key] not in pins, f"duplicate pinned tensor for {name}")
        pins[row[key]] = (name, row["output_sha256"])

    photos = json.loads((fixtures / "int8_photos.json").read_text())
    for chips in photos.values():
        for row in chips.values():
            put(row, "photo_input_sha256", "photo")
    for row in json.loads((fixtures / "speaker_profiles.json").read_text()):
        put(row, "input_sha256", row["wav"])
    return inputs


def captures(sources, *, allow_empty=False):
    for source in sources:
        require(source.is_dir(), f"expected a directory with reports and UART logs: {source}")
        paths = sorted(p for p in source.rglob("*.json") if p.name in ("report.json", "failure.json"))
        require(paths or allow_empty, f"no captures in {source}")
        for path in paths:
            require(path.name != "failure.json", f"failed measurement: {path}")
            # Pass a directory, never just the JSON. load replays both UART logs.
            yield path.parent, load(path.parent)


def check_series(model, pins, series, core, *, allow_missing=False):
    """Validate one capture for each expected tensor, with no per-input tuning."""
    first = series[0][1]
    graph = first["graph"]
    require(pins, "no pinned real input")
    require(graph["input_bytes"] <= 12 * 1024**2, "input exceeds profile partition")
    require(len({name for name, _ in pins.values()}) == len(pins), "duplicate pinned input name")
    expected = dict(pins)
    for digest, kind in pattern_hashes(graph["input_bytes"], model["input_element_bytes"]).items():
        require(digest not in expected, "duplicate input identity in the fixture")
        expected[digest] = (kind, model["output_sha256"] if kind == "fixed" else None)
    require(len(expected) == len(pins) + len(PATTERNS), "synthetic inputs must be distinct")
    seen = {}
    for path, r in series:
        require(
            "isolated" not in r and "espdl" in r and "op_sha256" in r,
            f"need a paired whole model with --check-ops: {path}",
        )
        require(r["rounds"] >= 3, "need at least three clean runs")
        require(
            r["model_sha256"] == model["model_sha256"] and r["chip"] == Path(model["path"]).parent.name,
            "wrong export or chip",
        )
        require(
            r["graph"]["input_element_bytes"] == model["input_element_bytes"]
            and r["output_bytes"] == model["output_bytes"],
            "catalog I/O layout differs",
        )
        same_plan(first, r, core)
        digest = r["input_sha256"]
        require(digest in expected, f"unrecognized input: {path}")
        kind, golden = expected[digest]
        require(kind not in seen, f"duplicate input {kind}")
        require(golden is None or golden == r["output_sha256"], f"{kind} differs from the pinned output")
        seen[kind] = (path, r, digest in pins)
    missing = [k for k, _ in expected.values() if k not in seen]
    require(not missing or allow_missing, f"missing {', '.join(missing)}")
    return seen


def measure(model, series, core):
    fixed = series["fixed"][1]
    baseline = operator_samples(fixed, core)
    fixed_us = median(durations(fixed, core))
    rows = []
    for kind, (path, r, real) in sorted(series.items()):
        clean = durations(r, core)
        elapsed = median(clean)
        ref = reference_us(r, core)
        nomi_total = staged(r, core)
        ref_total = staged(r, core, "espdl")
        require(min(elapsed, ref, nomi_total, ref_total) > 0, "unresolved clean timer")
        samples = operator_samples(r, core)
        times = list(map(median, samples))
        hot = max(range(len(times)), key=times.__getitem__)
        changes = [after - median(before) for after, before in zip(times, baseline, strict=True)]
        moved = max(range(len(changes)), key=lambda i: abs(changes[i]))
        before, after = baseline[moved], samples[moved]
        overlap = min(before) <= max(after) and min(after) <= max(before)
        rows.append(
            {
                "chip": r["chip"],
                "model": Path(model["path"]).name,
                "plan": r["plan"],
                "cores": core,
                "rounds": r["rounds"],
                "input": kind,
                "real": real,
                "nomi_us": elapsed,
                "nomi_min_us": min(clean),
                "nomi_max_us": max(clean),
                "espdl_us": ref,
                "espdl_source": "saved UART" if "reused_reference" in r else "measured",
                "speedup": ref / elapsed,
                "nomi_staged_us": nomi_total,
                "espdl_staged_us": ref_total,
                "staged_speedup": ref_total / nomi_total,
                "arena_bytes": r["graph"]["arena_bytes"],
                "pack_bytes": r["graph"]["file_bytes"],
                "worker_free_bytes": stack_free(r) if core == 2 else "",
                "hot_op": hot,
                "hot_category": describe(r["graph"]["ops"][hot])[1],
                "hot_us": times[hot],
                "delta_vs_fixed_us": elapsed - fixed_us,
                "moved_op": moved if changes[moved] else "",
                "moved_category": describe(r["graph"]["ops"][moved])[1] if changes[moved] else "",
                "moved_delta_us": changes[moved],
                "moved_ranges_overlap": overlap if changes[moved] else "",
                "model_sha256": r["model_sha256"],
                "pack_sha256": r["pack_sha256"],
                "nomi_firmware_sha256": r["nomi"]["firmware_sha256"],
                "espdl_firmware_sha256": r["espdl"]["firmware_sha256"],
                "host_sha256": r["host_sha256"],
                "emulator_sha256": r["emulator_sha256"],
                "input_sha256": r["input_sha256"],
                "output_sha256": r["output_sha256"],
                "directory": str(path),
            }
        )
    return rows


def group_reports(models, reports):
    selected = {m["model_sha256"]: m for m in models}
    require(selected and len(selected) == len(models), "expected distinct matching catalog exports")
    by_model = defaultdict(list)
    by_chip = {}
    for path, r in reports:
        digest = r["model_sha256"]
        if digest not in selected:
            continue
        require("espdl" in r, f"missing ESP-DL reference: {path}")
        first = by_chip.setdefault(r["chip"], r)
        for key in ("rounds", "cores", "host_sha256", "emulator_sha256", "plan"):
            require(first[key] == r[key], f"mixed {key}: {path}")
        for engine in ("nomi", "espdl"):
            for key in ("target", "firmware_sha256"):
                require(first[engine][key] == r[engine][key], f"mixed {engine} {key}: {path}")
        by_model[digest].append((path, r))
    return by_model


def coverage(models, pins, reports, core):
    """Audit available inputs without treating an incomplete run as a benchmark."""
    by_model = group_reports(models, reports)
    chips = {}
    for model in models:
        digest = model["model_sha256"]
        real = pins.get(digest)
        require(real, f"no pinned real input for {model['path']}")
        labels = [label for label, _ in real.values()] + list(PATTERNS)
        require(len(set(labels)) == len(labels), "duplicate input name")
        series = by_model.get(digest)
        seen = check_series(model, real, series, core, allow_missing=True) if series else {}
        chip = Path(model["path"]).parent.name
        counts = chips.setdefault(chip, {
            "verified": 0, "expected": 0, "real_verified": 0, "real_expected": 0,
            "exports": 0, "missing": {},
        })
        counts["verified"] += len(seen)
        counts["expected"] += len(labels)
        counts["real_verified"] += sum(is_real for _, _, is_real in seen.values())
        counts["real_expected"] += len(real)
        counts["exports"] += 1
        if len(seen) < len(labels):
            counts["missing"][model["path"]] = [label for label in labels if label not in seen]
    return chips


def collect(models, pins, reports, core):
    by_model = group_reports(models, reports)
    rows = []
    problems = []
    for model in models:
        digest = model["model_sha256"]
        try:
            require(digest in by_model, "no measurements")
            series = check_series(model, pins.get(digest), by_model[digest], core)
            rows.extend(measure(model, series, core))
        except ValueError as error:
            problems.append(f"{model['path']}: {error}")
    require(
        not problems, f"incomplete matrix ({len(problems)}/{len(models)} exports)\n" + "\n".join(problems)
    )
    return rows


def ratios(rows, field):
    # The three WAV files count as one model, exactly like a single photograph.
    per_model = defaultdict(list)
    for row in rows:
        per_model[row["model_sha256"]].append(row[field])
    return {key: geometric_mean(values) for key, values in per_model.items()}


def real_frames(rows, captures):
    for row in rows:
        if not row["real"]:
            continue
        _, report = captures[row["model_sha256"], row["input_sha256"]]
        # Keep the untimed part of the graph in the denominator. Independent
        # per-operator medians can sum to more than the measured frame.
        frame = profile(report, row["cores"])
        require(frame["us"] > 0, "unresolved operator timer")
        yield row, report, frame


def shape_variant(attrs):
    """Separate geometry and execution flags without using addresses or weight values."""
    flags = []
    for name in ("pad", "groups", "dilation", "upsample", "activation8", "weight8", "wide", "relu"):
        if name in attrs:
            value = attrs[name]
            if isinstance(value, list):
                value = "x".join(map(str, value))
            flags.append(f"{name}={value}")
    if "lut" in attrs:
        # A parameter-free ReLU uses Lookup::RELU, distinct from no activation.
        lut = attrs["lut"]
        if lut is None:
            activation = "none"
        elif lut == {"start": 0, "len": 0}:
            activation = "relu"
        else:
            activation = {256: "compact", 1021: "interleaved"}.get(lut["len"])
            require(activation is not None, "unknown activation lookup")
        flags.append(f"activation={activation}")
    return " ".join(flags)


def shape_costs(rows, captures):
    """Rank measured shapes on one chip, weighting each model equally across its real inputs."""
    inputs = Counter(r["model_sha256"] for r in rows if r["real"])
    groups = defaultdict(list)
    for row, report, frame in real_frames(rows, captures):
        for index, (record, us) in enumerate(zip(report["graph"]["ops"], frame["ops_us"], strict=True)):
            op, category, attrs = describe(record)
            macs, _ = mac_rate(report, op, attrs, us)
            geometry = shape(attrs)
            if op == "JoinedPointwise":
                geometry += f"->{attrs['shifts']['len']}"
            key = category, geometry, shape_variant(attrs), macs
            groups[key].append((us / frame["us"], row, index, frame["trial"], us))
    result = []
    for (category, geometry, flags, macs), calls in groups.items():
        share, example, index, trial, example_us = max(calls, key=lambda call: call[0])
        _, report = captures[example["model_sha256"], example["input_sha256"]]
        mhz = report["nomi"]["target"]["cpu_mhz"]
        elapsed = sum(call[-1] for call in calls)
        unresolved = sum(call[-1] == 0 for call in calls)
        # Aggregate throughput uses total work and time. A zero timer cannot
        # establish a rate. Do not silently drop those calls from the total.
        rate = macs * len(calls) / (mhz * elapsed) if macs is not None and not unresolved else None
        weighted = math.fsum(part / inputs[r["model_sha256"]] for part, r, *_ in calls)
        result.append({
            "chip": example["chip"],
            "cores": example["cores"],
            "plan": example["plan"],
            "category": category,
            "shape": geometry,
            "variant": flags,
            "models": len(inputs),
            "affected_models": len({r["model_sha256"] for _, r, *_ in calls}),
            "mean_share_pct": 100 * weighted / len(inputs),
            "calls": len(calls),
            "total_us": elapsed,
            "zero_us_calls": unresolved,
            "macs_per_call": macs,
            "cpu_mhz": mhz,
            "macs_per_cycle": rate,
            "example_model": example["model"],
            "example_input": example["input"],
            "example_op": index,
            "example_trial": trial,
            "example_us": example_us,
            "example_share_pct": 100 * share,
            "example_directory": example["directory"],
        })
    return sorted(result, key=lambda r: (-r["mean_share_pct"], r["category"], r["shape"], r["variant"]))


def estimate_categories(rows, captures, factor):
    """Apply one hypothetical speedup at a time, preserving the real-input model weights."""
    per_model = defaultdict(list)
    examples = {}
    for row, report, frame in real_frames(rows, captures):
        key = row["model_sha256"]
        total = frame["us"]
        times = defaultdict(int)
        for i, (op, us) in enumerate(zip(report["graph"]["ops"], frame["ops_us"], strict=True)):
            category = describe(op)[1]
            times[category] += us
            share = us / total
            if category not in examples or share > examples[category][0]:
                examples[category] = (share, row, i, frame["trial"], us)
        per_model[key].append((row["speedup"], {k: us / total for k, us in times.items()}))
    result = []
    measured = geometric_mean(ratios([r for r in rows if r["real"]], "speedup").values())
    for category, (share, example, index, trial, us) in examples.items():
        scores, shares = [], []
        affected = 0
        for inputs in per_model.values():
            affected += any(category in fractions for _, fractions in inputs)
            projected = []
            for ratio, fractions in inputs:
                part = fractions.get(category, 0)
                projected.append(ratio / (1 - part + part / factor))
            scores.append(geometric_mean(projected))
            shares.append(fmean(f.get(category, 0) for _, f in inputs))
        estimate = geometric_mean(scores)
        require(math.isfinite(estimate), "estimated speedup out of range")
        result.append(
            {
                "chip": example["chip"],
                "cores": example["cores"],
                "plan": example["plan"],
                "category": category,
                "models": len(per_model),
                "affected_models": affected,
                "mean_share_pct": 100 * fmean(shares),
                "measured_speedup": measured,
                "assumed_op_speedup": factor,
                "estimated_speedup": estimate,
                "estimated_gain_pct": 100 * (estimate / measured - 1),
                "estimated_wins": sum(score > 1 for score in scores),
                "example_model": example["model"],
                "example_input": example["input"],
                "example_op": index,
                "example_trial": trial,
                "example_us": us,
                "example_share_pct": 100 * share,
                "example_directory": example["directory"],
            }
        )
    return sorted(result, key=lambda r: (-r["estimated_speedup"], r["category"]))


def show_estimates(estimates, top):
    print(f"  Estimates only, one category at {estimates[0]['assumed_op_speedup']:g}x, real inputs")
    for r in estimates[:top]:
        print(
            f"    {r['category']} | mean share {r['mean_share_pct']:.1f}% | "
            f"estimated ESP-DL/Nomi {r['estimated_speedup']:.4f}x, "
            f"{r['estimated_wins']}/{r['models']} wins | "
            f"{r['example_model']} {r['example_input']} --op {r['example_op']}"
        )


def memory_peaks(rows, limits):
    """The stack low-water mark can occur on any input, including synthetic cases."""
    result = []
    for key, limit in limits.items():
        minimum = key == "worker_free_bytes"
        if minimum and rows[0]["cores"] != 2:
            continue
        peak = (min if minimum else max)(rows, key=lambda row: row[key])
        missed = 0
        if limit is not None:
            missed = sum((r[key] < limit if minimum else r[key] > limit) for r in rows)
        result.append({
            "field": key, "limit": limit, "missed": missed, "bytes": peak[key],
            "model": Path(peak["model"]).stem, "input": peak["input"],
        })
    return result


def matrix_dataset(rows, candidate, baseline, estimates, memory=None):
    """Group inputs for navigation. Only real inputs contribute to the model list and score."""
    from profile_report import model_summary

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["model_sha256"]].append(row)
    models = []
    for series in grouped.values():
        real = [r for r in series if r["real"]]
        name = Path(real[0]["model"]).stem
        inputs = []
        synthetic = {r["input"]: r for r in series if not r["real"]}
        for row in real + [synthetic[k] for k in PATTERNS]:
            key = row["model_sha256"], row["input_sha256"]
            report = candidate[key][1]
            old = baseline[key][1] if baseline else None
            entry = model_summary(report, row["cores"], old, row.get("comparison") == "incl. input")
            entry.update(
                name=name, input=row["input"], real=row["real"], delta=row["delta_vs_fixed_us"],
                moved=row["moved_op"], moved_category=row["moved_category"],
                moved_delta=row["moved_delta_us"], overlap=row["moved_ranges_overlap"],
            )
            inputs.append(entry)
        models.append({
            "name": name,
            "inputs": inputs,
            "clean": geometric_mean(r["nomi_us"] for r in real),
            "espdl": geometric_mean(r["espdl_us"] for r in real),
            "comparison": {
                "percent": 100 * (1 / geometric_mean(r["baseline_speedup"] for r in real) - 1)
            } if baseline else None,
        })
    first = rows[0]
    report = candidate[first["model_sha256"], first["input_sha256"]][1]
    real = [r for r in rows if r["real"]]
    scores = ratios(real, "speedup")
    return {
        "name": "入力別の比較",
        "chip": first["chip"], "core": first["cores"], "plan": first["plan"], "rounds": first["rounds"],
        "target": report["nomi"]["target"], "emu": report["emulator"],
        "models": models, "excluded": [], "inputs": len(rows), "real": len(real),
        "memory": memory or [],
        "priorities": [
            [r["mean_share_pct"], r["category"], r["affected_models"], r["example_share_pct"] / 100,
             Path(r["example_model"]).stem, r["example_op"], r["example_input"]]
            for r in sorted(estimates, key=lambda e: (-e["mean_share_pct"], e["category"]))
        ],
        "wins": sum(x > 1 for x in scores.values()), "pairs": len(scores),
        "ratio": geometric_mean(scores.values()), "baseline": bool(baseline),
    }


def audit(models, pins, sources, core):
    """Index only after checking coverage and duplicates on each side separately."""
    selected = {m["model_sha256"] for m in models}
    reports = [(p, r) for p, r in captures(sources) if r["model_sha256"] in selected]
    rows = collect(models, pins, reports, core)
    return rows, {(r["model_sha256"], r["input_sha256"]): (p, r) for p, r in reports}


def timing_change(before, after, core, same_pack, include_input):
    def times(report):
        return [r["us"] + (r["input_us"] if include_input else 0) for r in samples(report, core, "clean")]

    left, right = times(before), times(after)
    old, new = median(left), median(right)
    # Compare real instrumented frames. Operator indices are meaningful
    # only for the exact same graph. Categories survive fusion/repacking.
    category, change = group_deltas(before, after, core)[0]
    op = delta = ""
    if same_pack:
        x, y = (profile(r, core)["ops_us"] for r in (before, after))
        diffs = [v - u for u, v in zip(x, y, strict=True)]
        i = max(range(len(diffs)), key=lambda i: abs(diffs[i]))
        if diffs[i]:
            op, delta = i, diffs[i]
    return {
        "comparison": "incl. input" if include_input else "clean",
        "before_us": old,
        "after_us": new,
        "change_us": new - old,
        "change_pct": 100 * (new - old) / old,
        "baseline_speedup": old / new,
        "ranges_overlap": min(left) <= max(right) and min(right) <= max(left),
        "changed_category": category if change else "",
        "category_change_us": change,
        "changed_op": op,
        "op_change_us": delta,
        "arena_change_bytes": after["graph"]["arena_bytes"] - before["graph"]["arena_bytes"],
        "stack_free_change_bytes": stack_free(after) - stack_free(before) if core == 2 else "",
        "baseline_plan": before["plan"],
        "baseline_pack_sha256": before["pack_sha256"],
        "baseline_firmware_sha256": before["nomi"]["firmware_sha256"],
        "baseline_host_sha256": before["host_sha256"],
    }


def compare_matrices(rows, baseline, candidate, allow_plan_change, require_new):
    require(baseline.keys() == candidate.keys(), "incomparable matrix inputs")
    staged_chips = set()
    same = {}
    for key, (path, after) in candidate.items():
        _, before = baseline[key]
        same[key] = comparable(before, after, allow_plan_change)
        for field in ("target", "firmware_sha256"):
            require(
                before["espdl"][field] == after["espdl"][field],
                f"changed ESP-DL {field}: {path}",
            )
        require(
            not require_new or before["nomi"]["firmware_sha256"] != after["nomi"]["firmware_sha256"],
            f"same Nomi firmware: {path}",
        )
        if not same[key] or before["plan"] != after["plan"]:
            staged_chips.add(after["chip"])
    for row in rows:
        key = row["model_sha256"], row["input_sha256"]
        path, before = baseline[key]
        _, after = candidate[key]
        row.update(timing_change(before, after, row["cores"], same[key], row["chip"] in staged_chips))
        row["baseline_directory"] = str(path)


def summarize_changes(rows, top):
    scores = ratios([r for r in rows if r["real"]], "baseline_speedup")
    regressions = [r for r in rows if r["change_us"] > 0]
    print(
        f"  vs baseline ({rows[0]['comparison']})  {sum(v > 1 for v in scores.values())}/{len(scores)} "
        f"real-input model wins | before/after {geometric_mean(scores.values()):.4f}x | "
        f"{len(regressions)}/{len(rows)} slower inputs"
    )
    gains = [r for r in rows if r["real"] and r["change_us"] < 0]
    for row in (
        sorted(regressions, key=lambda r: -r["change_pct"])[:top]
        + sorted(gains, key=lambda r: r["change_us"])[:top]
    ):
        overlap = " (ranges overlap)" if row["ranges_overlap"] else ""
        change = ""
        if row["changed_category"]:
            change = f" | largest group change {row['changed_category']} {row['category_change_us'] / 1000:+.3f} ms (instrumented)"
        print(
            f"  {row['change_pct']:+.2f}% {row['model']} {row['input']} | "
            f"{row['before_us'] / 1000:.3f} -> {row['after_us'] / 1000:.3f} ms{overlap}{change}"
        )


def real_scores(real):
    scores = ratios(real, "speedup")
    staged_scores = ratios(real, "staged_speedup")
    wins = sum(x > 1 for x in scores.values())
    return scores, wins, geometric_mean(scores.values()), geometric_mean(staged_scores.values())


def combined_inputs(subsets):
    """A chip-specific firmware is expected. Keep the experiment itself fixed."""
    fields = ("plan", "cores", "rounds", "host_sha256", "emulator_sha256")
    runs = {tuple(group[0][key] for key in fields) for group in subsets.values()}
    if len(subsets) > 1 and len(runs) == 1:
        return [r for group in subsets.values() for r in group if r["real"]]
    return []


def benchmark_markdown(subsets, target):
    """Use only verified captures. Preserve each clip's latency and threshold result."""
    summary = [
        "| Target | Faster exports | Inference | Including transfer | Real inputs"
        + (f" ≥ {target:g}× including transfer" if target else "") + " |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    details = [
        "| Export | Target | Input | Nomi (ms) | ESP-DL (ms) | Speedup |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]

    def append_summary(label, real):
        scores, wins, clean, total = real_scores(real)
        count = str(len(real))
        if target:
            count = f"{sum(r['staged_speedup'] >= target for r in real)} / {count}"
        summary.append(f"| {label} | {wins} / {len(scores)} | {clean:.3f}× | {total:.3f}× | {count} |")

    settings = []
    for chip, group in subsets.items():
        label = chip.upper()
        first = group[0]
        settings.append(f"{label} `{first['plan']}` ({first['cores']}c, {first['rounds']} runs)")
        real = [r for r in group if r["real"]]
        append_summary(label, real)
        for r in sorted(real, key=lambda r: (r["staged_speedup"], r["model"], r["input"])):
            details.append(
                f"| `{r['model']}` | {label} | `{r['input']}` | {r['nomi_staged_us'] / 1000:,.3f} | "
                f"{r['espdl_staged_us'] / 1000:,.3f} | {r['staged_speedup']:.3f}× |"
            )
    if combined := combined_inputs(subsets):
        append_summary("Combined", combined)
    return "\n".join([
        ", ".join(settings), "", *summary, "",
        "Speedup is ESP-DL time divided by Nomi time. Geometric means weight each export equally.",
        "Per-input medians below include transfer of the quantized tensor from flash.", "", *details, "",
    ])


def summarize(rows, top):
    real = [r for r in rows if r["real"]]
    synthetic = [r for r in rows if not r["real"]]
    scores, wins, speedup, total = real_scores(real)
    first = rows[0]
    print(
        f"{first['chip']} {first['cores']}c {first['plan']} | {len(rows)} verified inputs | n={first['rounds']} clean"
    )
    saved = sum(row.get("espdl_source") == "saved UART" for row in rows)
    if saved:
        print(f"  Reused verified ESP-DL UART for {saved}/{len(rows)} inputs")
    print(
        f"  Real inputs  {wins}/{len(scores)} model wins | ESP-DL/Nomi {speedup:.4f}x | incl. input {total:.4f}x"
    )
    print(
        f"  Synthetic    {sum(r['speedup'] > 1 for r in synthetic)}/{len(synthetic)} input wins | ESP-DL/Nomi {geometric_mean(r['speedup'] for r in synthetic):.4f}x"
    )
    for digest in sorted(scores, key=scores.get)[:top]:
        worst = min((r for r in real if r["model_sha256"] == digest), key=lambda r: r["speedup"])
        print(
            f"  {scores[digest]:.4f}x {worst['model']} | slowest relative input {worst['input']} | Nomi {worst['nomi_us'] / 1000:.3f} ms, ESP-DL {worst['espdl_us'] / 1000:.3f} ms | hot #{worst['hot_op']} {worst['hot_category']} {worst['hot_us'] / 1000:.3f} ms (instrumented)"
        )
    return wins / len(scores), speedup


def staged_target(rows, target, top):
    """Keep every pinned clip separate, including clips from the same model."""
    real = sorted((r for r in rows if r["real"]), key=lambda r: r["staged_speedup"])
    missed = [r for r in real if r["staged_speedup"] < target]
    worst = real[0]
    print(
        f"  Incl. input  {len(real) - len(missed)}/{len(real)} real inputs at least {target:g}x | "
        f"minimum {worst['staged_speedup']:.4f}x {worst['model']} {worst['input']}"
    )
    for row in missed[:top]:
        budget = row["espdl_staged_us"] / target
        elapsed = row["nomi_staged_us"]
        print(
            f"  {row['staged_speedup']:.4f}x {row['model']} {row['input']} | "
            f"Nomi {elapsed / 1000:.3f} ms, target {budget / 1000:.3f} ms | "
            f"save {(elapsed - budget) / 1000:.3f} ms incl. input"
        )
    if missed:
        return (
            f"{worst['chip']} {len(missed)}/{len(real)} real inputs below {target:g}x incl. input, "
            f"worst {worst['model']} {worst['input']} ({worst['staged_speedup']:.4f}x)"
        )


def selected_models(args):
    return [
        m
        for m in json.loads(CATALOG.read_text())["models"]
        if (not args.chip or Path(m["path"]).parent.name == args.chip) and args.filter in m["path"]
    ]


def show_coverage(args):
    by_chip = coverage(
        selected_models(args), real_inputs(CATALOG.parent),
        captures(args.sources, allow_empty=True), args.cores,
    )
    complete = not any(r["missing"] for r in by_chip.values())
    if args.json:
        print(json.dumps({"complete": complete, "chips": by_chip}, indent=2))
    else:
        for chip, r in sorted(by_chip.items()):
            print(
                f"{chip} {r['verified']}/{r['expected']} inputs verified, "
                f"{r['real_verified']}/{r['real_expected']} real, "
                f"{r['exports'] - len(r['missing'])}/{r['exports']} exports complete"
            )
            for model, missing in r["missing"].items():
                print(f"  {Path(model).stem} missing {', '.join(missing)}")
    if not complete:
        raise SystemExit(1)


def run_matrix(args):
    limits = {
        "arena_bytes": args.max_arena_bytes,
        "pack_bytes": args.max_pack_bytes,
        "worker_free_bytes": args.min_worker_stack_bytes,
    }
    require(all(n is None or n >= 0 for n in limits.values()), "memory limits must be nonnegative")
    for value, label in (
        (args.min_speedup, "--min-speedup"),
        (args.min_staged_speedup, "--min-staged-speedup"),
        (args.min_win_rate, "--min-win-rate"),
    ):
        require(
            math.isfinite(value) and value >= 0,
            f"{label} must be finite and nonnegative",
        )
    require(args.min_win_rate <= 1, "--min-win-rate is a fraction from 0 to 1")
    factor = args.estimate_op_speedup
    if factor is not None:
        require(math.isfinite(factor) and factor > 1, "--estimate-op-speedup must be finite and greater than 1")
    if args.estimates_csv:
        require(factor is not None, "--estimates-csv requires --estimate-op-speedup")
    paths = [path.resolve() for path in (args.csv, args.estimates_csv, args.shapes_csv, args.html, args.markdown) if path]
    require(len(paths) == len(set(paths)), "choose distinct output paths")
    for path in paths:
        if path.exists():
            raise FileExistsError(path)
    limit = args.max_regression_pct
    require(
        args.baseline or not (limit is not None or args.allow_plan_change or args.require_new_firmware),
        "matrix comparison options require --baseline",
    )
    if limit is not None:
        require(
            math.isfinite(limit) and limit >= 0,
            "--max-regression-pct must be finite and nonnegative",
        )
    models = selected_models(args)
    pins = real_inputs(CATALOG.parent)
    rows, candidate = audit(models, pins, args.sources, args.cores)
    baseline = None
    if args.baseline:
        _, baseline = audit(models, pins, args.baseline, args.cores)
        compare_matrices(rows, baseline, candidate, args.allow_plan_change, args.require_new_firmware)
    subsets = {chip: [r for r in rows if r["chip"] == chip] for chip in sorted({r["chip"] for r in rows})}
    if args.markdown:
        with args.markdown.open("x", encoding="utf-8") as f:
            f.write(benchmark_markdown(subsets, args.min_staged_speedup))
    memory = {chip: memory_peaks(subset, limits) for chip, subset in subsets.items()}
    estimates = {}
    if factor is not None or args.html:
        estimates = {chip: estimate_categories(subset, candidate, factor or 2) for chip, subset in subsets.items()}
    shapes = []
    if args.shapes_csv:
        shapes = [r for subset in subsets.values() for r in shape_costs(subset, candidate)]
    if args.html:
        from profile_report import write_html

        write_html([
            matrix_dataset(subset, candidate, baseline, estimates[chip], memory[chip]) for chip, subset in subsets.items()
        ], args.html)
    for path, data in (
        (args.csv, rows),
        (args.shapes_csv, shapes),
        (args.estimates_csv, [r for group in estimates.values() for r in group]),
    ):
        if path:
            with path.open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=data[0].keys())
                writer.writeheader()
                writer.writerows(data)
    failed, problems = [], []
    for chip, subset in subsets.items():
        wins, speedup = summarize(subset, args.top)
        if args.min_staged_speedup:
            problem = staged_target(subset, args.min_staged_speedup, args.top)
            if problem:
                problems.append(problem)
        for item in memory[chip]:
            low = item["field"] == "worker_free_bytes"
            extreme = "min" if low else "max"
            message = (
                f"{chip} {extreme} {item['field']} {item['bytes']} B | {item['model']} {item['input']}"
            )
            print("  " + message)
            if item["missed"]:
                problems.append(
                    f"{message} | {item['missed']}/{len(subset)} inputs "
                    f"{'below' if low else 'above'} {item['limit']} B"
                )
        if factor is not None:
            show_estimates(estimates[chip], args.top)
        if args.baseline:
            summarize_changes(subset, args.top)
        if wins < args.min_win_rate or speedup < args.min_speedup:
            failed.append(chip)
    if combined := combined_inputs(subsets):
        scores, wins, clean, total = real_scores(combined)
        print(
            f"Combined  {wins}/{len(scores)} model wins on {len(combined)} real inputs | "
            f"ESP-DL/Nomi {clean:.4f}x | incl. input {total:.4f}x"
        )
    elif len(subsets) > 1:
        print("Combined result omitted because the plan, cores, runs, host or emulator differ")
    if failed:
        problems.append("real-input target missed on " + ", ".join(failed))
    if limit is not None:
        slower = [r for r in rows if r["change_pct"] > limit]
        if slower:
            worst = max(slower, key=lambda r: r["change_pct"])
            problems.append(
                f"{len(slower)} inputs exceed {limit:g}% regression, worst: {worst['chip']} "
                f"{worst['model']} {worst['input']} (+{worst['change_pct']:.3f}%)"
            )
    require(not problems, "\n".join(problems))
