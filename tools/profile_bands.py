"""Compare convolution work across verified plans, including split and fused layers."""

import csv

from inference_profile import (
    comparable,
    convolution_macs,
    describe,
    load,
    profile,
    require,
    shape,
    staged,
)
from verify_arena import input_reads


def parent(report):
    require("isolated" not in report and "op_sha256" in report, "need a whole run with --check-ops")
    require("cooperative_us" not in report["nomi"]["target"], "cooperative waits obscure filter costs")
    if report["plan"] == "full":
        return report["pack_sha256"], report["graph"]["arena_bytes"], len(report["graph"]["ops"])
    require("full_host" in report, "missing full host comparison")
    full = report["full_host"]
    return full["pack_sha256"], full["arena_bytes"], full["ops"]


def geometry(op, attrs):
    # Height and vertical padding vary at band edges. Even the parameter
    # offsets can change when the compiler retries with a compact layout.
    # Compare workloads by shape, never by layer index or filter address.
    outputs = attrs["shifts"]["len"]
    if op == "JoinedPointwise":
        channels = "+".join(str(c) for c in attrs["channels"] if c)
        return f"w{attrs['spatial'][1]} c{channels}->{outputs} upsample={attrs['upsample']}"
    _, width, channels = attrs["hwc"]
    sy, sx = attrs.get("stride", (1, 1))
    types = ""
    if op == "Wide.Conv":
        types = f" a{8 if attrs['activation8'] else 16}w{8 if attrs['weight8'] else 16}"
    return (
        f"w{width} c{channels}->{outputs} s{sy}x{sx} px{attrs.get('pad', (0, 0))[1]} "
        f"g{attrs.get('groups', 1)} d{attrs.get('dilation', 1)}{types}"
    )


def convolutions(report, frame):
    groups = {}
    for i, (record, us) in enumerate(zip(report["graph"]["ops"], frame["ops_us"], strict=True)):
        op, category, attrs = describe(record)
        macs = convolution_macs(op, attrs)
        if macs is None:
            continue
        key = category, geometry(op, attrs)
        if key not in groups:
            groups[key] = {
                "first_op": i, "first_shape": shape(attrs), "calls": 0, "valid_macs": 0, "us": 0,
            }
        group = groups[key]
        group["calls"] += 1
        group["valid_macs"] += macs
        group["us"] += us
    return groups


def differences(base, candidate, cores):
    require(parent(base) == parent(candidate), "different full packs")
    require(cores in base["cores"], "missing requested cores")
    comparable(base, candidate, allow_plan_change=True)
    require(base["nomi"]["firmware_sha256"] == candidate["nomi"]["firmware_sha256"], "different Nomi firmware")
    frames = [profile(r, cores) for r in (base, candidate)]
    before, after = [convolutions(r, f) for r, f in zip((base, candidate), frames)]
    require(before or after, "no convolutions to compare")
    rows = []
    empty = {"first_op": None, "first_shape": "", "calls": 0, "valid_macs": 0, "us": 0}
    for key in sorted(before.keys() | after.keys()):
        old, new = before.get(key, empty), after.get(key, empty)
        row = {"category": key[0], "geometry": key[1]}
        for name, group, frame in zip(("before", "after"), (old, new), frames):
            row[f"{name}_trial"] = frame["trial"]
            for field in ("first_op", "first_shape", "calls", "valid_macs", "us"):
                row[f"{name}_{field}"] = group[field]
        for field in ("calls", "valid_macs", "us"):
            row[f"delta_{field}"] = new[field] - old[field]
        rows.append(row)
    return sorted(rows, key=lambda r: -abs(r["delta_us"]))


def run_bands(args):
    captures = (args.baseline, args.candidate)
    require(all(path.is_dir() for path in captures), "bands needs capture directories with UART logs")
    base, candidate = [load(path) for path in captures]
    rows = differences(base, candidate, args.cores)
    if args.csv:
        with args.csv.open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(f"{base['model']} {base['chip']} {args.cores}c | same firmware and full pack, n={base['rounds']}")
    for name, report in (("before", base), ("after", candidate)):
        frame = profile(report, args.cores)
        reads = input_reads(report["graph"])
        traffic = sum(reads) if reads else report["graph"]["input_bytes"]
        calls, macs, us = (sum(row[f"{name}_{k}"] for row in rows) for k in ("calls", "valid_macs", "us"))
        print(
            f"{name} {report['plan']} | arena {report['graph']['arena_bytes']:,} B | "
            f"input {traffic:,} B | clean incl. input {staged(report, args.cores) / 1000:.3f} ms | "
            f"trial #{frame['trial']} convolutions {us / 1000:.3f} ms, remaining {(frame['us'] - us) / 1000:.3f} ms "
            f"| {calls:,} calls, {macs:,} valid MACs"
        )
    print("Largest time changes by convolution geometry (instrumented, first example in each plan)")
    for r in rows[:args.top]:
        first = ["-" if r[k] is None else f"#{r[k]}" for k in ("before_first_op", "after_first_op")]
        print(
            f"  {r['delta_us'] / 1000:+9.3f} ms  {r['category']} {r['geometry']} "
            f"| {r['before_calls']} -> {r['after_calls']} calls | {r['delta_valid_macs']:+,} MACs "
            f"| {first[0]} -> {first[1]}"
        )
