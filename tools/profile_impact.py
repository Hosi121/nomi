"""Relate measured isolated speedups to a single verified full inference."""

import csv
from statistics import median

from inference_profile import comparable, describe, durations, load, profile, require


def checked_capture(path):
    require(path.is_dir(), f"impact needs a capture directory with UART logs: {path}")
    report = load(path)
    require("op_sha256" in report, f"rerun with --check-ops: {path}")
    require("cooperative_us" not in report["nomi"]["target"], "cooperative waits cannot be attributed to a replay")
    return report


def check_source(full, replay, firmware):
    require("isolated" in replay, "each --pair needs two --op runs")
    scope = replay["isolated"]
    i = scope["index"]
    for key in ("format", "chip", "cores", "rounds", "model_sha256", "emulator_sha256", "plan"):
        require(full[key] == replay[key], f"#{i} replay differs from whole model in {key}")
    require(full["nomi"]["target"] == replay["nomi"]["target"], f"#{i} replay target changed")
    require(replay["nomi"]["firmware_sha256"] == firmware, f"#{i} wrong replay firmware")
    require(scope["source_pack_sha256"] == full["pack_sha256"], f"#{i} wrong source pack")
    require(scope["source_input_sha256"] == full["input_sha256"], f"#{i} wrong source input")
    require(i < len(full["graph"]["ops"]) and replay["graph"]["ops"] == [full["graph"]["ops"][i]],
            f"#{i} wrong source operator")
    require(full["op_sha256"][i] == replay["output_sha256"], f"#{i} wrong source destination")
    return i


def estimate(full, pairs, cores, candidate=None):
    """Scale only the measured indices, using their shares of one representative frame."""
    require("isolated" not in full and cores in full["cores"], "need a whole baseline with the requested cores")
    require(not full["graph"]["streams_input"], "operator replay requires resident input")
    frame = profile(full, cores)
    clean = median(durations(full, cores))
    require(frame["us"] > 0 and clean > 0, "zero whole-model time")
    old_fw = full["nomi"]["firmware_sha256"]
    new_fw = None
    measured = None
    observed = None
    if candidate is not None:
        comparable(full, candidate)
        new_fw = candidate["nomi"]["firmware_sha256"]
        measured = median(durations(candidate, cores))
        observed = profile(candidate, cores)

    replays = {}
    for old, new in pairs:
        if new_fw is None:
            new_fw = new["nomi"]["firmware_sha256"]
        require(old_fw != new_fw, "expected a different candidate firmware")
        i = check_source(full, old, old_fw)
        check_source(full, new, new_fw)
        comparable(old, new)
        require(i not in replays, f"duplicate operator #{i}")
        a, b = (median(durations(r, cores)) for r in (old, new))
        require(min(a, b) > 0, f"#{i} replay below timer resolution")
        replays[i] = a, b
    require(replays, "expected a replay pair")

    # The isolated clean timer covers dispatch. Its ratio is a proxy for
    # the change in the graph. Never sum isolated durations or extrapolate
    # the result of one layer to other layers with the same opcode.
    rows = []
    for i, (op, us) in enumerate(zip(full["graph"]["ops"], frame["ops_us"], strict=True)):
        share = us / frame["us"]
        before, after = replays.get(i, (None, None))
        saving = clean * share * (1 - after / before) if before is not None else None
        rows.append({
            "index": i,
            "category": describe(op)[1],
            "trial": frame["trial"],
            "in_graph_us": us,
            "share_pct": 100 * share,
            "replay_before_us": before,
            "replay_after_us": after,
            "estimated_saved_us": saving,
            "candidate_trial": observed["trial"] if observed else None,
            "candidate_in_graph_us": observed["ops_us"][i] if observed else None,
            "instrumented_saved_us": us - observed["ops_us"][i] if observed else None,
        })
    covered = [rows[i] for i in sorted(replays)]
    return {
        "baseline_us": clean,
        "estimated_us": clean - sum(r["estimated_saved_us"] for r in covered),
        "measured_us": measured,
        "coverage_pct": sum(r["share_pct"] for r in covered),
        "rows": rows,
    }


def run_impact(args):
    full = checked_capture(args.baseline)
    pairs = ((checked_capture(a), checked_capture(b)) for a, b in args.pair)
    candidate = checked_capture(args.candidate) if args.candidate else None
    result = estimate(full, pairs, args.cores, candidate)
    rows = result["rows"]
    if args.csv:
        with args.csv.open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    base, predicted, actual = (result[k] for k in ("baseline_us", "estimated_us", "measured_us"))
    print(f"{full['model']} {full['chip']} {args.cores}c | {len(args.pair)}/{len(rows)} operators, "
          f"{result['coverage_pct']:.2f}% of instrumented trial {rows[0]['trial']}")
    print(f"Clean baseline {base / 1000:.3f} ms | estimate {predicted / 1000:.3f} ms "
          f"({100 * (predicted / base - 1):+.2f}%) assuming all other costs unchanged")
    if actual is not None:
        print(f"Measured clean {actual / 1000:.3f} ms ({100 * (actual / base - 1):+.2f}%) | "
              f"measured minus estimate {(actual - predicted) / 1000:+.3f} ms")
    covered = [r for r in rows if r["estimated_saved_us"] is not None]
    for r in sorted(covered, key=lambda r: -abs(r["estimated_saved_us"]))[:args.top]:
        print(f"  #{r['index']} {r['category']} | replay {r['replay_before_us']:g} -> "
              f"{r['replay_after_us']:g} us | estimated saving {r['estimated_saved_us']:+.2f} us")
    missing = [r for r in rows if r["estimated_saved_us"] is None]
    rank = "in_graph_us" if actual is None else "instrumented_saved_us"
    for r in sorted(missing, key=lambda r: -abs(r[rank]))[:args.top]:
        if r[rank]:
            detail = (f"{r['share_pct']:.2f}% of baseline trial" if actual is None
                      else f"instrumented saving {r[rank]:+d} us")
            print(f"  #{r['index']} {r['category']} | no replay, {detail}")
