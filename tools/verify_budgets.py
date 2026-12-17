"""Find exact host plans under activation limits using pinned ESP-DL inputs and outputs."""

import argparse
import csv
import json
import re
import subprocess
import tempfile
from pathlib import Path
from statistics import median

from inference_profile import (
    STREAM_PLANS,
    convolution_macs,
    describe,
    require,
)
from int8_inputs import pattern_bytes
from verify_arena import input_reads
from verify_profile import (
    CATALOG,
    ERRORS,
    ROOT,
    compile_pack,
    error_message,
    execute,
    is_no_plan,
    sha,
)


def verify_output(row, output):
    require(
        len(output) == row["output_bytes"], "output length differs from the catalog"
    )
    require(sha(output) == row["output_sha256"], "output differs from the catalog")


def measure(host, model, chip, row, plan, replayed, limit=None, *, interface=None):
    # A failed compiler or runner must never inherit a previous result.
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        try:
            pack, meta, report = compile_pack(
                host, model, chip, plan, folder, arena_limit=limit
            )
        except subprocess.CalledProcessError as exc:
            if is_no_plan(exc, plan, limit):
                return None
            raise
        require(not meta.get("stateful"), "stateful pack requires profile_sequence")
        require(meta["streams_input"] is (plan in STREAM_PLANS), "wrong input mode")
        require(
            meta["rounding"] == {"p4": "HalfEven", "s3": "HalfUp"}[chip],
            "wrong rounding mode",
        )
        require(
            meta["input_element_bytes"] == row["input_element_bytes"],
            "input element width changed",
        )
        require(
            sum(o["bytes"] for o in meta["outputs"]) == row["output_bytes"],
            "output layout differs from catalog",
        )
        if interface is not None:
            for field in ("input_bytes", "outputs"):
                require(
                    interface.setdefault(field, meta[field]) == meta[field],
                    f"{field} changed for {plan}",
                )
        reads = input_reads(meta)
        digest = sha(pack.read_bytes())
        if digest not in replayed:
            x, y = folder / "input.bin", folder / "output.bin"
            x.write_bytes(
                pattern_bytes("fixed", meta["input_bytes"], meta["input_element_bytes"])
            )
            execute(host, "run-quant", pack, x, y)
            verify_output(row, y.read_bytes())
            replayed.add(digest)
        macs = sum(
            convolution_macs(k, attrs) or 0
            for k, _, attrs in map(describe, meta["ops"])
        )
        return {
            "arena_bytes": meta["arena_bytes"],
            "live_bytes": report["peak_live"],
            "pack_bytes": meta["file_bytes"],
            "ops": len(meta["ops"]),
            "input_reads": len(reads) or 1,
            "input_read_bytes": sum(reads) if reads else meta["input_bytes"],
            "conv_macs": macs,
            "pack_sha256": digest,
            "output_sha256": row["output_sha256"],
        }


def read_baseline(path, revision, models):
    """Keep the same byte limits when a new full or small plan gets smaller."""
    selected = {row["path"]: row["model_sha256"] for row in models}
    result = {}
    with path.open(newline="") as source:
        for item in csv.DictReader(source):
            name = item["model"]
            if name not in selected:
                continue
            require(
                item["catalog"] == revision
                and item["chip"] == Path(name).parent.name
                and item["model_sha256"] == selected[name],
                f"baseline source changed for {name}",
            )
            compiler = item.get("anchor_host_sha256", item["host_sha256"])
            size = (
                int(item["anchor_bytes"])
                if "anchor_bytes" in item
                else min(int(item["full_bytes"]), int(item["small_bytes"]))
            )
            require(
                0 < size < 2**32 and re.fullmatch("[a-f0-9]{64}", compiler or ""),
                "invalid baseline",
            )
            require(
                result.setdefault(name, (size, compiler)) == (size, compiler),
                f"conflicting baseline for {name}",
            )
    require(result.keys() == selected.keys(), "missing models in baseline")
    require(
        len({compiler for _, compiler in result.values()}) == 1,
        "mixed baseline compilers",
    )
    return result


def pressure(n, interface, *, streamed=False):
    # Outputs may alias. The sum of their logical sizes isn't a lower bound.
    largest = max(o["bytes"] for o in interface["outputs"])
    for field, size in (
        ("input", interface["input_bytes"]),
        ("largest-output", largest),
    ):
        if size >= n and not (streamed and field == "input"):
            return field + ("-equals-limit" if size == n else "-exceeds-limit")
    return "layout"


def smallest(attempts):
    """Pick a verified pack, retaining the exact limit that produced it."""
    return min(
        ((key, info) for key, info in attempts.items() if info is not None),
        key=lambda item: (
            item[1]["arena_bytes"],
            item[1]["conv_macs"],
            item[1]["input_read_bytes"],
            item[0][1] or 0,
            item[0][0],
        ),
    )


def probe_nearby(failed, interface, stream_plan, steps, attempts, check):
    # Use bisection to choose probes only. A missed placement at one limit
    # says nothing about every lower limit. A pack can also use less than
    # its compile limit, so always report both numbers.
    largest = max(o["bytes"] for o in interface["outputs"])
    for limit in sorted(failed):
        low = max(limit + 1, largest)
        if stream_plan != "stream-budget":
            low = max(low, interface["input_bytes"])
        for _ in range(steps):
            high = smallest(attempts)[1]["arena_bytes"]
            if low >= high:
                break
            mid = (low + high) // 2
            resident = check("budget", mid) if mid >= interface["input_bytes"] else None
            streamed = (
                check("stream-budget", mid) if stream_plan == "stream-budget" else None
            )
            if not (resident or streamed):
                low = mid + 1
    return smallest(attempts)


def sweep(
    host,
    root,
    row,
    percentages,
    limits,
    host_sha,
    baseline,
    stream_plan,
    nearby_steps=0,
):
    model = root / row["path"]
    chip = model.parent.name
    require(
        sha(model.read_bytes()) == row["model_sha256"],
        "source differs from the pinned catalog",
    )
    replayed = set()
    interface = {}
    attempts = {}

    def check(plan, limit=None):
        key = plan, limit
        if key not in attempts:
            attempts[key] = measure(
                host, model, chip, row, plan, replayed, limit, interface=interface
            )
        return attempts[key]

    full, small = check("full"), check("small")
    stream = None
    if stream_plan == "stream" and "stream" in row["host_plans"]:
        stream = check("stream")
    anchor, compiler = baseline.get(
        row["path"], (min(full["arena_bytes"], small["arena_bytes"]), host_sha)
    )
    base = {
        "chip": chip,
        "model": row["path"],
        "model_sha256": row["model_sha256"],
        "input_bytes": interface["input_bytes"],
        "output_bytes": row["output_bytes"],
        "largest_output_bytes": max(o["bytes"] for o in interface["outputs"]),
        "full_bytes": full["arena_bytes"],
        "small_bytes": small["arena_bytes"],
        "anchor_bytes": anchor,
        "anchor_host_sha256": compiler,
        "full_ops": full["ops"],
        "full_conv_macs": full["conv_macs"],
    }
    cases = [(f"{p}%", anchor * p // 100) for p in percentages] + [
        (f"{n} B", n) for n in limits
    ]
    results = []
    failed = set()
    for label, n in cases:
        require(n > 0, "budget rounded down to zero bytes")
        info = check("budget", n)
        stream_status = "unsupported" if stream_plan else "not-requested"
        if stream_plan == "stream-budget":
            stream = check(stream_plan, n)
            stream_status = "verified" if stream else "no-plan"
        elif stream:
            stream_status = "verified" if stream["arena_bytes"] <= n else "over-limit"
        if not info and stream_status != "verified":
            failed.add(n)
        results.append(
            {
                **base,
                "target": label,
                "limit_bytes": n,
                "status": "verified" if info else "no-plan",
                "pressure": "" if info else pressure(n, interface),
                **(info if info else dict.fromkeys(full, "")),
                "stream_plan": stream_plan or "",
                "stream_status": stream_status,
                "stream_pressure": (
                    pressure(n, interface, streamed=True)
                    if stream_status == "no-plan"
                    else ""
                ),
                **{f"stream_{key}": stream[key] if stream else "" for key in full},
            }
        )

    if nearby_steps:
        (plan, cap), best = probe_nearby(
            failed, interface, stream_plan, nearby_steps, attempts, check
        )
        for result in results:
            n = result["limit_bytes"]
            fields = {
                "nearby_plan": plan,
                "nearby_compile_bytes": cap,
                "nearby_arena_bytes": best["arena_bytes"],
                "nearby_extra_bytes": max(0, best["arena_bytes"] - n),
                "nearby_live_bytes": best["live_bytes"],
                "nearby_pack_sha256": best["pack_sha256"],
                "nearby_output_sha256": best["output_sha256"],
            }
            result.update(fields if n in failed else dict.fromkeys(fields, ""))

    require(
        sha(model.read_bytes()) == row["model_sha256"], "source changed during sweep"
    )
    yield from results


def run(args):
    catalog = json.loads(CATALOG.read_text())
    models = [
        r
        for r in catalog["models"]
        if (not args.chip or Path(r["path"]).parent.name == args.chip)
        and args.filter in r["path"]
    ]
    require(models, "no catalog entries matched")
    nearby_steps = getattr(args, "nearby_steps", 0)
    require(0 <= nearby_steps <= 32, "--nearby-steps must be in 0..32")
    limits = args.limits or []
    percentages = args.percent or ([] if limits else [90, 75, 50])
    require(all(1 <= p <= 100 for p in percentages), "percentages must be in 1..100")
    require(all(0 < n < 2**32 for n in limits), "byte limits must be in 1..2^32-1")
    require(
        len(set(limits)) == len(limits) and len(set(percentages)) == len(percentages),
        "duplicate target",
    )
    require(not args.csv.exists(), f"refusing to overwrite {args.csv}")
    baseline = {}
    if args.baseline:
        require(percentages, "--baseline requires percentage targets")
        baseline = read_baseline(args.baseline, catalog["revision"], models)
    host_sha = sha(args.host.read_bytes())
    results = []
    for row in models:
        require(
            row["native"] and {"full", "small"} <= set(row["host_plans"]),
            f"unsupported {row['path']}",
        )
        print(row["path"], flush=True)
        for item in sweep(
            args.host,
            args.upstream,
            row,
            percentages,
            limits,
            host_sha,
            baseline,
            args.stream,
            nearby_steps,
        ):
            results.append(
                {"catalog": catalog["revision"], "host_sha256": host_sha, **item}
            )
    require(sha(args.host.read_bytes()) == host_sha, "compiler changed during sweep")
    with args.csv.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    for target in dict.fromkeys(r["target"] for r in results):
        group = [r for r in results if r["target"] == target]
        fits = [r for r in group if r["status"] == "verified"]
        added = sum(r["conv_macs"] > r["full_conv_macs"] for r in fits)
        change = [
            100 * (r["conv_macs"] / r["full_conv_macs"] - 1)
            for r in fits
            if r["full_conv_macs"]
        ]
        line = f"{target:>12} {len(fits)}/{len(models)} verified, {added} with extra convolution MACs"
        if change:
            line += f" (median {median(change):+.2f}%, max {max(change):+.2f}%)"
        if args.stream:
            streamed = [r for r in group if r["stream_status"] == "verified"]
            extra = sum(r["status"] == "no-plan" for r in streamed)
            line += f", {len(streamed)} {args.stream} verified ({extra} additional)"
        print(line)
        for r in group:
            if r.get("nearby_plan"):
                cap = r["nearby_compile_bytes"]
                source = f" (compile limit {cap} B)" if cap is not None else ""
                print(
                    f"  {r['chip']} {Path(r['model']).stem}: verified {r['nearby_plan']}{source}, "
                    f"{r['nearby_arena_bytes']} B arena (+{r['nearby_extra_bytes']} B)"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "upstream", type=Path, help="pinned esp-dl checkout or matching catalog mirror"
    )
    parser.add_argument("--host", type=Path, default=ROOT / "target/release/nomi-host")
    parser.add_argument("--chip", choices=["s3", "p4"])
    parser.add_argument(
        "--filter", default="", help="substring of the pinned model path"
    )
    parser.add_argument("--csv", required=True, type=Path)
    stream = parser.add_mutually_exclusive_group()
    stream.add_argument(
        "--stream",
        action="store_const",
        const="stream",
        help="also check supported row-streamed inputs separately",
    )
    stream.add_argument(
        "--stream-budget",
        dest="stream",
        action="store_const",
        const="stream-budget",
        help="also plan input reads and intermediate bands under each byte limit",
    )
    parser.add_argument(
        "--baseline", type=Path, help="use the reference sizes in an earlier sweep CSV"
    )
    parser.add_argument(
        "--percent",
        type=int,
        nargs="+",
        help="percent of min(full, small), defaults to 90 75 50",
    )
    parser.add_argument(
        "--bytes", dest="limits", type=int, nargs="+", help="absolute activation limits"
    )
    parser.add_argument(
        "--nearby-steps",
        type=int,
        default=0,
        help="on a miss, try up to N other limits per target and report the smallest verified pack arena found",
    )
    try:
        run(parser.parse_args())
    except ERRORS as exc:
        parser.error(error_message(exc))


if __name__ == "__main__":
    main()
