"""Find exact host plans under activation limits using pinned ESP-DL inputs and outputs."""

import argparse
import csv
import json
import re
import subprocess
import tempfile
from pathlib import Path

from inference_profile import convolution_macs, describe, require
from int8_inputs import pattern_bytes
from verify_profile import (
    CATALOG,
    ERRORS,
    ROOT,
    compile_pack,
    error_message,
    execute,
    sha,
)


def verify_output(row, output):
    require(
        len(output) == row["output_bytes"], "output length differs from the catalog"
    )
    require(sha(output) == row["output_sha256"], "output differs from the catalog")


def measure(host, model, chip, row, plan, replayed, limit=None):
    # A failed compiler or runner must never inherit a previous result.
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        try:
            pack, meta, report = compile_pack(
                host, model, chip, plan, folder, arena_limit=limit
            )
        except subprocess.CalledProcessError as exc:
            # Only a deliberate no-fit result is a data point. Compiler failures,
            # invalid layouts and bad output hashes must fail the entire check.
            if (
                limit
                and exc.returncode == 1
                and exc.cmd[1] == "compile-espdl-budget"
                and re.fullmatch(
                    rf"Error: no supported band plan fits {limit} bytes \(ordinary plan uses \d+\)\s*",
                    exc.stderr or "",
                )
            ):
                return None
            raise
        require(
            meta["input_element_bytes"] == row["input_element_bytes"],
            "input element width changed",
        )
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


def sweep(host, root, row, percentages, limits, host_sha, baseline):
    model = root / row["path"]
    chip = model.parent.name
    require(
        sha(model.read_bytes()) == row["model_sha256"],
        "source differs from the pinned catalog",
    )
    replayed = set()
    full, small = (
        measure(host, model, chip, row, mode, replayed) for mode in ("full", "small")
    )
    anchor, compiler = baseline.get(
        row["path"], (min(full["arena_bytes"], small["arena_bytes"]), host_sha)
    )
    base = {
        "chip": chip,
        "model": row["path"],
        "model_sha256": row["model_sha256"],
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
    for label, n in cases:
        require(n > 0, "budget rounded down to zero bytes")
        info = measure(host, model, chip, row, "budget", replayed, n)
        yield {
            **base,
            "target": label,
            "limit_bytes": n,
            "status": "verified" if info else "no-plan",
            **(info if info else dict.fromkeys(full, "")),
        }

    require(
        sha(model.read_bytes()) == row["model_sha256"], "source changed during sweep"
    )


def run(args):
    catalog = json.loads(CATALOG.read_text())
    models = [
        r
        for r in catalog["models"]
        if (not args.chip or Path(r["path"]).parent.name == args.chip)
        and args.filter in r["path"]
    ]
    require(models, "no catalog entries matched")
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
            args.host, args.upstream, row, percentages, limits, host_sha, baseline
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
        fits = [
            r for r in results if r["target"] == target and r["status"] == "verified"
        ]
        added = sum(r["conv_macs"] > r["full_conv_macs"] for r in fits)
        print(
            f"{target:>12} {len(fits)}/{len(models)} verified, {added} with extra convolution MACs"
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
    try:
        run(parser.parse_args())
    except ERRORS as exc:
        parser.error(error_message(exc))


if __name__ == "__main__":
    main()
