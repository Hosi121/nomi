"""Check signed key bounds with the exact query, key and LUT bytes of a verified model."""

import csv
import hashlib
import tempfile
from pathlib import Path

from inference_profile import describe, integer, load, require
from int8_inputs import pattern_bytes
from profile_pack import operator_bank
from verify_espdl_catalog import execute


def distance(table, shift):
    require(len(table) == 512 and integer(shift) and shift <= 21, "invalid score lookup")
    # Holes are not a zero suffix. The last entry persists for all clamped indices.
    end = len(bytes(table).rstrip(b"\0"))
    return (end << shift) if end < 512 else 2**32 - 1


def head_bounds(queries, keys, threshold):
    """Use the preceding 64-key panel's peak even for subsets of 16 or 32."""
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        raise ValueError("bounds requires NumPy") from exc

    n = len(queries) // 64
    panels = n // 64
    require(len(queries) == len(keys) == n * 64 and panels >= 2, "need at least two full panels")
    q = np.frombuffer(queries, np.int8).reshape(n, 64)
    # Only complete panels participate. K is stored as [group, channel, lane].
    k = np.frombuffer(keys, np.int8, panels * 4096).reshape(-1, 64, 16)
    k = k.transpose(0, 2, 1).reshape(-1, 64).astype(np.int32)
    boxes = {}
    for width in (16, 32, 64):
        groups = k[64:].reshape(-1, width, 64)
        boxes[width] = groups.min(axis=1).T, groups.max(axis=1).T
    counts = {width: [0, 0] for width in boxes}
    # Keep storage linear in the sequence length. Both dot products and
    # bounds have magnitude <= 64 * 128**2. Subtraction also fits INT32.
    for start in range(0, n, 64):
        rows = q[start:start + 64].astype(np.int32)
        pos, neg = rows.clip(min=0), rows.clip(max=0)
        dots = rows @ k.T
        peak = np.maximum.accumulate(dots.reshape(len(rows), panels, 64).max(axis=2), axis=1)
        for width, (lo, hi) in boxes.items():
            before = peak[:, :-1].repeat(64 // width, axis=1)
            upper = pos @ hi + neg @ lo
            exact = dots[:, 64:].reshape(len(rows), -1, width).max(axis=2)
            require((upper >= exact).all(), "key bound below an observed dot product")
            if threshold <= 2 * 64 * 128**2:
                counts[width][0] += int((before - upper >= threshold).sum())
                counts[width][1] += int((before - exact >= threshold).sum())
    for width, (hits, possible) in counts.items():
        checks = n * (panels - 1) * (64 // width)
        yield dict(
            tokens=n, width=width, zero_distance=threshold,
            blocks=n * panels * (64 // width), checks=checks, skip=hits, oracle=possible,
            dots_per_check=hits * width / checks,
        )


def span(data, desc, size):
    start = desc["start"]
    require(
        integer(start) and desc["len"] == size and start + size <= len(data),
        "invalid attention snapshot span",
    )
    return memoryview(data)[start:start + size]


def analyze(op, bank, arena):
    name, _, a = describe(op)
    require(name == "BlockedKeyValueAttention" and a["width"] == 64 and a["wide"] is False,
            "expected blocked INT8 attention with head width 64")
    heads, size = a["heads"], a["dst"]["len"]
    require(integer(heads, 1) and integer(size, 1) and size % (64 * heads) == 0, "invalid attention shape")
    pitch = size // heads
    q, k, _ = (span(arena, desc, size) for desc in a["qkv"])
    table = span(bank, a["score_table"], 512)
    threshold = distance(table, a["index_shift"])
    # This is the static P4 gate only. Each worker also needs room for
    # the bounds and can disable them after sampling its first 16 queries.
    eligible = (
        max(table) <= 127 and all(x == table[255] for x in table[256:])
        and threshold <= 1024 and (pitch // 64) % 64 <= 1
    )
    for head in range(heads):
        region = slice(head * pitch, (head + 1) * pitch)
        for row in head_bounds(q[region], k[region], threshold):
            yield dict(head=head, eligible=eligible and row["width"] == 64, **row)


def check_file(path, digest):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"different bytes: {path}")


def snapshots(args, compile_pack, work):
    require(args.capture.is_dir(), "need a capture directory with UART logs")
    report = load(args.capture)
    require(report["chip"] == "p4" and "op_sha256" in report and "isolated" not in report,
            "need a whole P4 run with --check-ops")
    check_file(args.host, report["host_sha256"])
    check_file(args.model, report["model_sha256"])
    meta = report["graph"]
    source = work / "input.bin"
    if args.input:
        source.write_bytes(args.input.read_bytes())
    else:
        require(report["input"] in ("fixed", "random", "edges", "zeros"), "provide the original --input")
        source.write_bytes(pattern_bytes(report["input"], meta["input_bytes"], meta["input_element_bytes"]))
    check_file(source, report["input_sha256"])
    pack, actual, _ = compile_pack(
        args.host, args.model, "p4", report["plan"], work, arena_limit=report.get("compile_arena_bytes"),
    )
    check_file(pack, report["pack_sha256"])
    require(actual == meta, "rebuilt graph differs from capture")
    for i, op in enumerate(meta["ops"]):
        if args.op is not None and args.op != i:
            continue
        attrs = op.get("BlockedKeyValueAttention")
        if not attrs:
            continue
        if args.op is None and (
            attrs["width"] != 64 or attrs["wide"] or attrs["dst"]["len"] < attrs["heads"] * 128 * 64
        ):
            continue
        with tempfile.TemporaryDirectory(dir=work) as directory:
            part = Path(directory) / "single"
            execute(args.host, "isolate-quant", pack, source, str(i), part)
            check_file(part / "output.bin", report["op_sha256"][i])
            bank = operator_bank((part / "model.q8").read_bytes())
            for row in analyze(op, bank, (part / "input.bin").read_bytes()):
                yield dict(pack_sha256=report["pack_sha256"], input_sha256=report["input_sha256"], op=i, **row)
    check_file(args.host, report["host_sha256"])


def run_bounds(args, compile_pack):
    with tempfile.TemporaryDirectory(prefix="nomi-bounds-") as directory:
        rows = list(snapshots(args, compile_pack, Path(directory)))
    require(rows, "no matching blocked attention operator")
    if args.csv:
        with args.csv.open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print("Potential skips over complete panels, before runtime sampling. Cost limit in dots per check.")
    print("  op  tokens  keys    gap    skip  oracle  cost limit  P4 candidate")
    for op, width in sorted({(r["op"], r["width"]) for r in rows}):
        group = [r for r in rows if (r["op"], r["width"]) == (op, width)]
        first = group[0]
        blocks, checks, hits, oracle = (sum(r[k] for r in group) for k in ("blocks", "checks", "skip", "oracle"))
        print(f"{op:4} {first['tokens']:7} {width:5} {first['zero_distance']:6} "
              f"{hits/blocks:7.2%} {oracle/blocks:7.2%} {hits*width/checks:11.2f}  {first['eligible']}")
