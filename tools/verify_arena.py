"""Validate a compiler --arena-report and identify the buffers at its live peak."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


def check(ok, message):
    if not ok:
        raise ValueError(message)


def fields(record, keys, label):
    check(isinstance(record, dict), f"{label}: expected an object")
    for key in keys:
        value = record.get(key)
        check(type(value) is int and value >= 0, f"{label}: invalid {key}")
        yield value


@dataclass(frozen=True)
class Binding:
    index: int
    name: str
    owner: int
    offset: int
    start: int
    length: int
    reserved: int
    first: int
    last: int

    def __str__(self):
        return f"#{self.index} {self.name}".rstrip()

    def live(self, step):
        return self.first <= step <= self.last


def check_aliases(rows, report):
    for kind in ("donations", "shuffles"):
        records = report.get(kind, [])
        check(isinstance(records, list), f"invalid {kind}")
        for i, record in enumerate(records):
            label = f"{kind}[{i}]"
            src, dst, step = fields(record, ("src", "dst", "last_read"), label)
            check(src < len(rows) and dst < len(rows) and src != dst, f"{label}: invalid source/destination")
            a, b = rows[src], rows[dst]
            root = rows[b.owner]
            label = f"{label} {a} -> {b} at op {step}"
            check(
                a.owner == b.owner != dst and a.length == b.length and a.start == b.start,
                f"{label}: source and destination must alias the same extent",
            )
            check(step == b.first, f"{label}: destination starts at op {b.first}, not at last read")
            if kind == "donations":
                start, length = fields(record, ("start", "length"), label)
                check(a.first < step, f"{label}: source must predate the donation")
                check(
                    length > 0
                    and root.start + root.length <= start
                    and start + length <= root.start + root.reserved,
                    f"{label}: scratch outside the unused tail of {root}",
                )
            else:
                (idx,) = fields(record, ("scratch",), label)
                check(idx < len(rows), f"{label}: invalid shuffle scratch index")
                tmp = rows[idx]
                check(
                    a.offset == b.offset == 0 and root.length == a.length and a.first <= step,
                    f"{label}: shuffle must cover the entire source",
                )
                check(
                    tmp.owner == idx != b.owner and tmp.first == tmp.last == step and tmp.length * 2 == b.length,
                    f"{label}: invalid half-size scratch {tmp}",
                )
            for other in rows:
                if other.index not in (src, dst, b.owner) and other.owner == b.owner and other.live(step):
                    raise ValueError(f"{label}: would overwrite live view {other}")


def verify(report):
    capacity, peak = fields(report, ("capacity", "peak_live"), "arena")
    check(report.get("unit") in ("f32", "i8"), "expected f32 or i8 units")
    width = 4 if report["unit"] == "f32" else 1
    raw = report.get("bindings")
    check(isinstance(raw, list) and raw, "missing bindings")
    keys = ("owner", "offset", "start", "length", "reserved", "first", "last")
    rows = []
    for i, row in enumerate(raw):
        values = tuple(fields(row, keys, f"binding #{i}"))
        check(isinstance(row.get("name", ""), str), f"binding #{i}: invalid name")
        rows.append(Binding(i, row.get("name", ""), *values))
    for b in rows:
        check(b.first <= b.last, f"{b}: reversed lifetime")
        check(b.start + max(b.length, b.reserved) <= capacity, f"{b}: exceeds {capacity * width} B arena")
        check(b.owner < len(rows), f"{b}: invalid owner #{b.owner}")
        root = rows[b.owner]
        check(root.owner == b.owner and b.start == root.start + b.offset, f"{b}: invalid owner or offset")
        if b.index == b.owner:
            check(b.length <= b.reserved, f"{b}: reservation too small")
        else:
            check(b.reserved == 0 and b.offset + b.length <= root.length, f"{b}: invalid view of {root}")
            check(root.first <= b.first and b.last <= root.last, f"{b}: lifetime exceeds {root}")

    # Lifetimes are inclusive. At a start, a buffer with last == first is still live.
    live, largest = [], []
    high, at = 0, 0
    for b in sorted((r for r in rows if r.reserved), key=lambda r: r.first):
        live = [r for r in live if r.last >= b.first]
        for other in live:
            start = max(b.start, other.start)
            end = min(b.start + b.reserved, other.start + other.reserved)
            if start < end:
                raise ValueError(f"op {b.first}: {b} overlaps {other} in bytes [{start * width}, {end * width})")
        live.append(b)
        size = sum(r.reserved for r in live)
        if size > high:
            high, at, largest = size, b.first, live.copy()
    check(peak == high, f"peak_live claims {peak * width} B, found {high * width} B at op {at}")
    check_aliases(rows, report)
    return {
        "bindings": len(rows),
        "arena": capacity * width,
        "peak": high * width,
        "at": at,
        "width": width,
        "largest": sorted(largest, key=lambda b: -b.reserved),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--max-arena-bytes", type=int)
    args = parser.parse_args()
    try:
        check(args.top >= 0, "--top must be nonnegative")
        data = json.loads(args.report.read_text())
        if isinstance(data, dict) and data.get("format") == "nomi-profile-v2":
            check("placement" in data, "profile contains no arena report")
            data = data["placement"]
        result = verify(data)
        print(
            f"{result['bindings']} bindings, {result['arena']} arena bytes, "
            f"{result['peak']} bytes required simultaneously at op {result['at']}"
        )
        for row in result["largest"][: args.top]:
            print(f"  {row.reserved * result['width']:>10,} B  ops {row.first}..{row.last}  {row}")
        if args.max_arena_bytes is not None:
            check(result["arena"] <= args.max_arena_bytes, f"arena exceeds {args.max_arena_bytes} B")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
