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


def check_expansion(rows, report):
    """The projection takes over the input address on its last read."""
    if "expansion" not in report:
        return None
    src, dst, step = fields(report["expansion"], ("src", "dst", "last_read"), "expansion")
    check(report["unit"] == "i8" and 0 < src < len(rows) and dst < len(rows), "invalid expansion indices")
    a, b = rows[src], rows[dst]
    check(a.owner == src and b.owner == dst and a.start == b.start and 0 < a.length < b.length,
          "expansion requires a smaller input at the output address")
    check(a.first == a.last == step - 1 and b.first == step, "expansion lifetime mismatch")
    check(not any(r.owner == src and r.index != src for r in rows), "expansion would overwrite a view")
    check(any(record.get("src") == dst and record.get("last_read") == step + 1
              for record in report.get("bias_updates", [])), "expansion missing the final bias update")
    return {"start": a.start, "len": a.length}, {"start": b.start, "len": b.length}


def check_projection(i, op, wide, previous):
    """Recognize and validate the runtime's disjoint suffix and saved first row."""
    label = f"op {i} expansion"
    src, dst = op["src"], op["dst"]
    check(src == previous, f"{label}: input must come from the preceding operation")
    check(op.get("kernel") == [1, 1], f"{label}: expected a pointwise kernel")
    if not wide:
        check(op.get("pad") == [0, 0] and op.get("stride") == [1, 1] and op.get("groups") == 1,
              f"{label}: expected a dense projection")
    hwc = op.get("hwc")
    check(isinstance(hwc, list) and len(hwc) == 3 and hwc[0] == 1
          and all(type(n) is int and n > 0 for n in hwc), f"{label}: invalid row geometry")
    count, channels = hwc[1:]
    size = 2 if wide else 1
    filters, = fields(op.get("shifts"), ("len",), label)
    check(size * channels <= 160 and src["len"] == size * channels * count, f"{label}: invalid saved row")
    check(size * filters >= src["len"] and dst["len"] == size * filters * count,
          f"{label}: first output row does not cover the input")
    return src, dst


def decode_op(record, step):
    label = f"op {step}"
    check(isinstance(record, dict) and len(record) == 1, f"{label}: invalid operator")
    name, attrs = next(iter(record.items()))
    if name in ("Wide", "Transformer", "Tensor", "Detector"):
        check(isinstance(attrs, dict) and len(attrs) == 1, f"{label}: invalid nested operator")
        kind, attrs = next(iter(attrs.items()))
        name += "." + kind
    check(isinstance(attrs, dict) and "dst" in attrs, f"{label}: missing destination")
    return name, attrs


def check_aliases(rows, report, graph):
    updates = []
    for kind in ("donations", "shuffles", "bias_updates"):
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
            elif kind == "bias_updates":
                check(
                    a.owner == src and a.first + 1 == step and not a.offset and not b.offset and a.length > 0,
                    f"{label}: expected a private projection on the previous step",
                )
                updates.append({"start": a.start, "len": a.length})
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
    expansion = check_expansion(rows, report)
    if graph is not None and report["unit"] == "i8":
        check(isinstance(graph, dict) and isinstance(graph.get("ops"), list), "invalid encoded graph")
        capacity = report["capacity"]
        if "arena_bytes" in graph:
            size, = fields(graph, ("arena_bytes",), "graph")
            check(size == capacity, "encoded graph and placement disagree on arena size")
        encoded = []
        projected = None
        previous = None
        for i, op in enumerate(graph["ops"]):
            kind, attrs = decode_op(op, i)
            wide = kind.startswith("Wide.")
            dst = attrs["dst"]
            start, length = fields(dst, ("start", "len"), f"op {i} destination")
            check(start + length <= capacity, f"op {i}: destination out of bounds")
            if kind in ("Conv", "AlignedConv", "Wide.PackedConv", "Wide.PackedConvW8") and "src" in attrs:
                x, size = fields(attrs["src"], ("start", "len"), f"op {i} source")
                check(x + size <= capacity, f"op {i}: source out of bounds")
                if x == start and size < length:
                    check(i == len(graph["ops"]) - 2, f"op {i}: expected expansion just before the final bias")
                    projected = check_projection(i, attrs, wide, previous)
                else:
                    check(x + size <= start or start + length <= x, f"op {i}: overlapping projection")
            if kind in ("Wide.Binary", "AddConstant") and attrs.get("left" if wide else "src") == dst:
                if wide:
                    check(attrs.get("kind") == "Add", f"op {i}: unsupported in-place binary")
                    check(isinstance(attrs.get("right"), dict), f"op {i}: invalid in-place bias")
                    values = attrs["right"].get("Constant")
                else:
                    values = attrs.get("values")
                _, size = fields(values, ("start", "len"), f"op {i}")
                check(size > 0 and not dst["len"] % size and not (wide and size % 2), f"op {i}: bias period")
                check(previous == dst, f"op {i}: bias does not update the preceding output")
                encoded.append(dst)
            previous = dst
        check(encoded == updates, "in-place bias updates differ from the encoded graph")
        check(projected == expansion, "expansion differs from the encoded graph")


def input_reads(graph):
    """Return the actual traffic, including repeated reads of the same halo."""
    result = []
    for step, op in enumerate(graph["ops"]):
        if "ReadInput" not in op:
            continue
        label = f"op {step}"
        read = op["ReadInput"]
        offset, = fields(read, ("offset",), label)
        start, size = fields(read.get("dst"), ("start", "len"), label)
        check(size > 0 and offset + size <= graph["input_bytes"], f"{label}: input read out of bounds")
        check(start + size <= graph["arena_bytes"], f"{label}: input destination out of bounds")
        result.append(size)
    check(graph.get("streams_input", False) is bool(result), "input mode disagrees with ReadInput")
    return result


def operands(op, step):
    """Decode activation spans only. Kernels and tables live in the parameter bank."""
    label = f"op {step}"
    name, attrs = decode_op(op, step)
    if "sources" in attrs:
        src = attrs["sources"]
        check(isinstance(src, list) and all(isinstance(s, dict) for s in src), f"{label}: invalid sources")
        inputs = [s for s in src if s.get("len") != 0]
    elif "src" in attrs:
        inputs = [attrs["src"]]
    elif "left" in attrs and "right" in attrs:
        right = attrs["right"]
        inputs = [attrs["left"]]
        if name == "Wide.Binary":
            check(isinstance(right, dict) and len(right) == 1, f"{label}: invalid binary operand")
            kind, value = next(iter(right.items()))
            check(kind in ("Tensor", "Constant"), f"{label}: unknown binary operand")
            _, length = fields(value, ("start", "len"), label)
            check(length > 0, f"{label}: empty binary operand")
            if kind == "Tensor":
                inputs.append(value)
        else:
            inputs.append(right)
    else:
        check(name in ("Fill", "ReadInput"), f"{label}: unrecognized band operands")
        inputs = []
    return [*inputs, attrs["dst"]]


def check_bands(rows, bands, graph):
    check(isinstance(bands, dict), "invalid bands")
    streamed = bands.get("streams_input", False)
    check(type(streamed) is bool, "invalid band input flag")
    buffers, views = bands.get("buffers"), bands.get("views")
    check(isinstance(buffers, list) and buffers and isinstance(views, list) and views, "missing band data")
    next_row, groups, outputs = 0, [], []
    for i, buffer in enumerate(buffers):
        label = f"buffer {i}"
        start, length, count = fields(buffer, ("start", "length", "count"), label)
        output = buffer.get("output")
        check(type(output) is bool and not start % 16, f"{label}: invalid output flag or alignment")
        parts = rows[next_row:next_row + count]
        check(0 < count == len(parts), f"{label}: invalid section count")
        pos = start
        for part in parts:
            check(
                part.index == part.owner and part.start == pos and part.reserved == part.length > 0,
                f"{label}: noncontiguous section {part}",
            )
            check(streamed or i or part.first == 0, f"{label}: input starts late")
            check(part.last < len(views) or output, f"{label}: section outlives graph")
            check(not output or part.last == len(views), f"{label}: output released early")
            pos += part.length
        check(pos == start + length, f"{label}: incomplete coverage")
        next_row += count
        groups.append(parts)
        if output:
            outputs.append(length)
    check(next_row == len(rows) and outputs, "unbound sections or no public outputs")
    if graph is not None:
        check(isinstance(graph, dict) and isinstance(graph.get("ops"), list), "invalid band graph")
        check(len(views) == len(graph["ops"]), "band operator count mismatch")
        check(graph.get("streams_input", False) is streamed, "band input mode mismatch")
        input_reads(graph)
        check(streamed or buffers[0]["length"] == graph.get("input_bytes"), "band input size mismatch")
        out = graph.get("outputs")
        check(
            isinstance(out, list) and all(isinstance(o, dict) and type(o.get("bytes")) is int for o in out)
            and sorted(outputs) == sorted(o["bytes"] for o in out),
            "band output sizes mismatch",
        )
    # Only resident inputs are initialized before the first instruction.
    # Track actual writes independently of the claimed lifetimes.
    written = [[] for _ in buffers]
    if not streamed:
        written[0].append((buffers[0]["start"], buffers[0]["start"] + buffers[0]["length"]))
    for step, ids in enumerate(views):
        label = f"op {step}"
        check(
            isinstance(ids, list) and ids and all(type(i) is int and 0 <= i < len(groups) for i in ids),
            f"{label}: invalid band buffer",
        )
        if graph is None:
            continue
        spans = operands(graph["ops"][step], step)
        check(len(ids) == len(spans), f"{label}: band arity mismatch")
        for index, (i, span) in enumerate(zip(ids, spans)):
            lo, size = fields(span, ("start", "len"), label)
            hi, buffer = lo + size, buffers[i]
            check(
                buffer["start"] <= lo < hi <= buffer["start"] + buffer["length"],
                f"{label}: operand outside buffer {i}",
            )
            for part in groups[i]:
                if lo < part.start + part.length and part.start < hi:
                    check(part.live(step), f"{label}: operand touches dead section {part}")
            if index < len(ids) - 1:
                check(any(a <= lo and hi <= b for a, b in written[i]), f"{label}: read before write in buffer {i}")
            else:
                check((streamed or i != 0) and i not in ids[:-1], f"{label}: aliased destination")
                merged = []
                for start, end in sorted([*written[i], (lo, hi)]):
                    if merged and start <= merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], end))
                    else:
                        merged.append((start, end))
                written[i] = merged
    if graph is not None:
        for i, buffer in enumerate(buffers):
            if buffer["output"]:
                start = buffer["start"]
                check(written[i] == [(start, start + buffer["length"])], f"buffer {i}: unwritten output")


def verify(report, graph=None):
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
    check_aliases(rows, report, graph)
    if "bands" in report:
        check_bands(rows, report["bands"], graph)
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
    parser.add_argument("--graph", type=Path, help="check encoded destinations, in-place updates and band operands from nomi-host inspect --json")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--max-arena-bytes", type=int)
    args = parser.parse_args()
    try:
        check(args.top >= 0, "--top must be nonnegative")
        data = json.loads(args.report.read_text())
        graph = json.loads(args.graph.read_text()) if args.graph else None
        if isinstance(data, dict) and data.get("format") == "nomi-profile-v2":
            check("placement" in data, "profile contains no arena report")
            if not args.graph:
                graph = data.get("graph")
            data = data["placement"]
        if args.graph:
            check(isinstance(data, dict) and data.get("unit") == "i8", "--graph requires a quantized placement")
            check(isinstance(graph, dict) and graph.get("format") == "nomi-quant-v1"
                  and "arena_bytes" in graph and graph.get("ops"), "--graph requires a quantized inspection")
        result = verify(data, graph)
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
