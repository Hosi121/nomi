"""Export a checked ESP-IDF INT8 or FP32 graph profile frame as a Chrome/Perfetto trace."""

import argparse
import hashlib
import json
import re
import statistics
import subprocess
from pathlib import Path


def describe(line):
    op = line.split(" ", 2)[1]
    attrs = {}
    for key in ("chw", "hwc", "kernel", "stride", "pad", "spatial", "channels", "dims"):
        m = re.search(rf"\b{key}: (\[[0-9, ]+\])", line)
        if m:
            attrs[key] = json.loads(m[1])
    m = re.search(r"\bgroups: (\d+)", line)
    if m:
        attrs["groups"] = int(m[1])
    m = re.search(r"shifts: Span \{ start: \d+, len: (\d+) \}", line)
    if m:
        attrs["filters"] = int(m[1])
    category = op
    if "kernel" in attrs:
        kh, kw = attrs["kernel"]
        category += f" {kh}x{kw}"
        if attrs.get("groups", 1) > 1:
            channels = attrs["chw"][0] if "chw" in attrs else attrs.get("hwc", [None])[-1]
            category += " depthwise" if channels == attrs["groups"] else " grouped"
    return op, category, attrs


def captured_frames(log, model, count):
    pack = model.read_bytes()
    if re.findall(r"profile model_sha256=([0-9a-f]{64})", log) != [hashlib.sha256(pack).hexdigest()]:
        raise ValueError("expected a single capture of the supplied model")
    passed = re.search(r"YOLO PASS values=\d+ failures=0 max_abs=(\d+\.\d+) ", log)
    if not passed or (pack.startswith(b"NOMIQ801") and float(passed[1]) != 0):
        raise ValueError("missing successful output check")
    samples = {}
    for frame, op, us in re.findall(r"profile frame=(\d+) op=(\d+) us=(\d+)", log):
        frame, op, us = map(int, (frame, op, us))
        times = samples.setdefault(frame, [])
        if op != len(times):
            raise ValueError(f"missing or duplicated operator in frame {frame}")
        times.append(us)
    totals = {}
    for frame, cores, elapsed in re.findall(
        r"frame=(\d+) cores=(\d+) jobs=\d+ worker_stack_free=\d+ elapsed_us=(\d+)", log
    ):
        frame, cores, elapsed = map(int, (frame, cores, elapsed))
        if frame != len(totals):
            raise ValueError("missing or duplicated frame")
        totals[frame] = cores, elapsed
    if len(totals) < 3 or len(totals) % 2 == 0 or set(samples) != set(range(2, len(totals), 2)):
        raise ValueError("incomplete warmup/control/profile sequence")
    result = []
    for frame, times in samples.items():
        cores, elapsed = totals[frame]
        control_cores, control = totals[frame - 1]
        if len(times) != count or control_cores != cores or sum(times) > elapsed:
            raise ValueError(f"operator count, mode or elapsed time mismatch in frame {frame}")
        result.append(
            {"frame": frame, "cores": cores, "elapsed_us": elapsed, "control_us": control, "ops_us": times}
        )
    return result


def trace_events(ops, total, times, metadata, *, waits=None):
    # One lane for one synchronous inference. Worker execution is included
    # in each operator's interval between consecutive returns to the caller.
    events = [
        {
            "ph": "X",
            "ts": 0,
            "dur": total,
            "pid": 1,
            "tid": 1,
            "name": "inference",
            "cat": "runtime",
            "args": metadata,
        }
    ]
    start = 0
    for index, ((op, category, attrs), duration) in enumerate(zip(ops, times, strict=True)):
        i = index + metadata.get("isolated_operator", 0)
        events.append(
            {
                "ph": "X",
                "ts": start,
                "dur": duration,
                "pid": 1,
                "tid": 1,
                "cat": category,
                "name": f"{i} {op}",
                "args": attrs,
            }
        )
        start += duration
        if waits and waits[index]:
            events.append({
                "ph": "X", "ts": start, "dur": waits[index], "pid": 1, "tid": 1,
                "cat": "runtime", "name": "vTaskDelay", "args": {"after": i},
            })
            start += waits[index]
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("uart", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cores", type=int, choices=[1, 2], default=2)
    parser.add_argument("--binary", type=Path, default=Path("target/release/nomi-host"))
    args = parser.parse_args()
    plan = subprocess.check_output([args.binary, "inspect", args.model, "--ops"], text=True)
    ops = [describe(line) for line in plan.splitlines() if line.startswith("op[")]
    frames = captured_frames(args.uart.read_text(errors="replace"), args.model, len(ops))
    selected = [f for f in frames if f["cores"] == args.cores]
    if not selected:
        parser.error("no measured frames at this core count")
    middle = statistics.median(f["elapsed_us"] for f in selected)
    f = min(selected, key=lambda row: abs(row["elapsed_us"] - middle))
    total = f["elapsed_us"]
    events = trace_events(
        ops, total, f["ops_us"], {"frame": f["frame"], "cores": f["cores"], "control_us": f["control_us"]}
    )
    args.output.write_text(json.dumps({"traceEvents": events}, separators=(",", ":")) + "\n")
    print(f"{len(ops)} operators, {args.cores} core(s), frame {f['frame']}")
    print("control (us)", [r["control_us"] for r in selected])
    print("profile (us)", [r["elapsed_us"] for r in selected])


if __name__ == "__main__":
    main()
