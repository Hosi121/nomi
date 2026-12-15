"""Replay a quantized temporal model on fresh sequences and check every step on ESP-EMU."""

import argparse
import csv
import io
import json
import math
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from statistics import median

from inference_profile import (
    check_engine,
    describe,
    durations,
    parse_uart,
    profile,
    require,
    staged,
)
from int8_inputs import pattern_bytes
from profile_storage import publish_record
from verify_profile import (
    ERRORS,
    REQUEST,
    compile_pack,
    error_message,
    execute,
    firmware_snapshot,
    host_probes,
    run_catalog,
    sha,
)


def frames(engine, chunks, ops):
    """Split interleaved trials into one ordinary profile per sequence position."""
    width = len(engine.get("modules", ops))
    samples = engine["samples"]
    require(not engine["watchdogs"], f"{engine['engine']} watchdog during sequence")
    require(len(samples) % chunks == 0, "incomplete sequence")
    for rows in engine["probes"].values():
        require(len(rows) == chunks * width, "incomplete sequence probes")
    for j in range(chunks):
        selected = []
        for sample in samples[j::chunks]:
            trial, position = divmod(sample["trial"], chunks)
            require(position == j, f"missing or reordered step {j}")
            selected.append({**sample, "trial": trial})
        probes = {core: rows[j * width:(j + 1) * width] for core, rows in engine["probes"].items()}
        yield {**engine, "samples": selected, "probes": probes}


def verify_steps(report):
    """Enforce independent host outputs, all Nomi destinations and ESP-DL history across every core."""
    ops = report["graph"]["ops"]
    steps = report["steps"]
    modules = report["espdl"].get("modules", [])
    nomi = [i for i, op in enumerate(ops) if describe(op)[0] == "Wide.StreamingCache"]
    espdl = [i for i, name in enumerate(modules) if name == "StreamingCache"]
    require(nomi and len(nomi) == len(espdl), "missing or inconsistent temporal cache probes")
    # Independent branches may be scheduled differently. Compare each complete
    # cache trajectory, keeping duplicates and the association between steps.
    traces = {name: [0] * len(indices) for name, indices in (("nomi", nomi), ("espdl", espdl))}
    require(report["nomi"]["target"] == report["espdl"]["target"], "different target settings")
    n, e = (frames(report[name], len(steps), ops) for name in ("nomi", "espdl"))
    for j, (step, a, b) in enumerate(zip(steps, n, e, strict=True)):
        view = {**report, **step, "nomi": a, "espdl": b}
        # Intern the pair (previous trajectory, current digest) for this step.
        # Equal histories receive the same ID without retaining every prefix.
        trajectory_ids = {}
        try:
            for engine, indices in (("nomi", nomi), ("espdl", espdl)):
                check_engine(view, engine)
                # check_engine already compares every core with the host or with the first core.
                probes = view[engine]["probes"][str(report["cores"][0])]
                for k, index in enumerate(indices):
                    key = (traces[engine][k], probes[index]["bytes"], probes[index]["sha256"])
                    traces[engine][k] = trajectory_ids.setdefault(key, len(trajectory_ids))
            require(
                Counter(traces["nomi"]) == Counter(traces["espdl"]),
                "StreamingCache history differs from ESP-DL",
            )
        except ValueError as exc:
            raise ValueError(f"sequence step {j}: {exc}") from exc
        yield view


def check_batch(args, work, report, values):
    """Independently run every available full window, without extending the initial prefix."""
    folder = work / "batch"
    folder.mkdir()
    batch = args.batch_model.read_bytes()
    source = folder / "original.espdl"
    source.write_bytes(batch)
    pack, meta, _ = compile_pack(args.host, source, args.chip, args.plan, folder)
    graph = report["graph"]
    size, stride = meta["input_bytes"], graph["input_bytes"]
    require(
        not meta.get("stateful") and meta["outputs"] == graph["outputs"]
        and meta["input_element_bytes"] == graph["input_element_bytes"]
        and 0 < size <= len(values) and size % stride == 0,
        "batch model must accept a whole number of chunks and have the same output descriptors",
    )
    src, dst = folder / "input.bin", folder / "output.bin"
    for end in range(size, len(values) + 1, stride):
        src.write_bytes(values[end - size:end])
        execute(args.host, "run-quant", pack, src, dst)
        j = end // stride - 1
        require(sha(dst.read_bytes()) == report["steps"][j]["output_sha256"], f"batch mismatch at step {j}")
    return {"model_sha256": sha(batch), "pack_sha256": sha(pack.read_bytes()), "window_chunks": size // stride}


def build(args, work):
    require(2 <= args.chunks <= 65535 and 1 <= args.rounds <= 100 and args.timeout > 0, "invalid sequence settings")
    host = sha(args.host.read_bytes())
    model = args.model.read_bytes()
    source = work / "original.espdl"
    source.write_bytes(model)
    pack, meta, layout = compile_pack(args.host, source, args.chip, args.plan, work)
    require(meta.get("stateful") and not meta["streams_input"], "expected a resident stateful model")
    width = meta["input_bytes"]
    size = width * args.chunks
    require(0 < size <= 12 * 1024**2 - REQUEST.size, "sequence too large for input partition")
    values = args.input.read_bytes() if args.input else pattern_bytes(args.pattern, size, meta["input_element_bytes"])
    require(len(values) == size, f"expected {size} sequence bytes")
    src, dst = work / "input.bin", work / "output.bin"
    src.write_bytes(values)
    command = [args.host, "run-quant-sequence", pack, src, dst]
    execute(*command)
    expected = dst.read_bytes()
    output_bytes = sum(o["bytes"] for o in meta["outputs"])
    require(output_bytes and len(expected) == args.chunks * output_bytes, "unexpected sequence output length")
    ops = meta["ops"]
    hashes = host_probes(command, ops * args.chunks)
    require(dst.read_bytes() == expected, "host replay changed sequence outputs")
    packed = pack.read_bytes()
    emulator = shutil.which(args.esp_emu)
    require(emulator, f"cannot find {args.esp_emu}")
    report = {
        "format": "nomi-sequence-v1",
        "chip": args.chip,
        "plan": args.plan,
        "graph": meta,
        "placement": layout,
        "host_sha256": host,
        "emulator_sha256": sha(Path(emulator).read_bytes()),
        "model_sha256": sha(model),
        "pack_sha256": sha(packed),
        "input_sha256": sha(values),
        "output_bytes": output_bytes,
        "cores": [1, 2] if args.cores == "both" else [int(args.cores)],
        "rounds": args.rounds,
        "steps": [
            {
                "chunk_sha256": sha(values[j * width:(j + 1) * width]),
                "output_sha256": sha(expected[j * output_bytes:(j + 1) * output_bytes]),
                "op_sha256": hashes[j * len(ops):(j + 1) * len(ops)],
            }
            for j in range(args.chunks)
        ],
    }
    if args.batch_model:
        report["batch"] = check_batch(args, work, report, values)
    require(sha(args.host.read_bytes()) == host, "host changed during compilation or replay")
    return report, model, packed, values


def summaries(report):
    times, operations = io.StringIO(), io.StringIO()
    writer, op_writer = csv.writer(times), csv.writer(operations)
    writer.writerow(["cores", "step", "nomi_us", "espdl_us", "nomi_staged_us", "espdl_staged_us", "output_sha256"])
    op_writer.writerow(["cores", "step", "engine", "trial", "op", "type", "us", "bytes", "sha256"])
    names = [describe(op)[0] for op in report["graph"]["ops"]]
    for j, step in enumerate(verify_steps(report)):
        for core in report["cores"]:
            measured = []
            for engine, types in (("nomi", names), ("espdl", step["espdl"]["modules"])):
                measured.append(median(durations(step, core, engine=engine)))
                timed = profile(step, core, engine)
                probes = step[engine]["probes"][str(core)]
                for i, (op, us, probe) in enumerate(zip(types, timed["ops_us"], probes, strict=True)):
                    op_writer.writerow([core, j, engine, timed["trial"], i, op, us, probe["bytes"], probe["sha256"]])
            writer.writerow([core, j, *measured, staged(step, core), staged(step, core, "espdl"), step["output_sha256"]])
    return {"steps.csv": times.getvalue().encode(), "operators.csv": operations.getvalue().encode()}


def recheck(folder, report, records):
    for name, data in records.items():
        require((folder / name).read_bytes() == data, f"saved {name} differs from replay")
    document = (json.dumps(report, indent=2) + "\n").encode()
    require((folder / "sequence.json").read_bytes() == document, "saved sequence.json differs from replay")


def unprepared(folder, report):
    """Rebuild the control record with the exact same assets and host expectations."""
    control = {k: v for k, v in report.items() if k not in ("nomi", "espdl")}
    for name in ("nomi", "espdl"):
        raw = (folder / f"{name}.log").read_bytes()
        engine = parse_uart(raw.decode(errors="replace"))
        require(engine["target"] == report[name]["target"], f"different {name} target settings")
        control[name] = {
            **engine,
            "firmware_sha256": report[name]["firmware_sha256"],
            "uart_sha256": sha(raw),
        }
    recheck(folder, control, summaries(control))
    return control


def payback(before, after, setup_us):
    """First update count covering setup at the two observed median rates."""
    return math.ceil(setup_us / (before - after)) if before > after else None


def run(args):
    folder = args.output
    require(args.baseline is None or args.prepared, "--baseline requires --prepared")
    if not args.recheck:
        require(not folder.exists(), f"output already exists: {folder}")
        folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        report, model, packed, values = build(args, work)
        control = None
        # Preserve raw UART on failure. Only a complete checked capture
        # gets the final sequence.json marker.
        if not args.recheck:
            folder.mkdir()
        for name, data, image in (("nomi", packed, args.image), ("espdl", model, args.reference_image)):
            snapshot = firmware_snapshot(image)
            log = folder / f"{name}.log"
            prepared = args.prepared and name == "nomi"
            if not args.recheck:
                run_catalog(
                    args, work, log, snapshot, data, values, report, name,
                    chunks=args.chunks, check_ops=True, prepared=prepared,
                )
            raw = log.read_bytes()
            report[name] = {
                **parse_uart(raw.decode(errors="replace"), prepared=prepared),
                "firmware_sha256": sha(snapshot),
                "uart_sha256": sha(raw),
            }
        records = summaries(report)
        if args.recheck:
            recheck(folder, report, records)
        else:
            for name, data in records.items():
                (folder / name).write_bytes(data)
            publish_record(folder / "sequence.json", json.dumps(report, indent=2) + "\n")
        if args.baseline is not None:
            control = unprepared(args.baseline, report)
    print(f"verified {args.chunks} steps with history, {report['graph']['arena_bytes']} B arena")
    if plan := report["nomi"].get("prepared"):
        print(f"prepared plan uses {plan['bytes']} B of PSRAM, one-time setup {plan['setup_us']} us")
    if "batch" in report:
        print(f"verified {args.chunks + 1 - report['batch']['window_chunks']} complete windows against host batch")
    for core in report["cores"]:
        a, b = [median(durations(report, core, engine=k)) for k in ("nomi", "espdl")]
        print(f"{core}c median per chunk across {args.rounds} replays | Nomi {a:g} us | ESP-DL {b:g} us | {b/a:.3f}x")
        if control is not None:
            before = median(durations(control, core))
            count = payback(before, a, plan["setup_us"])
            recovery = f"{count} updates" if count else "never"
            print(f"{core}c unprepared {before:g} us | {before/a:.3f}x | estimated setup payback {recovery}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=["s3", "p4"])
    parser.add_argument("model", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-image", type=Path, required=True)
    parser.add_argument("--host", type=Path, default=Path("target/release/nomi-host"))
    parser.add_argument("--esp-emu", default="esp-emu")
    parser.add_argument("--plan", choices=["full", "small"], default="full")
    parser.add_argument("--cores", choices=["1", "2", "both"], default="both")
    parser.add_argument("--chunks", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--recheck", action="store_true")
    parser.add_argument("--prepared", action="store_true", help="decode Nomi operators once in PSRAM")
    parser.add_argument("--baseline", type=Path, help="recheck an unprepared capture and estimate setup payback")
    parser.add_argument("--batch-model", type=Path, help="compare complete rolling windows against a stateless model")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="concatenated input chunks in model byte order")
    source.add_argument("--pattern", choices=["fixed", "edges", "zeros", "random"], default="random")
    try:
        run(parser.parse_args())
    except ERRORS as exc:
        parser.error(error_message(exc))


if __name__ == "__main__":
    main()
