"""Profile quantized ESP-DL models and Nomi packs on ESP-EMU, check outputs and compare verified runs."""

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from statistics import geometric_mean, median

from inference_profile import (
    BUDGET_PLANS,
    STREAM_PLANS,
    check_engine,
    check_matches,
    check_uart,
    choose,
    compare,
    compare_catalog,
    compare_inputs,
    describe,
    durations,
    failed_replay,
    groups,
    load,
    module_csv,
    operator_csv,
    parse_uart,
    placement_info,
    range_csv,
    rank,
    reference_diagnostic,
    reference_us,
    require,
    stack_free,
    staged,
    summary,
    trace,
    validate,
    watchdog_diagnostic,
)
from int8_inputs import pattern_bytes
from profile_pack import attention_layout, convolution_digest, lookup_digest
from profile_storage import publish_folder, publish_record
from verify_espdl_catalog import CATALOG, ROOT, execute

MODEL = 0x310000
PROFILE = MODEL + 16 * 1024**2
REQUEST = struct.Struct("<4s7I")
SPEAKER = CATALOG.parent / "speaker_profiles.json"
ERRORS = (ValueError, OSError, KeyError, TypeError, IndexError, subprocess.CalledProcessError)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_host(args, report, output):
    catalog = json.loads(CATALOG.read_text())
    checks = ["host"]
    for row in catalog["models"]:
        if row["model_sha256"] != report["model_sha256"]:
            continue
        require(Path(row["path"]).parent.name == args.chip, "catalog model belongs to another chip")
        if "isolated" in report:
            break
        require(
            row["input_element_bytes"] == report["graph"]["input_element_bytes"]
            and row["output_bytes"] == len(output),
            "catalog I/O layout mismatch",
        )
        if not args.input and args.pattern == "fixed":
            require(row["output_sha256"] == sha(output), "host differs from fixed ESP-DL catalog output")
            checks.append("catalog@" + catalog["revision"][:12])
        break
    if "isolated" in report:
        return ["host", "host prefix"]
    if args.input:
        photos = json.loads((CATALOG.parent / "int8_photos.json").read_text())
        for model, chips in photos.items():
            row = chips.get(args.chip)
            # A different storage plan must still reproduce the same output.
            if (
                row
                and row["model_sha256"] == report["model_sha256"]
                and row["photo_input_sha256"] == report["input_sha256"]
            ):
                require(row["output_sha256"] == sha(output), "host differs from pinned photo output")
                checks.append("photo/" + model)
        if args.chip == "p4":
            for row in json.loads(SPEAKER.read_text()):
                if all(row[k] == report[k] for k in ("model_sha256", "input_sha256")):
                    require(row["output_sha256"] == sha(output), "host differs from pinned speaker embedding")
                    checks.append(f"speaker/{row['seconds']}s/{row['wav']}")
    if args.expected:
        golden = args.expected.read_bytes()
        if output != golden:
            index = next(
                (i for i, (a, b) in enumerate(zip(output, golden)) if a != b), min(len(output), len(golden))
            )
            raise ValueError(
                f"host differs from expected output at byte {index} ({len(output)} vs {len(golden)} bytes)"
            )
        checks.append("expected")
    return checks


def host_probes(command, ops):
    """Hash one host destination at a time. Keep intermediate tensors out of reports."""
    lengths = [describe(op)[2]["dst"]["len"] for op in ops]
    with (
        tempfile.TemporaryFile() as errors,
        subprocess.Popen([*command, "--emit-ops"], stdout=subprocess.PIPE, stderr=errors) as child,
    ):
        hashes = []
        for length in lengths:
            chunk = child.stdout.read(length)
            if len(chunk) != length:
                break
            hashes.append(sha(chunk))
        require(not child.stdout.read(1), "unexpected extra host output bytes")
        if child.wait():
            errors.seek(0)
            raise ValueError(f"host replay failed: {errors.read().decode(errors='replace').strip()}")
    require(len(hashes) == len(ops), "incomplete host replay")
    return hashes


def inspect_pack(host, pack):
    meta = json.loads(execute(host, "inspect", pack, "--json"))
    require(meta["format"] == "nomi-quant-v1", "unsupported host inspection format")
    require(meta["file_bytes"] == pack.stat().st_size, "pack size differs from inspection")
    require(0 < len(meta["ops"]) <= 65535, "unsupported operator count")
    return meta


def is_no_plan(exc, plan, limit):
    """Only a deliberate, request-specific no-fit is a recoverable result."""
    return bool(
        limit and plan in BUDGET_PLANS and exc.returncode == 1
        and len(exc.cmd) > 1 and exc.cmd[1] == f"compile-espdl-{plan}"
        and re.fullmatch(
            rf"Error: no supported band plan fits {limit} bytes \(ordinary plan uses \d+\)\s*",
            exc.stderr or "",
        )
    )


def compile_pack(host, model, chip, plan, work, *, arena_limit=None):
    command = "compile-espdl" if plan == "full" else f"compile-espdl-{plan}"
    pack = work / "model.q8"
    layout = work / "arena.json"
    options = []
    if plan in BUDGET_PLANS:
        require(type(arena_limit) is int and 0 < arena_limit < 2**32, "budget needs --max-arena-bytes in 1..2^32-1")
        options.append(str(arena_limit))
    execute(host, command, chip, model, pack, *options, "--arena-report", layout)
    meta = inspect_pack(host, pack)
    require(meta["streams_input"] is (plan in STREAM_PLANS), "pack input mode differs from --plan")
    if plan in BUDGET_PLANS:
        require(meta["arena_bytes"] <= arena_limit, "compiler exceeded the requested arena budget")
    placement = json.loads(layout.read_text())
    placement_info(placement, meta)
    return pack, meta, placement


def export_selection(args, report, decision):
    """Rebuild the exact measured pack. Publish only after every check has passed."""
    out = args.export
    require(not out.exists() and not out.is_symlink(), f"export path already exists: {out}")

    def check_sources():
        require(sha(args.host.read_bytes()) == report["host_sha256"], "host differs from selected profile")
        require(sha(args.model.read_bytes()) == report["model_sha256"], "model differs from selected profile")

    check_sources()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp) / "selected"
        work.mkdir()
        pack, meta, placement = compile_pack(
            args.host, args.model, report["chip"], report["plan"], work, arena_limit=report.get("compile_arena_bytes"),
        )
        check_sources()
        require(sha(pack.read_bytes()) == report["pack_sha256"], "rebuilt pack differs from selected profile")
        require(meta == report["graph"], "rebuilt graph differs from selected profile")
        if "placement" in report:
            require(placement == report["placement"], "rebuilt placement differs from selected profile")
        manifest = {
            "format": "nomi-selection-v1",
            "target": report["nomi"]["target"],
            "firmware_sha256": report["nomi"]["firmware_sha256"],
            **{k: report[k] for k in (
                "chip", "model", "model_sha256", "plan", "pack_sha256", "host_sha256", "emulator",
                "emulator_sha256", "rounds", "input", "input_sha256", "output_sha256", "checks",
            )},
            **decision,
        }
        for key in ("compile_arena_bytes", "full_host"):
            if key in report:
                manifest[key] = report[key]
        (work / "selection.json").write_text(json.dumps(manifest, indent=2) + "\n")
        require(not out.exists() and not out.is_symlink(), f"export path already exists: {out}")
        publish_folder(work, out)
    print(f"exported {report['plan']} {decision['cores']}c to {out} | SHA-256 {report['pack_sha256']}")


def check_full_host(args, work, meta, src, output):
    """Independently run the unbounded host plan even when it cannot boot on the chip."""
    folder = work / "unbounded"
    folder.mkdir()
    pack, original, _ = compile_pack(args.host, args.model, args.chip, "full", folder)
    for key in ("rounding", "input_bytes", "input_element_bytes", "outputs"):
        require(original[key] == meta[key], f"full host plan differs in {key}")
    dest = folder / "output.bin"
    execute(args.host, "run-quant", pack, src, dest)
    expected = dest.read_bytes()
    require(expected == output, f"bounded output differs from full host plan (expected {sha(expected)}, got {sha(output)})")
    return {
        "pack_sha256": sha(pack.read_bytes()), "output_sha256": sha(expected),
        "arena_bytes": original["arena_bytes"], "ops": len(original["ops"]),
    }


def prepare(args, work):
    host_digest = sha(args.host.read_bytes())
    if getattr(args, "packed", False):
        require(args.plan not in BUDGET_PLANS, "budget requires the original .espdl model")
        require(not args.reference_image, "--packed requires a Nomi pack, omit --reference-image")
        # Snapshot once so inspection, host replay and target execution all
        # consume the same bytes even if a build replaces the source file.
        pack = work / "model.q8"
        pack.write_bytes(args.model.read_bytes())
        source_digest = sha(pack.read_bytes())
        meta = inspect_pack(args.host, pack)
        require(meta["rounding"] == ("HalfUp" if args.chip == "s3" else "HalfEven"), "pack rounding differs from chip")
        require(meta["streams_input"] is (args.plan in STREAM_PLANS), "pack input mode differs from --plan")
        placement = None
    else:
        source_digest = sha(args.model.read_bytes())
        pack, meta, placement = compile_pack(
            args.host, args.model, args.chip, args.plan, work, arena_limit=getattr(args, "max_arena_bytes", None),
        )
    require(not meta.get("stateful"), "stateful model requires tools/profile_sequence.py")
    src, dst = work / "input.bin", work / "output.bin"
    values = (
        args.input.read_bytes()
        if args.input
        else pattern_bytes(args.pattern, meta["input_bytes"], meta["input_element_bytes"])
    )
    require(len(values) == meta["input_bytes"], f"expected {meta['input_bytes']} input bytes, got {len(values)}")
    src.write_bytes(values)
    isolated = None
    if args.op is not None:
        require(0 <= args.op < len(meta["ops"]), "operator index outside the compiled graph")
        require(
            not args.reference_image and not args.expected,
            "--op replays one destination, omit whole-model --reference-image and --expected",
        )
        original = meta["ops"][args.op]
        single = work / "single"
        execute(args.host, "isolate-quant", pack, src, str(args.op), single)
        isolated = {
            "index": args.op,
            "source_pack_sha256": sha(pack.read_bytes()),
            "source_input_sha256": sha(values),
        }
        pack, src = single / "model.q8", single / "input.bin"
        meta = inspect_pack(args.host, pack)
        require(meta["ops"] == [original], "isolated operator does not match source")
        values = src.read_bytes()
        require(len(values) == meta["input_bytes"] == meta["arena_bytes"], "invalid operator snapshot")
    command = [args.host, "run-quant", pack, src, dst]
    if args.check_ops:
        hashes = host_probes(command, meta["ops"])
    else:
        execute(*command)
    output = dst.read_bytes()
    full = None
    if not isolated and placement is not None and (
        args.plan in BUDGET_PLANS or (args.plan == "small" and getattr(args, "cooperative", False))
    ):
        full = check_full_host(args, work, meta, src, output)
    require(sha(args.host.read_bytes()) == host_digest, "host binary changed during conversion or replay")
    require(sha(args.model.read_bytes()) == source_digest, "source model changed during conversion")
    emulator = shutil.which(args.esp_emu)
    require(emulator, f"cannot find esp-emu: {args.esp_emu}")
    version = re.search(r"esp-emu\s+(\S+)", execute(emulator, "--version"))
    require(version, "unknown esp-emu version")
    packed = pack.read_bytes()
    report = {
        "format": "nomi-profile-v2",
        "chip": args.chip,
        "plan": args.plan,
        "model": args.model.name,
        "model_sha256": source_digest,
        "pack_sha256": sha(packed),
        "input": args.input.name if args.input else args.pattern,
        "input_sha256": sha(values),
        "output_bytes": len(output),
        "output_sha256": sha(output),
        "graph": meta,
        "cores": [1, 2] if args.cores == "both" else [int(args.cores)],
        "rounds": args.rounds,
        "host_sha256": host_digest,
        "emulator": version[1],
        "emulator_sha256": sha(Path(emulator).read_bytes()),
    }
    if isolated:
        require(output == (single / "output.bin").read_bytes(), "host replay differs from original operator")
        if parameters := convolution_digest(original, packed, meta["rounding"]):
            isolated["conv_sha256"] = parameters
        if parameters := lookup_digest(original, packed):
            isolated["lookup_sha256"] = parameters
        if layout := attention_layout(original, packed, values):
            isolated["attention"] = layout
        report["isolated"] = isolated
    elif placement is not None:
        report["placement"] = placement
    report["checks"] = verify_host(args, report, output)
    if args.plan in BUDGET_PLANS:
        report["compile_arena_bytes"] = args.max_arena_bytes
    if full:
        report["checks"].append("full host")
        report["full_host"] = full
    if args.check_ops:
        report["op_sha256"] = hashes
    return report, pack, values


CHECKPOINT = "nomi.checkpoint"


def interrupted_pair(directory):
    """Never resume a failed capture or use a checkpoint in place of a report."""
    if (
        directory
        and (directory / CHECKPOINT).is_file()
        and not any((directory / name).exists() for name in ("failure.json", "report.json"))
    ):
        return directory
    return None


def firmware_snapshot(image):
    with image.open("rb") as file:
        snapshot = file.read(MODEL + 1)
    require(0 < len(snapshot) <= MODEL, "use a merged catalog image without an embedded model")
    return snapshot


def checkpoint(args, report, firmware_sha, log):
    # Bind the log to the freshly checked host request including the pack,
    # graph, input, outputs, probes, rounds, cores and emulator.
    request = {k: v for k, v in report.items() if k != "nomi"}
    return {
        "format": "nomi-interrupted-pair-v1",
        "request_sha256": sha(json.dumps(request, sort_keys=True).encode()),
        "firmware_sha256": firmware_sha,
        "reference_sha256": sha(firmware_snapshot(args.reference_image)),
        "reference_ops": bool(getattr(args, "reference_ops", False)),
        "log_sha256": sha(log),
    }


def prior_reference(args, report):
    """Reuse only the independent ESP-DL run while testing a new Nomi build."""
    source = getattr(args, "reuse_reference", None)
    if source is None:
        return None
    require(args.reference_image, "--reuse-reference requires --reference-image")
    require(source.is_dir() and not (source / "failure.json").exists(), f"need a successful capture: {source}")
    original = (source / "report.json").read_bytes()
    old = validate(json.loads(original))
    require("espdl" in old, "source capture has no ESP-DL measurement")
    uart = check_uart(source, old, "report.json")["espdl"]
    # The request header also carries the Nomi operator count. The actual
    # pack, host and Nomi firmware can change without changing this request.
    for key in (
        "format", "chip", "model_sha256", "input_sha256", "output_sha256", "output_bytes",
        "cores", "rounds", "emulator_sha256",
    ):
        require(report[key] == old[key], f"ESP-DL reference differs in {key}")
    for key in ("input_bytes", "input_element_bytes", "outputs", "rounding"):
        require(report["graph"][key] == old["graph"][key], f"ESP-DL reference differs in {key}")
    require(len(report["graph"]["ops"]) == len(old["graph"]["ops"]), "different request operator count")
    ref = old["espdl"]
    require(("modules" in ref) == getattr(args, "reference_ops", False), "different ESP-DL module request")
    require(ref["firmware_sha256"] == sha(firmware_snapshot(args.reference_image)), "different ESP-DL firmware")
    return uart, {
        "report_sha256": sha(original),
        "uart_sha256": sha(uart),
        "firmware_sha256": ref["firmware_sha256"],
    }


def run_catalog(args, work, log, snapshot, data, values, report, name, *, chunks=1, check_ops=False, prepared=False):
    """Write a catalog request bound to the snapshot used for the firmware digest."""
    prefix = struct.pack("<I12x", len(data)) if name == "nomi" else b""
    require(len(prefix) + len(data) <= PROFILE - MODEL, "model exceeds 16 MiB partition")
    require(REQUEST.size + len(values) <= 12 * 1024**2, "input exceeds profile partition")
    require(1 <= chunks <= 65535 and len(values) % chunks == 0, "invalid sequence extent")
    require(not prepared or name == "nomi", "only Nomi can use a prepared plan")
    coop = getattr(args, "cooperative", False)
    require(not coop or (name == "nomi" and chunks == 1 and not prepared), "unsupported cooperative request")
    magic = b"NPP1" if prepared else b"NPS1" if chunks > 1 else b"NPR2"
    with (work / "merged-binary.bin").open("wb") as f:
        f.write(snapshot)
        f.seek(MODEL)
        f.write(prefix)
        f.write(data)
        f.seek(PROFILE)
        f.write(REQUEST.pack(
            b"NPY1" if coop else magic,
            len(data),
            len(values) // chunks,
            len(report["graph"]["ops"]),
            report["rounds"],
            sum(report["cores"]),
            int(check_ops),
            chunks if prepared or chunks > 1 else 0,
        ))
        f.write(values)
    run_guest(work, log, args.chip, args.esp_emu, args.timeout, "nomi: profile done", "nomi: catalog bytes=")


def run_engine(args, work, report, name, source, values, image, *, saved=None):
    data = source.read_bytes()
    require(
        sha(data) == report["pack_sha256" if name == "nomi" else "model_sha256"],
        "model or pack changed after host verification",
    )
    # A rebuild can replace the original image while the simulator is running.
    # Hash exactly the snapshot that is about to receive this request.
    snapshot = firmware_snapshot(image)
    if name == "nomi" and getattr(args, "pc_elf", None):
        elf = args.pc_elf.read_bytes()
        require(hashlib.sha256(elf).digest() in snapshot, "ELF hash missing from catalog firmware")
        (work / "app.elf").write_bytes(elf)
    if name == "espdl" and (args.output / CHECKPOINT).exists():
        stamp = json.loads((args.output / CHECKPOINT).read_text())
        require(sha(snapshot) == stamp["reference_sha256"], "ESP-DL firmware changed during paired capture")
    log = args.output / (name + ".log")
    previous = getattr(args, "resume_from", None) if name == "nomi" else None
    if saved is not None:
        raw, record = saved
        require(name == "espdl" and sha(snapshot) == record["firmware_sha256"], "ESP-DL firmware changed")
        log.write_bytes(raw)
        report["reused_reference"] = record
    elif previous:
        require(args.reference_image and interrupted_pair(previous), "need an interrupted paired capture")
        raw = (previous / "nomi.log").read_bytes()
        recorded = json.loads((previous / CHECKPOINT).read_text())
        require(
            recorded == checkpoint(args, report, sha(snapshot), raw),
            "checkpoint differs from request, firmware or UART log",
        )
        log.write_bytes(raw)
    else:
        check_ops = args.check_ops if name == "nomi" else getattr(args, "reference_ops", False)
        run_catalog(args, work, log, snapshot, data, values, report, name, check_ops=check_ops)
    report[name] = parse_uart(log.read_text(errors="replace"))
    require(
        ("cooperative_us" in report[name]["target"]) == getattr(args, "cooperative", False),
        "cooperative mode differs from request",
    )
    report[name]["firmware_sha256"] = sha(snapshot)
    check_engine(report, name)
    if name == "nomi" and args.reference_image and not report[name]["watchdogs"]:
        stamp = recorded if previous else checkpoint(args, report, report[name]["firmware_sha256"], log.read_bytes())
        publish_record(args.output / CHECKPOINT, json.dumps(stamp) + "\n")
    if name == "espdl":
        require(
            ("modules" in report[name]) == getattr(args, "reference_ops", False),
            "reference module request mismatch, rebuild the ESP-DL catalog firmware",
        )


def run_guest(work, log, chip, emulator, timeout, marker, reject):
    raw = work / "verification.log"
    raw.unlink(missing_ok=True)
    proc = subprocess.run(
        [
            sys.executable,
            ROOT / "tools/check_qemu.py",
            work,
            "--chip",
            "esp32" + chip,
            "--psram-mib",
            "8" if chip == "s3" else "32",
            "--esp-emu",
            emulator,
            "--marker",
            marker,
            "--fail-on-reset",
            "--reject-marker",
            reject,
            "--timeout",
            str(timeout),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    if raw.exists():
        shutil.move(raw, log)
    require(
        not proc.returncode,
        f"{log.stem} simulator failed, see {log}\n"
        + proc.stderr.strip().replace(str(raw), str(log))
        + "\n"
        + "\n".join(proc.stdout.splitlines()[-3:]),
    )


def sweep_operator(args):
    """Keep deliberately modified operator inputs out of ordinary timing reports."""
    from profile_sweep import check_sweep, sweep_data

    require(args.timeout > 0, "expected a positive timeout")
    with tempfile.TemporaryDirectory(prefix="nomi-sweep-") as tmp:
        work = Path(tmp)
        report, pack, original = prepare(args, work)
        graph = report["graph"]
        mode = graph["rounding"]
        require(mode == ("HalfUp" if args.chip == "s3" else "HalfEven"), "rounding mode does not match chip")
        info, values, expected = sweep_data(graph["ops"][0], mode, pack.read_bytes(), original)
        args.output.mkdir(parents=True, exist_ok=True)
        require(not any(args.output.iterdir()), f"choose an empty output directory: {args.output}")
        report.update(
            format="nomi-operator-sweep-v1", input="signed-domain", sweep=info, checks=[],
            original_arena_sha256=sha(original), input_sha256=sha(values),
            output_bytes=len(expected), output_sha256=sha(expected), op_sha256=[sha(expected)],
        )
        stage = "host"
        try:
            src, dst = work / "domains.bin", work / "expected-host.bin"
            src.write_bytes(values)
            execute(args.host, "run-quant", pack, src, dst)
            require(sha(args.host.read_bytes()) == report["host_sha256"], "host binary changed during sweep")
            check_sweep(info, expected, dst.read_bytes())
            report["checks"].append("host")
            stage = "nomi"
            run_engine(args, work, report, "nomi", pack, values, args.image)
            require(not report["nomi"]["watchdogs"], "watchdog during sweep")
            report["checks"].append("ESP-EMU")
        except ERRORS as exc:
            failure = {"stage": stage, "error": error_message(exc), "capture": report}
            publish_record(args.output / "failure.json", json.dumps(failure, separators=(",", ":")) + "\n")
            raise
        publish_record(args.output / "sweep.json", json.dumps(report, separators=(",", ":")) + "\n")
        domain = "INT8 pairs across positions" if "row_width" in info else "signed inputs"
        if info["op"] == "PRelu":
            domain += f" in each of {info['channels']} channels"
        print(
            f"verified #{args.op} {info['op']} | all {info['domain']} {domain} | "
            f"{mode} | integer reference, host and ESP-EMU {args.chip} {args.cores} core modes"
        )


def capture(args):
    with tempfile.TemporaryDirectory(prefix="nomi-profile-") as tmp:
        work = Path(tmp)
        report, pack, values = prepare(args, work)
        saved = prior_reference(args, report)
        args.output.mkdir(parents=True, exist_ok=True)
        require(not any(args.output.iterdir()), f"choose an empty output directory: {args.output}")
        stage = "nomi"
        try:
            run_engine(args, work, report, "nomi", pack, values, args.image)
            if args.reference_image:
                stage = "espdl"
                run_engine(args, work, report, "espdl", args.model, values, args.reference_image, saved=saved)
                report["checks"].append("ESP-DL flash")
                if getattr(args, "resume_from", None):
                    report["resumed_nomi"] = True
                if pairs := getattr(args, "require_match", None):
                    report["required_matches"] = pairs
                    check_matches(report, pairs)
            stage = "timing"
            watchdogs = sum(report[engine]["watchdogs"] for engine in ("nomi", "espdl") if engine in report)
            require(not watchdogs, f"{watchdogs} task watchdog warnings, timing invalid")
            validate(report)
        except ERRORS as exc:
            # A valid Nomi replay can still help diagnose an interrupted
            # timing or a diverging reference. Never publish it as a pass.
            reason = error_message(exc)
            log = args.output / "nomi.log"
            if stage == "nomi" and "op_sha256" in report and log.is_file():
                try:
                    detail = failed_replay(report, log.read_text(errors="replace"))
                except ERRORS as diagnostic:
                    detail = error_message(diagnostic)
                if detail:
                    reason += f"\n{detail}"
            failure = {"stage": stage, "error": reason, "capture": report}
            publish_record(args.output / "failure.json", json.dumps(failure, separators=(",", ":")) + "\n")
            (args.output / CHECKPOINT).unlink(missing_ok=True)
            if stage != "nomi":
                for core in report["cores"]:
                    trace(report, core, args.output / f"diagnostic-{core}c.json", reason)
                operator_csv(report, args.output / "diagnostic.csv")
            hint = reference_diagnostic(report, args.output / "diagnostic-reference.csv") if stage == "espdl" else ""
            if stage == "timing":
                hint = watchdog_diagnostic(args.output, report)
            raise ValueError(f"{reason}{hint} (see {args.output}/failure.json)") from exc
        save_report(report, args.output)
        if getattr(args, "pc_elf", None):
            from profile_pc import sample_operator

            sample_operator(args, work, report)
        return report


def reuse(args, directory, row, *, real_pin=None):
    """Revalidate both UART logs and the exact workload before reusing a completed capture."""
    require(not (directory / "failure.json").exists(), f"cannot reuse a failed capture: {directory}")
    r = load(directory)
    emulator = shutil.which(args.esp_emu)
    require(emulator, f"cannot find esp-emu: {args.esp_emu}")
    pattern = getattr(args, "pattern", "fixed")
    expected = {
        "chip": args.chip,
        "plan": args.plan,
        "rounds": args.rounds,
        "cores": [1, 2] if args.cores == "both" else [int(args.cores)],
        "model": args.model.name,
        "model_sha256": row["model_sha256"],
        "output_bytes": row["output_bytes"],
        "host_sha256": sha(args.host.read_bytes()),
        "emulator_sha256": sha(Path(emulator).read_bytes()),
    }
    if real_pin is not None:
        expected["input_sha256"], expected["output_sha256"] = real_pin
        require(sha(args.input.read_bytes()) == expected["input_sha256"], "pinned input changed")
    else:
        require(not getattr(args, "input", None), "cannot reuse an unpinned input")
        expected["input"] = pattern
        if pattern == "fixed":
            expected["output_sha256"] = row["output_sha256"]
        size = r["graph"]["input_bytes"]
        require(size <= 12 * 1024**2, "input exceeds profile partition")
        expected["input_sha256"] = sha(pattern_bytes(pattern, size, row["input_element_bytes"]))
    for key, value in expected.items():
        require(r[key] == value, f"cannot reuse a different {key}")
    require(
        "isolated" not in r
        and args.check_ops == ("op_sha256" in r)
        and getattr(args, "cooperative", False) == ("cooperative_us" in r["nomi"]["target"])
        and (args.plan not in BUDGET_PLANS or r["compile_arena_bytes"] == args.max_arena_bytes)
        and getattr(args, "reference_ops", False) == ("modules" in r.get("espdl", {}))
        and bool(args.reference_image) == ("espdl" in r),
        "cannot reuse different verification settings",
    )
    for name, path in (("nomi", args.image), ("espdl", args.reference_image)):
        if path:
            require(
                r[name]["firmware_sha256"] == sha(path.read_bytes()), f"cannot reuse different {name} firmware"
            )
    args.output.mkdir()
    for log in ("nomi.log", "espdl.log") if args.reference_image else ("nomi.log",):
        shutil.copyfile(directory / log, args.output / log)
    save_report(r, args.output)
    return r


def save_report(report, output):
    for core in report["cores"]:
        trace(report, core, output / f"trace-{core}c.json")
    operator_csv(report, output / "operators.csv")
    module_csv(report, output / "reference.csv")
    if "modules" in report.get("espdl", {}):
        range_csv(report, output / "reference-ranges.csv")
    # Completion is visible only after the entire report has been written.
    publish_record(output / "report.json", json.dumps(report, separators=(",", ":")) + "\n")
    (output / CHECKPOINT).unlink(missing_ok=True)


def check_budget(args, report):
    if args.max_arena_bytes is not None:
        require(report["graph"]["arena_bytes"] <= args.max_arena_bytes, f"arena exceeds {args.max_arena_bytes} B")
    if args.max_pack_bytes is not None:
        require(report["graph"]["file_bytes"] <= args.max_pack_bytes, f"pack exceeds {args.max_pack_bytes} B")
    if args.min_worker_stack_bytes is not None and 2 in report["cores"]:
        require(
            stack_free(report) >= args.min_worker_stack_bytes,
            f"unused worker stack below {args.min_worker_stack_bytes} B",
        )


def error_message(exc):
    return (getattr(exc, "stderr", None) or str(exc)).strip()


def catalog_rows(args, row):
    """One independent model per directory. Keep failures in the denominator."""
    model = args.upstream / row["path"]
    base = {"model": row["path"], "directory": model.stem}
    if not row["native"] or args.plan not in row["host_plans"]:
        return [{**base, "status": "pending"}]
    try:
        require(sha(model.read_bytes()) == row["model_sha256"], "source differs from the pinned catalog")
        task = argparse.Namespace(**vars(args))
        task.model, task.output = model, args.output / model.stem
        if getattr(args, "reuse_reference", None):
            task.reuse_reference = args.reuse_reference / model.stem
        previous = args.reuse_from / model.stem if args.reuse_from else None
        if previous and (previous / "report.json").is_file():
            report = reuse(task, previous, row)
            base["reused"] = "yes"
        else:
            task.resume_from = interrupted_pair(previous)
            report = capture(task)
            engines = [
                name for name, reused in (("nomi", task.resume_from), ("espdl", report.get("reused_reference")))
                if reused
            ]
            base["reused"] = "+".join(engines) or "no"
        check_budget(args, report)
        results = []
        for core in report["cores"]:
            elapsed = median(durations(report, core))
            costs = groups(report, core)
            hot = max(costs, key=costs.get)
            result = {
                **base,
                "status": "pass",
                "cores": core,
                "clean_us": elapsed,
                "incl_input_us": staged(report, core),
                "arena_bytes": report["graph"]["arena_bytes"],
                "pack_bytes": report["graph"]["file_bytes"],
                "worker_free_bytes": stack_free(report) if core == 2 else "",
                "op_count": len(report["graph"]["ops"]),
                "top_category": hot,
                "top_us": costs[hot],
            }
            if "espdl" in report:
                ref = median(durations(report, core, engine="espdl"))
                result.update(
                    espdl_us=ref,
                    espdl_over_nomi=reference_us(report, core) / elapsed,
                    espdl_incl_input_us=staged(report, core, "espdl"),
                )
            results.append(result)
        return results
    except ERRORS as exc:
        failure = args.output / model.stem / "failure.json"
        stage = json.loads(failure.read_text())["stage"] if failure.exists() else "host"
        if (args.output / model.stem / "report.json").exists():
            stage = "budget"
        return [{**base, "status": "fail", "stage": stage, "error": error_message(exc)}]


def catalog(args):
    require(args.jobs > 0, "--jobs must be positive")
    require(not args.reuse_from or args.reuse_from.is_dir(), "--reuse-from requires an existing catalog directory")
    rows = [
        row
        for row in json.loads(CATALOG.read_text())["models"]
        if Path(row["path"]).parent.name == args.chip and args.filter in row["path"]
    ]
    require(rows, "no matching catalog models")
    require(len({Path(r["path"]).stem for r in rows}) == len(rows), "duplicate model name")
    args.output.mkdir(parents=True, exist_ok=True)
    require(not any(args.output.iterdir()), f"choose an empty output directory: {args.output}")
    (args.output / "inventory.json").write_text(json.dumps([row["path"] for row in rows]) + "\n")
    counts, ratios = defaultdict(int), defaultdict(list)
    columns = [
        "model",
        "directory",
        "status",
        "reused",
        "cores",
        "clean_us",
        "espdl_us",
        "espdl_over_nomi",
        "incl_input_us",
        "espdl_incl_input_us",
        "arena_bytes",
        "pack_bytes",
        "worker_free_bytes",
        "op_count",
        "top_category",
        "top_us",
        "stage",
        "error",
    ]
    with (args.output / "summary.csv").open("x", newline="") as out, ThreadPoolExecutor(args.jobs) as pool:
        writer = csv.DictWriter(out, columns)
        writer.writeheader()
        tasks = [pool.submit(catalog_rows, args, row) for row in rows]
        for task in as_completed(tasks):
            results = task.result()
            writer.writerows(results)
            out.flush()
            first = results[0]
            counts[first["status"]] += 1
            print(f"{first['status']:7} {first['model']} {first.get('error', '')}".rstrip(), flush=True)
            for record in results:
                if "espdl_us" in record:
                    ratios[record["cores"]].append(record["espdl_over_nomi"])
    print(
        f"{counts['pass']}/{len(rows)} passed, {counts['fail']} failed, {counts['pending']} pending | "
        f"n={args.rounds} per mode | {args.output}/summary.csv"
    )
    for core, values in ratios.items():
        mode = "clean incl. input" if args.plan in STREAM_PLANS else "clean"
        print(
            f"{core}c paired {mode} medians only: {sum(v > 1 for v in values)}/{len(values)} faster, "
            f"geometric mean ESP-DL/Nomi {geometric_mean(values):.3f}x"
        )
    require(not counts["fail"], "catalog contains failures, see summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="compile, verify and time one model")
    sweep = commands.add_parser("sweep", help="verify every signed input of one isolated unary operator")
    sweep.add_argument("--op", type=int, required=True, help="zero-based operator to check")
    sweep.set_defaults(input=None, expected=None, pattern="fixed", rounds=1, reference_image=None, check_ops=True)
    batch = commands.add_parser("catalog", help="profile a pinned catalog and save results including failures")
    batch.add_argument(
        "--reuse-from", type=Path, help="copy compatible verified captures from a previous or interrupted catalog"
    )
    batch.add_argument("--jobs", type=int, default=1, help="parallel simulators (default 1)")
    batch.add_argument("--filter", default="", help="substring in catalog paths")
    batch.set_defaults(input=None, expected=None, pattern="fixed", op=None)
    tune = commands.add_parser("tune", help="measure distinct plans on fixed input, validate and export the winner")
    tune.set_defaults(pattern="fixed", expected=None, op=None, check_ops=True, reference_ops=False)
    plans = ["full", "small", "stream", *BUDGET_PLANS]
    tune.add_argument(
        "--plans", nargs="+", choices=plans, help="restrict candidates. By default, try budget and stream-budget if ordinary packs miss the requested limits",
    )
    tune.add_argument("--holdout", nargs="+", default=[], type=Path, help="other raw tensors to test the fixed choice")
    tune.add_argument("--fit-only", action="store_true", help="skip boots that exceed the arena or pack limit")
    previous = tune.add_mutually_exclusive_group()
    previous.add_argument("--reuse-full", nargs="+", type=Path, help="verified full runs for fixed then each pinned holdout")
    previous.add_argument("--reuse-from", type=Path, help="recheck a previous tune directory and measure missing runs")
    tune.add_argument("--max-regret-pct", type=float, help="maximum delay vs. the fastest eligible plan on each holdout")
    for command in (run, batch, sweep, tune):
        command.add_argument("chip", choices=["s3", "p4"])
        if command == batch:
            command.add_argument("upstream", type=Path, help="pinned ESP-DL checkout")
        elif command in (run, sweep):
            command.add_argument("model", type=Path, help="single-input .espdl model or .q8 file with --packed")
            command.add_argument("--packed", action="store_true", help="verify an existing Nomi .q8 pack directly")
        else:
            command.add_argument("model", type=Path, help="single-input .espdl model")
        command.add_argument("image", type=Path, help="tests/catalog Nomi merged-binary.bin")
        command.add_argument("output", type=Path, help="new or empty report directory")
        if command != tune:
            command.add_argument("--plan", choices=plans if command == run else plans[:3], default="full")
        if command in (run, tune):
            command.add_argument(
                "--cooperative", action="store_true",
                help="allow idle tasks at operator boundaries every 500 ms and time delays (Nomi only)",
            )
        command.add_argument("--cores", choices=["1", "2", "both"], default="both")
        command.add_argument("--esp-emu", default="esp-emu")
        command.add_argument("--timeout", type=int, default=1800, help="wall seconds per firmware")
        command.add_argument("--host", type=Path, default=ROOT / "target/release/nomi-host")
        if command == sweep:
            continue
        command.add_argument(
            "--reuse-reference", type=Path,
            help="recheck ESP-DL UART from a previous run, catalog or tune directory while measuring Nomi",
        )
        if command == tune:
            command.add_argument("--reference-image", type=Path, help="verify ESP-DL once per input")
            command.add_argument("--rounds", type=int, default=3, help="clean and instrumented rounds per mode, 1..100")
            continue
        command.add_argument("--reference-image", type=Path, help="also verify and time an ESP-DL catalog image")
        command.add_argument(
            "--reference-ops",
            action="store_true",
            help="time ESP-DL modules separately and match their outputs to Nomi (implies --check-ops)",
        )
        command.add_argument(
            "--check-ops", action="store_true", help="check every operator against the host in a separate replay"
        )
        command.add_argument(
            "--rounds", type=int, default=3, help="clean and instrumented repetitions per mode, 1..100"
        )
    inputs = run.add_mutually_exclusive_group()
    inputs.add_argument("--pattern", choices=["fixed", "random", "edges", "zeros"], default="fixed")
    inputs.add_argument("--input", type=Path, help="raw quantized input, little-endian for INT16")
    run.add_argument("--expected", type=Path, help="additional trusted concatenated raw outputs")
    run.add_argument("--op", type=int, help="replay only this zero-based operator on its host arena snapshot")
    run.add_argument("--pc-elf", type=Path, help="sample PCs in a separate --op replay using the firmware ELF")
    run.add_argument("--pc-period", type=int, help="sample every N trace ticks with --pc-elf (default 3)")
    run.add_argument(
        "--resume-from", type=Path, help="recheck Nomi's completed log and rerun ESP-DL after interruption"
    )
    show = commands.add_parser("show", help="recheck and display a saved measurement")
    show.add_argument("report", type=Path)
    show.add_argument("--ranges-csv", type=Path, help="new CSV of ranges between ordered ESP-DL matches")
    for command in (run, show):
        command.add_argument(
            "--require-match",
            action="append",
            nargs=2,
            type=int,
            metavar=("NOMI_OP", "ESPDL_MODULE"),
            help="require equal bytes at these zero-based operator outputs, repeatable (run implies --reference-ops)",
        )
    diff = commands.add_parser("compare", help="compare two verified measurements or two complete catalogs")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)
    bounds = commands.add_parser("bounds", help="check exact INT8 key bounds against captured P4 attention inputs")
    bounds.add_argument("capture", type=Path, help="whole-model run directory with --check-ops")
    bounds.add_argument("model", type=Path, help="the same .espdl file")
    bounds.add_argument("--host", type=Path, default=ROOT / "target/release/nomi-host")
    bounds.add_argument("--input", type=Path, help="original raw tensor, required for custom inputs")
    bounds.add_argument("--op", type=int, help="limit to one zero-based blocked attention operator")
    bounds.add_argument("--csv", type=Path, help="new per-head CSV for 16, 32 and 64 keys")
    pick = commands.add_parser("choose", help="choose the fastest measured plan and core count within budget")
    pick.add_argument("reports", nargs="+", type=Path, help="comparable reports from the same firmware and host")
    pick.add_argument("--export", type=Path, help="new directory for the verified pack, placement and selection")
    pick.add_argument("--model", type=Path, help="original .espdl source for --export")
    pick.add_argument("--host", type=Path, help="matching nomi-host for --export (default target/release/nomi-host)")
    pick.add_argument(
        "--cores", type=int, choices=(1, 2), help="restrict all candidates and holdouts to this core count"
    )
    pick.add_argument(
        "--holdout",
        nargs="+",
        type=Path,
        help="evaluate the chosen plan on other inputs, one report per plan per input",
    )
    pick.add_argument(
        "--max-regret-pct",
        type=float,
        help="fail if the selection trails the fastest eligible holdout plan by more than this percent",
    )
    vary = commands.add_parser("inputs", help="find input-sensitive operators in one firmware and pack")
    vary.add_argument("reports", nargs="+", type=Path, help="reports for different inputs")
    locate = commands.add_parser("locate", help="find lost ESP-DL matches using a different verified input")
    locate.add_argument("capture", type=Path, help="capture directory, including a failed ESP-DL replay")
    locate.add_argument("--control", type=Path, required=True, help="verified --reference-ops directory")
    locate.add_argument("--csv", type=Path, help="new per-module diagnostic CSV without timings")
    html = commands.add_parser(
        "html", help="build a standalone interactive report from verified captures or catalogs"
    )
    html.add_argument("sources", nargs="+", type=Path)
    html.add_argument("--output", type=Path, required=True, help="new HTML file")
    html.add_argument("--cores", type=int, choices=(1, 2), default=2)
    html.add_argument(
        "--baseline", nargs="+", type=Path, help="compare sources in order with these earlier measurements"
    )
    matrix = commands.add_parser(
        "matrix", help="verify complete pinned real and synthetic inputs, summarize per chip"
    )
    coverage = commands.add_parser(
        "coverage", help="recheck matrix captures and list missing inputs, exit 1 until complete"
    )
    coverage.add_argument("--json", action="store_true", help="write coverage and missing inputs as JSON")
    for command in (matrix, coverage):
        command.add_argument(
            "sources", nargs="+", type=Path, help="capture directories, searched recursively including UART logs"
        )
        command.add_argument("--chip", choices=("p4", "s3"), help="default requires both chips")
        command.add_argument("--filter", default="", help="substring in pinned catalog paths")
        command.add_argument("--cores", type=int, choices=(1, 2), default=2)
    matrix.add_argument("--csv", type=Path, help="new per-input CSV")
    matrix.add_argument("--markdown", type=Path, help="new real-input speedup and latency tables for the README")
    matrix.add_argument(
        "--shapes-csv", type=Path, help="rank operator shapes by measured time share on real inputs per chip"
    )
    matrix.add_argument("--html", type=Path, help="new offline report with a selector for each verified input")
    matrix.add_argument(
        "--estimate-op-speedup", type=float, metavar="FACTOR",
        help="estimate the real-input score if one operator category at a time runs FACTOR times faster",
    )
    matrix.add_argument("--estimates-csv", type=Path, help="new per-category CSV of hypothetical results")
    matrix.add_argument(
        "--baseline", nargs="+", type=Path, help="compare to a complete earlier matrix by model and input digest"
    )
    for command in (diff, html, matrix):
        command.add_argument(
            "--allow-plan-change", action="store_true", help="compare different packs of the same model"
        )
    for command in (diff, matrix):
        command.add_argument(
            "--require-new-firmware", action="store_true", help="fail if the Nomi firmware SHA-256 is unchanged"
        )
        command.add_argument(
            "--max-regression-pct", type=float, help="fail if any compared median regresses beyond this percent"
        )
    matrix.add_argument(
        "--min-speedup", type=float, default=0, help="minimum real-input geometric mean per chip"
    )
    matrix.add_argument(
        "--min-staged-speedup", type=float, default=0,
        help="minimum ESP-DL/Nomi ratio including input transfer for every individual photo or audio clip",
    )
    matrix.add_argument(
        "--min-win-rate", type=float, default=0, help="minimum fraction of model wins per chip"
    )
    priority = commands.add_parser("rank", help="rank operator costs across a verified fixed-input catalog")
    priority.add_argument("catalog", type=Path)
    priority.add_argument("--cores", type=int, choices=(1, 2), default=2)
    impact = commands.add_parser("impact", help="estimate whole-model savings from paired operator replays")
    impact.add_argument("baseline", type=Path, help="verified whole-model capture before the change")
    impact.add_argument("--pair", type=Path, nargs=2, action="append", metavar=("BEFORE", "AFTER"),
                        required=True, help="two --op captures of the same index, repeat for each index")
    impact.add_argument("--candidate", type=Path, help="check the estimate against the new whole-model capture")
    impact.add_argument("--cores", type=int, choices=(1, 2), default=2)
    impact.add_argument("--csv", type=Path, help="new CSV including operators without replays")
    bands = commands.add_parser("bands", help="attribute changes in convolution work and time across row plans")
    bands.add_argument("baseline", type=Path, help="verified whole-model capture from the same firmware")
    bands.add_argument("candidate", type=Path, help="verified capture sharing the same full pack")
    bands.add_argument("--cores", type=int, choices=(1, 2), default=2)
    bands.add_argument("--csv", type=Path, help="new CSV including every convolution geometry")
    for command in (run, batch, show, diff, pick, tune, matrix):
        command.add_argument("--max-arena-bytes", type=int, help="fail above this Nomi activation arena budget")
        command.add_argument("--max-pack-bytes", type=int, help="maximum bytes in the compiled Nomi pack")
        command.add_argument(
            "--min-worker-stack-bytes", type=int, help="require this much unused stack in dual-core mode"
        )
    for command in (run, show, diff, vary, priority, matrix, impact, bands):
        command.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    try:
        if getattr(args, "reuse_reference", None):
            require(args.reference_image, "--reuse-reference requires --reference-image")
            require(args.reuse_reference.is_dir(), "--reuse-reference needs a previous capture or run directory")
        if hasattr(args, "top"):
            require(args.top >= 0, "--top must be nonnegative")
        if args.command == "sweep":
            sweep_operator(args)
            return
        if args.command == "bounds":
            from profile_bounds import run_bounds

            run_bounds(args, compile_pack)
            return
        if args.command == "html":
            from profile_report import export_html

            export_html(args.sources, args.cores, args.output, args.baseline, args.allow_plan_change)
            return
        if args.command == "coverage":
            from profile_matrix import show_coverage

            show_coverage(args)
            return
        if args.command == "matrix":
            from profile_matrix import run_matrix

            run_matrix(args)
            return
        if args.command == "rank":
            rank(args.catalog, args.cores, args.top)
            return
        if args.command == "impact":
            from profile_impact import run_impact

            run_impact(args)
            return
        if args.command == "bands":
            from profile_bands import run_bands

            run_bands(args)
            return
        if args.command == "inputs":
            compare_inputs([load(path) for path in args.reports], args.top)
            return
        if args.command == "locate":
            from profile_locate import locate

            locate(args.control, args.capture, args.csv)
            return
        for budget in (args.max_arena_bytes, args.max_pack_bytes, args.min_worker_stack_bytes):
            require(budget is None or budget >= 0, "memory limits must be nonnegative")
        if args.command in ("run", "tune"):
            require(not (args.cooperative and args.reference_image), "--cooperative needs a standalone Nomi run")
        if args.command in ("choose", "tune"):
            limit = args.max_regret_pct
            require(
                limit is None or (math.isfinite(limit) and limit >= 0),
                "--max-regret-pct must be finite and nonnegative",
            )
        if args.command == "tune":
            from profile_tune import tune as measure_plans

            require(1 <= args.rounds <= 100 and args.timeout > 0, "expected 1..100 rounds and positive timeout")
            measure_plans(args)
            return
        if args.command == "choose":
            require(bool(args.export) == bool(args.model), "provide --model and --export together")
            require(not args.host or args.export, "--host requires --export")
            args.host = args.host or ROOT / "target/release/nomi-host"
            choose(
                [load(path) for path in args.reports],
                args.max_arena_bytes,
                args.min_worker_stack_bytes,
                [load(path) for path in (args.holdout or [])],
                limit,
                args.cores,
                max_pack=args.max_pack_bytes,
                publish=partial(export_selection, args) if args.export else None,
            )
            return
        if args.command in ("run", "catalog"):
            if args.command == "run" and args.require_match:
                require(all(min(pair) >= 0 for pair in args.require_match), "negative operator index")
                args.reference_ops = True
            if args.reference_ops:
                require(args.reference_image, "--reference-ops needs --reference-image")
                args.check_ops = True
            require(1 <= args.rounds <= 100 and args.timeout > 0, "expected 1..100 rounds and positive timeout")
        if args.command == "catalog":
            catalog(args)
            return
        if args.command == "run":
            if args.pc_period is not None:
                require(args.pc_elf and args.pc_period > 0, "positive --pc-period requires --pc-elf")
            if args.pc_elf:
                require(args.op is not None and args.cores != "both", "--pc-elf needs --op and --cores 1 or 2")
                require(args.pc_elf.is_file(), f"missing application ELF: {args.pc_elf}")
                args.check_ops = True
            report = capture(args)
        elif args.command == "show":
            report = load(args.report)
            if args.require_match:
                check_matches(report, args.require_match)
            if args.ranges_csv:
                range_csv(report, args.ranges_csv)
        else:
            limit = args.max_regression_pct
            require(
                limit is None or (math.isfinite(limit) and limit >= 0),
                "--max-regression-pct must be finite and nonnegative",
            )
            catalogs = [(p / "summary.csv").is_file() for p in (args.baseline, args.candidate)]
            if any(catalogs):
                require(all(catalogs), "compare needs two catalogs or two individual captures")
                reports = compare_catalog(
                    args.baseline, args.candidate, args.top, args.allow_plan_change, limit, args.require_new_firmware
                )
                for entry in reports:
                    check_budget(args, entry)
                return
            report = load(args.candidate)
            compare(load(args.baseline), report, args.top, args.allow_plan_change, limit, args.require_new_firmware)
        if args.command != "compare":
            summary(report, args.top)
            pairs = report.get("required_matches", []) + (args.require_match or [])
            for n, e in sorted({tuple(p) for p in pairs}):
                print(f"verified Nomi #{n} = ESP-DL #{e} in every measured core mode")
        check_budget(args, report)
    except ERRORS as exc:
        parser.error(error_message(exc))


if __name__ == "__main__":
    main()
