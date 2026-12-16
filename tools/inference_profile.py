"""Check and summarize ESP-EMU inference profiles. All durations are guest microseconds."""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from profile_int8 import trace_events
from verify_arena import input_reads
from verify_arena import verify as verify_arena

BUDGET_PLANS = ("budget", "stream-budget")
STREAM_PLANS = ("stream", "stream-budget")
WATCHDOG = "task_wdt: Task watchdog got triggered"
GUEST_ERROR = re.compile(r"^(?:\x1b\[[0-9;]*m)*E \(\d+\) (.+)", re.MULTILINE)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def op_index(report, index):
    return report["isolated"]["index"] if "isolated" in report else index


def parse_uart(log, *, prepared=False):
    """Accept one complete request. Op records belong to the preceding ops frame."""
    watchdogs = log.count(WATCHDOG)
    lines = [line.split("nomi: ", 1)[1].strip() for line in log.splitlines() if "nomi: " in line]
    require(len(lines) >= 4 and lines[-1] == "profile done", "missing profile completion marker")
    header = re.fullmatch(
        r"profile v=2 engine=(nomi|espdl) chip=esp32(s3|p4) rev=(\d+) "
        r"cpu_mhz=(\d+) psram_mhz=(\d+) psram_bytes=(\d+) idf=(\S+) "
        r"flash=(\S+) tick_hz=(\d+) opt=(\w+)(?: ltdetr_fp_contract=(off))?",
        lines[0],
    )
    require(header, "invalid profile header (wrong firmware or protocol)")
    target = {
        "chip": header[2],
        "revision": int(header[3]),
        "cpu_mhz": int(header[4]),
        "psram_mhz": int(header[5]),
        "psram_bytes": int(header[6]),
        "idf": header[7],
        "flash": header[8],
        "tick_hz": int(header[9]),
        "opt": header[10],
    }
    extra = {}
    # Some ESP-DL kernels log an error and return without writing their
    # destination. A later layer may hide the stale bytes, even on all inputs.
    for error in GUEST_ERROR.finditer(log):
        if watchdogs and error[1].startswith("task_wdt:"):
            continue  # Keep the separate timeline for failed watchdog runs.
        extra["guest_error"] = error[1].strip()
        break
    if header[11]:
        require(header[1] == "espdl" and header[2] == "p4", "unexpected reference compiler option")
        extra["ltdetr_fp_contract"] = header[11]
    data = re.fullmatch(
        r"payload model=([0-9a-f]{64}) input=([0-9a-f]{64}) arena=(\d+) "
        r"mode=(resident|stream)",
        lines[1],
    )
    require(data, "missing model/input identity")
    coop = lines[2] == "cooperative interval_us=500000"
    if coop:
        require(header[1] == "nomi" and not prepared, "unexpected cooperative mode")
        target["cooperative_us"] = 500000
    if prepared:
        record = re.fullmatch(r"prepared bytes=([1-9]\d*) setup_us=([1-9]\d*) memory=psram", lines[2])
        require(header[1] == "nomi" and record, "missing prepared plan measurement")
        size = int(record[1])
        require(size + int(data[3]) <= target["psram_bytes"], "plan and arena exceed PSRAM")
        extra["prepared"] = {"bytes": size, "setup_us": int(record[2]), "memory": "psram"}
    samples = []
    probes = {}
    for line in lines[3 if prepared or coop else 2:-1]:
        if coop and samples and "delay_us" not in samples[-1]:
            delay = re.fullmatch(r"delays count=(\d+) us=(\d+)", line)
            require(delay, "missing cooperative delay record")
            samples[-1].update(delays=int(delay[1]), delay_us=int(delay[2]))
            continue
        module = re.fullmatch(r"module=(\d+) type=([a-zA-Z0-9_.:/+-]+)", line)
        if module:
            require(header[1] == "espdl" and not samples, "unexpected reference module")
            modules = extra.setdefault("modules", [])
            require(int(module[1]) == len(modules), "missing or duplicate reference module")
            modules.append(module[2])
            continue
        probe = re.fullmatch(r"probe cores=([12]) op=(\d+) bytes=(\d+) hash=([0-9a-f]{64})", line)
        if probe:
            require(
                samples and samples[-1]["kind"] == "ops" and samples[-1]["cores"] == int(probe[1]),
                "probe outside diagnostic replay",
            )
            rows = probes.setdefault(probe[1], [])
            require(len(rows) == int(probe[2]), f"expected probe {len(rows)}, got {probe[2]}")
            rows.append({"bytes": int(probe[3]), "sha256": probe[4]})
            continue
        op = re.fullmatch(r"op=(\d+) us=(\d+) delay_us=(\d+)" if coop else r"op=(\d+) us=(\d+)", line)
        if op:
            require(samples and samples[-1]["kind"] == "ops", "op outside instrumented frame")
            require(str(samples[-1]["cores"]) not in probes, "op after diagnostic replay started")
            times = samples[-1]["ops_us"]
            require(int(op[1]) == len(times), f"expected op {len(times)}, got {op[1]}")
            times.append(int(op[2]))
            if coop:
                samples[-1].setdefault("waits_us", []).append(int(op[3]))
            continue
        m = re.fullmatch(
            r"sample cores=([12]) trial=(\d+) kind=(warmup|clean|ops) us=(\d+) "
            r"input_us=(\d+) jobs=(\d+) stack=(\d+) bytes=(\d+) hash=([0-9a-f]{64})",
            line,
        )
        require(m, f"unexpected profile record: {line[:160]}")
        require(m[1] not in probes, "sample after diagnostic replay for the same core mode")
        samples.append(
            {
                "cores": int(m[1]),
                "trial": int(m[2]),
                "kind": m[3],
                "us": int(m[4]),
                "input_us": int(m[5]),
                "jobs": int(m[6]),
                "stack": int(m[7]),
                "output_bytes": int(m[8]),
                "output_sha256": m[9],
                "ops_us": [],
            }
        )
    return {
        **extra,
        "engine": header[1],
        "target": target,
        "model_sha256": data[1],
        "input_sha256": data[2],
        "arena_bytes": int(data[3]),
        "mode": data[4],
        "samples": samples,
        "probes": probes,
        "watchdogs": watchdogs,
    }


def check_probes(report, name):
    probes = report[name]["probes"]
    require(isinstance(probes, dict), "invalid diagnostic replay")
    if name == "espdl" and "modules" in report[name]:
        require("op_sha256" in report, "reference replay requires Nomi destination checks")
        modules = report[name]["modules"]
        require(
            isinstance(modules, list)
            and 0 < len(modules) <= 46340
            and all(isinstance(m, str) and re.fullmatch(r"[a-zA-Z0-9_.:/+-]+", m) for m in modules),
            "invalid reference module list",
        )
        require(set(probes) == set(map(str, report["cores"])), "missing reference replay")
        first = None
        for core, results in probes.items():
            require(
                isinstance(results, list)
                and len(results) == len(modules)
                and all(
                    isinstance(r, dict) and integer(r.get("bytes"), 1) and digest(r.get("sha256")) for r in results
                ),
                f"{core}c incomplete reference module replay",
            )
            if first is None:
                first = results
            else:
                for i, (a, b) in enumerate(zip(first, results, strict=True)):
                    require(a == b, f"ESP-DL module #{i} {modules[i]} output differs between core modes")
        return
    if name == "espdl" or "op_sha256" not in report:
        require(not probes, "unexpected diagnostic replay")
        return
    ops = report["graph"]["ops"]
    hashes = report["op_sha256"]
    require(
        isinstance(hashes, list) and len(hashes) == len(ops) and all(digest(h) for h in hashes),
        "missing host operator hashes",
    )
    require(set(probes) == set(map(str, report["cores"])), "missing diagnostic replay")
    for core, results in probes.items():
        require(isinstance(results, list) and len(results) == len(ops), f"{core}c incomplete diagnostic replay")
        for i, actual in enumerate(results):
            check_destination(report, core, i, actual)


def check_destination(report, core, i, actual):
    _, category, attrs = describe(report["graph"]["ops"][i])
    expected = report["op_sha256"][i]
    count = attrs["dst"]["len"]
    require(
        isinstance(actual, dict) and integer(actual.get("bytes")) and digest(actual.get("sha256")),
        f"{core}c invalid probe for operator #{op_index(report, i)}",
    )
    if actual["bytes"] != count or actual["sha256"] != expected:
        raise ValueError(
            f"{core}c first divergent operator #{op_index(report, i)} {category} {shape(attrs)}: "
            f"destination starts at arena offset {attrs['dst']['start']}, "
            f"expected {count} B {expected}, got {actual['bytes']} B {actual['sha256']}"
        )


def failed_replay(report, log):
    """Diagnose a failed clean frame without accepting a partial run as a profile."""
    lines = [line.split("nomi: ", 1)[1].strip() for line in log.splitlines() if "nomi: " in line]
    starts = [i for i, line in enumerate(lines) if line.startswith("diagnostic replay ")]
    if not starts:
        return ""
    require(len(starts) == 1, "ambiguous failure replay")
    start = starts[0]
    header = re.fullmatch(r"diagnostic replay cores=([12]) initial_error=(-?\d+)", lines[start])
    end = re.fullmatch(r"inference failed \((-?\d+)\), replay=(-?\d+) completed=(\d+)/(\d+)", lines[-1])
    require(header and end and end[1] == header[2] and int(end[1]) != 0, "incomplete failure replay")
    core, completed, total = int(header[1]), int(end[3]), int(end[4])
    payload = f"payload model={report['pack_sha256']} input={report['input_sha256']} "
    identities = [line for line in lines if line.startswith("payload ")]
    require(len(identities) == 1 and identities[0].startswith(payload), "failure replay payload mismatch")
    ops = report["graph"]["ops"]
    probes = lines[start + 1 : -1]
    require(core in report["cores"] and total == len(ops) == len(report["op_sha256"]), "wrong failure replay")
    require(len(probes) == completed <= total, "failure replay count mismatch")
    for i, line in enumerate(probes):
        match = re.fullmatch(rf"probe cores={core} op={i} bytes=(\d+) hash=([0-9a-f]{{64}})", line)
        require(match, f"missing or unordered failure probe #{i}")
        check_destination(report, core, i, {"bytes": int(match[1]), "sha256": match[2]})
    prefix = f"{core}c diagnostic replay matched {completed}/{total} destinations"
    if completed == total:
        return f"{prefix}. Original sample remains invalid."
    require(int(end[2]) != 0, "successful failure replay lacks destinations")
    op, category, attrs = describe(ops[completed])
    hint = ""
    if end[2] == "-2" and op.split(".")[0] in (
        "Tensor", "Transformer", "Attention", "Detector", "BlockedAttention", "BlockedKeyValueAttention",
    ):
        hint = ". Check CONFIG_NOMI_ESPDL_TRANSFORMER in the target firmware"
    return f"{prefix}. First incomplete operator #{op_index(report, completed)} {category} {shape(attrs)}{hint}"


def sequence(cores, rounds, instrument):
    for core in cores:
        yield core, 0, "warmup"
        for kind in ("clean", "ops") if instrument else ("clean",):
            for trial in range(1, rounds + 1):
                yield core, trial, kind


def check_engine(report, name):
    engine = report[name]
    require(engine["engine"] == name, f"expected {name} firmware")
    if "guest_error" in engine:
        raise ValueError(f"{name} firmware error: {engine['guest_error']}")
    if "ltdetr_fp_contract" in engine:
        require(
            name == "espdl" and report["chip"] == "p4" and engine["ltdetr_fp_contract"] == "off",
            "unexpected reference compiler option",
        )
    require(integer(engine.get("watchdogs", 0)), "invalid watchdog counter")
    require(digest(engine["firmware_sha256"]), "invalid firmware hash")
    target = engine["target"]
    coop = "cooperative_us" in target
    if coop:
        require(
            name == "nomi" and target["cooperative_us"] == 500000 and "espdl" not in report,
            "unexpected cooperative mode",
        )
    require(
        target["chip"] == report["chip"]
        and target["psram_bytes"] == (8 if report["chip"] == "s3" else 32) * 1024**2,
        "target or PSRAM mismatch",
    )
    require(
        integer(target["revision"])
        and integer(target["cpu_mhz"], 1)
        and integer(target["psram_mhz"], 1)
        and integer(target["tick_hz"], 1)
        and all(isinstance(target[k], str) and target[k] for k in ("idf", "flash", "opt")),
        "invalid target metadata",
    )
    require(engine["input_sha256"] == report["input_sha256"], f"{name} input mismatch")
    key = "pack_sha256" if name == "nomi" else "model_sha256"
    require(engine["model_sha256"] == report[key], f"{name} model mismatch")
    meta = report["graph"]
    mode = "stream" if name == "nomi" and meta["streams_input"] else "resident"
    require(engine["mode"] == mode, f"{name} input mode mismatch")
    require(
        integer(engine["arena_bytes"]) and engine["arena_bytes"] == (meta["arena_bytes"] if name == "nomi" else 0),
        f"{name} arena size mismatch",
    )
    check_probes(report, name)
    modules = engine.get("modules")
    require(modules is None or name == "espdl", "unexpected module list for nomi")
    expected = list(sequence(report["cores"], report["rounds"], name == "nomi" or bool(modules)))
    op_count = len(modules or meta["ops"])
    require(
        isinstance(engine["samples"], list) and len(engine["samples"]) == len(expected),
        f"{name} incomplete or duplicate sample series",
    )
    for row, (core, trial, kind) in zip(engine["samples"], expected):
        where = f"{name} {core}c {kind} #{trial}"
        require(
            integer(row["cores"])
            and integer(row["trial"])
            and (row["cores"], row["trial"], row["kind"]) == (core, trial, kind),
            f"expected {where}, samples missing, duplicated or out of order",
        )
        require(
            integer(row["output_bytes"])
            and row["output_bytes"] == report["output_bytes"]
            and row["output_sha256"] == report["output_sha256"],
            f"{where} output mismatch: expected {report['output_bytes']} bytes {report['output_sha256']}, "
            f"got {row['output_bytes']} bytes {row['output_sha256']}",
        )
        require(
            integer(row["us"], 1) and integer(row["input_us"]) and integer(row["jobs"]) and integer(row["stack"]),
            f"{where} invalid time or worker counters",
        )
        require(mode != "stream" or row["input_us"] == 0, f"{where} unexpected resident copy")
        if core == 1 or name == "espdl":
            require(row["jobs"] == row["stack"] == 0, f"{where} unexpected worker counters")
        require(("delay_us" in row) == ("delays" in row) == coop, f"{where} missing or unexpected delays")
        require(("waits_us" in row) == (coop and kind == "ops"), f"{where} missing or unexpected waits")
        if coop:
            require(
                integer(row["delays"]) and integer(row["delay_us"])
                and row["delays"] <= op_count
                and (row["delays"] or not row["delay_us"])
                and row["delays"] * target["cooperative_us"] + row["delay_us"] <= row["us"],
                f"{where} invalid cooperative delays",
            )
            if kind == "ops":
                waits = row["waits_us"]
                require(
                    isinstance(waits, list) and len(waits) == op_count and all(integer(t) for t in waits)
                    and sum(waits) == row["delay_us"] and sum(bool(t) for t in waits) <= row["delays"],
                    f"{where} inconsistent delays at operator boundaries",
                )
        times = row["ops_us"]
        require(
            isinstance(times, list) and len(times) == (op_count if kind == "ops" else 0),
            f"{where} operator count mismatch",
        )
        require(
            all(integer(t) for t in times) and sum(times) + row.get("delay_us", 0) <= row["us"],
            f"{where} operator intervals exceed measured duration",
        )


def check_matches(report, pairs):
    """Enforce only boundaries selected by the caller, independently of the final output."""
    require(isinstance(pairs, list), "invalid match list")
    if not pairs:
        return
    ref = report.get("espdl", {})
    require("modules" in ref and "op_sha256" in report, "operator matches need a --reference-ops capture")
    for pair in pairs:
        require(
            isinstance(pair, list) and len(pair) == 2 and all(integer(v) for v in pair),
            "expected two nonnegative operator indices per match",
        )
        n, e = pair
        require(
            n < len(report["graph"]["ops"]) and e < len(ref["modules"]),
            f"operator pair #{n}, #{e} outside the measured graphs",
        )
        for core in report["cores"]:
            got = report["nomi"]["probes"][str(core)][n]
            expected = ref["probes"][str(core)][e]
            require(
                got == expected,
                f"{core}c Nomi #{n} {describe(report['graph']['ops'][n])[1]} differs from "
                f"ESP-DL #{e} {ref['modules'][e]}: got {got['bytes']} B {got['sha256']}, "
                f"expected {expected['bytes']} B {expected['sha256']}",
            )


def placement_info(placement, meta):
    info = verify_arena(placement, meta)
    require(
        placement["unit"] == "i8" and info["arena"] == meta["arena_bytes"],
        "placement disagrees with quantized graph arena",
    )
    return info


def validate(report):
    require(report["format"] == "nomi-profile-v2", "unknown profile version")
    require(
        report["chip"] in ("s3", "p4")
        and report["cores"] in ([1], [2], [1, 2])
        and all(integer(core) for core in report["cores"]),
        "invalid chip or core selection",
    )
    require(
        all(isinstance(report[k], str) and report[k] for k in ("model", "input", "emulator")),
        "invalid profile label",
    )
    require(integer(report["rounds"], 1) and report["rounds"] <= 100, "invalid repetition count")
    for key in ("model_sha256", "pack_sha256", "input_sha256", "output_sha256", "host_sha256", "emulator_sha256"):
        require(digest(report[key]), f"invalid {key}")
    meta = report["graph"]
    if "placement" in report:
        placement_info(report["placement"], meta)
    require(
        meta["format"] == "nomi-quant-v1" and isinstance(meta["ops"], list) and meta["ops"],
        "expected a nonempty quantized graph",
    )
    isolated = "isolated" in report
    if isolated:
        scope = report["isolated"]
        require(
            integer(scope["index"])
            and digest(scope["source_pack_sha256"])
            and digest(scope["source_input_sha256"])
            and ("conv_sha256" not in scope or digest(scope["conv_sha256"]))
            and len(meta["ops"]) == 1
            and "espdl" not in report
            and meta["input_bytes"] == meta["arena_bytes"]
            and report["checks"] == ["host", "host prefix"],
            "invalid isolated operator report",
        )
        if "attention" in scope:
            attention_identity(report)
        if "lookup_sha256" in scope:
            lookup_identity(report)
    require(
        report["plan"] in ("full", "small", "stream", *BUDGET_PLANS)
        and meta["streams_input"] is (report["plan"] in STREAM_PLANS and not isolated),
        "plan/input mode mismatch",
    )
    require(
        meta["rounding"] == ("HalfUp" if report["chip"] == "s3" else "HalfEven"),
        "rounding mode does not match chip",
    )
    require(
        integer(meta["file_bytes"], 1)
        and integer(meta["arena_bytes"], 1)
        and integer(meta["input_bytes"], 1)
        and integer(meta["input_element_bytes"])
        and meta["input_element_bytes"] in (1, 2)
        and meta["input_bytes"] % meta["input_element_bytes"] == 0,
        "invalid arena or input size",
    )
    if report["plan"] in BUDGET_PLANS:
        limit = report.get("compile_arena_bytes")
        require(
            integer(limit, 1) and meta["arena_bytes"] <= limit < 2**32 and (isolated or "full_host" in report),
            "missing or violated compiled arena limit or full host check",
        )
        if report["plan"] == "stream-budget" and not isolated:
            require("bands" in report.get("placement", {}), "missing streamed band placement")
    else:
        require("compile_arena_bytes" not in report, "unexpected compiler limit")
    require(
        integer(report["output_bytes"], 1)
        and isinstance(meta["outputs"], list)
        and all(
            integer(x["bytes"], 1)
            and integer(x["element_bytes"], 1)
            and x["element_bytes"] in (1, 2)
            and x["bytes"] % x["element_bytes"] == 0
            and type(x["exponent"]) is int
            for x in meta["outputs"]
        )
        and sum(x["bytes"] for x in meta["outputs"]) == report["output_bytes"],
        "output layout mismatch",
    )
    for index, op in enumerate(meta["ops"]):
        _, _, attrs = describe(op)
        dst = attrs["dst"]
        require(
            integer(dst["start"]) and integer(dst["len"]) and dst["start"] + dst["len"] <= meta["arena_bytes"],
            f"op {op_index(report, index)} destination exceeds the arena",
        )
        if isolated:
            require(
                dst["len"] == report["output_bytes"]
                and len(meta["outputs"]) == 1
                and ("op_sha256" not in report or report["op_sha256"] == [report["output_sha256"]]),
                "isolated output differs from operator destination",
            )
    require(
        isinstance(report["checks"], list)
        and all(isinstance(c, str) for c in report["checks"])
        and "host" in report["checks"]
        and ("full host" in report["checks"]) == ("full_host" in report)
        and ("ESP-DL flash" in report["checks"]) == ("espdl" in report),
        "inconsistent output checks",
    )
    if "full_host" in report:
        full = report["full_host"]
        require(
            not isolated and report["plan"] in ("small", *BUDGET_PLANS) and isinstance(full, dict)
            and digest(full.get("pack_sha256")) and full.get("output_sha256") == report["output_sha256"]
            and integer(full.get("arena_bytes"), 1) and integer(full.get("ops"), 1),
            "invalid full host comparison",
        )
    check_engine(report, "nomi")
    require(report["nomi"].get("watchdogs", 0) == 0, "nomi watchdog interrupted the profile")
    if "reused_reference" in report:
        source = report["reused_reference"]
        require(
            isinstance(source, dict)
            and digest(source.get("report_sha256"))
            and digest(source.get("uart_sha256"))
            and "espdl" in report
            and source.get("firmware_sha256") == report["espdl"]["firmware_sha256"],
            "invalid ESP-DL reference provenance",
        )
    if "espdl" in report:
        check_engine(report, "espdl")
        require(report["espdl"].get("watchdogs", 0) == 0, "espdl watchdog interrupted the profile")
        require(report["espdl"]["target"] == report["nomi"]["target"], "ESP-DL/Nomi target mismatch")
    check_matches(report, report.get("required_matches", []))
    return report


def check_uart(path, report, filename):
    """Return the exact bytes checked against the report for any subsequent replay."""
    logs = {}
    for name in ("nomi", "espdl"):
        if name in report:
            raw = (path / f"{name}.log").read_bytes()
            if name == "espdl" and "reused_reference" in report:
                require(
                    hashlib.sha256(raw).hexdigest() == report["reused_reference"]["uart_sha256"],
                    "reused ESP-DL UART digest differs",
                )
            logged = parse_uart(raw.decode(errors="replace"))
            recorded = {k: v for k, v in report[name].items() if k != "firmware_sha256"}
            recorded.setdefault("watchdogs", 0)
            require(recorded == logged, f"{name} UART and {filename} disagree")
            logs[name] = raw
    return logs


def watchdog_diagnostic(path, report):
    """Locate warnings relative to UART records without salvaging any timings."""
    if not any(report.get(name, {}).get("watchdogs") for name in ("nomi", "espdl")):
        return ""
    try:
        logs = check_uart(path, report, "failure.json")
    except (OSError, ValueError) as exc:
        return f"\nCannot locate watchdog warnings in unverified logs: {exc}"
    notes = []
    for name, data in logs.items():
        pending = 0
        counts = Counter()
        for line in data.decode(errors="replace").splitlines():
            pending += line.count(WATCHDOG)
            if not pending or "nomi: " not in line:
                continue
            event = line.split("nomi: ", 1)[1].strip()
            sample = re.match(r"sample cores=([12]) trial=\d+ kind=(warmup|clean|ops) ", event)
            # A warning may also occur during startup, probing or UART output.
            label = f"before {sample[1]}c {sample[2]}" if sample else "outside sample records"
            counts[label] += pending
            pending = 0
        if pending:
            counts["outside sample records"] += pending
        if counts:
            detail = ", ".join(f"{n} {label}" for label, n in counts.items())
            notes.append(f"{name}.log: {detail}")
    return "\n" + "\n".join(notes)


def load(path):
    path = Path(path)
    if path.is_dir() and not (path / "report.json").exists() and (path / "failure.json").is_file():
        failure = json.loads((path / "failure.json").read_text())
        detail = reference_diagnostic(failure["capture"]) if failure["stage"] == "espdl" else ""
        if failure["stage"] == "timing":
            detail = watchdog_diagnostic(path, failure["capture"])
        raise ValueError(f"failed {failure['stage']} capture, timing invalid: {failure['error']}{detail}")
    report = validate(json.loads((path / "report.json" if path.is_dir() else path).read_text()))
    if path.is_dir():
        check_uart(path, report, "report.json")
    return report


def attention_identity(report):
    name, _, attrs = describe(report["graph"]["ops"][0])
    evidence = report["isolated"]["attention"]
    require(
        name in ATTENTION and isinstance(evidence, dict) and evidence.get("layout") == name
        and all(digest(evidence.get(k)) for k in ("input_sha256", "rows_sha256", "bank_sha256"))
        and evidence["input_sha256"] == report["input_sha256"]
        and (name != "Attention" or evidence["rows_sha256"] == report["input_sha256"])
        and "conv_sha256" not in report["isolated"],
        "invalid isolated attention layout evidence",
    )
    return "Attention", attrs, evidence["rows_sha256"], evidence["bank_sha256"]


def lookup_identity(report):
    """An isolated lookup can move in the bank without changing its function."""
    op, _, attrs = describe(report["graph"]["ops"][0])
    scope = report["isolated"]
    field = "table" if op == "Lut" else "lut"
    span = attrs.get(field) if isinstance(attrs, dict) else None
    require(
        op in ("Lut", "Conv", "AlignedConv", "JoinedPointwise")
        and isinstance(span, dict) and integer(span["start"]) and integer(span["len"])
        and span["len"] in (0, 256, 1021)
        and (span["len"] or span["start"] == 0)
        and digest(scope["lookup_sha256"]) and "conv_sha256" not in scope and "attention" not in scope,
        "invalid isolated lookup evidence",
    )
    # The digest covers the selected column and every byte of the three
    # projection spans, including S3 limit words. Retain all tensor offsets.
    normalized = {k: v for k, v in attrs.items() if k != field}
    if op != "Lut":
        for key in ("weights", "bias", "shifts"):
            require(integer(attrs[key]["start"]) and integer(attrs[key]["len"], 1), f"invalid lookup {key}")
            normalized[key] = {"len": attrs[key]["len"]}
    return op, normalized, scope["lookup_sha256"]


def isolated_operation(report):
    """Normalize verified storage-only differences for a replayed operator."""
    op, _, attrs = describe(report["graph"]["ops"][0])
    if "attention" in report["isolated"]:
        return attention_identity(report)
    if "lookup_sha256" in report["isolated"]:
        return lookup_identity(report)
    if "conv_sha256" in report["isolated"]:
        parameters = report["isolated"]["conv_sha256"]
        require(
            digest(parameters) and op in ("Conv", "AlignedConv") and attrs["groups"] == 1 and attrs["lut"] is None,
            "invalid isolated convolution digest",
        )
        # The live parameter bytes, including output channel count, were
        # hashed on capture. Keep rounding, all tensor spans and geometry.
        return "Conv", {
            **{key: value for key, value in attrs.items() if key not in ("weights", "bias", "shifts")},
            "channels": attrs["shifts"]["len"],
            "rounding": report["graph"]["rounding"],
            "conv_sha256": parameters,
        }
    if op == "Wide.PackedConv3x3" and attrs["hwc"][-1] == 3:
        # Each eight-filter RGB block appends five zero taps to the 27
        # samples. Only rebase the adjacent constants of this exact layout.
        # Keep the original filter offset, tensor spans, and all geometry.
        weights, bias, shifts = (attrs[k] for k in ("filter", "bias", "shifts"))
        channels = shifts["len"]
        start = weights["start"]
        require(
            integer(channels, 8) and channels % 8 == 0 and integer(start)
            and weights == {"start": start, "len": channels * 64}
            and bias == {"start": start + channels * 64, "len": channels * 8}
            and shifts["start"] == start + channels * 72,
            "invalid packed RGB constants",
        )
        attrs = {
            **attrs,
            "filter": {**weights, "len": channels * 54},
            "bias": {**bias, "start": start + channels * 54},
            "shifts": {**shifts, "start": start + channels * 62},
        }
    if op in {"Wide.PackedConv", "Wide.PackedConvW8", "Wide.PackedConv3x3"}:
        return "Wide.Conv", {
            "stride": [1, 1],
            "pad": [0, 0],
            "groups": 1,
            "activation8": False,
            "weight8": op == "Wide.PackedConvW8",
            "dilation": 1,
            **attrs,
        }
    return op, attrs


def comparable(base, candidate, allow_plan_change=False):
    """Refuse to attribute a change in workload or measurement protocol to a kernel."""
    left, right = (r.get("isolated", {}) for r in (base, candidate))
    same = base["pack_sha256"] == candidate["pack_sha256"]
    restored = False
    if same:
        # Older captures of the exact same binary predate the optional
        # parameter digest. Never ignore conflicting digests.
        if "conv_sha256" in left and "conv_sha256" in right:
            require(left["conv_sha256"] == right["conv_sha256"], "conflicting convolution digests")
        if "lookup_sha256" in left and "lookup_sha256" in right:
            require(left["lookup_sha256"] == right["lookup_sha256"], "conflicting lookup digests")
        if "attention" in left and "attention" in right:
            require(left["attention"] == right["attention"], "conflicting attention snapshots")
        optional = ("conv_sha256", "lookup_sha256", "attention")
        left, right = ({k: v for k, v in scope.items() if k not in optional} for scope in (left, right))
    if left != right or ("isolated" in base and not same):
        # Repacking changes the parent pack. The model, original input,
        # operator, entire pre-op arena and output must still match.
        require(
            allow_plan_change
            and "isolated" in base
            and "isolated" in candidate
            and all(base["isolated"][k] == candidate["isolated"][k] for k in ("index", "source_input_sha256"))
            and isolated_operation(base) == isolated_operation(candidate),
            "incomparable operator scope",
        )
        # Equality above checked both restored arenas, the parameter banks
        # and all attributes. Only a change of layout may alter the raw bytes.
        restored = (
            "attention" in left and "attention" in right
            and left["attention"]["layout"] != right["attention"]["layout"]
        )
    require(restored or base["input_sha256"] == candidate["input_sha256"], "incomparable input_sha256")
    for key in (
        "format",
        "chip",
        "cores",
        "rounds",
        "model_sha256",
        "output_sha256",
        "output_bytes",
        "emulator_sha256",
    ):
        require(base[key] == candidate[key], f"incomparable {key}")
    require(base["nomi"]["target"] == candidate["nomi"]["target"], "incomparable IDF, clock or device")
    require(
        allow_plan_change or base.get("compile_arena_bytes") == candidate.get("compile_arena_bytes"),
        "incomparable compiler budget",
    )
    for key in ("rounding", "input_bytes", "input_element_bytes", "outputs"):
        require(base["graph"][key] == candidate["graph"][key], f"incomparable graph {key}")
    require(not same or base["graph"] == candidate["graph"], "conflicting metadata for the same pack")
    if same and "op_sha256" in base and "op_sha256" in candidate:
        require(base["op_sha256"] == candidate["op_sha256"], "host operator hashes differ for the same pack")
    require(
        allow_plan_change or (same and base["plan"] == candidate["plan"]),
        "pack or plan changed (use --allow-plan-change to compare the same model across plans)",
    )
    return same


ATTENTION = {"Attention", "BlockedAttention", "BlockedKeyValueAttention"}


def describe(record):
    """Return the opcode, a timing bucket, and the full decoded attributes."""
    require(isinstance(record, dict) and len(record) == 1, "invalid operation")
    ((op, attrs),) = record.items()
    if op in ("Wide", "Transformer", "Tensor", "Detector"):
        require(isinstance(attrs, dict) and len(attrs) == 1, "invalid nested operation")
        ((name, attrs),) = attrs.items()
        op += "." + name
    require(isinstance(attrs, dict), "invalid operator attributes")
    if op == "Wide.PackedConv3x3":
        attrs = {**attrs, "kernel": [3, 3], "stride": [attrs["stride"]] * 2, "pad": [1, 1], "groups": 1}
    category = op
    if op in ATTENTION:
        category += " INT16" if attrs["wide"] else " INT8"
    if "kernel" in attrs:
        kh, kw = attrs["kernel"]
        category += f" {kh}x{kw}"
        if attrs.get("groups", 1) > 1:
            category += " depthwise" if attrs["hwc"][-1] == attrs["groups"] else " grouped"
    return op, category, attrs


def convolution_macs(op, attrs):
    """Count valid input/filter products, irrespective of storage padding or SIMD width."""
    if op == "JoinedPointwise":
        channels = [n for n in attrs["channels"] if n]
        outputs = attrs["dst"]["len"]
        upsample = attrs.get("upsample", 0)
        # Both the portable kernel and PIE compute a shared low-resolution
        # dot once per 2x2 cell only for this two-source case.
        if len(channels) == 2 and upsample in (1, 2):
            require(outputs % 4 == 0, "partial nearest-neighbor cell")
            low = upsample - 1
            return outputs * channels[1 - low] + outputs // 4 * channels[low]
        return outputs * sum(channels)
    convolutions = {"Conv", "AlignedConv", "Wide.Conv", "Wide.PackedConv", "Wide.PackedConvW8", "Wide.PackedConv3x3"}
    if op not in convolutions or "shifts" not in attrs:
        return None

    def taps(size, kernel, stride, pad, dilation):
        extent = 1 + (kernel - 1) * dilation
        require(stride > 0 and 0 < extent <= size + 2 * pad, "invalid convolution geometry")
        count = (size + 2 * pad - extent) // stride + 1
        # For each kernel offset, count positions in which it hits a real input.
        total = 0
        for tap in range(kernel):
            offset = pad - tap * dilation
            first = max(0, -(-offset // stride))
            end = min(count, (size + offset - 1) // stride + 1)
            total += max(0, end - first)
        return total

    h, w, c = attrs["hwc"]
    kh, kw = attrs["kernel"]
    if op in {"Wide.PackedConv", "Wide.PackedConvW8"}:
        sy, sx, py, px, groups = 1, 1, 0, 0, 1
    else:
        sy, sx = attrs["stride"]
        py, px = attrs["pad"]
        groups = attrs["groups"]
    require(groups > 0 and c % groups == 0, "invalid convolution groups")
    # Wide.Conv uses dilation along the sequence (width) only.
    return (
        taps(h, kh, sy, py, 1)
        * taps(w, kw, sx, px, attrs.get("dilation", 1))
        * (c // groups)
        * attrs["shifts"]["len"]
    )


def attention_geometry(attrs):
    heads, width = attrs["heads"], attrs["width"]
    require(integer(heads, 1) and integer(width, 1) and type(attrs["wide"]) is bool, "invalid attention geometry")
    size = attrs["dst"]["len"]
    require(integer(size, 1), "invalid attention output length")
    tokens, rem = divmod(size, heads * width * (2 if attrs["wide"] else 1))
    require(not rem, "partial attention row")
    return heads, tokens, width


def mac_rate(report, op, attrs, us):
    if op in ATTENTION:
        # The model requests two complete products QK^T and softmax(QK^T)V.
        # Skipped zero tiles reduce work but do not change the logical count.
        heads, tokens, width = attention_geometry(attrs)
        macs = 2 * heads * tokens**2 * width
    else:
        macs = convolution_macs(op, attrs)
    if not us or macs is None:
        return macs, None
    return macs, macs / (us * report["nomi"]["target"]["cpu_mhz"])


def shape(attrs):
    if "hwc" in attrs:
        value = "x".join(map(str, attrs["hwc"]))
        if "shifts" in attrs:
            value += f"->{attrs['shifts']['len']}"
        if "stride" in attrs:
            value += " s" + "x".join(map(str, attrs["stride"]))
        return value
    if "heads" in attrs and "width" in attrs and "wide" in attrs:
        heads, tokens, width = attention_geometry(attrs)
        return f"{heads} heads x {tokens} tokens x {width} INT{16 if attrs['wide'] else 8}"
    if "channels" in attrs and "spatial" in attrs:
        return "x".join(map(str, attrs["spatial"])) + " c" + "+".join(str(c) for c in attrs["channels"] if c)
    if all(k in attrs for k in ("m", "k", "n")):
        return "x".join(str(attrs[k]) for k in ("m", "k", "n"))
    if "dst" in attrs and isinstance(attrs["dst"], dict):
        return f"{attrs['dst']['len']} B"
    return ""


def samples(report, cores, kind, engine="nomi"):
    return [row for row in report[engine]["samples"] if row["kind"] == kind and row["cores"] == cores]


def durations(report, cores, kind="clean", engine="nomi"):
    return [row["us"] for row in samples(report, cores, kind, engine)]


def staged(report, cores, engine="nomi"):
    """Time from quantized bytes in flash to inference completion."""
    return median(row["input_us"] + row["us"] for row in samples(report, cores, "clean", engine))


def reference_us(report, cores):
    """Match Nomi's clean interval. A streamed graph already reads its input in that interval."""
    if report["graph"]["streams_input"]:
        return staged(report, cores, "espdl")
    return median(durations(report, cores, engine="espdl"))


def stack_free(report):
    return min(row["stack"] for row in report["nomi"]["samples"] if row["cores"] == 2)


def profile(report, cores, engine="nomi"):
    # Per-frame totals keep the times additive. The sum of independent medians
    # need not match any measured total. Use the real frame nearest the median.
    frames = samples(report, cores, "ops", engine)
    mid = median(row["us"] for row in frames)
    return min(frames, key=lambda row: abs(row["us"] - mid))


def trace(report, cores, output, diagnostic=None):
    frame = profile(report, cores)
    meta = {"frame": frame["trial"], "cores": cores, "control_us": median(durations(report, cores))}
    if diagnostic:
        meta["invalid_timing"] = diagnostic
    if "isolated" in report:
        meta["isolated_operator"] = report["isolated"]["index"]
    events = trace_events(
        [describe(op) for op in report["graph"]["ops"]], frame["us"], frame["ops_us"], meta,
        waits=frame.get("waits_us"),
    )
    output.write_text(json.dumps({"traceEvents": events}, separators=(",", ":")) + "\n")


def groups(report, cores, *, merge_layouts=False):
    result = defaultdict(int)
    for op, t in zip(report["graph"]["ops"], profile(report, cores)["ops_us"]):
        name, category, attrs = describe(op)
        if merge_layouts:
            if name in ATTENTION:
                category = "Attention" + category[len(name):]
            elif name == "Transformer.RotaryKeys":
                category = "Transformer.Rotary"
            elif name == "AlignedConv":
                category = "Conv" + category[len(name):]
            elif name in ("Wide.Conv", "Wide.PackedConv", "Wide.PackedConvW8", "Wide.PackedConv3x3"):
                operands = "W8" if name == "Wide.PackedConvW8" or attrs.get("weight8") else "W16"
                operands += "A8" if attrs.get("activation8") else "A16"
                category = f"Wide.Conv {operands}" + category[len(name):]
        result[category] += t
    return result


def group_deltas(base, candidate, cores):
    """Separate plan layout changes from changes in time spent on the same math."""
    merge = base["pack_sha256"] != candidate["pack_sha256"]
    old, new = (groups(r, cores, merge_layouts=merge) for r in (base, candidate))
    changes = [(key, new.get(key, 0) - old.get(key, 0)) for key in sorted(old.keys() | new.keys())]
    return sorted(changes, key=lambda pair: -abs(pair[1]))


def operator_samples(report, cores):
    """Per-op distributions are useful for ranking, but do not sum their medians."""
    return list(zip(*(frame["ops_us"] for frame in samples(report, cores, "ops")), strict=True))


def module_boundaries(report, cores):
    """Match values without consulting or publishing timings, including on failure."""
    ref = report.get("espdl", {})
    if "modules" not in ref:
        return []

    def key(row):
        return row["bytes"], row["sha256"]

    nomi = defaultdict(list)
    for index, probe in enumerate(report["nomi"]["probes"][str(cores)]):
        nomi[key(probe)].append(index)
    probes = ref["probes"][str(cores)]
    counts = Counter(map(key, probes))
    rows = []
    for i, (name, probe) in enumerate(zip(ref["modules"], probes, strict=True)):
        candidates = nomi[key(probe)]
        unique = len(candidates) == counts[key(probe)] == 1
        status = "unique" if unique else "ambiguous" if candidates else "unmatched"
        rows.append(
            {
                "cores": cores,
                "module": i,
                "type": name,
                **probe,
                "match": status,
                "candidates": " ".join(map(str, candidates)),
                "nomi_op": candidates[0] if unique else None,
            }
        )
    return rows


def reference_diagnostic(report, output=None):
    """Give a starting point for investigation. Fused or split layers can be unmatched too."""
    ref = report.get("espdl", {})
    if not ref or ref.get("model_sha256") != report["model_sha256"] or ref.get("input_sha256") != report["input_sha256"]:
        return ""
    if "modules" not in ref:
        return "\nrerun with --reference-ops to locate unmatched intermediate outputs"
    try:
        check_probes(report, "nomi")
        check_probes(report, "espdl")
        rows = [row for core in report["cores"] for row in module_boundaries(report, core)]
    except (ValueError, IndexError, TypeError, KeyError):
        return ""  # Never obscure an incomplete or malformed capture.
    if output is not None and rows:
        with output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    previous = None
    for row in rows:
        if row["match"] == "unique":
            previous = row
        elif row["match"] == "unmatched":
            note = f"\nfirst unmatched ESP-DL #{row['module']} {row['type']} ({row['bytes']} B)"
            if previous is not None:
                note += f" after ESP-DL #{previous['module']} = Nomi #{previous['nomi_op']}"
            return note + " (check split/fused layers before attributing the mismatch)"
    return ""


def module_rows(report, cores):
    """An equal tensor is a possible boundary, not proof of identical work."""
    rows = module_boundaries(report, cores)
    if not rows:
        return []
    nomi_frame = profile(report, cores)
    ref_frame = profile(report, cores, "espdl")
    for row, t in zip(rows, ref_frame["ops_us"], strict=True):
        index = row["nomi_op"]
        unique = index is not None
        elapsed = nomi_frame["ops_us"][index] if unique else None
        row.update(
            espdl_trial=ref_frame["trial"],
            espdl_us=t,
            nomi_category=describe(report["graph"]["ops"][index])[1] if unique else None,
            nomi_trial=nomi_frame["trial"],
            nomi_us=elapsed,
            nomi_minus_espdl_us=elapsed - t if unique else None,
        )
    return rows


def module_csv(report, output):
    rows = [row for core in report["cores"] for row in module_rows(report, core)]
    if rows:
        with output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[
                "cores", "module", "type", "bytes", "sha256", "espdl_trial", "espdl_us",
                "match", "candidates", "nomi_op", "nomi_category", "nomi_trial", "nomi_us", "nomi_minus_espdl_us",
            ])
            writer.writeheader()
            writer.writerows(rows)


def ordered_boundaries(rows, operators):
    """Keep unique equal outputs that cross no other unique output in execution order."""
    # ESP-DL can schedule several convolutions, then their activations.
    # A cut inside that run assigns both filters to the first fused op
    # and only the cost of an activation to the second. Keep it together.
    activations = {"Swish", "Relu", "LeakyRelu", "PRelu", "HardSwish", "Sigmoid", "Clip"}
    later = operators
    forward = []
    for row in reversed(rows):
        i = row["nomi_op"]
        if i is not None:
            forward.append((row["module"], i, i < later))
            later = min(later, i)
    earlier = -1
    last = len(rows) - 1, operators - 1
    for j, i, before_later in reversed(forward):
        if i > earlier and before_later:
            if (j, i) == last:
                yield j, i, "unique"
                return
            if (
                j < last[0] and i < last[1]
                and not (rows[j]["type"] in activations and rows[j + 1]["type"] in activations)
            ):
                yield j, i, "unique"
        earlier = max(earlier, i)
    # Use the verified whole-model output for any remaining work. The
    # last written tensor need not be the model's only output.
    yield last[0], last[1], "output"


def reference_ranges(report, cores):
    """Partition instrumented frames at candidate boundaries, without assuming identical graphs."""
    rows = module_boundaries(report, cores)
    if not rows:
        return []
    nomi_frame = profile(report, cores)
    ref_frame = profile(report, cores, "espdl")
    nomi, ref = nomi_frame["ops_us"], ref_frame["ops_us"]
    ops = report["graph"]["ops"]
    result = []
    j0 = i0 = 0
    for j, i, boundary in ordered_boundaries(rows, len(ops)):
        left = sum(nomi[i0 : i + 1])
        right = sum(ref[j0 : j + 1])
        result.append({
            "cores": cores, "espdl_first": j0, "espdl_last": j,
            "espdl_types": " + ".join(r["type"] for r in rows[j0 : j + 1]),
            "nomi_first": i0, "nomi_last": i,
            "nomi_types": " + ".join(describe(op)[1] for op in ops[i0 : i + 1]),
            "boundary": boundary, "bytes": rows[j]["bytes"] if boundary == "unique" else report["output_bytes"],
            "espdl_trial": ref_frame["trial"], "nomi_trial": nomi_frame["trial"],
            "espdl_us": right, "nomi_us": left, "nomi_minus_espdl_us": left - right,
        })
        j0, i0 = j + 1, i + 1
    return result


def range_csv(report, path):
    rows = [row for core in report["cores"] for row in reference_ranges(report, core)]
    require(rows, "range comparison needs --reference-ops")
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def core_timings(report):
    """Corresponding medians within one instrumented run, including dispatch costs."""
    if report["cores"] != [1, 2]:
        return None
    return [
        (median(a), median(b))
        for a, b in zip(operator_samples(report, 1), operator_samples(report, 2), strict=True)
    ]


def operator_csv(report, output):
    paired = core_timings(report)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "cores",
                "index",
                "category",
                "shape",
                "dst_start",
                "dst_bytes",
                "trial",
                "trial_us",
                "trial_share_pct",
                "median_us",
                "min_us",
                "max_us",
                "valid_macs",
                "macs_per_guest_cycle",
                "one_core_over_two_cores",
                "two_minus_one_core_us",
                "mac_basis",
            ]
        )
        for cores in report["cores"]:
            frame = profile(report, cores)
            for i, values in enumerate(operator_samples(report, cores)):
                op, category, attrs = describe(report["graph"]["ops"][i])
                elapsed = frame["ops_us"][i]
                macs, rate = mac_rate(report, op, attrs, elapsed)
                one, two = paired[i] if paired else (0, 0)
                writer.writerow(
                    [
                        cores,
                        op_index(report, i),
                        category,
                        shape(attrs),
                        attrs["dst"]["start"],
                        attrs["dst"]["len"],
                        frame["trial"],
                        elapsed,
                        round(100 * elapsed / frame["us"], 5),
                        median(values),
                        min(values),
                        max(values),
                        macs,
                        round(rate, 6) if rate is not None else None,
                        round(one / two, 6) if two else None,
                        two - one if paired else None,
                        "dense_attention" if op in ATTENTION else "valid_convolution" if macs is not None else "",
                    ]
                )


def same_plan(first, r, core=None):
    """Only the input/output data may vary between these captures."""
    same_build(first, r, core)
    require(first["rounds"] == r["rounds"], "incomparable rounds")


def same_build(first, r, core=None):
    """Match executable, graph and target without comparing sample distributions."""
    require(first.get("compile_arena_bytes") == r.get("compile_arena_bytes"), "incomparable compiler budget")
    for key in ("index", "source_pack_sha256"):
        require(
            first.get("isolated", {}).get(key) == r.get("isolated", {}).get(key), "incomparable operator scope"
        )
    if core is None:
        require(first["cores"] == r["cores"], "incomparable cores")
    else:
        require(core in first["cores"] and core in r["cores"], f"missing {core}c measurement")
    for key in (
        "format",
        "chip",
        "model_sha256",
        "plan",
        "pack_sha256",
        "graph",
        "emulator_sha256",
        "host_sha256",
    ):
        require(first[key] == r[key], f"incomparable {key}")
    for key in ("firmware_sha256", "target"):
        require(first["nomi"][key] == r["nomi"][key], f"incomparable {key}")


def compare_inputs(reports, top):
    """This is a diagnostic, never a speedup claim."""
    require(len(reports) >= 2, "provide at least two inputs")
    require(len({r["input_sha256"] for r in reports}) == len(reports), "duplicate input")
    first = reports[0]
    for r in reports[1:]:
        same_plan(first, r)
    names = []
    for r in reports:
        digest = r.get("isolated", {}).get("source_input_sha256", r["input_sha256"])
        names.append(f"{r['input']}@{digest[:8]}")
    print(f"{first['model']} {first['chip']} | same firmware and pack, varying input | n={first['rounds']}")
    for cores in first["cores"]:
        print(f"{cores}c clean medians")
        for name, r in zip(names, reports):
            print(f"   {median(durations(r, cores)) / 1000:9.3f} ms  {name}")
        rows = []
        times = [operator_samples(r, cores) for r in reports]
        for i, records in enumerate(zip(*times, strict=True)):
            low, *_, high = sorted((median(v), name, v) for name, v in zip(names, records))
            if high[0] > low[0]:
                rows.append((high[0] - low[0], i, low, high))
        print("   Largest instrumented median ranges")
        for delta, i, low, high in sorted(rows, key=lambda row: -row[0])[:top]:
            _, category, attrs = describe(first["graph"]["ops"][i])
            note = " (ranges overlap)" if min(high[2]) <= max(low[2]) else ""
            print(
                f"   {delta / 1000:8.3f} ms  #{op_index(first, i)} {category} {shape(attrs)} "
                f"{low[1]} {low[0]:g} -> {high[1]} {high[0]:g} us{note}"
            )
        if not rows:
            print("   no difference at timer resolution")


def summary(report, top):
    target = report["nomi"]["target"]
    meta = report["graph"]
    print(
        f"{report['model']} | {report['plan']} | {report['input']} | ESP-EMU {report['emulator']} "
        f"{report['chip']} rev{target['revision']} {target['cpu_mhz']} MHz"
    )
    print(f"Nomi firmware SHA-256 {report['nomi']['firmware_sha256'][:12]} | pack {report['pack_sha256'][:12]}")
    if source := report.get("reused_reference"):
        print(f"Reused verified ESP-DL UART from report SHA-256 {source['report_sha256']}")
    if "isolated" in report:
        print(
            f"isolated operator #{op_index(report, 0)} including dispatch | input staging restores the entire arena"
        )
    print(f"verified {report['output_bytes']} B {report['output_sha256']} ({', '.join(report['checks'])})")
    if full := report.get("full_host"):
        print(
            f"full host output matched | arena {full['arena_bytes']:,} -> {meta['arena_bytes']:,} B"
            f" | ops {full['ops']} -> {len(meta['ops'])}"
        )
    if report.get("espdl", {}).get("ltdetr_fp_contract") and "ltdetr" in report["model"].lower():
        print("ESP-DL LT-DETRv2 private operators: -ffp-contract=off")
    if "op_sha256" in report:
        print(f"verified all {len(meta['ops'])} destinations against host in a separate replay per core mode")
    if meta["streams_input"]:
        reads = input_reads(meta)
        print(
            f"{len(reads)} input reads | {sum(reads):,} B requested for {meta['input_bytes']:,} B"
            f" ({sum(reads) / meta['input_bytes']:.2f}x)"
        )
    print(
        f"arena {meta['arena_bytes']:,} B | pack {meta['file_bytes']:,} B | {len(meta['ops'])} ops | "
        f"n={report['rounds']} after 1 warmup, clean median [min..max]"
    )
    if "placement" in report:
        info = placement_info(report["placement"], meta)
        print(
            f"verified {info['bindings']} arena bindings | live peak {info['peak']:,} B "
            f"at planner step {info['at']} | {info['arena'] - info['peak']:,} B above live peak"
        )
        for b in info["largest"][:top]:
            print(f"  {b.reserved:>10,} B  steps {b.first}..{b.last}  {b}")
    for cores in report["cores"]:
        clean = durations(report, cores)
        middle = median(clean)
        frame = profile(report, cores)
        total = frame["us"]
        print(
            f"{cores}c {middle / 1000:.3f} ms [{min(clean) / 1000:.3f}..{max(clean) / 1000:.3f}]"
            f" | incl. input {staged(report, cores) / 1000:.3f} ms"
            f" | instrumented #{frame['trial']} {total / 1000:.3f} ms ({100 * (total / middle - 1):+.1f}%)"
            f" | outside ops {total - sum(frame['ops_us'])} us"
        )
        if "cooperative_us" in target:
            delay = median(row["delay_us"] for row in samples(report, cores, "clean"))
            print(
                f"  cooperative every {target['cooperative_us']} us at op boundaries"
                f" | delays included, clean median {delay:g} us"
                f" | trace {frame['delays']} delays, {frame['delay_us']} us outside ops"
            )
        if "espdl" in report:
            other = reference_us(report, cores)
            note = (
                " (both incl. input)"
                if meta["streams_input"]
                else (f" | incl. input {staged(report, cores, 'espdl') / staged(report, cores):.3f}x")
            )
            print(f"   ESP-DL {other / 1000:.3f} ms | ESP-DL/Nomi {other / middle:.3f}x{note}")
        if cores == 2:
            rows = samples(report, cores, "clean")
            ratio = f"1c/2c {median(durations(report, 1)) / middle:.3f}x | " if 1 in report["cores"] else ""
            print(
                f"   {ratio}worker jobs {median(row['jobs'] for row in rows):g} | "
                f"min free worker stack {stack_free(report)} B"
            )
        for name, us in sorted(groups(report, cores).items(), key=lambda pair: -pair[1])[:top]:
            print(
                f"   {us / 1000:8.3f} ms {100 * us / total:5.1f}%  {name:<28} "
                f"if 2x: -{50 * us / total:.1f}% total time"
            )
        for i, us in sorted(enumerate(frame["ops_us"]), key=lambda pair: -pair[1])[:top]:
            op, category, attrs = describe(meta["ops"][i])
            _, rate = mac_rate(report, op, attrs, us)
            suffix = f" | {rate:.2f} MAC/guest cycle" if rate is not None else ""
            if suffix and op in ATTENTION:
                suffix += " (dense equivalent)"
            print(
                f"   {us / 1000:8.3f} ms {100 * us / total:5.1f}%  #{op_index(report, i)} {category} {shape(attrs)}{suffix}"
            )
        if rows := module_rows(report, cores):
            matches = [row for row in rows if row["match"] == "unique"]
            print(
                f"   ESP-DL modules: {len(matches)}/{len(rows)} unique output matches "
                "(timed separately, fusion may differ)"
            )
            for item in sorted(matches, key=lambda r: -r["nomi_minus_espdl_us"])[:top]:
                print(
                    f"   {item['nomi_minus_espdl_us'] / 1000:+8.3f} ms  Nomi #{item['nomi_op']} "
                    f"{item['nomi_category']} {item['nomi_us'] / 1000:.3f} ms vs "
                    f"ESP-DL #{item['module']} {item['type']} {item['espdl_us'] / 1000:.3f} ms"
                )
    if top and (paired := core_timings(report)):
        slower = sorted(((b - a, i, a, b) for i, (a, b) in enumerate(paired) if b > a), reverse=True)
        if slower:
            print(f"{len(slower)} ops slower in dual-core mode (instrumented medians including dispatch)")
            for delta, i, one, two in slower[:top]:
                _, category, attrs = describe(meta["ops"][i])
                print(f"   +{delta:g} us ({one:g} -> {two:g})  #{op_index(report, i)} {category} {shape(attrs)}")


def compare_firmware(base, candidate, require_new):
    before, after = (r["nomi"]["firmware_sha256"] for r in (base, candidate))
    if before == after:
        require(not require_new, f"same Nomi firmware {before}, check build and merge-bin")
        print(f"same Nomi firmware {before[:12]}")
    else:
        print(f"Nomi firmware {before[:12]} -> {after[:12]}")


def compare(base, candidate, top, allow_plan_change=False, max_regression=None, require_new_firmware=False):
    same = comparable(base, candidate, allow_plan_change)
    compare_firmware(base, candidate, require_new_firmware)
    if "isolated" in base:
        print(f"isolated operator #{op_index(base, 0)} including dispatch")
    before, after = (r["graph"]["arena_bytes"] for r in (base, candidate))
    print(
        f"{base['model']} {base['chip']} | {base['plan']} -> {candidate['plan']} | "
        f"arena {before:,} -> {after:,} B ({after - before:+,})"
    )
    include_input = not same and "isolated" not in base
    if include_input:
        print("different packs: only whole-model and category totals are comparable")
    elif not same and "attention" in base["isolated"]:
        old, new = (r["isolated"]["attention"]["layout"] for r in (base, candidate))
        print(f"{old} -> {new} | identical arena in token order and parameter bank (restore time excluded)")
    elif not same:
        print("repacked operator, identical arena snapshot (restore time excluded)")
    if 2 in base["cores"]:
        print(f"min free worker stack {stack_free(base)} -> {stack_free(candidate)} B")
    failures = []
    for cores in base["cores"]:
        a, b, change = comparison_times(base, candidate, cores, include_input)
        boundary = "clean incl. input" if include_input else "clean"
        print(f"{cores}c {boundary} {a / 1000:.3f} -> {b / 1000:.3f} ms ({change:+.2f}%, {a / b:.3f}x)")
        if max_regression is not None and change > max_regression:
            failures.append(f"{cores}c regression {change:.3f}% exceeds {max_regression:g}%")
        for key, delta in group_deltas(base, candidate, cores)[:top]:
            print(f"   {delta / 1000:+8.3f} ms  {key} (instrumented)")
        if same:
            left, right = (profile(r, cores)["ops_us"] for r in (base, candidate))
            diffs = [(y - x, i) for i, (x, y) in enumerate(zip(left, right))]
            for label, sign in (("slower", 1), ("faster", -1)):
                for delta, i in sorted(diffs, key=lambda pair: -pair[0] * sign)[:top]:
                    if delta * sign <= 0:
                        continue
                    _, category, attrs = describe(base["graph"]["ops"][i])
                    print(f"   {delta / 1000:+8.3f} ms  {label} #{op_index(base, i)} {category} {shape(attrs)}")
    require(not failures, ", ".join(failures))


def plan_times(reports, max_arena, min_stack, core, max_pack=None):
    choices = []
    first = reports[0]
    require("isolated" not in first, "choose requires complete model reports")
    require(len({r["plan"] for r in reports}) == len(reports), "duplicate plan for the same input")
    if core is not None:
        # A [1, 2] run and a [2] run share a measurement only for 2 cores.
        # Project validated reports, keeping all other comparison guards.
        require(all(core in r["cores"] for r in reports), f"missing {core}c measurement")
        reports = [{**r, "cores": [core]} for r in reports]
        first = reports[0]
    for report in reports:
        comparable(first, report, allow_plan_change=True)
        require(
            first["nomi"]["firmware_sha256"] == report["nomi"]["firmware_sha256"]
            and first["host_sha256"] == report["host_sha256"],
            "select plans from the same firmware and host",
        )
        arena = report["graph"]["arena_bytes"]
        packed = report["graph"]["file_bytes"]
        for cores in report["cores"]:
            why = ""
            if max_arena is not None and arena > max_arena:
                why = "arena over budget"
            elif max_pack is not None and packed > max_pack:
                why = "pack over budget"
            elif cores == 2 and min_stack is not None and stack_free(report) < min_stack:
                why = "worker stack below minimum"
            choices.append((staged(report, cores), arena, cores, report["plan"], why))
    require(choices, f"missing {core}c measurement")
    return sorted(choices)


def choose(reports, max_arena, min_stack, holdout=(), max_regret=None, core=None, *, max_pack=None, publish=None):
    """Select once, then compare against the fastest feasible plan on each unseen input."""
    require(max_regret is None or holdout, "--max-regret-pct requires --holdout")
    choices = plan_times(reports, max_arena, min_stack, core, max_pack)
    first = reports[0]
    training = {r["plan"]: r for r in reports}
    best = None
    candidates, scores = [], []
    print(f"{first['model']} {first['chip']} | median incl. input | activation arena | pack")
    for elapsed, arena, cores, plan, why in choices:
        report = training[plan]
        packed = report["graph"]["file_bytes"]
        candidates.append({
            "plan": plan,
            "cores": cores,
            "median_including_input_us": elapsed,
            "arena_bytes": arena,
            "pack_bytes": packed,
            "pack_sha256": report["pack_sha256"],
            "worker_free_bytes": stack_free(report) if cores == 2 else None,
            "rejected": why or None,
        })
        if not why and best is None:
            best = (plan, cores)
            why = "fastest measured within budget"
        print(f"   {plan:6} {cores}c {elapsed / 1000:9.3f} ms {arena:10,} B {packed:10,} B  {why}".rstrip())
    require(best, "no measured configuration fits the budget")
    if holdout:
        groups = defaultdict(list)
        for r in holdout:
            require(r["input_sha256"] != first["input_sha256"], "holdout repeats the selection input")
            require(r["plan"] in training, "unexpected holdout plan")
            same_plan(training[r["plan"]], r, core)
            groups[r["input_sha256"]].append(r)
        print(f"fixed selection {best[0]} {best[1]}c | held-out inputs, same budget")
        regrets = []
        for key, runs in groups.items():
            require({r["plan"] for r in runs} == training.keys(), f"{key[:8]}: incomplete holdout plan set")
            times = plan_times(runs, max_arena, min_stack, core, max_pack)
            eligible = {(p, c): t for t, _, c, p, why in times if not why}
            require(best in eligible, f"{key[:8]}: selected plan exceeds budget on held-out input")
            fastest = min(eligible, key=eligible.get)
            measured, optimum = eligible[best], eligible[fastest]
            regret = 100 * (measured - optimum) / optimum
            regrets.append(regret)
            scores.append({
                "input": runs[0]["input"],
                "input_sha256": key,
                "output_sha256": runs[0]["output_sha256"],
                "selected_us": measured,
                "best_plan": fastest[0],
                "best_cores": fastest[1],
                "best_us": optimum,
                "regret_pct": regret,
            })
            # Keep a same-core resident baseline, even when the arena budget
            # rules it out. Only eligible runs participate in the optimum.
            for elapsed, arena, cores, plan, why in times:
                if plan == "full" and cores == best[1]:
                    scores[-1].update(full_us=elapsed, full_arena_bytes=arena, full_eligible=not why)
            print(
                f"   {runs[0]['input']}@{key[:8]}  {measured / 1000:.3f} ms | "
                f"best {fastest[0]} {fastest[1]}c {optimum / 1000:.3f} ms | +{regret:.3f}%"
            )
        print(f"{len(groups)} held-out inputs | worst regret {max(regrets):.3f}%")
        require(max_regret is None or max(regrets) <= max_regret, f"held-out regret above {max_regret}%")
    if publish is not None:
        publish(training[best[0]], {
            "cores": best[1],
            "limits": {
                "max_arena_bytes": max_arena,
                "max_pack_bytes": max_pack,
                "min_worker_stack_bytes": min_stack,
                "cores": core,
                "max_regret_pct": max_regret,
            },
            "candidates": candidates,
            "holdouts": scores,
        })
    return best


def catalog_reports(catalog, core=None):
    """CSV is only the inventory. Recover every measurement from its original logs."""
    with (catalog / "summary.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    by_model = defaultdict(list)
    for row in rows:
        require(row["status"] in ("pass", "fail", "pending"), "unexpected catalog status")
        by_model[row["model"]].append(row)
    inventory = catalog / "inventory.json"
    if inventory.is_file():
        paths = json.loads(inventory.read_text())
        require(
            isinstance(paths, list)
            and all(isinstance(p, str) for p in paths)
            and len(paths) == len(set(paths))
            and by_model.keys() <= set(paths),
            "invalid catalog inventory",
        )
        for path in paths:
            if path not in by_model:
                by_model[path].append({"model": path, "status": "pending", "error": "capture incomplete"})
    reports = []
    excluded = []
    seen = set()
    for path, entries in by_model.items():
        row = entries[0]
        if row["status"] != "pass":
            require(len(entries) == 1, f"duplicate model: {path}")
            excluded.append(row)
            continue
        directory = row["directory"]
        require(
            directory == Path(path).stem
            and Path(directory).name == directory
            and directory not in ("", ".", ".."),
            "invalid catalog directory",
        )
        report = load(catalog / directory)
        require(
            all(r["directory"] == directory and r["status"] == "pass" for r in entries)
            and sorted(r["cores"] for r in entries) == list(map(str, report["cores"])),
            f"{path}: incomplete or duplicate core rows",
        )
        require(
            report["input"] == "fixed" and "isolated" not in report and Path(report["model"]).stem == directory,
            "expected a whole fixed-input catalog capture",
        )
        require(core is None or core in report["cores"], f"no verified {core}c measurement for {path}")
        require(report["model_sha256"] not in seen, "duplicate model")
        seen.add(report["model_sha256"])
        if reports:
            first = reports[0]
            for key in ("format", "chip", "cores", "plan", "rounds", "emulator_sha256", "host_sha256"):
                require(report[key] == first[key], f"incomparable {key}")
            for engine in ("nomi", "espdl"):
                require((engine in first) == (engine in report), "incomparable reference coverage")
                if engine in report:
                    for key in ("target", "firmware_sha256"):
                        require(report[engine][key] == first[engine][key], f"incomparable {engine} {key}")
            require(("op_sha256" in report) == ("op_sha256" in first), "incomparable replay coverage")
            require(
                ("modules" in report.get("espdl", {})) == ("modules" in first.get("espdl", {})),
                "incomparable reference module coverage",
            )
        reports.append(report)
    require(reports, "no verified reports in catalog")
    return reports, excluded


def pair_catalogs(baseline, candidate, allow_plan_change=False):
    """No survivor bias. Compare the same set of verified models in both builds."""
    left, skipped_a = catalog_reports(baseline)
    right, skipped_b = catalog_reports(candidate)
    for skip in (skipped_a, skipped_b):
        require(
            all(r["status"] == "pending" and not r.get("error") for r in skip),
            "cannot compare failed or incomplete catalogs",
        )
    require(
        {r["model"] for r in skipped_a} == {r["model"] for r in skipped_b},
        "catalogs have different pending models",
    )
    a = {r["model_sha256"]: r for r in left}
    b = {r["model_sha256"]: r for r in right}
    require(a.keys() == b.keys(), "catalogs have different verified models")
    pairs = []
    for key in sorted(a, key=lambda k: a[k]["model"]):
        try:
            comparable(a[key], b[key], allow_plan_change)
        except ValueError as exc:
            raise ValueError(f"{a[key]['model']}: {exc}") from exc
        pairs.append((a[key], b[key]))
    return pairs, skipped_b


def comparison_times(base, candidate, core, include_input):
    a, b = (staged(r, core) if include_input else median(durations(r, core)) for r in (base, candidate))
    return a, b, (b - a) * 100 / a


def compare_catalog(baseline, candidate, top, allow_plan_change=False, max_regression=None, require_new_firmware=False):
    pairs, skipped = pair_catalogs(baseline, candidate, allow_plan_change)
    # catalog_reports already requires one firmware hash throughout each catalog.
    compare_firmware(*pairs[0], require_new_firmware)
    include_input = any(a["pack_sha256"] != b["pack_sha256"] for a, b in pairs)
    first = pairs[0][0]
    boundary = "clean incl. input" if include_input else "clean"
    print(
        f"{first['chip']} | {len(pairs)} verified pairs | {len(skipped)} pending | {boundary} | n={first['rounds']}"
    )
    failures = []
    for core in first["cores"]:
        rows = [(*comparison_times(a, b, core, include_input), b["model"]) for a, b in pairs]
        wins = sum(b < a for a, b, _, _ in rows)
        losses = sum(b > a for a, b, _, _ in rows)
        ratio = geometric_mean(a / b for a, b, _, _ in rows)
        print(
            f"{core}c {wins} faster, {losses} slower, {len(rows) - wins - losses} tied | geometric mean before/after {ratio:.3f}x"
        )
        for label, sign in (("slower", 1), ("faster", -1)):
            for a, b, change, model in sorted(rows, key=lambda r: -r[2] * sign)[:top]:
                if sign * change > 0:
                    print(f"   {label} {change:+7.2f}% {a / 1000:10.3f} -> {b / 1000:10.3f} ms  {model}")
        if max_regression is not None:
            failures.extend(
                f"{model} {core}c +{change:.3f}%" for _, _, change, model in rows if change > max_regression
            )
    require(not failures, f"regression above {max_regression}%: " + ", ".join(failures))
    return [b for _, b in pairs]


def rank(catalog, core, top):
    """Weight every verified model equally, including zero cost for absent operators."""
    reports, excluded = catalog_reports(catalog, core)
    failed = sum(r["status"] == "fail" for r in excluded)
    n = len(reports)
    print(f"{reports[0]['chip']} {core}c | {n} verified | {failed} failed | {len(excluded) - failed} pending")
    print("Mean time share across verified models. Halving each category in isolation gives the estimated saving.")
    ranked = priorities(reports, core)
    for share, category, count, high, model, index in ranked[:top]:
        print(
            f"   {share:5.1f}%  {category:<28} {count:2d}/{n} models | "
            f"if 2x: -{share / 2:.1f}% | {model} --op {index} ({100 * high:.1f}%)"
        )
    return ranked


def priorities(reports, core):
    costs = defaultdict(list)
    examples = {}
    for r in reports:
        frame = profile(r, core)
        for category, us in groups(r, core).items():
            costs[category].append(us / frame["us"])
        for i, (op, us) in enumerate(zip(r["graph"]["ops"], frame["ops_us"], strict=True)):
            category = describe(op)[1]
            example = (us / frame["us"], r["model"], op_index(r, i))
            examples[category] = max(examples.get(category, example), example)
    ranked = sorted(
        ((100 * sum(shares) / len(reports), category) for category, shares in costs.items()),
        key=lambda item: (-item[0], item[1]),
    )
    return [(share, category, len(costs[category]), *examples[category]) for share, category in ranked]
