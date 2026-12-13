"""Find lost tensor matches using a second input as a control. No timing comparisons."""

import csv
import json

from inference_profile import (
    check_engine,
    check_uart,
    describe,
    digest,
    load,
    module_boundaries,
    require,
    same_build,
    validate,
)


def diagnostic_capture(path):
    """Read only a complete, repeatable reference disagreement, including both UART logs."""
    require(path.is_dir(), "provide the capture directory with its UART logs")
    failure = path / "failure.json"
    if not failure.is_file():
        return load(path), False
    require(not (path / "report.json").exists(), "both a failure and a report in the same directory")
    record = json.loads(failure.read_text())
    require(record["stage"] == "espdl", "need a complete ESP-DL replay")
    report = record["capture"]
    require("espdl" in report, "missing ESP-DL capture")
    check_uart(path, report, failure.name)

    # Check Nomi against the host as usual. Check that every ESP-DL frame
    # produced the same digest as its own warmup. Never promote this to a
    # verified timing report or change the expected digest in the capture.
    nomi = report.copy()
    ref = nomi.pop("espdl")
    nomi.pop("required_matches", None)
    nomi["checks"] = [c for c in nomi["checks"] if c != "ESP-DL flash"]
    validate(nomi)
    require(ref["samples"] and digest(ref["samples"][0]["output_sha256"]), "missing reference output")
    check_engine({**report, "output_sha256": ref["samples"][0]["output_sha256"]}, "espdl")
    require(not ref.get("watchdogs"), "ESP-DL watchdog interrupted the profile")
    require(ref["target"] == nomi["nomi"]["target"], "ESP-DL/Nomi target mismatch")
    return report, True


def locate(control, suspect, output=None):
    """Use only one-to-one matches under the control. Keep unknowns in the CSV."""
    require(control.is_dir() and not (control / "failure.json").exists(), "need a verified control directory")
    base = load(control)
    report, failed = diagnostic_capture(suspect)
    same_build(base, report)
    require(base["input_sha256"] != report["input_sha256"], "use a different input for the control")
    for r in (base, report):
        require("modules" in r.get("espdl", {}), "both captures need --reference-ops")
    for key in ("firmware_sha256", "modules", "ltdetr_fp_contract"):
        require(base["espdl"].get(key) == report["espdl"].get(key), f"incomparable ESP-DL {key}")

    rows = []
    for core in report["cores"]:
        nomi = report["nomi"]["probes"][str(core)]
        ref = report["espdl"]["probes"][str(core)]
        before = None
        first = None
        count = 0
        for row in module_boundaries(base, core):
            i, j = row["nomi_op"], row["module"]
            require(ref[j]["bytes"] == row["bytes"], f"ESP-DL #{j} output size changed")
            status = "unknown"
            if i is not None:
                count += 1
                status = "equal" if nomi[i] == ref[j] else "different"
                if first is None:
                    if status == "different":
                        first = f"ESP-DL #{j} {row['type']} / Nomi #{i} {describe(report['graph']['ops'][i])[1]}"
                    else:
                        before = f"ESP-DL #{j} = Nomi #{i}"
            rows.append({
                "cores": core, "module": j, "type": row["type"], "bytes": row["bytes"],
                "control_match": row["match"], "control_sha256": row["sha256"],
                "nomi_op": i, "status": status, "espdl_sha256": ref[j]["sha256"],
                "nomi_sha256": nomi[i]["sha256"] if i is not None else "",
            })
        print(f"{core}c | {count}/{len(ref)} unique control matches | {len(ref) - count} unknown")
        if first:
            print(f"  First differing candidate: {first}")
            if before:
                print(f"  Previous equal candidate: {before}")
        else:
            print("  No difference at mapped boundaries. Unmapped outputs remain unresolved.")
    if output:
        with output.open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    require(not failed, "diagnosis only, capture still failed and timing remains invalid")
