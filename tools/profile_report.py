"""Export compact data for a standalone report. No model, activation or input bytes are embedded."""

import json
from pathlib import Path
from statistics import geometric_mean, median

from inference_profile import (
    catalog_reports,
    comparable,
    comparison_times,
    core_timings,
    describe,
    durations,
    group_deltas,
    groups,
    load,
    mac_rate,
    module_rows,
    op_index,
    operator_samples,
    pair_catalogs,
    placement_info,
    priorities,
    profile,
    reference_ranges,
    reference_us,
    require,
    shape,
    stack_free,
    staged,
)


def model_summary(r, core, baseline=None, include_input=False):
    require(core in r["cores"], f"{r['model']} has no {core}c measurement")
    frame = profile(r, core)
    clean = durations(r, core)
    paired = core_timings(r)
    comparison = None
    original = None
    if baseline is not None:
        before, after, change = comparison_times(baseline, r, core, include_input)
        if baseline["pack_sha256"] == r["pack_sha256"]:
            original = profile(baseline, core)["ops_us"]
        comparison = {
            "before": before,
            "after": after,
            "percent": change,
            "staged": include_input,
            "arena": baseline["graph"]["arena_bytes"],
            "pack": baseline["graph"]["file_bytes"],
            "stack": stack_free(baseline) if core == 2 else None,
            "same": original is not None,
            "changes": group_deltas(baseline, r, core)[:5],
            "firmware": baseline["nomi"]["firmware_sha256"],
        }
        if original is None and "attention" in r.get("isolated", {}):
            comparison["attention_layouts"] = [m["isolated"]["attention"]["layout"] for m in (baseline, r)]
    ops = []
    for i, (record, times) in enumerate(zip(r["graph"]["ops"], operator_samples(r, core), strict=True)):
        op, category, attrs = describe(record)
        us = frame["ops_us"][i]
        _, rate = mac_rate(r, op, attrs, us)
        ops.append(
            [
                op_index(r, i),
                category,
                shape(attrs),
                us,
                min(times),
                max(times),
                round(rate, 2) if rate is not None else None,
                attrs["dst"]["start"],
                attrs["dst"]["len"],
                paired[i] if paired else None,
                us - original[i] if original is not None else None,
            ]
        )
    memory = None
    if "placement" in r:
        info = placement_info(r["placement"], r["graph"])
        memory = {
            "step": info["at"],
            "peak": info["peak"],
            "bindings": info["bindings"],
            "live": [[str(b), b.first, b.last, b.start, b.reserved] for b in info["largest"]],
        }
    reference = None
    if rows := module_rows(r, core):
        ref_frame = profile(r, core, "espdl")
        fields = (
            "module",
            "type",
            "espdl_us",
            "match",
            "candidates",
            "nomi_op",
            "nomi_category",
            "nomi_us",
            "nomi_minus_espdl_us",
            "bytes",
        )
        reference = {
            "trial": ref_frame["trial"],
            "us": ref_frame["us"],
            "rows": [[row[k] for k in fields] for row in rows],
            "ranges": reference_ranges(r, core),
            "required": r.get("required_matches", []),
        }
    return {
        "name": Path(r["model"]).stem,
        "input": r["input"],
        "checks": r["checks"],
        "isolated": r.get("isolated", {}).get("index"),
        "attention": r.get("isolated", {}).get("attention"),
        "checked": "op_sha256" in r,
        "clean": median(clean),
        "low": min(clean),
        "high": max(clean),
        "staged": staged(r, core),
        "core_times": [median(durations(r, c)) for c in (1, 2)] if paired else None,
        "espdl": reference_us(r, core) if "espdl" in r else None,
        "reference": reference,
        "ref_firmware": r.get("espdl", {}).get("firmware_sha256"),
        "reused_reference": r.get("reused_reference"),
        "arena": r["graph"]["arena_bytes"],
        "memory": memory,
        "pack": r["graph"]["file_bytes"],
        "stack": stack_free(r) if core == 2 else None,
        "profile": frame["us"],
        "trial": frame["trial"],
        "ops": sorted(ops, key=lambda op: -op[3]),
        "groups": sorted(groups(r, core).items(), key=lambda group: -group[1]),
        "output": r["output_sha256"],
        "model_sha": r["model_sha256"],
        "pack_sha": r["pack_sha256"],
        "source": r.get("isolated", {}).get("source_input_sha256", r["input_sha256"]),
        "contract": r.get("espdl", {}).get("ltdetr_fp_contract"),
        "firmware": r["nomi"]["firmware_sha256"],
        "comparison": comparison,
    }


def dataset(source, core, baseline=None, allow_plan_change=False):
    catalog = (source / "summary.csv").is_file()
    if baseline is not None:
        require(catalog == (baseline / "summary.csv").is_file(), "pair like sources for HTML comparison")
        if catalog:
            pairs, excluded = pair_catalogs(baseline, source, allow_plan_change)
        else:
            a, b = load(baseline), load(source)
            comparable(a, b, allow_plan_change)
            pairs, excluded = [(a, b)], []
        reports = [r for _, r in pairs]
        include_input = any("isolated" not in a and a["pack_sha256"] != b["pack_sha256"] for a, b in pairs)
        models = [model_summary(r, core, a, include_input) for a, r in pairs]
    else:
        reports, excluded = catalog_reports(source, core) if catalog else ([load(source)], [])
        models = [model_summary(r, core) for r in sorted(reports, key=lambda r: r["model"])]
    pairs = [m["espdl"] / m["clean"] for m in models if m["espdl"] is not None]
    first = reports[0]
    return {
        "name": source.name,
        "chip": first["chip"],
        "core": core,
        "plan": first["plan"],
        "target": first["nomi"]["target"],
        "emu": first["emulator"],
        "rounds": first["rounds"],
        "models": models,
        "excluded": [[r["model"], r["status"], r.get("error", "")] for r in excluded],
        "priorities": [
            [percent, category, count, share, Path(model).stem, index]
            for percent, category, count, share, model, index in priorities(reports, core)
        ],
        "wins": sum(v > 1 for v in pairs),
        "pairs": len(pairs),
        "ratio": geometric_mean(pairs) if pairs else None,
        "baseline": "/".join(baseline.parts[-2:]) if baseline else None,
    }


def export_html(sources, core, output, baselines=None, allow_plan_change=False):
    baselines = baselines or []
    require(len(baselines) <= len(sources), "more baselines than sources")
    data = [
        dataset(source, core, baselines[i] if i < len(baselines) else None, allow_plan_change)
        for i, source in enumerate(sources)
    ]
    write_html(data, output)


def write_html(data, output):
    # Keep even user-supplied filenames inside the inert JSON script element.
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    with output.open("x", encoding="utf-8") as file:
        file.write(template.replace("{{DATA}}", encoded))
    print(output)
