"""Measure each distinct pack once per input, then export one fixed choice."""

import json
import tempfile
from argparse import Namespace
from pathlib import Path

from inference_profile import choose, require
from int8_inputs import pattern_bytes
from profile_matrix import real_inputs
from verify_profile import (
    CATALOG,
    capture,
    compile_pack,
    export_selection,
    interrupted_pair,
    reuse,
    sha,
)


def plans_for(args, model):
    supported = model["host_plans"] if model else ["full", "small"]
    plans = args.plans or supported
    require(plans and len(set(plans)) == len(plans), "expected distinct plans")
    require(not model or set(plans) <= set(supported), "unsupported plan for this catalog model")
    require(
        not args.reuse_full or (model and "full" in plans), "--reuse-full needs a pinned model and full plan"
    )
    # Prefer the existing full run if another plan emits exactly the same file.
    return sorted(plans, key=lambda p: p != "full")


def compile_candidates(args, plans):
    """Compare the whole compiled pack, including the graph and all parameter bytes."""
    candidates, aliases = {}, {}
    with tempfile.TemporaryDirectory(prefix="nomi-candidates-") as tmp:
        for plan in plans:
            work = Path(tmp) / plan
            work.mkdir()
            pack, meta, _ = compile_pack(args.host, args.model, args.chip, plan, work)
            digest = sha(pack.read_bytes())
            if digest in candidates:
                other, graph = candidates[digest]
                require(graph == meta, "inconsistent graph for equivalent plans")
                aliases[plan] = other
                print(f"same pack: {plan} = {other}", flush=True)
            else:
                candidates[digest] = (plan, meta)
    return candidates, aliases


def tune(args, *, pinned_export=None):
    """Selection always uses fixed. Optional holdouts can reject, never replace, the winner."""
    require(not args.output.exists() or not any(args.output.iterdir()), "choose an empty output directory")
    require(args.holdout or args.max_regret_pct is None, "--max-regret-pct requires --holdout")
    require(
        not args.reuse_full or len(args.reuse_full) == len(args.holdout) + 1,
        "--reuse-full needs the fixed run followed by one run per holdout",
    )
    if args.reuse_from:
        require(args.reuse_from.is_dir(), "--reuse-from needs a previous tune directory")
    if getattr(args, "reuse_reference", None):
        require(args.reference_image, "--reuse-reference requires --reference-image")
        require(args.reuse_reference.is_dir(), "--reuse-reference needs a previous tune directory")
    source, host = sha(args.model.read_bytes()), sha(args.host.read_bytes())
    firmware = sha(args.image.read_bytes())
    reference = sha(args.reference_image.read_bytes()) if args.reference_image else None
    rows = json.loads(CATALOG.read_text())["models"]
    model = next((r for r in rows if r["model_sha256"] == source), None)
    if pinned_export is not None:
        require(model == pinned_export, "catalog export changed during tuning")
    require(
        not model or Path(model["path"]).parent.name == args.chip, "catalog model belongs to another chip"
    )
    require(not args.reuse_from or model, "--reuse-from needs a pinned model")
    candidates, aliases = compile_candidates(args, plans_for(args, model))
    first = next(iter(candidates.values()))[1]
    size = first["input_bytes"]
    fixed = sha(pattern_bytes("fixed", size, first["input_element_bytes"]))
    inputs = [(None, fixed)]
    reusing = args.reuse_full or args.reuse_from
    pinned = reusing or pinned_export is not None
    pins = real_inputs(CATALOG.parent).get(source, {}) if pinned else {}
    for path in args.holdout:
        require(path.stat().st_size == size, f"expected {size} input bytes: {path}")
        digest = sha(path.read_bytes())
        require(digest not in {key for _, key in inputs}, f"repeated selection or holdout input: {path}")
        require(not pinned or digest in pins, f"unexpected unpinned holdout: {path}")
        inputs.append((path, digest))
    if pinned_export is not None:
        require(pins and len(args.holdout) == len(pins), "incomplete pinned holdouts")

    # Replay the reference only once per input. choose() checks the exact same
    # inputs and outputs for the remaining plans before allowing publication.
    train, test = [], []
    for index, (pack, (plan, graph)) in enumerate(candidates.items()):
        for n, (path, key) in enumerate(inputs):
            run = Namespace(**vars(args))
            run.plan, run.input, run.pattern = plan, path, "fixed"
            run.output = args.output / plan / (f"holdout-{n}" if n else "fixed")
            run.reference_image = args.reference_image if index == 0 else None
            if getattr(args, "reuse_reference", None):
                run.reuse_reference = args.reuse_reference / plan / run.output.name if index == 0 else None
            print(f"{plan} {run.output.name} {key[:12]}", flush=True)
            previous = None
            if args.reuse_from:
                previous = args.reuse_from / plan / run.output.name
                require(not (previous / "failure.json").exists(), f"cannot reuse a failed capture: {previous}")
            if args.reuse_full and plan == "full":
                previous = args.reuse_full[n]
                require((previous / "report.json").is_file(), f"missing full capture: {previous}")
            if previous and (previous / "report.json").is_file():
                run.output.parent.mkdir(parents=True, exist_ok=True)
                pin = (key, pins[key][1]) if n else None
                report = reuse(run, previous, model, real_pin=pin)
                print("   reused verified capture", flush=True)
            else:
                run.resume_from = interrupted_pair(previous)
                report = capture(run)
                if "reused_reference" in report:
                    print("   reused verified ESP-DL UART", flush=True)
            require(
                report["model_sha256"] == source and report["host_sha256"] == host, "model or host changed"
            )
            require(report["nomi"]["firmware_sha256"] == firmware, "Nomi firmware changed during tuning")
            if run.reference_image:
                require(report["espdl"]["firmware_sha256"] == reference, "reference changed during tuning")
            require(report["input_sha256"] == key, "input changed during tuning")
            if pinned_export is not None:
                expected = pins[key][1] if n else model["output_sha256"]
                require(report["output_sha256"] == expected, "pinned output changed during tuning")
            require(report["pack_sha256"] == pack and report["graph"] == graph, "pack changed during tuning")
            (test if n else train).append(report)

    def publish(report, decision):
        params = Namespace(export=args.output / "selected", host=args.host, model=args.model)
        decision["equivalent_plans"] = aliases
        if args.reference_image:
            decision["reference_plan"] = train[0]["plan"]
            decision["reference_firmware_sha256"] = reference
            reused = {
                r["input_sha256"]: r["reused_reference"]
                for r in train + test if "reused_reference" in r
            }
            if reused:
                decision["reused_references"] = reused
        export_selection(params, report, decision)

    return choose(
        train,
        args.max_arena_bytes,
        args.min_worker_stack_bytes,
        test,
        args.max_regret_pct,
        max_pack=args.max_pack_bytes,
        publish=publish,
    )
