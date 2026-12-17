"""Reproduce the pinned real and synthetic workload for one ESP target."""

import argparse
import csv
import json
import math
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import prepare_profile_audio as audio
import prepare_profile_photo as photo
from int8_inputs import pattern_bytes
from profile_matrix import PATTERNS, captures, collect, real_inputs, summarize
from profile_tune import tune
from verify_profile import (
    CATALOG,
    ERRORS,
    ROOT,
    SPEAKER,
    capture,
    error_message,
    interrupted_pair,
    require,
    reuse,
    sha,
)


def image_input(args, model, path, folder):
    from PIL import Image

    source, crop = photo.example(path, args.upstream, args.bus)
    with Image.open(source) as image:
        data = photo.prepare(image.crop(crop) if crop else image, *photo.recipe(model))
    dst = folder / "photo.bin"
    with dst.open("xb") as output:
        output.write(data)
    return dst


def speaker_input(args, name, digest, folder):
    pin = next((p for p in json.loads(SPEAKER.read_text()) if p["input_sha256"] == digest), None)
    require(pin and args.audio_image, "speaker verification needs --audio-image")
    wav = args.upstream / "examples/speaker_verification/main" / name
    require(sha(wav.read_bytes()) == pin["wav_sha256"], f"wrong WAV: {wav}")
    output = folder / Path(name).stem
    audio.prepare(
        argparse.Namespace(
            espdl=args.upstream,
            image=args.audio_image,
            wav=wav,
            output=output,
            seconds=pin["seconds"],
            esp_emu=args.esp_emu,
            timeout=args.timeout,
        )
    )
    return output / "input.i16"


def workloads(args, models, pins):
    """Verify all selected model files and real tensors before starting the timed jobs."""
    tasks = []
    for row in models:
        path = Path(row["path"])
        model = args.upstream / path
        require(row["native"] and args.plan in row["host_plans"], f"unsupported plan for {path}")
        require(sha(model.read_bytes()) == row["model_sha256"], f"catalog export changed: {path}")
        real = pins.get(row["model_sha256"])
        require(real, f"missing pinned real input for {path}")
        folder = args.output / "inputs" / path.stem
        folder.mkdir(parents=True)
        cases = [(pattern, None, None) for pattern in PATTERNS]
        for digest, (name, output) in real.items():
            if name == "photo":
                src = image_input(args, model, path, folder)
            else:
                src = speaker_input(args, name, digest, folder)
            require(sha(src.read_bytes()) == digest, f"{path} {name}: raw tensor differs from pinned input")
            cases.append((name, src, (digest, output)))
        if getattr(args, "tune", False):
            task = argparse.Namespace(**vars(args))
            task.model = model
            task.holdout = [src for _, src, _ in cases if src is not None]
            task.output = args.output / f"{args.chip}-{path.stem}"
            if getattr(args, "reuse_reference", None):
                task.reuse_reference = args.reuse_reference / task.output.name
            if task.reuse_from:
                previous = task.reuse_from / task.output.name
                task.reuse_from = previous if previous.exists() else None
            tasks.append((task, row, real))
            continue
        for name, src, pin in cases:
            task = argparse.Namespace(**vars(args))
            task.model, task.input, task.pattern = model, src, name
            task.output = args.output / f"{path.stem}-{Path(name).stem}"
            if getattr(args, "reuse_reference", None):
                task.reuse_reference = args.reuse_reference / task.output.name
            tasks.append((task, row, pin))
    return tasks


def attach_full_runs(tasks, reports):
    """Match fixed and holdout captures by their verified contents, independent of directory names."""
    by_model = {row["model_sha256"]: (task, pins) for task, row, pins in tasks}
    found = {}
    fixed = {}
    for folder, report in reports:
        model = report["model_sha256"]
        if model not in by_model:
            continue
        task, pins = by_model[model]
        digest = report["input_sha256"]
        if digest not in pins:
            graph = report["graph"]
            size = graph["input_bytes"]
            require(size <= 12 * 1024**2, "input exceeds profile partition")
            layout = size, graph["input_element_bytes"]
            if layout not in fixed:
                fixed[layout] = sha(pattern_bytes("fixed", *layout))
            if digest != fixed[layout]:
                continue
            digest = None
        modes = [1, 2] if task.cores == "both" else [int(task.cores)]
        require(report["plan"] == "full", f"expected full plan: {folder}")
        require(report["cores"] == modes, f"different --cores for full capture: {folder}")
        require((model, digest) not in found, f"duplicate full capture: {folder}")
        found[model, digest] = folder
    for model, (task, pins) in by_model.items():
        # workloads() constructs the holdout list in this same pin order.
        # tune() rechecks the pack, host, firmware, input and output before use.
        keys = [None, *pins]
        require(all((model, key) in found for key in keys), f"incomplete full captures for {task.model.name}")
        task.reuse_full = [found[model, key] for key in keys]


def run_one(task, row, pin):
    if getattr(task, "tune", False):
        plan, cores = tune(task, pinned_export=row)
        return f"selected {plan} {cores}c"
    previous = task.reuse_from / task.output.name if task.reuse_from else None
    if previous and (previous / "report.json").is_file():
        reuse(task, previous, row, real_pin=pin)
        return "reused"
    task.resume_from = interrupted_pair(previous)
    report = capture(task)
    require(report["model_sha256"] == row["model_sha256"], "catalog export changed during run")
    if pin:
        require((report["input_sha256"], report["output_sha256"]) == pin, "pinned input or output changed")
    if "reused_reference" in report:
        return "resumed, reused ESP-DL UART" if task.resume_from else "measured, reused ESP-DL UART"
    return "resumed" if task.resume_from else "measured"


def summarize_selections(tasks, destination):
    """Summarize only freshly exported, verified choices, one row per held-out tensor."""
    rows = []
    cohort = None
    for task, model, pins in tasks:
        folder = task.output / "selected"
        result = json.loads((folder / "selection.json").read_text())
        identity = [result[k] for k in (
            "target", "firmware_sha256", "reference_firmware_sha256", "host_sha256", "emulator_sha256", "rounds", "limits"
        )]
        require(cohort is None or cohort == identity, "tuning builds or constraints differ")
        cohort = identity
        require(result["model_sha256"] == model["model_sha256"], "different tuning export")
        require(sha((folder / "model.q8").read_bytes()) == result["pack_sha256"], "selected pack changed")
        candidates = result["candidates"]
        eligible = [c for c in candidates if not c["rejected"]]
        best = eligible[0]
        require(
            all(best[k] == result[k] for k in ("plan", "cores", "pack_sha256")),
            "selection differs from fastest eligible fixed run",
        )
        scores = result["holdouts"]
        require(
            len(scores) == len(pins) and {s["input_sha256"] for s in scores} == pins.keys(),
            "incomplete tuning holdouts",
        )
        for score in scores:
            name, expected = pins[score["input_sha256"]]
            require(score["output_sha256"] == expected, "wrong tuning output")
            full_fields = ("full_us", "full_arena_bytes", "full_eligible")
            baseline = any(c["plan"] == "full" and c["cores"] == best["cores"] for c in candidates)
            require(all((k in score) == baseline for k in full_fields), "inconsistent full baseline")
            rows.append({
                "model": model["path"], "input": name, "configurations": len(candidates),
                "eligible": len(eligible), "min_arena_bytes": min(c["arena_bytes"] for c in eligible),
                **{k: best[k] for k in ("plan", "cores", "arena_bytes", "pack_bytes", "worker_free_bytes")},
                "fixed_us": best["median_including_input_us"],
                **{k: score[k] for k in (
                    "selected_us", "best_plan", "best_cores", "best_us", "regret_pct",
                )},
                **{k: score.get(k) for k in full_fields},
                "arena_saved_bytes": score["full_arena_bytes"] - best["arena_bytes"] if baseline else None,
                "full_over_selected": score["full_us"] / score["selected_us"] if baseline else None,
            })
    with destination.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    worst = max(rows, key=lambda row: row["regret_pct"])
    print(
        f"models {len(tasks)}, held-out inputs {len(rows)} | worst regret {worst['regret_pct']:.3f}% "
        f"on {worst['model']} {worst['input']} | {destination}"
    )


def run(args):
    require(args.jobs > 0 and args.timeout > 0, "jobs and timeout must be positive")
    require(3 <= args.rounds <= 100, "expected 3..100 rounds")
    limits = (args.max_arena_bytes, args.max_pack_bytes, args.min_worker_stack_bytes, args.max_regret_pct)
    require(args.tune or all(value is None for value in limits), "selection limits require --tune")
    if getattr(args, "fit_only", False):
        require(args.tune and any(value is not None for value in limits[:2]),
                "--fit-only needs --tune and either --max-arena-bytes or --max-pack-bytes")
    require(all(value is None or value >= 0 for value in limits), "limits must be nonnegative")
    require(args.max_regret_pct is None or math.isfinite(args.max_regret_pct), "expected finite regret")
    if args.cores is None:
        args.cores = "both" if args.tune else 2
    if not args.prepare_only:
        require(args.image and args.reference_image, "provide --image and --reference-image")
        for binary in (args.image, args.reference_image, args.host):
            require(binary.is_file(), f"missing binary: {binary}")
    if args.reuse_from:
        require(args.reuse_from.is_dir(), "expected a previous matrix directory")
    if getattr(args, "reuse_reference", None):
        require(args.reference_image, "--reuse-reference requires --reference-image")
        require(args.reuse_reference.is_dir(), "--reuse-reference needs a previous matrix directory")
    if getattr(args, "reuse_full_from", None):
        require(args.tune, "--reuse-full-from requires --tune")
    models = [
        row
        for row in json.loads(CATALOG.read_text())["models"]
        if Path(row["path"]).parent.name == args.chip and args.filter in row["path"]
    ]
    require(models, "no matching catalog exports")
    pins = real_inputs(CATALOG.parent)
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = workloads(args, models, pins)
    if getattr(args, "reuse_full_from", None):
        attach_full_runs(tasks, captures(args.reuse_full_from))
    count = sum(1 + len(task.holdout) for task, _, _ in tasks) if args.tune else len(tasks)
    print(f"{len(models)} models, {count} inputs, chip {args.chip}", flush=True)
    if args.prepare_only:
        return
    failed = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = {pool.submit(run_one, *item): item[0].output.name for item in tasks}
        for future in as_completed(jobs):
            try:
                print(future.result(), jobs[future], flush=True)
            except ERRORS as exc:
                print("failed", jobs[future], error_message(exc), flush=True)
                failed += 1
    require(not failed, f"{failed}/{len(tasks)} measurements failed")
    if args.tune:
        summarize_selections(tasks, args.output / "choices.csv")
        return
    rows = collect(models, pins, captures([args.output]), args.cores)
    summarize(rows, 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=("s3", "p4"))
    parser.add_argument("upstream", type=Path, help="pinned ESP-DL checkout")
    parser.add_argument("output", type=Path, help="new directory for inputs and reports")
    parser.add_argument("--image", type=Path, help="Nomi catalog merged binary")
    parser.add_argument("--reference-image", type=Path, help="ESP-DL catalog merged binary")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--reuse-reference", type=Path, help="reuse ESP-DL logs from a matching earlier matrix")
    source.add_argument(
        "--reuse-full-from", type=Path, nargs="+", metavar="MATRIX",
        help="for --tune, recheck the full plan's fixed and real captures in earlier matrices with the same --cores",
    )
    parser.add_argument("--audio-image", type=Path, help="tests/speaker_input merged binary")
    parser.add_argument("--bus", type=Path, help="pinned bus.jpg")
    parser.add_argument("--filter", default="", help="substring in catalog paths")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", choices=("full", "small", "stream"), default="full")
    mode.add_argument("--tune", action="store_true", help="choose on fixed input, test on all pinned real inputs")
    parser.add_argument("--fit-only", action="store_true", help="with --tune, skip boots over the arena or pack limit")
    parser.add_argument("--cores", type=int, choices=(1, 2), help="default: 2, or both with --tune")
    parser.add_argument("--max-arena-bytes", type=int)
    parser.add_argument("--max-pack-bytes", type=int)
    parser.add_argument("--min-worker-stack-bytes", type=int)
    parser.add_argument("--max-regret-pct", type=float, help="maximum delay on any real input with --tune")
    parser.add_argument("--esp-emu", default="esp-emu")
    parser.add_argument("--host", type=Path, default=ROOT / "target/release/nomi-host")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=43200, help="wall seconds per firmware")
    parser.add_argument("--jobs", type=int, default=1, help="parallel simulators")
    parser.add_argument(
        "--prepare-only", action="store_true", help="check pinned models and real inputs only"
    )
    parser.add_argument(
        "--reuse-from", type=Path, help="copy compatible verified runs from an earlier matrix"
    )
    parser.set_defaults(op=None, expected=None, check_ops=True, reference_ops=False, plans=None, reuse_full=None)
    try:
        run(parser.parse_args())
    except (*ERRORS, EOFError, wave.Error, ImportError) as exc:
        parser.error(error_message(exc) or "incomplete inputs")


if __name__ == "__main__":
    main()
