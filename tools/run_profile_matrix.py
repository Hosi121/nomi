"""Reproduce the pinned real and synthetic workload for one ESP target."""

import argparse
import json
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import prepare_profile_audio as audio
import prepare_profile_photo as photo
from profile_matrix import PATTERNS, captures, collect, real_inputs, summarize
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
        for name, src, pin in cases:
            task = argparse.Namespace(**vars(args))
            task.model, task.input, task.pattern = model, src, name
            task.output = args.output / f"{path.stem}-{Path(name).stem}"
            tasks.append((task, row, pin))
    return tasks


def run_one(task, row, pin):
    previous = task.reuse_from / task.output.name if task.reuse_from else None
    if previous and (previous / "report.json").is_file():
        reuse(task, previous, row, real_pin=pin)
        return "reused"
    task.resume_from = interrupted_pair(previous)
    report = capture(task)
    require(report["model_sha256"] == row["model_sha256"], "catalog export changed during run")
    if pin:
        require((report["input_sha256"], report["output_sha256"]) == pin, "pinned input or output changed")
    return "resumed" if task.resume_from else "measured"


def run(args):
    require(args.jobs > 0 and args.timeout > 0, "jobs and timeout must be positive")
    require(3 <= args.rounds <= 100, "expected 3..100 rounds")
    if not args.prepare_only:
        require(args.image and args.reference_image, "provide --image and --reference-image")
        for binary in (args.image, args.reference_image, args.host):
            require(binary.is_file(), f"missing binary: {binary}")
    if args.reuse_from:
        require(args.reuse_from.is_dir(), "expected a previous matrix directory")
    models = [
        row
        for row in json.loads(CATALOG.read_text())["models"]
        if Path(row["path"]).parent.name == args.chip and args.filter in row["path"]
    ]
    require(models, "no matching catalog exports")
    pins = real_inputs(CATALOG.parent)
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = workloads(args, models, pins)
    print(f"{len(models)} models, {len(tasks)} inputs, chip {args.chip}", flush=True)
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
    rows = collect(models, pins, captures([args.output]), args.cores)
    summarize(rows, 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=("s3", "p4"))
    parser.add_argument("upstream", type=Path, help="pinned ESP-DL checkout")
    parser.add_argument("output", type=Path, help="new directory for inputs and reports")
    parser.add_argument("--image", type=Path, help="Nomi catalog merged binary")
    parser.add_argument("--reference-image", type=Path, help="ESP-DL catalog merged binary")
    parser.add_argument("--audio-image", type=Path, help="tests/speaker_input merged binary")
    parser.add_argument("--bus", type=Path, help="pinned bus.jpg")
    parser.add_argument("--filter", default="", help="substring in catalog paths")
    parser.add_argument("--plan", choices=("full", "small", "stream"), default="full")
    parser.add_argument("--cores", type=int, choices=(1, 2), default=2)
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
    parser.set_defaults(op=None, expected=None, check_ops=True, reference_ops=False)
    try:
        run(parser.parse_args())
    except (*ERRORS, EOFError, wave.Error, ImportError) as exc:
        parser.error(error_message(exc) or "incomplete inputs")


if __name__ == "__main__":
    main()
