"""Export an INT16 speaker input using the ESP-DL WAV front end in ESP-EMU."""

import argparse
import io
import json
import re
import shutil
import struct
import tempfile
import wave
from pathlib import Path
from statistics import median

from verify_profile import (
    ERRORS,
    MODEL,
    PROFILE,
    SPEAKER,
    error_message,
    require,
    run_guest,
    sha,
)


def parse_capture(text, seconds, model_hash, wav_hash):
    """Require all four preprocessor passes and the UART bytes to agree."""
    require(text.count("nomi: audio done") == 1 and "task_wdt:" not in text, "incomplete audio run or watchdog")
    rows = [
        line for line in text.splitlines() if line.startswith(("model ", "wav ", "prep ", "raw ", "embedding "))
    ]
    require(rows[:2] == [f"model {model_hash}", f"wav {wav_hash}"], "wrong model or WAV in firmware")
    require(len(rows) >= 8, "missing audio data")
    frames = []
    nbytes = 16_000 * seconds  # 100 frames/s, 80 bins, INT16
    for trial, row in enumerate(rows[2:6]):
        match = re.fullmatch(rf"prep {trial} ([1-9]\d*) {nbytes} ([0-9a-f]{{64}})", row)
        require(match, f"missing preprocessing sample #{trial}")
        frames.append((int(match[1]), match[2]))
    buf = bytearray()
    for row in rows[6:-1]:
        match = re.fullmatch(r"raw (\d+) ([0-9a-f]+)", row)
        require(match and int(match[1]) == len(buf), f"missing or duplicated input data at {len(buf)}")
        chunk = bytes.fromhex(match[2])
        require(len(chunk) == min(128, nbytes - len(buf)), "truncated input data")
        buf.extend(chunk)
    require(len(buf) == nbytes and {h for _, h in frames} == {sha(buf)}, "audio input hash mismatch")
    output = re.fullmatch(r"embedding ([0-9a-f]{64})", rows[-1])
    require(output, "missing raw embedding hash")
    return bytes(buf), output[1], [t for t, _ in frames[1:]]


def parse_pipeline(text, pack_hash, input_hash, output_hash):
    """Verify both engines from WAV bytes to raw embeddings. Trial zero warms each path."""
    require(text.count("nomi: audio done") == 1 and "task_wdt:" not in text, "incomplete pipeline or watchdog")
    rows = [s for s in text.splitlines() if s.startswith(("pack ", "features ", "worker ", "pipeline "))]
    require(len(rows) == 11, "missing or duplicated pipeline records")
    pack = re.fullmatch(rf"pack {pack_hash} ([1-9]\d*)", rows[4])
    require(pack, "wrong pack or invalid arena")
    require(rows[5] == f"features {input_hash}", "Nomi features differ from ESP-DL")
    worker = re.fullmatch(r"worker ([1-9]\d*) ([1-9]\d*)", rows[-1])
    require(worker, "missing dual-core execution or worker stack exhausted")
    result = {
        "pack_sha256": pack_hash,
        "arena_bytes": int(pack[1]),
        "worker_jobs": int(worker[1]),
        "worker_free_bytes": int(worker[2]),
    }
    for engine, first in (("espdl", 0), ("nomi", 6)):
        samples = []
        for trial in range(4):
            sample = re.fullmatch(
                rf"pipeline {engine} {trial} ([1-9]\d*) ([1-9]\d*) {output_hash}", rows[first + trial]
            )
            require(sample, f"bad {engine} pipeline sample or embedding at trial {trial}")
            prep, total = int(sample[1]), int(sample[2])
            require(total > prep, "invalid pipeline timestamps")
            if trial:
                samples.append({"preprocess_us": prep, "inference_us": total - prep, "total_us": total})
        result[engine] = samples
    return result


def parse_windows(text, pcm, seconds):
    """Check the samples and trial order for both Nomi paths against ESP-DL."""
    rows = [line for line in text.splitlines() if line.startswith("window ")]
    require(len(rows) == 13, "missing or duplicated window records")
    header = re.fullmatch(r"window cache (\d+) (\d+)", rows[0])
    require(header and int(header[1]) == seconds * 32000 and int(header[2]) >= 640, "invalid stream cache")
    samples = []
    results = {}
    for hop in (160, 1600, 16000):
        for trial in range(4):
            row = rows[len(samples) + 1]
            match = re.fullmatch(
                rf"window espdl {hop} {trial} (\d+) (\d+) (\d+) (\d+) "
                r"([0-9a-f]{64}) ([0-9a-f]{64}) ([0-9a-f]{64})", row
            )
            require(match, f"invalid window for hop {hop}, trial {trial}")
            start = trial * hop * 2
            window = pcm[start:start + seconds * 32000]
            require(len(window) == seconds * 32000 and sha(window) == match[5], "wrong PCM window")
            hashes = match[6], match[7]
            require(results.setdefault(match[5], hashes) == hashes, "inconsistent features or embedding")
            data = {
                "hop_samples": hop,
                "trial": trial,
                "pcm_sha256": match[5],
                "input_sha256": match[6],
                "output_sha256": match[7],
            }
            for name, idx in (("full", 1), ("stream", 3)):
                prep, total = int(match[idx]), int(match[idx + 1])
                require(total > prep > 0, f"invalid {name} window timestamps")
                data[name] = {"preprocess_us": prep, "inference_us": total - prep, "total_us": total}
            samples.append(data)
    return {"cache_bytes": int(header[1]), "state_bytes": int(header[2]), "samples": samples}


def capture(args, image, model, data, pack, pack_offset, log):
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="nomi-audio-") as tmp:
        work = Path(tmp)
        with (work / "merged-binary.bin").open("wb") as f:
            f.write(image)
            f.seek(MODEL + (0 if args.seconds == 3 else 8 * 1024**2))
            f.write(model)
            f.seek(PROFILE)
            tag = b"WAV3" if getattr(args, "stream", False) else b"WAV2" if pack else b"WAV1"
            f.write(struct.pack("<4sIII", tag, args.seconds, len(data), len(model)))
            f.write(data)
            if pack:
                f.seek(PROFILE + pack_offset)
                f.write(struct.pack("<I12x", len(pack)))
                f.write(pack)
        run_guest(work, log, "p4", args.esp_emu, args.timeout, "nomi: audio done", "nomi: invalid audio request")


def check_saved(folder, buf, info):
    require((folder / "input.i16").read_bytes() == buf, "input.i16 differs from the UART bytes")
    saved = json.loads((folder / "audio.json").read_text())
    require(
        json.dumps(saved, sort_keys=True) == json.dumps(info, sort_keys=True),
        "audio.json differs from the UART or supplied files",
    )


def prepare(args):
    data = args.wav.read_bytes()
    require(len(data) <= 12 * 1024**2 - 16, "WAV exceeds input partition")
    with wave.open(io.BytesIO(data), "rb") as wav:
        require(
            wav.getnchannels() == 1
            and wav.getsampwidth() == 2
            and wav.getframerate() == 16_000
            and wav.getcomptype() == "NONE",
            "expected mono 16 kHz PCM16 WAV",
        )
        count = wav.getnframes()
        pcm = wav.readframes(count)
        require(count and len(pcm) == count * 2, "empty or incomplete WAV")
    seconds = args.seconds
    stream = getattr(args, "stream", False)
    if stream:
        require(getattr(args, "compare_pack", None), "--stream requires --compare-pack")
        require(count >= (seconds + 3) * 16000, f"--stream requires at least {seconds + 3} seconds")
    model = (args.espdl / "models/speaker_verification/models/p4" / f"sv_tdnn_tiny_{seconds}s.espdl").read_bytes()
    pins = [row for row in json.loads(SPEAKER.read_text()) if row["seconds"] == seconds]
    require(pins and {p["model_sha256"] for p in pins} == {sha(model)}, "expected pinned P4 speaker model")
    image = args.image.read_bytes()
    require(0 < len(image) <= MODEL and len(model) <= 8 * 1024**2, "invalid firmware or model size")
    pack = None
    pack_offset = 16 + (len(data) + 15) // 16 * 16
    if getattr(args, "compare_pack", None):
        pack = args.compare_pack.read_bytes()
        require(pack and pack_offset + 16 + len(pack) <= 12 * 1024**2, "invalid pack or WAV and pack too large")
        emulator = shutil.which(args.esp_emu)
        require(emulator, f"cannot find esp-emu: {args.esp_emu}")
        emulator_hash = sha(Path(emulator).read_bytes())
    require(args.timeout > 0, "timeout must be positive")
    recheck = getattr(args, "recheck", False)
    log = args.output / "audio.log"
    if not recheck:
        capture(args, image, model, data, pack, pack_offset, log)
    text = log.read_text(errors="replace")
    buf, output, times = parse_capture(text, seconds, sha(model), sha(data))
    matched = next((p for p in pins if p["wav_sha256"] == sha(data)), None)
    if matched:
        require(
            (sha(buf), output) == (matched["input_sha256"], matched["output_sha256"]),
            "features or raw embedding differ from pinned audio results",
        )
    info = {
        "seconds": seconds,
        "wav_sha256": sha(data),
        "model_sha256": sha(model),
        "firmware_sha256": sha(image),
        "input_sha256": sha(buf),
        "output_sha256": output,
        "pinned_wav": matched["wav"] if matched else None,
        "preprocess_us": times,
    }
    if pack:
        info["pipeline"] = parse_pipeline(text, sha(pack), sha(buf), output)
        info["emulator_sha256"] = emulator_hash
    elif any(s.startswith(("pipeline ", "pack ", "features ", "worker ")) for s in text.splitlines()):
        raise ValueError("this audio log needs --compare-pack")
    if stream:
        info["windows"] = parse_windows(text, pcm, seconds)
    else:
        require(not re.search(r"(?m)^window ", text), "this audio log needs --stream")
    dst = args.output / "input.i16"
    if recheck:
        check_saved(args.output, buf, info)
    else:
        dst.write_bytes(buf)
        (args.output / "audio.json").write_text(json.dumps(info, indent=2) + "\n")
    if pack:
        for engine in ("espdl", "nomi"):
            rows = info["pipeline"][engine]
            timings = [median(r[k] for r in rows) / 1000 for k in ("preprocess_us", "inference_us", "total_us")]
            print(f"{engine} 2c | prep {timings[0]:.3f} ms | model {timings[1]:.3f} ms | WAV to embedding {timings[2]:.3f} ms")
    if stream:
        windows = info["windows"]
        print(f"additional stream storage {windows['cache_bytes']} B features + {windows['state_bytes']} B state")
        for hop in (160, 1600, 16000):
            rows = [s for s in windows["samples"] if s["hop_samples"] == hop]
            full, reused = [median(r[k]["total_us"] for r in rows[1:]) / 1000 for k in ("full", "stream")]
            cold = rows[0]["stream"]["total_us"] / 1000
            print(f"PCM to embedding | hop {hop // 16} ms | first {cold:.3f} ms | "
                  f"next 3 windows, median {full:.3f} -> {reused:.3f} ms ({full / reused:.3f}x)")
    print(f"{dst} ({len(buf)} B) | ESP-DL preprocessing median {median(times) / 1000:.3f} ms | embedding {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("espdl", type=Path, help="pinned ESP-DL checkout")
    parser.add_argument("image", type=Path, help="tests/speaker_input merged-binary.bin")
    parser.add_argument("wav", type=Path, help="mono 16 kHz PCM16 WAV")
    parser.add_argument("output", type=Path, help="directory for input.i16, audio.json and raw UART")
    parser.add_argument("--recheck", action="store_true", help="audit a saved run without starting ESP-EMU or writing files")
    parser.add_argument("--seconds", type=int, choices=(3, 6), required=True)
    parser.add_argument(
        "--compare-pack", type=Path, help="also compare a resident .q8 pack with NOMI_SPEAKER_PIPELINE=ON"
    )
    parser.add_argument("--stream", action="store_true", help="check rolling PCM windows with --compare-pack")
    parser.add_argument("--esp-emu", default="esp-emu")
    parser.add_argument("--timeout", type=int, help="ESP-EMU timeout in seconds (300, or 1800 with --stream)")
    args = parser.parse_args()
    if args.timeout is None:
        args.timeout = 1800 if args.stream else 300
    try:
        prepare(args)
    except (*ERRORS, EOFError, wave.Error) as exc:
        parser.error(error_message(exc) or "incomplete WAV")


if __name__ == "__main__":
    main()
