"""Export an INT16 speaker input using the ESP-DL WAV front end in ESP-EMU."""

import argparse
import io
import json
import re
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
        require(count and len(wav.readframes(count)) == count * 2, "empty or incomplete WAV")
    seconds = args.seconds
    model = (args.espdl / "models/speaker_verification/models/p4" / f"sv_tdnn_tiny_{seconds}s.espdl").read_bytes()
    pins = [row for row in json.loads(SPEAKER.read_text()) if row["seconds"] == seconds]
    require(pins and {p["model_sha256"] for p in pins} == {sha(model)}, "expected pinned P4 speaker model")
    image = args.image.read_bytes()
    require(0 < len(image) <= MODEL and len(model) <= 8 * 1024**2, "invalid firmware or model size")
    require(args.timeout > 0, "timeout must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    log = args.output / "audio.log"
    with tempfile.TemporaryDirectory(prefix="nomi-audio-") as tmp:
        work = Path(tmp)
        with (work / "merged-binary.bin").open("wb") as f:
            f.write(image)
            f.seek(MODEL + (0 if seconds == 3 else 8 * 1024**2))
            f.write(model)
            f.seek(PROFILE)
            f.write(struct.pack("<4sIII", b"WAV1", seconds, len(data), len(model)))
            f.write(data)
        run_guest(work, log, "p4", args.esp_emu, args.timeout, "nomi: audio done", "nomi: invalid audio request")
    buf, output, times = parse_capture(log.read_text(errors="replace"), seconds, sha(model), sha(data))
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
    (args.output / "audio.json").write_text(json.dumps(info, indent=2) + "\n")
    dst = args.output / "input.i16"
    dst.write_bytes(buf)
    print(f"{dst} ({len(buf)} B) | ESP-DL preprocessing median {median(times) / 1000:.3f} ms | embedding {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("espdl", type=Path, help="pinned ESP-DL checkout")
    parser.add_argument("image", type=Path, help="tests/speaker_input merged-binary.bin")
    parser.add_argument("wav", type=Path, help="mono 16 kHz PCM16 WAV")
    parser.add_argument("output", type=Path, help="new directory for input.i16, audio.json and raw UART")
    parser.add_argument("--seconds", type=int, choices=(3, 6), required=True)
    parser.add_argument("--esp-emu", default="esp-emu")
    parser.add_argument("--timeout", type=int, default=300)
    try:
        prepare(parser.parse_args())
    except (*ERRORS, EOFError, wave.Error) as exc:
        parser.error(error_message(exc) or "incomplete WAV")


if __name__ == "__main__":
    main()
