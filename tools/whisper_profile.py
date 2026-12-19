"""Relate a verified Whisper tiny request to its fixed encoder and greedy steps."""

import hashlib
import struct


def dense_macs():
    # models/whisper/src/lib.rs and transformer.rs. Four projections per
    # encoder block and two audio projections per decoder block.
    layers, width, positions = 4, 384, 1500
    linear = layers * positions * width * width
    return {
        "encoder_projections": 4 * linear,
        "encoder_attention": 2 * layers * width * positions**2,
        "encoder_mlp": 2 * layers * positions * width * (4 * width),
        "cross_projections": 2 * linear,
    }


def predictions(report, path):
    if report["model"] != "whisper":
        raise ValueError("expected a Whisper capture")
    boot = report["samples"][0]
    output = path / f"round-{boot['round']}-{boot['cores']}c" / "guest.bin"
    raw = output.read_bytes()
    if hashlib.sha256(raw).hexdigest() != report["sha256"]["output.bin"]:
        raise ValueError("Whisper output does not match the capture")
    if len(raw) < 16 or raw[:8] != b"NWHOUT01":
        raise ValueError("expected a Whisper token and text output")
    count, size = struct.unpack_from("<II", raw, 8)
    if not 1 <= count <= 224 or 16 + count * 4 + size != len(raw):
        raise ValueError("invalid Whisper prediction count or text length")
    raw[16 + count * 4 :].decode("utf-8")
    for run in report["samples"]:
        stages = run.get("stages", {})
        if stages.get("vocabulary", {}).get("visits") != count:
            raise ValueError("Whisper token count differs from vocabulary visits")
        for name in (*dense_macs(), "decoder", "vocabulary"):
            if stages.get(name, {}).get("elapsed_us", 0) <= 0:
                raise ValueError(f"missing Whisper phase {name}")
    return count


def display(count, sample, baseline, control=None):
    work = dense_macs()
    pairs = sum(work.values())
    phases = sample["stages"]
    elapsed = sum(phases[name]["elapsed_us"] for name in work)
    print(
        f"Whisper tiny, 1,500 audio positions, {pairs:,} nominal dense MACs "
        f"in {elapsed / 1e6:.3f} s of guest time "
        f"({elapsed / sample['elapsed_us']:.1%} of round {sample['round']})"
    )
    print(
        "Phase                  GMAC   Guest ms   MMAC/s"
        + ("    Change ms" if baseline else "")
    )
    for name, macs in work.items():
        wall = phases[name]["elapsed_us"]
        change = ""
        if baseline:
            delta = wall - baseline["stages"][name]["elapsed_us"]
            change = f" {delta / 1000:>12,.2f}"
        print(
            f"{name:<20} {macs / 1e9:>6.3f} {wall / 1000:>10,.2f} "
            f"{macs / wall:>8.2f}{change}"
        )
    print(
        "Phase times include normalization, activation and I/O where applicable. "
        "MACs count matrix products only."
    )
    if control:
        clock, rates = control
        print(
            f"Separate FP32 control at {clock} MHz, {sample['cores']} core(s). "
            "Time for those matrix products at the control rates"
        )
        for kind, rate in rates.items():
            print(f"  {kind:<11} {rate:.3f} MMAC/s -> {pairs / rate / 1e6:.3f} s")
    decode = phases["decoder"]["elapsed_us"] / count / 1000
    select = phases["vocabulary"]["elapsed_us"] / count / 1000
    print(
        f"{count} predictions, including any EOT. Mean per prediction "
        f"{decode:.2f} ms decoder + {select:.2f} ms vocabulary "
        "(includes prompt processing, excludes audio projections)"
    )
