"""Relate a verified Whisper tiny request to its fixed encoder and greedy steps."""

import hashlib
import struct

REPLAY_BYTES = 8 + 384 * 1500 * 4  # NWHAUD01, then all normalized FP32 channels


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


def verify_ffn(report):
    """Identify runs comparing the ordered and optimized FFN on every tile."""
    if report["model"] != "whisper":
        return False
    timings = ("ffn_dense_up", "ffn_up", "ffn_dense_down", "ffn_down")
    enabled = False
    tiles = set()
    for sample in report["samples"]:
        stages = sample.get("stages", {})
        count = stages.get("ffn_up", {}).get("visits", 0)
        tiles.add(count)
        if not any(name in stages for name in (*timings, "ffn_verify")):
            continue
        enabled = True
        if count not in range(4, 4 * 1500 + 1, 4):
            raise ValueError("invalid Whisper FFN tile count")
        # The encoder enters each block once, then returns to it after
        # checking each tile. Check both the entry and the return markers.
        if stages.get("encoder_mlp", {}).get("visits") != count + 4:
            raise ValueError("incomplete Whisper comparison at encoder_mlp")
        for name in (*timings, "ffn_verify"):
            stage = stages.get(name, {})
            expected = count * (2 if name == "ffn_verify" else 1)
            if stage.get("visits") != expected or stage.get("elapsed_us", 0) <= 0:
                raise ValueError(f"incomplete Whisper comparison at {name}")
            if stage.get("read_us") or stage.get("write_us"):
                raise ValueError(f"unexpected Whisper I/O at {name}")
    if enabled and len(tiles) != 1:
        raise ValueError("inconsistent Whisper FFN tile counts across boots")
    return enabled


def verify_audio(report):
    """Check that every boot reloaded all earlier decoder K/V planes."""
    if report["model"] != "whisper":
        return False
    runs = [s.get("stages", {}) for s in report["samples"]]
    if not any("kv_verify" in stages for stages in runs):
        return False
    # Three layers, two files, six heads. PSRAM-backed heads generate no
    # file callbacks. SD holds either 750 raw or 657 packed sectors per head.
    sizes = {
        512 * (657 * packed + 750 * (total - packed))
        for total in (0, 18, 36)
        for packed in range(total + 1)
    }
    for stages in runs:
        check = stages.get("kv_verify", {})
        if (
            check.get("visits") != 36
            or check.get("elapsed_us", 0) <= 0
            or stages.get("cross_projections", {}).get("visits") != 7
            or "ffn_verify" not in stages
        ):
            raise ValueError("incomplete Whisper audio K/V verification")
        if (
            check.get("model_bytes")
            or check.get("write_bytes")
            or check.get("read_bytes") not in sizes
            or check["read_bytes"] != stages["cross_projections"].get("write_bytes")
        ):
            raise ValueError("unexpected Whisper I/O at kv_verify")
    return True


def show_ffn(sample):
    stages = sample["stages"]
    print(
        f"Whisper FFN verification, {stages['ffn_up']['visits']} tiles per boot. "
        "Compared 9,216,000 GELU and 2,304,000 residual FP32 bit patterns."
    )
    if "kv_verify" in stages:
        print(
            "Whisper audio K/V verification, 36 head planes, "
            "3,456,000 reloaded FP32 bit patterns per boot."
        )
    print("Projection           Dense ms    Trial ms    Change")
    saved = 0
    for label, suffix in (("Up and GELU", "up"), ("Down and add", "down")):
        dense = stages[f"ffn_dense_{suffix}"]["elapsed_us"]
        trial = stages[f"ffn_{suffix}"]["elapsed_us"]
        saved += dense - trial
        print(
            f"{label:<20} {dense / 1000:>8,.2f} {trial / 1000:>11,.2f} "
            f"{trial / dense - 1:>+9.2%}"
        )
    print(f"FFN time saved in this boot {saved / 1e6:+.3f} s, excluding comparisons.")


def repeat_plan(tokens):
    """Replay causal proposals using only preceding, confirmed token IDs."""
    # A previous four-token phrase can supply up to three additional
    # queries. The token that disproves a continuation still counts.
    simple, repeated = 1, 0  # The initial prompt always gives one prediction.
    pos = 1
    while pos < len(tokens):
        history = tokens[:pos]
        width = min(4, 224 - pos)
        match = next(
            (
                end
                for end in range(pos + 1 - width, 3, -1)
                if history[end - 4 : end] == history[-4:]
            ),
            None,
        )
        if match is None or width == 1:
            simple += 1
        else:
            repeated += 1
            for proposal in history[match : match + width - 1]:
                if pos + 1 == len(tokens) or proposal != tokens[pos]:
                    break
                pos += 1
        pos += 1
    return simple, repeated


def check_repeats(stages, tokens):
    plain = stages.get("decoder", {}).get("visits")
    if "decoder_repeat" not in stages:
        if "vocabulary_group" in stages or plain != len(tokens) + 1:
            raise ValueError("Whisper decoder needs setup and one visit per prediction")
        return
    normal, batches = repeat_plan(tokens)
    repeat = stages["decoder_repeat"]
    if (
        not batches
        or plain != normal + 1
        or repeat.get("visits") != batches
        or repeat.get("elapsed_us", 0) <= 0
    ):
        raise ValueError("Whisper decoder batches disagree with repeated token spans")
    # A batch can fall back to one scan per prediction on a tight heap.
    if "vocabulary_group" in stages:
        group = stages["vocabulary_group"]
        if (
            not 1 <= group.get("visits", 0) <= batches
            or group.get("elapsed_us", 0) <= 0
        ):
            raise ValueError("unexpected Whisper vocabulary group count or timing")


def predictions(report, path):
    replay = report["model"] == "whisper-replay"
    if not replay and report["model"] != "whisper":
        raise ValueError("expected a Whisper capture")
    if replay and report["bytes"]["input.bin"] != REPLAY_BYTES:
        raise ValueError("expected 1,500 normalized audio positions for Whisper replay")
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
    tokens = struct.unpack_from(f"<{count}I", raw, 16)
    for run in report["samples"]:
        stages = run.get("stages", {})
        if stages.get("vocabulary", {}).get("visits") != count:
            raise ValueError("Whisper token count differs from vocabulary visits")
        check_repeats(stages, tokens)
        if replay:
            load = stages.get("load_audio", {})
            if (
                load.get("visits") != 1
                or run.get("input_read") != REPLAY_BYTES
                or load.get("read_bytes", REPLAY_BYTES) != REPLAY_BYTES
                or any(k == "frontend" or k.startswith("encoder") for k in stages)
            ):
                raise ValueError("inconsistent Whisper replay stages or input reads")
        elif "load_audio" in stages:
            raise ValueError("Whisper replay cannot count as PCM inference")
        work = ("load_audio", "cross_projections") if replay else dense_macs()
        for name in (*work, "decoder", "vocabulary"):
            if stages.get(name, {}).get("elapsed_us", 0) <= 0:
                raise ValueError(f"missing Whisper phase {name}")
    return count


def breakdown(count, sample):
    """Split one complete boot into disjoint intervals. Keep totals in µs."""
    stages = sample["stages"]
    if "ffn_verify" in stages:
        return {
            "verified_tiles": stages["ffn_up"]["visits"],
            "verified_planes": stages.get("kv_verify", {}).get("visits", 0),
            "ffn_us": {
                name: stages[f"ffn_{name}"]["elapsed_us"]
                for name in ("dense_up", "up", "dense_down", "down")
            },
        }
    replay = "load_audio" in stages
    audio = (
        ("load_audio", "cross_projections")
        if replay
        else ("frontend", "encoder", *dense_macs())
    )
    audio_us = sum(stages.get(name, {}).get("elapsed_us", 0) for name in audio)
    steps = {}
    for name, extra in (
        ("decoder", "decoder_repeat"),
        ("vocabulary", "vocabulary_group"),
    ):
        supplement = stages.get(extra, {})
        p = stages[name]
        if supplement:
            p = {k: value + supplement.get(k, 0) for k, value in p.items()}
        step = {"elapsed_us": p["elapsed_us"]}
        if "model_bytes" in p:
            step.update(
                model_bytes=p["model_bytes"],
                other_bytes=p["read_bytes"] - p["model_bytes"],
                model_us=p["model_us"],
                other_us=p["read_us"] - p["model_us"],
                write_bytes=p["write_bytes"],
            )
        steps[name] = step
    remaining = (
        sample["elapsed_us"] - audio_us - sum(p["elapsed_us"] for p in steps.values())
    )
    if remaining < 0:
        raise ValueError("Whisper phase times exceed the inference interval")
    return {
        "predictions": count,
        "passes": stages["decoder"]["visits"]
        - 1
        + stages.get("decoder_repeat", {}).get("visits", 0),
        "batches": stages.get("decoder_repeat", {}).get("visits", 0),
        "shared": stages.get("vocabulary_group", {}).get("visits", 0),
        "replay": replay,
        "audio_us": audio_us,
        **steps,
        "other_us": remaining,
    }


def display(count, sample, baseline, control=None):
    if "ffn_verify" in sample["stages"]:
        show_ffn(sample)
        return
    work = dense_macs()
    phases = sample["stages"]
    if "load_audio" in phases:
        work = {"cross_projections": work["cross_projections"]}
        print(
            "Whisper decoder replay from normalized audio. Excludes PCM frontend and encoder. "
            f"Loading the saved features took {phases['load_audio']['elapsed_us'] / 1e6:.3f} s."
        )
    pairs = sum(work.values())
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
        "Dense MACs include skipped products and exclude non-matrix operations."
    )
    if control:
        clock, rates = control
        print(
            f"Separate FP32 control at {clock} MHz, {sample['cores']} core(s). "
            "Time for those matrix products at the control rates"
        )
        for kind, rate in rates.items():
            print(f"  {kind:<11} {rate:.3f} MMAC/s -> {pairs / rate / 1e6:.3f} s")
    costs = breakdown(count, sample)
    if costs["batches"]:
        passes = costs["passes"]
        print(
            f"{passes} decoder passes for {count} predictions, including {costs['batches']} "
            f"repeated-phrase batches and {costs['shared']} shared vocabulary scans. "
            f"{count - passes} proposed inputs matched the preceding greedy prediction."
        )
    decode = costs["decoder"]["elapsed_us"] / count / 1000
    select = costs["vocabulary"]["elapsed_us"] / count / 1000
    print(
        f"{count} predictions, including any EOT. Mean per prediction "
        f"{decode:.2f} ms decoder + {select:.2f} ms vocabulary "
        "(includes prompt processing, excludes audio projections)"
    )
    if all("model_bytes" in costs[name] for name in ("decoder", "vocabulary")):
        print(
            "File callbacks within those times, per prediction (may overlap computation)"
        )
        print(
            "Phase           Model B   Model ms   Other read B   Other read ms    Write B"
        )
        for name in ("decoder", "vocabulary"):
            p = costs[name]
            print(
                f"{name:<12} {p['model_bytes'] / count:>10,.0f} "
                f"{p['model_us'] / count / 1000:>10,.2f} "
                f"{p['other_bytes'] / count:>14,.0f} "
                f"{p['other_us'] / count / 1000:>15,.2f} "
                f"{p['write_bytes'] / count:>10,.0f}"
            )
