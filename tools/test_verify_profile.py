"""Run with python3 -m unittest discover -s tools."""

import copy
import csv
import io
import json
import struct
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

from inference_profile import (
    check_matches,
    choose,
    comparable,
    compare,
    compare_catalog,
    compare_inputs,
    convolution_macs,
    describe,
    durations,
    failed_replay,
    group_deltas,
    groups,
    load,
    mac_rate,
    module_rows,
    operator_csv,
    ordered_boundaries,
    parse_uart,
    priorities,
    profile,
    rank,
    reference_diagnostic,
    reference_ranges,
    reference_us,
    staged,
    trace,
    validate,
)
from prepare_profile_audio import (
    check_saved,
    parse_capture,
    parse_pipeline,
    parse_windows,
)
from profile_pack import convolution_digest, lookup_digest
from profile_report import export_html, model_summary
from verify_espdl_catalog import CATALOG
from verify_profile import (
    CHECKPOINT,
    capture,
    catalog_rows,
    check_budget,
    export_selection,
    interrupted_pair,
    pattern_bytes,
    reuse,
    run_engine,
    sha,
    verify_host,
)
from verify_profile import (
    prepare as prepare_profile,
)


def uart():
    lines = [
        (
            "profile v=2 engine=nomi chip=esp32s3 rev=0 cpu_mhz=160 psram_mhz=40 psram_bytes=8388608 "
            "idf=v5.5.2 flash=dio/80m tick_hz=100 opt=perf"
        ),
        f"payload model={'a' * 64} input={'b' * 64} arena=512 mode=resident",
    ]
    for cores, time in ((1, 200), (2, 120)):
        for kind, times in (
            ("warmup", [9999]),
            ("clean", [time, time + 1, time - 5]),
            ("ops", [time + 30, time + 10, time + 20]),
        ):
            for i, t in enumerate(times):
                trial = 0 if kind == "warmup" else i + 1
                lines.append(
                    f"sample cores={cores} trial={trial} kind={kind} us={t} input_us=10 "
                    f"jobs={cores - 1} stack={1024 * (cores - 1)} bytes=4 hash={'c' * 64}"
                )
                if kind == "ops":
                    lines.extend([f"op=0 us={t - 20}", "op=1 us=15"])
        for i in range(2):
            lines.append(f"probe cores={cores} op={i} bytes=4 hash={'d' * 64}")
    lines.append("profile done")
    return "\n".join(f"I (42) nomi: {line}" for line in lines)


def fixture():
    engine = parse_uart(uart())
    engine["firmware_sha256"] = "1" * 64
    return {
        "format": "nomi-profile-v2",
        "model": "model.espdl",
        "input": "fixed",
        "plan": "full",
        "cores": [1, 2],
        "chip": "s3",
        "rounds": 3,
        "checks": ["host"],
        "nomi": engine,
        "pack_sha256": "a" * 64,
        "input_sha256": "b" * 64,
        "output_sha256": "c" * 64,
        "model_sha256": "e" * 64,
        "emulator_sha256": "f" * 64,
        "host_sha256": "0" * 64,
        "output_bytes": 4,
        "op_sha256": ["d" * 64, "d" * 64],
        "emulator": "1.5.0",
        "graph": {
            "format": "nomi-quant-v1",
            "arena_bytes": 512,
            "file_bytes": 80,
            "input_bytes": 4,
            "input_element_bytes": 1,
            "streams_input": False,
            "rounding": "HalfUp",
            "outputs": [{"bytes": 4, "element_bytes": 1, "exponent": 0}],
            "ops": [
                {"Conv": {"hwc": [1, 1, 4], "groups": 4, "kernel": [3, 3], "dst": {"start": 12, "len": 4}}},
                {"Wide": {"Lookup": {"dst": {"start": 16, "len": 4}}}},
            ],
        },
    }


def reference_uart():
    return (
        uart()
        .replace("engine=nomi", "engine=espdl")
        .replace("a" * 64, "e" * 64)
        .replace(
            "arena=512 mode=resident",
            "arena=0 mode=resident\nI (42) nomi: module=0 type=Conv\nI (42) nomi: module=1 type=Mul",
        )
        .replace("jobs=1 stack=1024", "jobs=0 stack=0")
        .replace("op=1 bytes=4 hash=" + "d" * 64, "op=1 bytes=4 hash=" + "8" * 64)
    )


def paired_fixture():
    r = fixture()
    r["espdl"] = parse_uart(reference_uart())
    r["espdl"]["firmware_sha256"] = "9" * 64
    r["checks"].append("ESP-DL flash")
    return validate(r)


def sequence_fixture():
    result = paired_fixture()
    result["graph"]["stateful"] = True
    result["graph"]["ops"][0] = {"Wide": {"StreamingCache": {"dst": {"start": 12, "len": 4}}}}
    result["espdl"]["modules"][0] = "StreamingCache"
    result["steps"] = [
        {"output_sha256": c * 64, "op_sha256": [d * 64, "d" * 64]} for c, d in (("c", "d"), ("3", "4"))
    ]
    for name in ("nomi", "espdl"):
        engine = result[name]
        engine["samples"] = [
            {**row, "trial": row["trial"] * 2 + j, "output_sha256": step["output_sha256"]}
            for row in engine["samples"]
            for j, step in enumerate(result["steps"])
        ]
        for rows in engine["probes"].values():
            rows.extend([{**rows[0], "sha256": "4" * 64}, rows[1].copy()])
    return result


class SequenceTests(unittest.TestCase):
    def test_preparation_is_explicit_and_bounded(self):
        from profile_sequence import payback

        record = "I (42) nomi: prepared bytes=1904 setup_us=184 memory=psram"
        lines = uart().splitlines()
        lines.insert(2, record)
        raw = "\n".join(lines)
        engine = parse_uart(raw, prepared=True)
        self.assertEqual(engine["prepared"], {"bytes": 1904, "setup_us": 184, "memory": "psram"})
        self.assertEqual(payback(293, 214, 184), 3)
        self.assertEqual(payback(293, 201, 184), 2)
        self.assertIsNone(payback(293, 293, 184))
        self.assertIsNone(payback(293, 295, 184))
        with self.assertRaises(ValueError):
            parse_uart(raw)
        for invalid in (
            uart(),
            raw.replace(record, record + "\n" + record),
            raw.replace("=184 ", "=0 "),
            raw.replace("=1904 ", "=8388608 "),
            raw.replace("memory=psram", "memory=internal"),
            raw.replace("engine=nomi", "engine=espdl"),
        ):
            with self.assertRaises(ValueError):
                parse_uart(invalid, prepared=True)

    def test_verify_every_step_and_diagnose_missing_history(self):
        from profile_sequence import summaries

        result = sequence_fixture()
        rows = summaries(result)
        self.assertEqual(len(rows["steps.csv"].splitlines()), 5)
        self.assertEqual(len(rows["operators.csv"].splitlines()), 17)
        for probes in result["espdl"]["probes"].values():
            probes[2]["sha256"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "step 1.*history"):
            summaries(result)

    def test_invalid_sequence_is_not_a_speed_measurement(self):
        from profile_sequence import summaries

        for engine in ("nomi", "espdl"):
            for mutate in (
                lambda data: data["samples"].pop(),
                lambda data: data["samples"][0].update(trial=1),
                lambda data: data["samples"][3].update(output_sha256="0" * 64),
                lambda data: data["probes"]["2"].pop(),
                lambda data: data.update(watchdogs=1),
                lambda data: data["target"].update(cpu_mhz=80),
            ):
                result = sequence_fixture()
                mutate(result[engine])
                with self.assertRaises(ValueError):
                    summaries(result)

    def test_parallel_caches_must_keep_the_same_history_between_steps(self):
        from profile_sequence import summaries

        result = sequence_fixture()
        result["espdl"]["modules"][1] = "StreamingCache"
        result["graph"]["ops"][1] = {"Wide": {"StreamingCache": {"dst": {"start": 16, "len": 4}}}}
        result["steps"][0]["op_sha256"][1] = "8" * 64
        result["steps"][1]["op_sha256"][1] = "8" * 64
        for rows in result["nomi"]["probes"].values():
            rows[1]["sha256"] = rows[3]["sha256"] = "8" * 64
        for rows in result["espdl"]["probes"].values():
            rows[0], rows[1] = rows[1], rows[0]
            rows[2], rows[3] = rows[3], rows[2]
        summaries(result)
        for rows in result["espdl"]["probes"].values():
            rows[2], rows[3] = rows[3], rows[2]
        with self.assertRaisesRegex(ValueError, "step 1.*history"):
            summaries(result)


class FailedReplayTests(unittest.TestCase):
    def test_logged_kernel_error_invalidates_even_matching_final_output(self):
        error = "E (416) Conv: Negative mac_shift (-1) is not supported on PIE v1."
        for name, log in [("nomi", uart()), ("espdl", reference_uart())]:
            with self.subTest(engine=name):
                report = paired_fixture()
                entry = error if name == "nomi" else f"\x1b[0;31m{error}\x1b[0m"
                report[name].update(parse_uart(log.replace("I (42) nomi: profile done", f"{entry}\nI (42) nomi: profile done")))
                with self.assertRaisesRegex(ValueError, f"{name} firmware error: Conv: Negative mac_shift"):
                    validate(report)

    def setUp(self):
        self.report = fixture()
        self.report["graph"]["ops"][1] = {"Tensor": {"Bilinear": {"dst": {"start": 16, "len": 4}}}}
        self.log = "\n".join([
            *uart().splitlines()[:2],
            "I (45) nomi: diagnostic replay cores=2 initial_error=-2",
            f"I (46) nomi: probe cores=2 op=0 bytes=4 hash={'d' * 64}",
            "E (47) nomi: inference failed (-2), replay=-2 completed=1/2",
        ])

    def test_stops_at_first_unobserved_operator(self):
        detail = failed_replay(self.report, self.log)
        self.assertIn("matched 1/2", detail)
        self.assertIn("#1 Tensor.Bilinear", detail)
        self.assertIn("CONFIG_NOMI_ESPDL_TRANSFORMER", detail)
        self.assertEqual(failed_replay(self.report, uart()), "")
        with self.assertRaisesRegex(ValueError, "completion"):
            parse_uart(self.log)

    def test_rejects_corrupt_prefix_or_mismatched_workload(self):
        for old, new in [
            ("op=0", "op=1"),
            ("bytes=4", "bytes=6"),
            ("a" * 64, "c" * 64),
            ("b" * 64, "c" * 64),
            ("completed=1", "completed=0"),
            ("replay=-2", "replay=0"),
        ]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                failed_replay(self.report, self.log.replace(old, new))
        with self.assertRaisesRegex(ValueError, "first divergent operator #0"):
            failed_replay(self.report, self.log.replace("d" * 64, "e" * 64))

    def test_clean_error_cannot_be_cleared_by_a_matching_retry(self):
        finish = f"I (46) nomi: probe cores=2 op=1 bytes=4 hash={'d' * 64}\n"
        log = self.log.replace("E (47)", finish + "E (47)").replace("replay=-2 completed=1", "replay=0 completed=2")
        self.assertIn("remains invalid", failed_replay(self.report, log))
        with self.assertRaises(ValueError):
            parse_uart(log)


class ProfileTests(unittest.TestCase):
    def test_compiler_budget_requires_matching_host_output_and_size(self):
        r = fixture()
        r["plan"] = "budget"
        r["compile_arena_bytes"] = 512
        with self.assertRaisesRegex(ValueError, "full host"):
            validate(r)
        r["checks"].append("full host")
        r["full_host"] = {
            "pack_sha256": "f" * 64, "arena_bytes": 800, "output_sha256": r["output_sha256"], "ops": 1,
        }
        validate(r)
        for limit in (None, 511, 1 << 32, 1.0):
            with self.assertRaisesRegex(ValueError, "arena limit"):
                validate({**r, "compile_arena_bytes": limit})
        other = {**r, "compile_arena_bytes": 600}
        with self.assertRaisesRegex(ValueError, "compiler budget"):
            comparable(r, other)
        r["full_host"]["output_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "full host"):
            validate(r)

    def test_cooperative_delays_stay_in_frame_and_out_of_kernels(self):
        lines = []
        for line in uart().splitlines():
            lines.append(line)
            if "payload model=" in line:
                lines.append("I (42) nomi: cooperative interval_us=500000")
            if "nomi: op=" in line:
                lines[-1] += " delay_us=3000" if "op=0 us=210" in line else " delay_us=0"
            if "nomi: sample " in line:
                if "cores=1 trial=1 kind=ops" in line:
                    lines[-1] = line.replace(" us=230 ", " us=503230 ")
                    lines.append("I (42) nomi: delays count=1 us=3000")
                else:
                    if "cores=1 trial=3 kind=ops" in line:
                        lines[-1] = line.replace(" us=220 ", " us=600000 ")
                    lines.append("I (42) nomi: delays count=0 us=0")
        raw = "\n".join(lines)
        r = fixture()
        r["nomi"].update(parse_uart(raw))
        validate(r)
        frame = r["nomi"]["samples"][4]
        self.assertEqual(frame["us"], 503230)
        self.assertEqual(frame["delay_us"], 3000)
        self.assertEqual(frame["ops_us"], [210, 15])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            trace(r, 1, path)
            events = json.loads(path.read_text())["traceEvents"]
            self.assertEqual((events[2]["name"], events[2]["dur"], events[3]["ts"]), ("vTaskDelay", 3000, 3210))
        with self.assertRaisesRegex(ValueError, "incomparable"):
            comparable(fixture(), r, allow_plan_change=True)
        for invalid in (
            raw.replace("delays count=1", "delays count=2"),
            raw.replace("delays count=1", "delays count=0"),
            raw.replace("delay_us=3000", "delay_us=2999"),
            raw.replace("op=0 us=210", "op=0 us=502210"),
            raw.replace("I (42) nomi: delays count=1 us=3000\n", ""),
            raw.replace("I (42) nomi: cooperative interval_us=500000\n", ""),
        ):
            with self.assertRaises(ValueError):
                r["nomi"].update(parse_uart(invalid))
                validate(r)

    def test_packed_replay_uses_the_supplied_bytes_without_conversion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = Namespace(
                packed=True, model=root / "export.q8", host=root / "host", chip="s3", plan="full",
                reference_image=None, expected=None, input=None, pattern="edges", op=None,
                check_ops=True, esp_emu="esp-emu", rounds=3, cores="both",
            )
            args.model.write_bytes(bytes(range(80)))
            args.host.write_bytes(b"host")
            graph = fixture()["graph"]

            def probes(command, ops):
                self.assertEqual(command[:2], [args.host, "run-quant"])
                self.assertEqual(ops, graph["ops"])
                self.assertEqual(command[2].read_bytes(), args.model.read_bytes())
                command[-1].write_bytes(bytes(4))
                return ["d" * 64] * len(ops)

            with (
                patch("verify_profile.execute", side_effect=[json.dumps(graph), "esp-emu 1.5.0"]),
                patch("verify_profile.shutil.which", return_value=str(args.host)),
                patch("verify_profile.host_probes", side_effect=probes),
                patch("verify_profile.compile_pack", side_effect=AssertionError("unexpected compilation")),
            ):
                report, pack, values = prepare_profile(args, root)
            self.assertNotEqual(pack, args.model)
            self.assertEqual(report["pack_sha256"], sha(args.model.read_bytes()))
            self.assertEqual(report["model_sha256"], report["pack_sha256"])
            self.assertEqual(values, pattern_bytes("edges", 4, 1))
            self.assertEqual(report["checks"], ["host"])
            self.assertNotIn("placement", report)
            self.assertEqual(report["op_sha256"], ["d" * 64] * 2)

            for changes, message in (
                ({"reference_image": "espdl.bin"}, "--reference-image"),
                ({"plan": "stream"}, "input mode"),
                ({"chip": "p4"}, "rounding"),
            ):
                with (
                    self.subTest(changes),
                    patch("verify_profile.execute", return_value=json.dumps(graph)),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    prepare_profile(Namespace(**(vars(args) | changes)), root)

    def test_layout_changes_do_not_count_as_removed_computation(self):
        a = fixture()
        b = copy.deepcopy(a)
        b["pack_sha256"] = "8" * 64
        attrs = {"wide": False, "width": 64, "heads": 3, "dst": {"start": 0, "len": 3 * 64 * 65}}
        a["graph"]["ops"][0] = {"Attention": attrs}
        b["graph"]["ops"][0] = {"BlockedKeyValueAttention": attrs}
        a["graph"]["ops"][1] = {"Transformer": {"Rotary": {}}}
        b["graph"]["ops"][1] = {"Transformer": {"RotaryKeys": {}}}
        self.assertEqual(dict(group_deltas(a, b, 2)), {"Attention INT8": 0, "Transformer.Rotary": 0})
        self.assertIn("BlockedKeyValueAttention INT8", groups(b, 2))
        # A zero tile has the same logical workload even if the backend skips it.
        for op in ("Attention", "BlockedAttention", "BlockedKeyValueAttention"):
            macs, rate = mac_rate(a, op, attrs, 15)
            self.assertEqual(macs, 2 * 3 * 65 * 65 * 64)
            self.assertEqual(rate, macs / (15 * a["nomi"]["target"]["cpu_mhz"]))
        b["graph"]["ops"][0] = {"Attention": {**attrs, "wide": True}}
        deltas = dict(group_deltas(a, b, 2))
        self.assertEqual((deltas["Attention INT8"], deltas["Attention INT16"]), (-120, 120))
        with self.assertRaisesRegex(ValueError, "partial attention"):
            mac_rate(a, "Attention", {**attrs, "dst": {"len": 65}}, 1)
        a["graph"]["ops"][0] = {"Conv": {"kernel": [1, 1]}}
        b["graph"]["ops"][0] = {"AlignedConv": {"kernel": [1, 1]}}
        a["graph"]["ops"][1] = {"Wide": {"Conv": {"kernel": [1, 1], "weight8": True}}}
        b["graph"]["ops"][1] = {"Wide": {"PackedConvW8": {"kernel": [1, 1]}}}
        self.assertEqual(dict(group_deltas(a, b, 2)), {"Conv 1x1": 0, "Wide.Conv W8A16 1x1": 0})

    def test_isolated_conv_padding_requires_identical_live_constants(self):
        def make(padded):
            # Two complete taps of 16+4 filters. Offset both biases and
            # shifts so the test also covers repacking a preceding layer.
            weights = bytes(range(40))
            if padded:
                weights = weights[:32].ljust(256, b"\0") + weights[32:36].ljust(16, b"\0") + weights[36:].ljust(240, b"\0")
            offset = 16 if padded else 0
            bank = bytes(offset) + weights + bytes(range(100))
            pack = struct.pack("<8s16xIIII", b"NOMIQ801", 1, 4, len(bank), 2).ljust(64, b"\0") + bank
            op = {
                "hwc": [1, 2, 2], "kernel": [1, 1], "pad": [0, 0], "stride": [1, 1], "groups": 1, "lut": None,
                "src": {"start": 0, "len": 4}, "dst": {"start": 16, "len": 40},
                "weights": {"start": offset, "len": len(weights)},
                "bias": {"start": offset + len(weights), "len": 80},
                "shifts": {"start": offset + len(weights) + 80, "len": 20},
            }
            graph_op = {"AlignedConv" if padded else "Conv": op}
            report = fixture()
            report["pack_sha256"] = ("1" if padded else "2") * 64
            report["graph"]["ops"] = [graph_op]
            report["isolated"] = {
                "index": 38, "source_pack_sha256": report["pack_sha256"], "source_input_sha256": "9" * 64,
                "conv_sha256": convolution_digest(graph_op, pack),
            }
            return report, pack

        left, _ = make(False)
        right, pack = make(True)
        with self.assertRaisesRegex(ValueError, "scope"):
            comparable(left, right)
        self.assertFalse(comparable(left, right, True))
        old = copy.deepcopy(left)
        del old["isolated"]["conv_sha256"]
        self.assertTrue(comparable(old, left))
        with self.assertRaisesRegex(ValueError, "scope"):
            comparable(old, right, True)
        with patch.dict(right["graph"], rounding="HalfEven"), self.assertRaisesRegex(ValueError, "scope"):
            comparable(left, right, True)
        op = right["graph"]["ops"][0]
        for location in (80, 80 + 256 + 16, -100, -1):
            changed = bytearray(pack)
            changed[location] ^= 1
            key = convolution_digest(op, changed)
            with patch.dict(right["isolated"], conv_sha256=key), self.assertRaisesRegex(ValueError, "scope"):
                comparable(left, right, True)
        for location in (80 + 32, 80 + 256 + 4):
            changed = bytearray(pack)
            changed[location] = 1
            with self.assertRaisesRegex(ValueError, "padding"):
                convolution_digest(op, changed)
        with self.assertRaisesRegex(ValueError, "parameter bank"):
            convolution_digest(op, pack[:-1])

    def test_lookup_layout_comparison_covers_inactive_indices_and_fused_constants(self):
        def capture(name, interleaved):
            table = bytes(range(256))
            if interleaved:
                bank = bytearray(1024)
                bank[2::4] = table[128:] + table[:128]
                span = {"start": 2, "len": 1021}
            else:
                bank = bytearray(table)
                span = {"start": 0, "len": 256}
            attrs = {"src": {"start": 0, "len": 16}, "dst": {"start": 32, "len": 16}}
            if name == "Lut":
                attrs["table"] = span
            else:
                attrs.update(lut=span, hwc=[1, 1, 16], kernel=[1, 1], groups=1)
                for key, size in (("weights", 256), ("bias", 68), ("shifts", 16)):
                    attrs[key] = {"start": len(bank), "len": size}
                    bank.extend(bytes(size))
            pack = struct.pack("<8s16xIII", b"NOMIQ801", 1, 1, len(bank)).ljust(64, b"\0") + bank
            op = {name: attrs}
            r = fixture()
            r["graph"]["ops"] = [op]
            r["pack_sha256"] = sha(pack)
            r["isolated"] = {
                "index": 1, "source_input_sha256": "b" * 64, "source_pack_sha256": r["pack_sha256"],
                "lookup_sha256": lookup_digest(op, pack),
            }
            return r, pack

        for name in ("Lut", "Conv", "AlignedConv", "JoinedPointwise"):
            old, _ = capture(name, False)
            new, pack = capture(name, True)
            self.assertFalse(comparable(old, new, allow_plan_change=True))
            op = new["graph"]["ops"][0]
            scope = new["isolated"]
            original = scope["lookup_sha256"]
            conflict = copy.deepcopy(new)
            conflict["isolated"]["lookup_sha256"] = "f" * 64
            with self.assertRaisesRegex(ValueError, "conflicting lookup digests"):
                comparable(new, conflict, allow_plan_change=True)
            del conflict["isolated"]["lookup_sha256"]
            self.assertTrue(comparable(new, conflict))
            # An unused column is outside this operation. Every selected
            # index and every fused parameter must still be identical.
            other = bytearray(pack)
            other[64 + 1] ^= 1
            self.assertEqual(lookup_digest(op, other), original)
            for index in [64 + 2, 64 + 1022] + ([] if name == "Lut" else [64 + 1024, -17, -1]):
                changed = bytearray(pack)
                changed[index] ^= 1
                scope["lookup_sha256"] = lookup_digest(op, changed)
                with self.assertRaisesRegex(ValueError, "incomparable operator scope"):
                    comparable(old, new, allow_plan_change=True)
            scope.pop("lookup_sha256")
            with self.assertRaisesRegex(ValueError, "incomparable operator scope"):
                comparable(old, new, allow_plan_change=True)
            scope["lookup_sha256"] = original
            op[name]["dst"]["start"] += 1
            with self.assertRaisesRegex(ValueError, "incomparable operator scope"):
                comparable(old, new, allow_plan_change=True)

    def test_isolated_s3_convolution_hashes_complete_bias_records(self):
        for kernel in ([1, 1], [3, 3]):
            size = kernel[0] * kernel[1] * 16 * 32
            bank = bytes(size) + bytes(range(136)) + bytes(32)
            pack = struct.pack("<8s16xIII", b"NOMIQ801", 1, 4, len(bank)).ljust(64, b"\0") + bank
            attrs = {
                "hwc": [6, 6, 16], "kernel": kernel, "groups": 1, "lut": None,
                "weights": {"start": 0, "len": size},
                "bias": {"start": size, "len": 136},
                "shifts": {"start": size + 136, "len": 32},
            }
            op = {"Conv": attrs}
            key = convolution_digest(op, pack, "HalfUp")
            # Includes the first limit word, the next bias and the final limit word.
            for offset in [64, 68, 135]:
                changed = bytearray(pack)
                changed[64 + size + offset] ^= 1
                self.assertNotEqual(key, convolution_digest(op, changed, "HalfUp"))
            with self.assertRaisesRegex(ValueError, "bias span"):
                convolution_digest(op, pack, "HalfEven")
            with self.assertRaisesRegex(ValueError, "bias span"):
                convolution_digest({"AlignedConv": attrs}, pack, "HalfUp")
            with patch.dict(attrs["bias"], len=132), self.assertRaisesRegex(ValueError, "bias span"):
                convolution_digest(op, pack, "HalfUp")

    def test_measured_arena_must_fit_the_compiler_report(self):
        r = fixture()
        r["placement"] = {
            "unit": "i8",
            "capacity": 512,
            "peak_live": 32,
            "bindings": [
                {
                    "name": "x",
                    "owner": 0,
                    "first": 0,
                    "last": 1,
                    "start": 0,
                    "length": 4,
                    "offset": 0,
                    "reserved": 16,
                },
                {
                    "name": "out",
                    "owner": 1,
                    "first": 1,
                    "last": 2,
                    "start": 16,
                    "length": 4,
                    "offset": 0,
                    "reserved": 16,
                },
            ],
        }
        memory = model_summary(validate(r), 2)["memory"]
        self.assertEqual((memory["step"], memory["peak"], memory["bindings"]), (1, 32, 2))
        self.assertEqual(memory["live"][0], ["#0 x", 0, 1, 0, 16])
        for changes in ({"capacity": 511}, {"unit": "f32", "capacity": 128}, {"peak_live": 16}):
            with self.assertRaises(ValueError):
                validate({**r, "placement": {**r["placement"], **changes}})
        r["placement"]["bindings"][1]["start"] = 8
        with self.assertRaisesRegex(ValueError, "overlaps"):
            validate(r)

    def test_audio_front_end_checks_full_uart_and_both_identities(self):
        raw = bytes(range(128)) * 375
        lines = ["model " + "a" * 64, "wav " + "b" * 64]
        lines += [f"prep {i} {200 + i} {len(raw)} {sha(raw)}" for i in range(4)]
        lines += [f"raw {i} {raw[i : i + 128].hex()}" for i in range(0, len(raw), 128)]
        lines += ["embedding " + "f" * 64, "I (7) nomi: audio done"]

        def read(rows):
            return parse_capture("\n".join(rows), 3, "a" * 64, "b" * 64)

        self.assertEqual(read(lines), (raw, "f" * 64, [201, 202, 203]))
        for bad in (
            lines[1:],
            [lines[0], *lines[2:]],
            lines[:-1],
            lines + ["task_wdt:"],
            lines[:7] + lines[8:],
            lines[:7] + lines[6:],
            lines[:2] + [lines[2][:-1] + "xx"] + lines[3:],
            lines[:6] + [lines[6].replace("0001", "ff01")] + lines[7:],
        ):
            with self.assertRaises(ValueError):
                read(bad)

    def test_recheck_audio_rejects_changed_data_or_measurements_without_replacing_them(self):
        info = {"firmware_sha256": sha(b"firmware"), "pipeline": {"worker_jobs": 1, "nomi": [{"total_us": 123}]}}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            record = folder / "audio.json"
            (folder / "input.i16").write_bytes(b"input")
            record.write_text(json.dumps(info))
            check_saved(folder, b"input", info)
            with self.assertRaisesRegex(ValueError, "input.i16"):
                check_saved(folder, b"other", info)
            with self.assertRaisesRegex(ValueError, "audio.json"):
                check_saved(folder, b"input", {**info, "firmware_sha256": sha(b"other")})
            for field, value in (("worker_jobs", True), ("nomi", [{"total_us": 122}])):
                changed = copy.deepcopy(info)
                changed["pipeline"][field] = value
                record.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, "audio.json"):
                    check_saved(folder, b"input", info)
                self.assertEqual(record.read_text(), json.dumps(changed))

    def test_speaker_pipeline_checks_features_and_every_embedding_before_timing(self):
        pack, features, embedding = (sha(s) for s in (b"pack", b"input", b"output"))

        def trials(name):
            return [f"pipeline {name} {i} {10 + i} {20 + 2 * i} {embedding}" for i in range(4)]

        lines = trials("espdl") + [f"pack {pack} 2048", f"features {features}"] + trials("nomi")
        text = "\n".join(lines + ["worker 3 1024", "I (7) nomi: audio done"])
        result = parse_pipeline(text, pack, features, embedding)
        self.assertEqual(result["worker_free_bytes"], 1024)
        self.assertEqual(result["arena_bytes"], 2048)
        for name in ("espdl", "nomi"):
            self.assertEqual([s["total_us"] for s in result[name]], [22, 24, 26])
            self.assertEqual(result[name][1]["inference_us"], 12)
        for bad in (
            text.replace(pack, features),
            text.replace(features, embedding),
            text.replace(embedding, features, 1),
            text.replace(lines[-1], lines[-1].replace(embedding, pack)),
            text.replace(lines[1], lines[2]),
            text.replace(lines[3], ""),
            text.replace("11 22", "11 10"),
            text.replace("worker 3", "worker 0"),
            text.replace("worker 3 1024", "worker 3 0"),
            text + "\ntask_wdt:",
            text + "\n" + lines[-1],
            text.replace("audio done", "incomplete"),
        ):
            with self.assertRaises(ValueError):
                parse_pipeline(bad, pack, features, embedding)

    def test_speaker_windows_pin_pcm_and_check_cold_and_later_frames(self):
        pcm = bytes(range(251)) * 766
        rows = ["window cache 96000 656"]
        for hop in (160, 1600, 16000):
            for step in range(4):
                start = hop * step * 2
                checksum = sha(pcm[start:start + 96000])
                rows.append(f"window espdl {hop} {step} 20 40 10 30 {checksum} {sha(b'f')} {sha(b'e')}")
        text = "\n".join(rows)
        result = parse_windows(text, pcm, 3)
        self.assertEqual(len(result["samples"]), 12)
        self.assertEqual(result["samples"][0]["trial"], 0)
        self.assertEqual(result["samples"][-1]["stream"]["inference_us"], 20)
        self.assertEqual(result["samples"][-1]["full"]["total_us"], 40)
        for bad in (
            text.replace("96000 656", "192000 656"),
            text.replace("96000 656", "96000 0"),
            text.replace("espdl 1600 1", "espdl 1600 0"),
            text.replace(rows[-1], rows[1]),
            text.replace(rows[2], ""),
            text + "\n" + rows[1],
            text.replace(sha(b"f"), sha(b"changed"), 1),
            text.replace(sha(b"e"), sha(b"changed"), 1),
            text.replace("20 40 10 30", "20 20 10 30"),
            text.replace("20 40 10 30", "20 40 10 9"),
            text.replace(checksum, sha(b"other PCM")),
        ):
            with self.assertRaises(ValueError):
                parse_windows(bad, pcm, 3)
        with self.assertRaises(ValueError):
            parse_windows(text, pcm[:191999], 3)

    def test_speaker_output_pin_matches_the_input_hash_not_the_filename(self):
        row = json.loads((CATALOG.parent / "speaker_profiles.json").read_text())[0]
        args = Namespace(input="different.i16", chip="p4", expected=None)
        r = {**row, "graph": {"input_element_bytes": 2}}
        with self.assertRaisesRegex(ValueError, "speaker embedding"):
            verify_host(args, r, bytes(512))
        r["input_sha256"] = "a" * 64
        self.assertEqual(verify_host(args, r, bytes(512)), ["host"])

    def test_required_boundaries_fail_even_when_the_embedding_is_equal(self):
        r = paired_fixture()
        r["required_matches"] = [[0, 0], [1, 0]]
        validate(r)
        for pair, error in (
            ([0, 1], "Nomi #0 .* differs from ESP-DL #1 Mul"),
            ([0, 2], "outside"),
            ([-1, 0], "nonnegative"),
            ([False, 0], "nonnegative"),
        ):
            r["required_matches"] = [pair]
            with self.assertRaisesRegex(ValueError, error):
                validate(r)
        with self.assertRaisesRegex(ValueError, "reference-ops"):
            check_matches(fixture(), [[0, 0]])

    def test_reference_matches_require_unique_size_and_digest_in_both_engines(self):
        r = paired_fixture()
        a, b = module_rows(r, 2)
        self.assertEqual((a["match"], a["candidates"], b["match"]), ("ambiguous", "0 1", "unmatched"))
        self.assertIsNone(a["nomi_minus_espdl_us"])
        self.assertIsNone(b["nomi_op"])
        r["op_sha256"][0] = "8" * 64
        for probes in r["nomi"]["probes"].values():
            probes[0]["sha256"] = "8" * 64
        a, b = module_rows(validate(r), 2)
        self.assertEqual((a["nomi_op"], b["nomi_op"]), (1, 0))
        self.assertEqual((a["espdl_trial"], a["nomi_trial"], a["nomi_minus_espdl_us"]), (3, 3, -105))
        for probes in r["espdl"]["probes"].values():
            probes[1]["bytes"] = 7
        self.assertEqual(module_rows(validate(r), 2)[1]["match"], "unmatched")
        for probes in r["espdl"]["probes"].values():
            probes[1] = probes[0].copy()
        self.assertTrue(all(row["match"] == "ambiguous" for row in module_rows(validate(r), 2)))
        self.assertEqual(module_rows(fixture(), 2), [])

    def test_ranges_drop_crossing_matches_and_preserve_both_tails(self):
        def cuts(indices, count):
            rows = [{"module": j, "type": "Conv", "nomi_op": i} for j, i in enumerate(indices)]
            return list(ordered_boundaries(rows, count))

        self.assertEqual(cuts([1, 0, 2, None], 4), [(2, 2, "unique"), (3, 3, "output")])
        self.assertEqual(cuts([0, 2, 1, 3], 4), [(0, 0, "unique"), (3, 3, "unique")])
        self.assertEqual(cuts([None, None], 3), [(1, 2, "output")])
        self.assertEqual(cuts([0, 1], 3), [(0, 0, "unique"), (1, 2, "output")])
        self.assertEqual(cuts([0, 1, None], 2), [(0, 0, "unique"), (2, 1, "output")])
        self.assertEqual(reference_ranges(fixture(), 2), [])

    def test_ranges_keep_parallel_convolutions_and_activations_together(self):
        r = paired_fixture()
        r["op_sha256"][1] = "8" * 64
        for probes in r["nomi"]["probes"].values():
            probes[1]["sha256"] = "8" * 64
        ref = r["espdl"]
        ref["modules"] = ["Conv", "Conv", "Swish", "Swish"]
        for probes in ref["probes"].values():
            probes[:0] = [{"bytes": 4, "sha256": c * 64} for c in ("a", "b")]
        for s in ref["samples"]:
            if s["kind"] == "ops":
                s["ops_us"] = [s["us"] - 50, 30, 8, 7]
        rows = reference_ranges(validate(r), 2)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["boundary"], "unique")
        self.assertEqual((row["espdl_first"], row["espdl_last"], row["nomi_first"], row["nomi_last"]), (0, 3, 0, 1))
        self.assertEqual((row["espdl_us"], row["nomi_us"], row["nomi_minus_espdl_us"]), (135, 135, 0))
        self.assertEqual(row["espdl_types"], "Conv + Conv + Swish + Swish")
        # With a single activation after each convolution there are two distinct ranges.
        ref["modules"] = ["Conv", "Swish", "Conv", "Swish"]
        for probes in ref["probes"].values():
            probes[1], probes[2] = probes[2], probes[1]
        rows = reference_ranges(validate(r), 2)
        self.assertEqual([a["espdl_us"] for a in rows], [120, 15])
        self.assertEqual([a["nomi_us"] for a in rows], [120, 15])

    def test_reference_series_must_be_complete_and_repeatable(self):
        for alter, error in (
            (lambda r: r["espdl"]["probes"]["1"].pop(), "incomplete reference"),
            (lambda r: r["espdl"]["probes"]["2"][1].update(sha256="7" * 64), "module #1 Mul"),
            (lambda r: r["espdl"]["samples"][-1]["ops_us"].pop(), "operator count"),
            (lambda r: r["espdl"].pop("modules"), "unexpected diagnostic"),
            (lambda r: r["espdl"].update(ltdetr_fp_contract="off"), "compiler option"),
            (lambda r: r["espdl"]["samples"][-1].update(output_sha256="2" * 64), "output mismatch"),
        ):
            r = paired_fixture()
            alter(r)
            with self.assertRaisesRegex(ValueError, error):
                validate(r)
        for old, new in (("module=1", "module=0"), ("module=0", "module=1"), ("engine=espdl", "engine=nomi")):
            with self.assertRaisesRegex(ValueError, "reference module"):
                parse_uart(reference_uart().replace(old, new))

    def test_firmware_identity_comes_from_the_flashed_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image, source = root / "image", root / "source"
            source.write_bytes(b"source")
            image.write_bytes(b"flashed")
            r = fixture()
            r["model_sha256"] = sha(source.read_bytes())
            args = Namespace(output=root, chip="s3", esp_emu="esp-emu", timeout=30, reference_ops=True)

            def simulate(*args, **kwargs):
                image.write_bytes(b"rebuilt during measurement")
                (root / "verification.log").write_text(reference_uart().replace("e" * 64, r["model_sha256"]))
                return Namespace(returncode=0, stderr="", stdout="")

            with patch("verify_profile.subprocess.run", side_effect=simulate) as run:
                run_engine(args, root, r, "espdl", source, b"data", image)
                self.assertEqual(r["espdl"]["firmware_sha256"], sha(b"flashed"))
                args.reference_ops = False
                with self.assertRaisesRegex(ValueError, "reference module request mismatch"):
                    run_engine(args, root, r, "espdl", source, b"data", image)
                source.write_bytes(b"replacement")
                with self.assertRaisesRegex(ValueError, "changed after host verification"):
                    run_engine(args, root, r, "espdl", source, b"data", image)
                self.assertEqual(run.call_count, 2)

    def test_recheck_reference_replays_only_nomi_and_preserves_the_checked_uart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack, model, image, ref = [root / name for name in ("pack", "model", "image", "ref")]
            for path in (pack, model, image, ref):
                path.write_bytes(path.name.encode())
            source = root / "source"
            source.mkdir()
            old = paired_fixture()
            old["model_sha256"] = sha(model.read_bytes())
            old["espdl"]["model_sha256"] = old["model_sha256"]
            old["espdl"]["firmware_sha256"] = sha(ref.read_bytes())
            original = json.dumps(old).encode()
            reference = reference_uart().replace("e" * 64, old["model_sha256"]).encode()
            (source / "report.json").write_bytes(original)
            (source / "nomi.log").write_text(uart())
            (source / "espdl.log").write_bytes(reference)
            args = Namespace(
                output=root / "new", chip="s3", image=image, reference_image=ref, model=model,
                esp_emu="esp-emu", timeout=30, reference_ops=True, check_ops=True, reuse_reference=source,
            )
            host = fixture()
            del host["nomi"]
            host.update(model_sha256=old["model_sha256"], pack_sha256=sha(pack.read_bytes()), host_sha256="5" * 64)

            def simulate(_, log, *rest):
                self.assertEqual(log.name, "nomi.log")
                log.write_text(uart().replace("a" * 64, host["pack_sha256"]))

            with (
                patch("verify_profile.prepare", side_effect=lambda *_: (copy.deepcopy(host), pack, b"data")),
                patch("verify_profile.run_guest", side_effect=simulate) as guest,
            ):
                for key, value in (
                    ("chip", "p4"), ("cores", [1]), ("rounds", 4), ("emulator_sha256", "3" * 64),
                    ("input_sha256", "0" * 64), ("output_sha256", "0" * 64), ("model_sha256", "0" * 64),
                ):
                    with self.subTest(key=key), patch.dict(host, {key: value}), self.assertRaisesRegex(ValueError, key):
                        capture(args)
                with patch.dict(host["graph"], {"ops": []}), self.assertRaisesRegex(ValueError, "operator count"):
                    capture(args)
                with patch.object(args, "reference_ops", False), self.assertRaisesRegex(ValueError, "module"):
                    capture(args)
                ref.write_bytes(b"new firmware")
                with self.assertRaisesRegex(ValueError, "ESP-DL firmware"):
                    capture(args)
                ref.write_bytes(b"ref")
                (source / "espdl.log").write_bytes(reference.replace(b"stack=0", b"stack=1"))
                with self.assertRaisesRegex(ValueError, "UART"):
                    capture(args)
                (source / "espdl.log").write_bytes(reference)
                (source / "failure.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "successful capture"):
                    capture(args)
                (source / "failure.json").unlink()
                guest.assert_not_called()
                self.assertFalse(args.output.exists())
                capture(args)
                guest.assert_called_once()
            r = load(args.output)
            self.assertEqual(r["nomi"]["firmware_sha256"], sha(image.read_bytes()))
            self.assertEqual(r["espdl"], old["espdl"])
            self.assertEqual(r["reused_reference"], {
                "report_sha256": sha(original), "uart_sha256": sha(reference), "firmware_sha256": sha(b"ref"),
            })
            self.assertEqual(model_summary(r, 2)["reused_reference"], r["reused_reference"])
            (args.output / "espdl.log").write_bytes(reference + b"\n")
            with self.assertRaisesRegex(ValueError, "UART digest"):
                load(args.output)

    def test_interrupted_pair_rechecks_host_and_uart_and_runs_only_the_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack, model, image, ref = [root / name for name in ("pack", "model", "image", "ref")]
            for path in (pack, model, image, ref):
                path.write_bytes(path.name.encode())
            pending = root / "pending"
            args = Namespace(
                output=pending, chip="s3", image=image, reference_image=ref, model=model,
                esp_emu="esp-emu", timeout=30, reference_ops=True, check_ops=True,
            )
            host = fixture()
            del host["nomi"]
            host["model_sha256"] = sha(model.read_bytes())
            host["pack_sha256"] = sha(pack.read_bytes())
            def prepare(*_):
                return copy.deepcopy(host), pack, b"data"

            def interrupt(_, log, *rest):
                if log.name == "espdl.log":
                    raise KeyboardInterrupt
                log.write_text(uart().replace("a" * 64, host["pack_sha256"]))

            def finish(_, log, *rest):
                self.assertEqual(log.name, "espdl.log")
                log.write_text(reference_uart().replace("e" * 64, host["model_sha256"]))

            with patch("verify_profile.prepare", side_effect=prepare):
                with patch("verify_profile.run_guest", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
                    capture(args)
                self.assertEqual(interrupted_pair(pending), pending)
                self.assertFalse((pending / "report.json").exists())
                args.resume_from = pending
                with patch("verify_profile.run_guest", side_effect=finish) as guest:
                    for file in (pending / "nomi.log", image, ref):
                        args.output = root / ("different-" + file.name)
                        data = file.read_bytes()
                        file.write_bytes(data + b"changed")
                        with self.assertRaisesRegex(ValueError, "checkpoint differs"):
                            capture(args)
                        self.assertIsNone(interrupted_pair(args.output))
                        file.write_bytes(data)
                    args.output = root / "different-host"
                    with patch.dict(host, {"host_sha256": "a" * 64}), self.assertRaisesRegex(
                        ValueError, "checkpoint differs"
                    ):
                        capture(args)
                    guest.assert_not_called()
                    args.output = root / "finished"
                    capture(args)
                    self.assertEqual(guest.call_count, 1)
                self.assertTrue(load(args.output)["resumed_nomi"])
                self.assertFalse((args.output / CHECKPOINT).exists())
                (pending / "failure.json").write_text("{}")
                self.assertIsNone(interrupted_pair(pending))

    def test_photo_output_is_bound_to_source_and_input_even_after_repacking(self):
        by_hash = {row["model_sha256"]: row for row in json.loads(CATALOG.read_text())["models"]}
        photos = json.loads((CATALOG.parent / "int8_photos.json").read_text())
        for name, chips in photos.items():
            for chip, row in chips.items():
                pinned = by_hash[row["model_sha256"]]
                self.assertEqual(Path(pinned["path"]).parent.name, chip)
                self.assertTrue(row["pack_sha256"])
                candidate = {
                    "graph": {"input_element_bytes": pinned["input_element_bytes"]},
                    "pack_sha256": "0" * 64,
                    "model_sha256": row["model_sha256"],
                    "input_sha256": row["photo_input_sha256"],
                }
                args = Namespace(chip=chip, input=Path("test.i8"), expected=None)
                output = bytes(pinned["output_bytes"])
                with self.assertRaisesRegex(ValueError, "pinned photo"):
                    verify_host(args, candidate, output)
                with patch("verify_profile.sha", return_value=row["output_sha256"]):
                    self.assertIn("photo/" + name, verify_host(args, candidate, output))
                candidate["input_sha256"] = "1" * 64
                self.assertEqual(verify_host(args, candidate, output), ["host"])

    @unittest.skipUnless(find_spec("numpy") and find_spec("PIL"), "requires the optional photo dependencies")
    def test_photo_channel_order_rounding_and_clipping(self):
        from PIL import Image
        from prepare_profile_photo import prepare, recipe

        sample = Image.new("RGB", (1, 1), (1, 3, 255))
        self.assertEqual(prepare(sample, "s3", "rgb", 1, 1), bytes([1, 2, 127]))
        self.assertEqual(prepare(sample, "p4", "rgb", 1, 1), bytes([0, 2, 127]))
        self.assertEqual(prepare(sample, "p4", "bgr", (1, 120), 1), bytes([127, 2, 0]) * 120)
        patch = Image.new("RGB", (1, 1), (0, 255, 255))
        self.assertEqual(prepare(patch, "p4", "face", 1, -6), bytes([64, 64, 192]))
        self.assertEqual(
            prepare(patch, "p4", "text16", (2, 1), -14), bytes.fromhex("0040 0040 00c0 0000 0000 0000")
        )
        self.assertEqual(prepare(patch, "p4", "text8", (2, 1), -7), bytes([127, 127, 128, 0, 0, 0]))
        self.assertEqual(
            prepare(patch, "p4", "text-detect", (2, 1), -5)[:3],
            prepare(Image.new("RGB", (1, 1), (255, 255, 0)), "p4", "imagenet", 1, -5),
        )
        with self.assertRaisesRegex(ValueError, "unknown model"):
            recipe(CATALOG)

    def test_streamed_plan_compares_against_resident_reference_including_copy(self):
        r = fixture()
        r["espdl"] = copy.deepcopy(r["nomi"])
        self.assertEqual(reference_us(r, 2), 120)
        r["graph"]["streams_input"] = True
        self.assertEqual(reference_us(r, 2), 130)
        # The median of per-trial totals differs from the sum of medians.
        clean = [s for s in r["espdl"]["samples"] if s["cores"] == 2 and s["kind"] == "clean"]
        for s, us in zip(clean, [5, 0, 11], strict=True):
            s["input_us"] = us
        self.assertEqual(reference_us(r, 2), 125)

    def test_clean_series_and_real_median_frame(self):
        r = validate(fixture())
        self.assertEqual(durations(r, 2), [120, 121, 115])
        self.assertEqual(staged(r, 2), 130)
        self.assertEqual(profile(r, 2)["trial"], 3)
        self.assertEqual(groups(r, 2), {"Conv 3x3 depthwise": 120, "Wide.Lookup": 15})
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "trace.json"
            trace(r, 2, output)
            events = json.loads(output.read_text())["traceEvents"]
        self.assertEqual([(e["ts"], e["dur"]) for e in events], [(0, 140), (0, 120), (120, 15)])
        self.assertEqual(events[0]["args"]["control_us"], 120)

    def test_reject_truncated_duplicated_and_misplaced_records(self):
        log = uart()
        for bad in [
            log[:-4],
            log + "\n" + log,
            log.replace("op=1 us", "op=0 us", 1),
            log.replace("kind=ops", "kind=clean", 1),
            log.replace("op=1 bytes", "op=2 bytes", 1),
        ]:
            with self.assertRaises(ValueError):
                parse_uart(bad)

    def test_every_output_including_warmup_and_traced_frames(self):
        for i in (0, 1, 4, 7, 13):
            r = fixture()
            r["nomi"]["samples"][i]["output_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "output mismatch"):
                validate(r)

    def test_first_divergence_precedes_final_mismatch(self):
        r = fixture()
        r["nomi"]["samples"][0]["output_bytes"] = 42
        for obs in r["nomi"]["probes"]["2"]:
            obs["sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, r"2c first divergent operator #0 Conv 3x3 depthwise.*offset 12"):
            validate(r)

    def test_reject_intervals_incomplete_series_and_wrong_firmware(self):
        for alter in (
            lambda n: n["samples"].pop(),
            lambda n: n["samples"][0].update(trial=1),
            lambda n: n["samples"][4].update(ops_us=[10]),
            lambda n: n["samples"][4].update(ops_us=[10, 99999]),
            lambda n: n["samples"][4].update(ops_us=[-1, 40]),
            lambda n: n.update(input_sha256="e" * 64),
            lambda n: n.update(engine="espdl"),
            lambda n: n.update(model_sha256="b" * 64),
            lambda n: n.update(arena_bytes=32),
            lambda n: n["probes"].pop("1"),
        ):
            r = fixture()
            alter(r["nomi"])
            with self.assertRaises(ValueError):
                validate(r)

    def test_uart_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "report.json").write_text(json.dumps(fixture()))
            (path / "nomi.log").write_text(uart())
            load(path)
            (path / "nomi.log").write_text(uart().replace("us=9999", "us=123"))
            with self.assertRaisesRegex(ValueError, "UART"):
                load(path)

    def test_kernel_gate_rejects_the_same_flash_image(self):
        a, b = fixture(), fixture()
        with self.assertRaisesRegex(ValueError, "same Nomi firmware"):
            compare(a, b, 1, require_new_firmware=True)
        b["nomi"]["firmware_sha256"] = "2" * 64
        with redirect_stdout(io.StringIO()) as text:
            compare(a, b, 1, require_new_firmware=True)
        self.assertIn("Nomi firmware", text.getvalue())

    def test_reject_incomparable_workloads(self):
        a = fixture()
        for key in (
            "chip",
            "cores",
            "rounds",
            "model_sha256",
            "input_sha256",
            "output_sha256",
            "output_bytes",
            "emulator_sha256",
        ):
            with self.assertRaisesRegex(ValueError, key):
                comparable(a, {**a, key: "different"}, True)
        b = copy.deepcopy(a)
        b["nomi"]["target"]["cpu_mhz"] += 1
        with self.assertRaisesRegex(ValueError, "clock"):
            comparable(a, b)
        b = copy.deepcopy(a)
        b["graph"]["ops"].reverse()
        with self.assertRaisesRegex(ValueError, "metadata"):
            comparable(a, b)

    def test_threshold_uses_clean_median_and_only_fails_above_limit(self):
        a, b = fixture(), fixture()
        for sample in b["nomi"]["samples"]:
            if sample["kind"] == "clean" and sample["cores"] == 2:
                sample["us"] += 12
        with redirect_stdout(io.StringIO()):
            compare(a, b, 1, max_regression=10)
            with self.assertRaisesRegex(ValueError, "2c regression"):
                compare(a, b, 1, max_regression=9.9)

    def test_plan_choice_includes_staging_and_respects_memory_limits(self):
        a, b = fixture(), fixture()
        b["plan"] = "stream"
        b["graph"].update(arena_bytes=400, streams_input=True)
        b["pack_sha256"] = "1" * 64
        b["nomi"].update(mode="stream", arena_bytes=400, model_sha256="1" * 64)
        for row in b["nomi"]["samples"]:
            row.update(input_us=0, us=row["us"] + 3)
        validate(b)
        with self.assertRaisesRegex(ValueError, "allow-plan-change"):
            comparable(a, b)
        with redirect_stdout(io.StringIO()) as result:
            compare(a, b, 1, allow_plan_change=True)
            self.assertNotIn("faster #", result.getvalue())
            self.assertEqual(choose([a, b], 512, None), ("stream", 2))
            self.assertEqual(choose([a, b], 400, 1025), ("stream", 1))
            with self.assertRaisesRegex(ValueError, "no measured"):
                choose([a, b], 399, None)
            b["graph"]["file_bytes"] = 81
            self.assertEqual(choose([a, b], None, None, max_pack=80), ("full", 2))
            with self.assertRaisesRegex(ValueError, "no measured"):
                choose([a, b], None, None, max_pack=79)
            args = Namespace(max_arena_bytes=None, max_pack_bytes=80, min_worker_stack_bytes=None)
            check_budget(args, a)
            with self.assertRaisesRegex(ValueError, "pack exceeds"):
                check_budget(args, b)

    def test_export_rebuilds_the_winner_and_rejects_drift_before_publication(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            args = Namespace(export=root / "chosen", host=root / "host", model=root / "source.espdl")
            args.host.write_bytes(b"host")
            args.model.write_bytes(b"model")
            r = fixture()
            packed = b"x" * 80
            r.update(pack_sha256=sha(packed), host_sha256=sha(b"host"), model_sha256=sha(b"model"))
            r["nomi"]["model_sha256"] = r["pack_sha256"]
            r["placement"] = {
                "unit": "i8", "capacity": 512, "peak_live": 16,
                "bindings": [{
                    "name": "x", "owner": 0, "first": 0, "last": 1, "start": 0, "length": 4,
                    "offset": 0, "reserved": 16,
                }],
            }
            validate(r)
            altered = {}

            def execute(host, command, *rest):
                self.assertEqual(host, args.host)
                if command == "inspect":
                    return json.dumps({**r["graph"], **altered.get("graph", {})})
                self.assertEqual((command, *rest[:2]), ("compile-espdl", "s3", args.model))
                rest[2].write_bytes(altered.get("pack", packed))
                rest[4].write_text(json.dumps(altered.get("arena", r["placement"])))
                if "host" in altered:
                    args.host.write_bytes(altered["host"])

            def publish(report, decision):
                export_selection(args, report, decision)

            with patch("verify_profile.execute", execute):
                for changes, error in [
                    ({"pack": b"y" * 80}, "rebuilt pack"),
                    ({"pack": b"truncated"}, "pack size"),
                    ({"graph": {"rounding": "HalfEven"}}, "rebuilt graph"),
                    ({"arena": {**r["placement"], "bindings": [{**r["placement"]["bindings"][0], "name": "y"}]}},
                     "rebuilt placement"),
                    ({"host": b"changed"}, "host differs"),
                ]:
                    altered = changes
                    with self.assertRaisesRegex(ValueError, error):
                        choose([r], None, None, publish=publish)
                    self.assertFalse(args.export.exists())
                args.host.write_bytes(b"host")
                args.model.write_bytes(b"wrong model")
                with self.assertRaisesRegex(ValueError, "model differs"):
                    choose([r], None, None, publish=publish)
                args.model.write_bytes(b"model")
                altered = {}
                choose([r], 512, 1024, max_pack=80, publish=publish)
                decision = json.loads((args.export / "selection.json").read_text())
                self.assertEqual(decision["format"], "nomi-selection-v1")
                self.assertEqual((decision["plan"], decision["cores"]), ("full", 2))
                self.assertEqual(decision["limits"]["max_pack_bytes"], 80)
                self.assertEqual(decision["candidates"][0]["worker_free_bytes"], 1024)
                self.assertEqual(decision["firmware_sha256"], r["nomi"]["firmware_sha256"])
                self.assertEqual((args.export / "model.q8").read_bytes(), packed)
                self.assertEqual(json.loads((args.export / "arena.json").read_text()), r["placement"])
                with self.assertRaisesRegex(ValueError, "already exists"):
                    choose([r], None, None, publish=publish)

    def test_held_out_selection_is_frozen_and_compared_under_the_same_budget(self):
        def candidate(plan, digest, total):
            r = fixture()
            r.update(plan=plan, input_sha256=digest * 64)
            r["nomi"]["input_sha256"] = r["input_sha256"]
            if plan == "small":
                r["nomi"]["model_sha256"] = r["pack_sha256"] = "7" * 64
                r["graph"]["arena_bytes"] = r["nomi"]["arena_bytes"] = 400
            for s in r["nomi"]["samples"]:
                if s["kind"] == "clean" and s["cores"] == 2:
                    s["us"] = total - s["input_us"]
            return validate(r)

        train = [candidate("full", "b", 104), candidate("small", "b", 100)]
        test = [candidate("small", "8", 105), candidate("full", "8", 100)]
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(choose(train, None, 512, test, 5), ("small", 2))
            self.assertIn("worst regret 5.000%", output.getvalue())
            publish = Mock()
            with self.assertRaisesRegex(ValueError, "regret above"):
                choose(train, None, 512, test, 4.99, publish=publish)
            publish.assert_not_called()
            choose(train, None, 512, test, 5, publish=publish)
            selected, record = publish.call_args.args
            self.assertIs(selected, train[1])
            self.assertEqual(record["holdouts"][0]["regret_pct"], 5)
            self.assertEqual(choose(train, 400, 512, test, 0), ("small", 2))
            with self.assertRaisesRegex(ValueError, "incomplete holdout"):
                choose(train, None, None, test[:1])
            with self.assertRaisesRegex(ValueError, "selection input"):
                choose(train, None, None, train)
            with self.assertRaisesRegex(ValueError, "duplicate plan"):
                choose(train, None, None, test + test)
            for r in test:
                r["cores"] = [2]
                r["nomi"]["probes"].pop("1")
                r["nomi"]["samples"] = [s for s in r["nomi"]["samples"] if s["cores"] == 2]
                validate(r)
            with self.assertRaisesRegex(ValueError, "incomparable cores"):
                choose(train, None, None, test)
            self.assertEqual(choose(train, None, None, test, 5, core=2), ("small", 2))
            mixed = [candidate("full", "8", 104), test[0]]
            self.assertEqual(choose(mixed, None, None, core=2), ("full", 2))
            with self.assertRaisesRegex(ValueError, "missing 1c"):
                choose(mixed, None, None, core=1)
            test[0]["nomi"]["firmware_sha256"] = "4" * 64
            with self.assertRaisesRegex(ValueError, "firmware"):
                choose(train, None, None, test, core=2)

    def test_probe_order_and_strict_integer_fields(self):
        lines = uart().splitlines()
        at = next(i for i, line in enumerate(lines) if "probe cores=1" in line)
        for extra in (lines[at - 2], lines[at].replace("cores=1", "cores=2"), lines[1]):
            with self.assertRaises(ValueError):
                parse_uart("\n".join(lines[: at + 1] + [extra] + lines[at + 1 :]))
        for alter in (
            lambda r: r.update(cores=[True, 2]),
            lambda r: r["nomi"]["samples"][1].update(trial=True),
            lambda r: r["nomi"]["samples"][1].update(cores=True),
            lambda r: r["nomi"]["probes"]["1"][0].update(bytes=True),
            lambda r: r["nomi"]["probes"]["1"].__setitem__(0, None),
            lambda r: r["nomi"].update(watchdogs=False),
            lambda r: r["graph"]["outputs"][0].update(element_bytes=0),
            lambda r: r["graph"]["outputs"][0].update(exponent=True),
            lambda r: r["graph"]["ops"][0]["Conv"]["dst"].update(start=509),
        ):
            r = fixture()
            alter(r)
            with self.assertRaises(ValueError):
                validate(r)

    def test_operator_distributions_and_input_comparison(self):
        a = fixture()
        b = copy.deepcopy(a)
        b.update(input="edges", input_sha256="9" * 64)
        b["nomi"].update(input_sha256="9" * 64)
        for f in b["nomi"]["samples"]:
            if f["kind"] == "ops":
                f["us"] += 100
                f["ops_us"][1] += 100
        with redirect_stdout(io.StringIO()) as text:
            compare_inputs([validate(a), validate(b)], 1)
            self.assertIn("0.100 ms  #1 Wide.Lookup", text.getvalue())
            self.assertIn("edges@99999999", text.getvalue())
        with self.assertRaisesRegex(ValueError, "duplicate input"):
            compare_inputs([a, a], 1)
        for key, container in (("firmware_sha256", b["nomi"]), ("host_sha256", b)):
            with patch.dict(container, {key: "5" * 64}), self.assertRaisesRegex(ValueError, key):
                compare_inputs([a, b], 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "operators.csv"
            operator_csv(a, path)
            with path.open() as file:
                rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[2]["two_minus_one_core_us"], "-80")
        self.assertAlmostEqual(float(rows[2]["one_core_over_two_cores"]), 200 / 120, places=6)
        self.assertEqual(
            [rows[2][k] for k in ("cores", "index", "trial", "trial_us", "min_us", "median_us", "max_us")],
            ["2", "0", "3", "120", "110", "120", "130"],
        )

    def test_original_operator_scope_preserved(self):
        r = fixture()
        r.update(
            isolated={"index": 52, "source_pack_sha256": "7" * 64, "source_input_sha256": "6" * 64},
            checks=["host", "host prefix"],
            op_sha256=["c" * 64],
        )
        r["graph"]["ops"] = r["graph"]["ops"][:1]
        r["graph"]["input_bytes"] = r["graph"]["arena_bytes"]
        for frame in r["nomi"]["samples"]:
            frame["ops_us"] = frame["ops_us"][:1]
        for probes in r["nomi"]["probes"].values():
            probes[:] = [{"bytes": 4, "sha256": "c" * 64}]
        validate(r)
        self.assertEqual(priorities([r], 2)[0][-1], 52)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            trace(r, 2, path)
            self.assertEqual(json.loads(path.read_text())["traceEvents"][1]["name"], "52 Conv")
        with self.assertRaisesRegex(ValueError, "scope"):
            comparable(fixture(), r, True)
        # Repacking is allowed only for a byte-identical arena snapshot and
        # the same operation, even if the output is constant.
        left, right = copy.deepcopy(r), copy.deepcopy(r)
        attrs = {"src": {"start": 0, "len": 16}, "dst": {"start": 16, "len": 16}, "hwc": [1, 1, 8]}
        left["graph"]["ops"] = [{"Wide": {"Conv": {
            **attrs, "kernel": [3, 3], "stride": [2, 2], "pad": [1, 1], "groups": 1,
            "activation8": False, "weight8": False, "dilation": 1,
        }}}]
        right["graph"]["ops"] = [{"Wide": {"PackedConv3x3": {**attrs, "stride": 2}}}]
        right["isolated"]["source_pack_sha256"] = "a" * 64
        right["pack_sha256"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "scope"):
            comparable(left, right)
        self.assertFalse(comparable(left, right, True))
        with redirect_stdout(io.StringIO()) as output:
            compare(left, right, 1, allow_plan_change=True)
        self.assertIn("restore time excluded", output.getvalue())
        for record, change in (
            (right["isolated"], {"index": 51}),
            (right["isolated"], {"source_input_sha256": "e" * 64}),
            (right, {"input_sha256": "9" * 64}),
            (right["graph"]["ops"][0]["Wide"]["PackedConv3x3"], {"stride": 1}),
        ):
            with patch.dict(record, change), self.assertRaises(ValueError):
                comparable(left, right, True)
        mixed = {**attrs, "kernel": [1, 1], "shifts": {"start": 0, "len": 8}}
        conv = {**mixed, "stride": [1, 1], "pad": [0, 0], "groups": 1,
                "activation8": False, "weight8": True, "dilation": 1}
        left["graph"]["ops"] = [{"Wide": {"Conv": conv}}]
        right["graph"]["ops"] = [{"Wide": {"PackedConvW8": mixed}}]
        self.assertFalse(comparable(left, right, True))
        self.assertEqual(convolution_macs("Wide.PackedConvW8", mixed), 64)
        conv["weight8"] = False
        with self.assertRaisesRegex(ValueError, "scope"):
            comparable(left, right, True)
        rgb = {**attrs, "hwc": [1, 1, 3], "src": {"start": 0, "len": 6}}
        rgb.update(filter={"start": 16, "len": 432}, bias={"start": 448, "len": 64},
                   shifts={"start": 512, "len": 8})
        padded = {**rgb, "stride": 2, "filter": {"start": 16, "len": 512},
                  "bias": {"start": 528, "len": 64}, "shifts": {"start": 592, "len": 8}}
        left["graph"]["ops"] = [{"Wide": {"Conv": {
            **conv, **rgb, "kernel": [3, 3], "stride": [2, 2], "pad": [1, 1],
        }}}]
        right["graph"]["ops"] = [{"Wide": {"PackedConv3x3": padded}}]
        original = copy.deepcopy(right)
        self.assertFalse(comparable(left, right, True))
        self.assertEqual(right, original)
        for key, field in (("bias", "start"), ("filter", "len"), ("shifts", "start")):
            with patch.dict(padded[key], {field: padded[key][field] + 16}), self.assertRaisesRegex(
                ValueError, "RGB constants"
            ):
                comparable(left, right, True)
        with patch.dict(rgb["filter"], {"start": 32}), self.assertRaisesRegex(ValueError, "scope"):
            comparable(left, right, True)
        with self.assertRaisesRegex(ValueError, "complete model"):
            choose([r], None, None)
        r["nomi"]["probes"]["1"][0].update(sha256="1" * 64)
        with self.assertRaisesRegex(ValueError, "divergent operator #52"):
            validate(r)
        r["graph"]["ops"][0]["Conv"]["dst"]["len"] = 2
        with self.assertRaisesRegex(ValueError, "isolated output"):
            validate(r)

    def test_failed_reference_reports_the_first_unmatched_boundary_without_timings(self):
        r = paired_fixture()
        r["op_sha256"][1] = "e" * 64
        for probes in r["nomi"]["probes"].values():
            probes[1]["sha256"] = r["op_sha256"][1]
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)
            args = Namespace(output=dst, image="nomi", reference_image="ref", model="model")
            with (
                patch("verify_profile.prepare", return_value=(r, None, b"")),
                patch("verify_profile.run_engine", side_effect=[None, ValueError("reference mismatch")]),
                self.assertRaisesRegex(ValueError, "first unmatched ESP-DL #1 Mul"),
            ):
                capture(args)
            with self.assertRaisesRegex(ValueError, "after ESP-DL #0 = Nomi #0"):
                load(dst)
            self.assertFalse((dst / "report.json").exists())
            with (dst / "diagnostic-reference.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["match"] for row in rows], ["unique", "unmatched"] * 2)
            self.assertFalse(any(name.endswith("_us") for name in rows[0]))
            with patch.dict(r["espdl"], {"input_sha256": "9" * 64}):
                self.assertEqual(reference_diagnostic(r), "")
            r["espdl"]["probes"]["1"].pop()
            self.assertEqual(reference_diagnostic(r), "")

    def test_failed_watchdog_logs_identify_adjacent_trials_without_recovering_times(self):
        warning = "E (42) task_wdt: Task watchdog got triggered\n"
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)
            r = paired_fixture()
            clean = "I (42) nomi: sample cores=1 trial=1 kind=clean"
            ops = "I (42) nomi: sample cores=2 trial=1 kind=ops"
            nomi = warning + uart().replace(clean, warning * 2 + clean)
            espdl = reference_uart().replace(ops, warning + ops)
            for name, text in (("nomi", nomi), ("espdl", espdl)):
                (dst / (name + ".log")).write_text(text)
                r[name]["watchdogs"] = parse_uart(text)["watchdogs"]
            (dst / "failure.json").write_text(json.dumps({"stage": "timing", "error": "watchdog", "capture": r}))
            with self.assertRaisesRegex(ValueError, "timing invalid") as failed:
                load(dst)
            self.assertIn("nomi.log: 1 outside sample records, 2 before 1c clean", str(failed.exception))
            self.assertIn("espdl.log: 1 before 2c ops", str(failed.exception))
            self.assertNotIn("us=", str(failed.exception))
            (dst / "espdl.log").write_text(reference_uart())
            with self.assertRaisesRegex(ValueError, "unverified logs"):
                load(dst)

    def test_watchdog_and_reference_failures_never_publish_timings(self):
        for watchdog in (True, False):
            r = fixture()
            if watchdog:
                r["nomi"]["watchdogs"] = parse_uart("E (42) task_wdt: Task watchdog got triggered\n" + uart())[
                    "watchdogs"
                ]
                with self.assertRaisesRegex(ValueError, "watchdog"):
                    validate(r)
            with tempfile.TemporaryDirectory() as tmp:
                dst = Path(tmp)
                args = Namespace(
                    output=dst, image="nomi", reference_image=None if watchdog else "ref", model="model"
                )
                error = "watchdog" if watchdog else "reference mismatch"
                with (
                    patch("verify_profile.prepare", return_value=(r, None, b"")),
                    patch("verify_profile.run_engine", side_effect=[None, ValueError("reference mismatch")]),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    capture(args)
                self.assertFalse((dst / "report.json").exists())
                self.assertTrue((dst / "diagnostic.csv").exists())
                self.assertEqual(
                    json.loads((dst / "failure.json").read_text())["stage"], "timing" if watchdog else "espdl"
                )
                trace_args = json.loads((dst / "diagnostic-1c.json").read_text())["traceEvents"][0]["args"]
                self.assertIn(error, trace_args["invalid_timing"])

    def test_catalog_pending_failure_and_rank_from_real_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)
            args = Namespace(
                output=dst, upstream=dst, plan="full", max_arena_bytes=None, max_pack_bytes=None, min_worker_stack_bytes=None
            )
            path = "test/s3/model.espdl"
            entry = {"path": path, "native": True, "host_plans": ["full"], "model_sha256": "0" * 64}
            self.assertEqual(catalog_rows(args, {**entry, "native": False})[0]["status"], "pending")
            (dst / path).parent.mkdir(parents=True)
            (dst / path).write_bytes(b"bad")
            row = catalog_rows(args, entry)[0]
            self.assertEqual((row["status"], row["stage"]), ("fail", "host"))
            self.assertIn("pinned catalog", row["error"])
            (dst / "model").mkdir()
            (dst / "model" / "report.json").write_text(json.dumps(fixture()))
            (dst / "model" / "nomi.log").write_text(uart())
            (dst / "summary.csv").write_text(
                "model,directory,status,cores\n"
                "test/s3/unknown.espdl,unknown,pending,\ntest/s3/failed.espdl,failed,fail,\n"
                "test/s3/model.espdl,model,pass,1\ntest/s3/model.espdl,model,pass,2\n"
            )
            with redirect_stdout(io.StringIO()) as out:
                result = rank(dst, 2, 1)
            self.assertEqual(result[0][1], "Conv 3x3 depthwise")
            self.assertAlmostEqual(result[0][0], 100 * 120 / 140)
            self.assertIn("1 verified | 1 failed | 1 pending", out.getvalue())
            self.assertIn("--op 0", out.getvalue())
            (dst / "model" / "nomi.log").write_text(uart().replace("us=9999", "us=9"))
            with self.assertRaisesRegex(ValueError, "UART"):
                rank(dst, 2, 1)

    def test_catalog_comparison_requires_all_models_and_core_modes(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as messages:
            a, b = [Path(tmp) / name for name in ("old", "new")]
            path = "test/s3/model.espdl"
            for folder in (a, b):
                item = folder / "model"
                item.mkdir(parents=True)
                log = uart() if folder == a else uart().replace("us=120 input_us", "us=126 input_us")
                r = fixture()
                r["nomi"].update(parse_uart(log))
                (item / "report.json").write_text(json.dumps(r))
                (item / "nomi.log").write_text(log)
                (folder / "inventory.json").write_text(json.dumps([path]))
                (folder / "summary.csv").write_text(
                    "model,directory,status,cores,clean_us\n"
                    + "".join(f"{path},model,pass,{n},9999999\n" for n in (1, 2))
                )
            # Ignore stale times in CSV. Changing the middle sample from 120
            # to 126 shifts the true median to 121, a 0.833% regression.
            self.assertEqual(len(compare_catalog(a, b, 2, max_regression=1)), 1)
            self.assertIn("2c 0 faster, 1 slower", messages.getvalue())
            self.assertIn("0.120 ->      0.121 ms", messages.getvalue())
            with self.assertRaisesRegex(ValueError, "regression"):
                compare_catalog(a, b, 2, max_regression=0.5)
            (b / "inventory.json").write_text(json.dumps([path, "missing.espdl"]))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                compare_catalog(a, b, 2)
            (b / "summary.csv").write_text("model,directory,status,cores\n" + f"{path},model,pass,2\n")
            with self.assertRaisesRegex(ValueError, "core rows"):
                rank(b, 2, 2)

    def test_reference_fp_policy_is_in_the_uart_record(self):
        log = uart().replace("engine=nomi chip=esp32s3", "engine=espdl chip=esp32p4")
        self.assertNotIn("ltdetr_fp_contract", parse_uart(log))
        self.assertEqual(
            parse_uart(log.replace("opt=perf", "opt=perf ltdetr_fp_contract=off"))["ltdetr_fp_contract"], "off"
        )
        with self.assertRaisesRegex(ValueError, "compiler option"):
            parse_uart(uart().replace("opt=perf", "opt=perf ltdetr_fp_contract=off"))

    def test_macs_exclude_spatial_and_storage_padding(self):
        # Compare the two independent dimension counts against a direct
        # enumeration, including empty windows, stride and temporal dilation.
        for h, w, sy, sx, py, px, group_count, dilation in (
            (3, 5, 1, 1, 1, 1, 1, 1),
            (7, 8, 2, 2, 0, 1, 8, 1),
            (1, 9, 1, 2, 1, 4, 2, 3),
            (1, 2, 2, 1, 3, 5, 1, 2),
        ):
            a = {
                "hwc": [h, w, 8],
                "kernel": [3, 3],
                "stride": [sy, sx],
                "pad": [py, px],
                "shifts": {"len": 16},
                "groups": group_count,
                "dilation": dilation,
            }
            total = sum(
                1
                for y in range(0, h + 2 * py - 2, sy)
                for x in range(0, w + 2 * px - 2 * dilation, sx)
                for ky in range(3)
                for kx in range(3)
                if 0 <= y + ky - py < h and 0 <= x + kx * dilation - px < w
            )
            self.assertEqual(convolution_macs("Wide.Conv", a), total * 16 * 8 // group_count)
        self.assertIsNone(convolution_macs("Copy", {}))
        for step in (1, 2):
            fields = {"hwc": [4, 7, 8], "stride": step, "shifts": {"len": 16}}
            name, _, decoded = describe({"Wide": {"PackedConv3x3": fields}})
            taps_y, taps_x = (10, 19) if step == 1 else (5, 10)
            self.assertEqual(convolution_macs(name, decoded), taps_y * taps_x * 8 * 16)
            self.assertEqual(fields["stride"], step)
        self.assertEqual(
            convolution_macs("JoinedPointwise", {"channels": [16, 32, 0, 0], "dst": {"len": 128}}), 128 * 48
        )
        joined = {"channels": [16, 32, 0, 0], "dst": {"len": 4 * 65}}
        for flag, products in [(1, 16 + 4 * 32), (2, 4 * 16 + 32), (3, 4 * 48)]:
            self.assertEqual(convolution_macs("JoinedPointwise", dict(joined, upsample=flag)), 65 * products)
        joined.update(channels=[16, 32, 16, 0], upsample=1)
        self.assertEqual(convolution_macs("JoinedPointwise", joined), 4 * 65 * 64)

    def test_reuse_checks_firmware_input_and_uart_before_copying(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            r = fixture()
            image = src / "image"
            image.write_bytes(b"firmware")
            r["host_sha256"] = r["emulator_sha256"] = r["nomi"]["firmware_sha256"] = sha(image.read_bytes())
            r["input_sha256"] = r["nomi"]["input_sha256"] = sha(pattern_bytes("fixed", 4, 1))
            (src / "report.json").write_text(json.dumps(r))
            log = uart().replace("b" * 64, r["input_sha256"])
            (src / "nomi.log").write_text(log)
            args = Namespace(
                chip="s3",
                model=Path("model.espdl"),
                output=Path(tmp) / "copy",
                host=image,
                image=image,
                reference_image=None,
                esp_emu="fake",
                rounds=3,
                plan="full",
                cores="both",
                check_ops=True,
            )
            row = {k: r[k] for k in ("model_sha256", "output_bytes", "output_sha256")}
            row["input_element_bytes"] = 1
            with patch("verify_profile.shutil.which", return_value=str(image)):
                reuse(args, src, row)
                self.assertEqual(load(args.output), r)
                args.output = Path(tmp) / "rejected"
                args.rounds = 2
                with self.assertRaisesRegex(ValueError, "rounds"):
                    reuse(args, src, row)
                args.rounds = 3
                args.image = src / "nomi.log"
                with self.assertRaisesRegex(ValueError, "nomi firmware"):
                    reuse(args, src, row)
                (src / "nomi.log").write_text(log.replace("us=9999", "us=9"))
                with self.assertRaisesRegex(ValueError, "UART"):
                    reuse(args, src, row)
                self.assertFalse(args.output.exists())

    def test_reference_html_and_uart_audit(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            src = Path(tmp)
            r = paired_fixture()
            (src / "report.json").write_text(json.dumps(r))
            (src / "nomi.log").write_text(uart())
            (src / "espdl.log").write_text(reference_uart())
            out = src / "profile.html"
            export_html([src], 2, out)
            data = json.loads(
                out.read_text().split('id="captures" type="application/json">', 1)[1].split("</script>", 1)[0]
            )
            model = data[0]["models"][0]
            self.assertEqual(model["reference"]["trial"], 3)
            self.assertEqual(model["reference"]["rows"][0][:5], [0, "Conv", 120, "ambiguous", "0 1"])
            self.assertEqual(model["reference"]["rows"][1][:5], [1, "Mul", 15, "unmatched", ""])
            self.assertEqual(model["ref_firmware"], "9" * 64)
            (src / "espdl.log").write_text(reference_uart().replace("type=Mul", "type=Add"))
            with self.assertRaisesRegex(ValueError, "espdl UART"):
                load(src)
            (src / "espdl.log").write_text(reference_uart())
            r["espdl"]["unlogged"] = True
            (src / "report.json").write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError, "espdl UART"):
                load(src)

    def test_html_embeds_only_data_and_keeps_reports_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            r = fixture()
            label = "</script><script>alert(1)</script>"
            r["input"] = label
            (src / "report.json").write_text(json.dumps(r))
            (src / "nomi.log").write_text(uart())
            out = src / "profile.html"
            with redirect_stdout(io.StringIO()):
                export_html([src], 2, out)
            text = out.read_text()
            self.assertNotIn(label, text)
            embedded = text.split('id="captures" type="application/json">', 1)[1].split("</script>", 1)[0]
            data = json.loads(embedded)[0]
            self.assertEqual(data["models"][0]["input"], label)
            self.assertEqual(data["models"][0]["ops"][0][:2], [0, "Conv 3x3 depthwise"])
            self.assertEqual(data["models"][0]["clean"], 120)
            self.assertEqual(data["models"][0]["core_times"], [200, 120])
            self.assertEqual(data["models"][0]["ops"][0][-2], [200, 120])
            self.assertEqual(data["models"][0]["profile"], 140)
            self.assertEqual(data["pairs"], 0)
            with self.assertRaises(FileExistsError):
                export_html([src], 2, out)

    def test_html_deltas_are_checked_and_never_align_different_packs(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            src = Path(tmp)
            a, b = [src / name for name in ("old", "new")]
            for folder in (a, b):
                folder.mkdir()
                (folder / "report.json").write_text(json.dumps(fixture()))
                (folder / "nomi.log").write_text(uart())

            def comparison(output):
                encoded = (
                    output.read_text()
                    .split('id="captures" type="application/json">', 1)[1]
                    .split("</script>", 1)[0]
                )
                return json.loads(encoded)[0]["models"][0]

            out = src / "same.html"
            export_html([b], 2, out, [a])
            self.assertEqual(comparison(out)["ops"][0][-1], 0)
            r = fixture()
            r["nomi"]["model_sha256"] = r["pack_sha256"] = "7" * 64
            (b / "report.json").write_text(json.dumps(r))
            (b / "nomi.log").write_text(uart().replace("a" * 64, "7" * 64))
            out = src / "different.html"
            with self.assertRaisesRegex(ValueError, "pack or plan"):
                export_html([b], 2, out, [a])
            self.assertFalse(out.exists())
            export_html([b], 2, out, [a], True)
            self.assertIsNone(comparison(out)["ops"][0][-1])
            self.assertEqual(comparison(out)["comparison"]["before"], 130)

    def test_input_width(self):
        self.assertEqual(pattern_bytes("fixed", 8, 2), bytes((0, 0, 37, 0, 9, 0, 46, 0)))
        self.assertEqual(pattern_bytes("edges", 68, 2)[-4:], b"\x00\x80\xff\x7f")
        with self.assertRaises(ValueError):
            pattern_bytes("fixed", 3, 2)
