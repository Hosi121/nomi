"""Check the shape, cost and phase boundaries used in the Depth profile."""

import hashlib
import io
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import depth_profile as depth
import profile_sd


def boot(skip):
    times = {
        "embedding": 5,
        "projection": 20,
        "attention": 45,
        "feed_forward": 29 if skip else 34,
        "depth_head": 10,
    }
    if skip:
        times["skip"] = 5
    return {
        "elapsed_us": 209688158,
        "stages": {
            name: {"elapsed_us": t, "read_us": 0, "write_us": 0}
            for name, t in times.items()
        },
    }


def replay_report():
    visits = {
        "input": 18,
        "gelu_libm": 12,
        "gelu": 12,
        "check": 16,
        "predict_dense": 4,
        "predict": 4,
        "output": 16,
    }
    samples = []
    for i, t in enumerate((800, 900, 700), start=1):
        phases = {
            key: {"visits": n, "read_us": 0, "write_us": 0, "elapsed_us": 100}
            for key, n in visits.items()
        }
        phases["gelu"]["elapsed_us"] = 60
        phases["predict"]["elapsed_us"] = t
        phases["predict_dense"]["elapsed_us"] = 1000
        samples.append(
            {
                "round": i,
                "cores": 2,
                "elapsed_us": 10_000 + (i - 2),
                "model_read": 37_000,
                "input_read": 4_746_240,
                "output_written": 4_348_416,
                "peak_rust_heap": 1_950_000,
                "stages": phases,
            }
        )
    return {
        "model": "depth-replay",
        "chip": "esp32p4",
        "samples": samples,
        "bytes": {"model.bin": 37_000, "input.bin": 4_746_240, "output.bin": 4_348_416},
    }


class DepthReplay(unittest.TestCase):
    def test_phase_medians_are_independent_of_the_overall_median(self):
        report = replay_report()
        self.assertEqual(
            depth.replay_pairs(report, 2), {"gelu": (100, 60), "predict": (1000, 800)}
        )
        with self.assertRaisesRegex(ValueError, "no 1-core"):
            depth.replay_pairs(report, 1)
        report["bytes"]["output.bin"] -= 4
        with self.assertRaisesRegex(ValueError, "fixture"):
            depth.replay_pairs(report, 2)

    def test_checks_every_boot_even_when_a_bad_sample_cannot_move_the_median(self):
        for name, field in [
            (None, "output_written"),
            ("predict_dense", "visits"),
            ("check", "visits"),
            ("gelu", "read_us"),
            ("predict", "write_us"),
            ("gelu_libm", "elapsed_us"),
        ]:
            report = replay_report()
            sample = report["samples"][-1]
            row = sample["stages"][name] if name else sample
            row[field] = 0 if row[field] else 1
            with (
                self.subTest(name=name, field=field),
                self.assertRaisesRegex(ValueError, "round 3"),
            ):
                depth.replay_pairs(report, 2)

    def test_one_slower_kernel_fails_the_raw_capture_gate(self):
        report = replay_report()
        err = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(profile_sd, "load", return_value=report),
            patch.object(profile_sd, "allocation_warnings", return_value=0),
            patch.object(
                sys, "argv", ["profile_sd", folder, "--max-regression-pct", "2"]
            ),
            redirect_stderr(err),
            redirect_stdout(io.StringIO()),
        ):
            for sample in report["samples"]:
                sample["stages"]["gelu"]["elapsed_us"] = 102
            profile_sd.main()
            for sample in report["samples"]:
                sample["stages"]["gelu"]["elapsed_us"] += 1
            with self.assertRaises(SystemExit):
                profile_sd.main()
            self.assertIn("gelu slowed by 3.000%", err.getvalue())
            report["model"] = "depth"
            with self.assertRaises(SystemExit):
                profile_sd.main()
            self.assertIn("needs --baseline", err.getvalue())


class DepthProfile(unittest.TestCase):
    def test_complete_matching_fp32_control_with_a_separate_timing_median(self):
        data = [
            f"nomi: fp32_rate chip=esp32s3 round={i} op={kind} cores={cores} "
            f"mac={cores * 7_077_888} us={t * scale} mhz=160"
            for i, t in enumerate((91000, 90000, 95000), 1)
            for kind, scale in (("register", 1), ("projection", 2))
            for cores in (1, 2)
        ]
        passed = "nomi: FP32 checks PASS"
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "guest.log"
            path.write_text("\n".join([*data, passed]))
            clock, rates = depth.control_rates(path, "esp32s3", 2)
            self.assertEqual(clock, 160)
            self.assertEqual(rates["projection"], 14_155_776 / 182_000)
            self.assertEqual(rates["register"], 14_155_776 / 91_000)
            self.assertEqual(
                depth.control_rates(path, "esp32s3", 1)[1]["register"],
                rates["projection"],
            )
            with self.assertRaisesRegex(ValueError, "esp32p4"):
                depth.control_rates(path, "esp32p4", 2)
            for corrupted in [
                data,
                [*data, passed, passed],
                [*data, "nomi: FAIL", passed],
                [*data[1:], passed],
                [*data, data[0], passed],
                [*data[:-1], data[-1].replace("160", "240"), passed],
                [*data[:-1], data[-1].replace("14155776", "7077888"), passed],
                [*data[:-1], data[-1].replace("190000", "0"), passed],
            ]:
                path.write_text("\n".join(corrupted))
                with self.assertRaises(ValueError):
                    depth.control_rates(path, "esp32s3", 2)

    def test_network_cost_includes_the_class_token_and_rounds_each_axis(self):
        work = depth.counts(518, 518)
        self.assertEqual(sum(work.values()), 57_633_767_040)
        self.assertEqual(work["attention"], 2 * 1370**2 * 64 * 6 * 12)
        self.assertEqual(work["feed_forward"], 2 * 1370 * 384 * 1536 * 12)
        self.assertEqual(depth.counts(14, 28)["decoder"], 16_744_704)
        self.assertEqual(depth.counts(14, 28), depth.counts(28, 14))

    def test_match_the_input_bytes_and_source_resolution(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "input.bin"
            data = struct.pack("<8s4I", b"NDRGB001", 3, 2, 518, 518) + bytes(18)
            path.write_bytes(data)
            sizes = {"input.bin": len(data), "output.bin": 24, "model.bin": 98_847_436}
            report = {
                "model": "depth",
                "bytes": sizes,
                "sha256": {"input.bin": hashlib.sha256(data).hexdigest()},
            }
            self.assertEqual(depth.geometry(report, path), (3, 2, 518, 518))
            path.write_bytes(data[:-1] + b"x")
            with self.assertRaisesRegex(ValueError, "disagrees"):
                depth.geometry(report, path)
            path.write_bytes(data)
            sizes["output.bin"] = 518**2 * 4
            with self.assertRaisesRegex(ValueError, "geometry"):
                depth.geometry(report, path)
            with self.assertRaisesRegex(ValueError, "Depth request"):
                depth.geometry({**report, "model": "attention"}, path)

    def test_combine_only_when_phase_boundaries_changed(self):
        old, new = boot(False), boot(True)
        work = depth.counts(518, 518)
        self.assertEqual(
            depth.costs(old, work, combine=True), depth.costs(new, work, combine=True)
        )
        new["stages"]["skip"]["read_us"] = 3
        row = depth.costs(new, work, combine=False)["decoder"]
        self.assertEqual(row, (work["decoder"], 15, 12))
        log = io.StringIO()
        with redirect_stdout(log):
            depth.display((512, 512, 518, 518), new, old)
        self.assertIn("274.85 nominal MMAC/s", log.getvalue())
        self.assertIn("ffn+decoder", log.getvalue())
        del new["stages"]["attention"]
        with self.assertRaisesRegex(ValueError, "missing Depth phase"):
            depth.costs(new, work, combine=False)
