"""Fail a matrix with missing inputs, unverifiable logs, or mixed builds."""

import csv
import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from inference_profile import validate
from profile_matrix import captures, collect, pattern_hashes, run_matrix, summarize
from test_verify_profile import paired_fixture, reference_uart, uart


class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.model = {
            "path": "models/test/models/s3/model.espdl",
            "model_sha256": "e" * 64,
            "input_element_bytes": 1,
            "output_bytes": 4,
            "output_sha256": "c" * 64,
        }
        self.photo = "7" * 64
        self.pins = {"e" * 64: {self.photo: ("photo", "c" * 64)}}
        self.series = []
        for digest in [*pattern_hashes(4, 1), self.photo]:
            r = paired_fixture()
            # File names and display labels are not evidence of input identity.
            r["model"] = "wrong.espdl"
            r["input_sha256"] = r["nomi"]["input_sha256"] = r["espdl"]["input_sha256"] = digest
            self.series.append((Path(digest), validate(r)))

    def measure(self, series=None):
        return collect([self.model], self.pins, self.series if series is None else series, 2)

    def write(self, root):
        for path, r in self.series:
            directory = root / path
            directory.mkdir()
            (directory / "report.json").write_text(json.dumps(r))
            for engine, log in (("nomi", uart()), ("espdl", reference_uart())):
                (directory / f"{engine}.log").write_text(log.replace("b" * 64, r["input_sha256"]))

    def test_hashes_and_change_from_fixed_input(self):
        edited = self.series[-1][1]
        for frame in edited["nomi"]["samples"]:
            if frame["kind"] == "ops" and frame["cores"] == 2:
                frame["ops_us"][0] -= 35
        rows = self.measure()
        self.assertEqual({r["input"] for r in rows}, {"photo", "fixed", "random", "edges", "zeros"})
        (photo,) = [r for r in rows if r["real"]]
        self.assertEqual(photo["model"], "model.espdl")
        self.assertEqual(photo["input_sha256"], self.photo)
        self.assertEqual((photo["nomi_min_us"], photo["nomi_us"], photo["nomi_max_us"]), (115, 120, 121))
        self.assertEqual(
            (photo["moved_op"], photo["moved_delta_us"], photo["moved_ranges_overlap"]), (0, -35, False)
        )
        self.assertEqual(photo["delta_vs_fixed_us"], 0)
        self.assertEqual(photo["speedup"], 1)
        self.assertEqual(photo["espdl_staged_us"], 130)

    def test_missing_duplicate_and_unrecognized_tensors(self):
        for series, error in (
            ([], "no measurements"),
            (self.series[1:], "missing fixed"),
            (self.series[:-1], "missing photo"),
            (self.series + self.series[:1], "duplicate input"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.measure(series)
        self.series[-1][1]["input_sha256"] = "4" * 64
        with self.assertRaisesRegex(ValueError, "unrecognized input"):
            self.measure()

    def test_pinned_model_and_output_checks(self):
        self.model["output_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "fixed differs"):
            self.measure()
        self.model["output_sha256"] = "c" * 64
        self.pins["e" * 64][self.photo] = ("photo", "0" * 64)
        with self.assertRaisesRegex(ValueError, "photo differs"):
            self.measure()
        self.pins.clear()
        with self.assertRaisesRegex(ValueError, "no pinned real input"):
            self.measure()

    def test_no_mixing_and_no_missing_checks(self):
        r = self.series[-1][1]
        for record, key, value in (
            (r, "host_sha256", "3" * 64),
            (r, "emulator_sha256", "4" * 64),
            (r, "pack_sha256", "1" * 64),
            (r, "plan", "small"),
            (r, "rounds", 2),
            (r, "cores", [2]),
            (r["nomi"], "firmware_sha256", "2" * 64),
            (r["espdl"], "firmware_sha256", "1" * 64),
            (r["nomi"], "target", {}),
        ):
            with (
                self.subTest(key=key),
                patch.dict(record, {key: value}),
                self.assertRaisesRegex(ValueError, key),
            ):
                self.measure()
        for key, error in (("op_sha256", "check-ops"), ("espdl", "missing ESP-DL")):
            with patch.dict(r), self.assertRaisesRegex(ValueError, error):
                del r[key]
                self.measure()
        for _, report in self.series:
            report["rounds"] = 1
        with self.assertRaisesRegex(ValueError, "three clean runs"):
            self.measure()

    def test_logs_are_replayed_and_failures_block_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root)
            self.assertEqual(len(self.measure(captures([root]))), 5)
            log = root / self.photo / "espdl.log"
            original = log.read_text()
            log.write_text(original.replace("us=200 ", "us=250 "))
            with self.assertRaisesRegex(ValueError, "espdl UART"):
                self.measure(captures([root]))
            log.write_text(original)
            (root / "failure.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "failed measurement"):
                self.measure(captures([root]))

    def test_model_weight_does_not_depend_on_number_of_clips(self):
        rows = self.measure()
        real = next(r for r in rows if r["real"])
        for ratio in (1, 4, 16):
            rows.append(dict(real, model_sha256="f" * 64, speedup=ratio))
        with redirect_stdout(io.StringIO()):
            win_rate, speed = summarize(rows, 2)
        self.assertEqual(win_rate, 0.5)
        self.assertAlmostEqual(speed, 2)

    def test_thresholds_after_validation_and_exclusive_csv(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            self.write(root)
            catalog = root / "catalog.json"
            catalog.write_text(json.dumps({"models": [self.model]}))
            args = Namespace(
                sources=[root],
                top=1,
                cores=2,
                chip="s3",
                filter="model.espdl",
                min_speedup=1.2,
                min_win_rate=0.9,
                csv=root / "matrix.csv",
            )
            with (
                patch("profile_matrix.CATALOG", catalog),
                patch("profile_matrix.real_inputs", return_value=self.pins),
            ):
                with self.assertRaisesRegex(ValueError, "target missed on s3"):
                    run_matrix(args)
                self.assertEqual(len(list(csv.DictReader(args.csv.read_text().splitlines()))), 5)
                with self.assertRaises(FileExistsError):
                    run_matrix(args)
                args.csv = root / "invalid.csv"
                args.min_speedup = float("nan")
                with self.assertRaisesRegex(ValueError, "finite"):
                    run_matrix(args)
                args.min_speedup = args.min_win_rate = 0
                (root / self.photo / "report.json").unlink()
                with self.assertRaisesRegex(ValueError, "missing photo"):
                    run_matrix(args)
                self.assertFalse(args.csv.exists())
