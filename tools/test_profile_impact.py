import copy
import csv
import io
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from profile_impact import checked_capture, estimate, run_impact
from test_verify_profile import fixture


def replay(whole, index, time):
    r = copy.deepcopy(whole)
    r["isolated"] = {
        "index": index,
        "source_pack_sha256": whole["pack_sha256"],
        "source_input_sha256": whole["input_sha256"],
    }
    r["pack_sha256"] = "2" * 64
    r["input_sha256"] = "3" * 64
    r["graph"]["ops"] = [r["graph"]["ops"][index]]
    r["output_sha256"] = r["op_sha256"][index]
    r["op_sha256"] = [r["output_sha256"]]
    for row in r["nomi"]["samples"]:
        if row["kind"] == "clean":
            row["us"] = time
    return r


class ImpactTests(unittest.TestCase):
    def setUp(self):
        self.base = fixture()
        self.new = fixture()
        self.new["nomi"]["firmware_sha256"] = "9" * 64
        self.pair = replay(self.base, 0, 100), replay(self.new, 0, 50)

    def test_uses_one_real_frame_without_crediting_other_indices_or_overhead(self):
        # Two-core clean median is 120 us. Instrumented trial 3 took
        # 140 us, of which 120 us were spent in operator zero.
        result = estimate(self.base, [self.pair], 2)
        self.assertAlmostEqual(result["coverage_pct"], 100 * 120 / 140)
        self.assertAlmostEqual(result["estimated_us"], 120 * (1 - 0.5 * 120 / 140))
        self.assertIsNone(result["measured_us"])
        self.assertIsNone(result["rows"][1]["estimated_saved_us"])
        self.assertEqual(result["rows"][0]["trial"], 3)

    def test_includes_a_slowdown_and_keeps_observed_results_separate(self):
        second = replay(self.base, 1, 10), replay(self.new, 1, 20)
        result = estimate(self.base, [second, self.pair], 2, self.new)
        self.assertEqual(result["baseline_us"], result["measured_us"])
        self.assertAlmostEqual(result["estimated_us"], 120 * (1 - (60 - 15) / 140))
        self.assertLess(result["rows"][1]["estimated_saved_us"], 0)
        self.assertEqual(result["rows"][0]["instrumented_saved_us"], 0)

    def test_requires_matched_whole_model_operator_input_and_firmware(self):
        for path, value in (
            (("isolated", "source_pack_sha256"), "0" * 64),
            (("isolated", "source_input_sha256"), "0" * 64),
            (("isolated", "index"), 2),
            (("graph", "ops"), []),
            (("nomi", "firmware_sha256"), "0" * 64),
            (("nomi", "target"), {}),
            (("output_sha256",), "0" * 64),
            (("model_sha256",), "0" * 64),
            (("rounds",), 1),
            (("cores",), [2]),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                left, right = copy.deepcopy(self.pair)
                for report in (left, right):
                    target = report[path[0]] if len(path) == 2 else report
                    target[path[-1]] = value
                estimate(self.base, [(left, right)], 2)

    def test_rejects_replay_mixing_duplicate_indices_and_zero_time(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            estimate(self.base, [self.pair, self.pair], 2)
        with self.assertRaisesRegex(ValueError, "timer"):
            estimate(self.base, [(self.pair[0], replay(self.new, 0, 0))], 2)
        with self.assertRaisesRegex(ValueError, "firmware"):
            estimate(self.base, [self.pair], 2, self.base)
        extra = replay(self.base, 1, 10), replay(self.new, 1, 5)
        extra[1]["nomi"]["firmware_sha256"] = "4" * 64
        with self.assertRaisesRegex(ValueError, "firmware"):
            estimate(self.base, [self.pair, extra], 2)
        self.pair[1]["input_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "input_sha256"):
            estimate(self.base, [self.pair], 2)

    def test_requires_uart_directories_and_destination_checks(self):
        with self.assertRaisesRegex(ValueError, "UART"):
            checked_capture(Path(__file__))
        self.base.pop("op_sha256")
        with patch("profile_impact.load", return_value=self.base), self.assertRaisesRegex(ValueError, "check-ops"):
            checked_capture(Path(__file__).parent)

    def test_csv_keeps_unmeasured_operators_and_rejects_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "impact.csv"
            args = Namespace(baseline="base", pair=[("old", "new")], candidate="full", csv=path, cores=2, top=2)
            reports = {"base": self.base, "old": self.pair[0], "new": self.pair[1], "full": self.new}
            log = io.StringIO()
            with patch("profile_impact.checked_capture", side_effect=reports.__getitem__), redirect_stdout(log):
                run_impact(args)
                original = path.read_text()
                with self.assertRaises(FileExistsError):
                    run_impact(args)
            self.assertEqual(original, path.read_text())
            self.assertIn("measured minus estimate", log.getvalue())
            rows = list(csv.DictReader(io.StringIO(original)))
            self.assertEqual([r["index"] for r in rows], ["0", "1"])
            self.assertEqual(rows[1]["estimated_saved_us"], "")
