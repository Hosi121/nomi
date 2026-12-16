import csv
import json
import subprocess
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import verify_budgets as budgets


class BudgetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        model = root / "p4/example.espdl"
        model.parent.mkdir()
        model.write_bytes(b"source")
        host = root / "host"
        host.write_bytes(b"compiler")
        self.args = Namespace(
            baseline=None,
            host=host,
            upstream=root,
            csv=root / "report.csv",
            chip="p4",
            filter="",
            percent=None,
            limits=None,
        )
        self.row = {
            "path": "p4/example.espdl",
            "model_sha256": budgets.sha(b"source"),
            "native": True,
            "host_plans": ["full", "small"],
            "input_element_bytes": 1,
            "output_bytes": 3,
            "output_sha256": budgets.sha(b"abc"),
        }
        path = root / "catalog.json"
        path.write_text(json.dumps({"revision": "rev", "models": [self.row]}))
        self.enterContext(patch.object(budgets, "CATALOG", path))
        self.compile = self.enterContext(
            patch.object(budgets, "compile_pack", side_effect=self.make_pack)
        )
        self.execute = self.enterContext(
            patch.object(budgets, "execute", side_effect=self.predict)
        )
        self.enterContext(patch("builtins.print"))
        self.prediction = b"abc"

    @staticmethod
    def make_pack(host, model, chip, plan, folder, *, arena_limit=None):
        if arena_limit is not None and arena_limit < 50:
            raise subprocess.CalledProcessError(
                1,
                [host, "compile-espdl-budget"],
                stderr=f"Error: no supported band plan fits {arena_limit} bytes (ordinary plan uses 101)\n",
            )
        size = 50 if arena_limit else 101 if plan == "small" else 151
        pack = folder / "test.q8"
        pack.write_bytes(bytes(size))
        return (
            pack,
            {
                "input_element_bytes": 1,
                "input_bytes": 8,
                "arena_bytes": size,
                "file_bytes": size,
                "ops": [{"JoinedPointwise": {"channels": [4, 6], "dst": {"len": 8}}}],
            },
            {"peak_live": size - 1},
        )

    def predict(self, host, command, pack, x, y):
        self.assertEqual(command, "run-quant")
        self.assertEqual(x.read_bytes(), budgets.pattern_bytes("fixed", 8, 1))
        self.assertFalse(y.exists())
        y.write_bytes(self.prediction)

    def test_minimum_anchor_rounds_down_and_reuses_only_identical_packs(self):
        self.args.limits = [49]
        self.args.percent = [90, 50]
        budgets.run(self.args)
        with self.args.csv.open() as f:
            a, b, c = csv.DictReader(f)
        self.assertEqual(
            [a["limit_bytes"], b["limit_bytes"], c["limit_bytes"]], ["90", "50", "49"]
        )
        self.assertEqual(
            [a["status"], b["status"], c["status"]], ["verified", "verified", "no-plan"]
        )
        self.assertEqual(a["conv_macs"], "80")
        self.assertEqual(a["output_sha256"], self.row["output_sha256"])
        self.assertEqual(a["pack_sha256"], b["pack_sha256"])
        self.assertEqual(c["output_sha256"], "")
        self.assertEqual(c["arena_bytes"], "")
        self.assertEqual(self.execute.call_count, 3)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            budgets.run(self.args)

    def test_compare_against_fixed_reference_sizes(self):
        self.args.percent = [75]
        self.args.baseline = self.root / "reference.csv"
        self.args.baseline.write_text(
            "catalog,chip,model,model_sha256,host_sha256,full_bytes,small_bytes\n"
            f"rev,p4,{self.row['path']},{self.row['model_sha256']},{'1' * 64},304,200\n"
        )
        budgets.run(self.args)
        with self.args.csv.open() as f:
            (result,) = csv.DictReader(f)
        self.assertEqual(result["limit_bytes"], "150")
        self.assertEqual(result["small_bytes"], "101")
        self.assertEqual(result["anchor_bytes"], "200")
        self.assertEqual(result["anchor_host_sha256"], "1" * 64)
        self.assertEqual(
            budgets.read_baseline(self.args.csv, "rev", [self.row]),
            {self.row["path"]: (200, "1" * 64)},
        )
        with self.assertRaisesRegex(ValueError, "source changed"):
            budgets.read_baseline(self.args.csv, "wrong", [self.row])
        with self.assertRaisesRegex(ValueError, "missing models"):
            budgets.read_baseline(
                self.args.csv, "rev", [{**self.row, "path": "absent"}]
            )
        with self.args.baseline.open("a") as f:
            f.write(
                f"rev,p4,{self.row['path']},{self.row['model_sha256']},{'1' * 64},304,201\n"
            )
        with self.assertRaisesRegex(ValueError, "conflicting"):
            budgets.read_baseline(self.args.baseline, "rev", [self.row])

    def test_compiler_errors_never_become_measurements(self):
        message = "Error: no supported band plan fits 50 bytes (ordinary plan uses 101)"
        for code, command, text in [
            (1, "inspect", message),
            (1, "compile-espdl-budget", "failure\n" + message),
            (1, "compile-espdl-budget", message.replace("50 bytes", "51 bytes")),
            (-9, "compile-espdl-budget", message),
        ]:
            self.compile.side_effect = subprocess.CalledProcessError(
                code, ["host", command], stderr=text
            )
            with self.assertRaises(subprocess.CalledProcessError):
                budgets.measure("host", None, "p4", self.row, "budget", set(), 50)

    def test_mismatch_or_corrupt_source_aborts_without_publishing(self):
        for self.prediction in [b"xyz", b"abcd"]:
            with self.assertRaisesRegex(ValueError, "output"):
                budgets.run(self.args)
            self.assertFalse(self.args.csv.exists())
        (self.root / self.row["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "source"):
            budgets.run(self.args)
        self.assertFalse(self.args.csv.exists())

    def test_invalid_targets_fail_before_compiling(self):
        for p, n in [
            ([101], None),
            ([0], None),
            ([75, 75], None),
            (None, [2**32]),
            (None, [-1]),
        ]:
            self.args.percent, self.args.limits = p, n
            with self.assertRaises(ValueError):
                budgets.run(self.args)
        self.compile.assert_not_called()
