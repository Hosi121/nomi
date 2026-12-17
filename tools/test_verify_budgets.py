import csv
import json
import subprocess
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import verify_budgets as budgets


class CatalogBaselineTests(unittest.TestCase):
    def test_frozen_arena_sizes_cover_the_pinned_catalog_once(self):
        catalog = json.loads(budgets.CATALOG.read_text())
        path = budgets.CATALOG.with_name("espdl_arena.csv")
        sizes = budgets.read_baseline(path, catalog["revision"], catalog["models"])
        with path.open(newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), len(sizes))
        for row in rows:
            size, _ = sizes[row["model"]]
            self.assertEqual(size, min(int(row["full_bytes"]), int(row["small_bytes"])))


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
            stream=False,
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
        minimum = 30 if plan == "stream-budget" else 50
        if arena_limit is not None and arena_limit < minimum:
            raise subprocess.CalledProcessError(
                1,
                [host, f"compile-espdl-{plan}"],
                stderr=f"Error: no supported band plan fits {arena_limit} bytes (ordinary plan uses 101)\n",
            )
        size = (
            minimum if arena_limit else {"full": 151, "small": 101, "stream": 35}[plan]
        )
        streamed = plan in ("stream", "stream-budget")
        reads = (
            [
                {"ReadInput": {"dst": {"start": 0, "len": 5}, "offset": offset}}
                for offset in (0, 3)
            ]
            if streamed
            else []
        )
        pack = folder / "test.q8"
        pack.write_bytes(bytes(size))
        return (
            pack,
            {
                "input_element_bytes": 1,
                "input_bytes": 8,
                "streams_input": streamed,
                "rounding": "HalfEven",
                "outputs": [{"bytes": 3, "element_bytes": 1, "exponent": -5}],
                "arena_bytes": size,
                "file_bytes": size,
                "ops": [
                    *reads,
                    {"JoinedPointwise": {"channels": [4, 6], "dst": {"len": 8}}},
                ],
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
        self.assertEqual(c["stream_status"], "not-requested")
        self.assertEqual(c["stream_arena_bytes"], "")
        self.assertEqual(self.execute.call_count, 3)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            budgets.run(self.args)

    def enable_stream(self):
        self.args.stream = "stream"
        self.row["host_plans"].append("stream")
        budgets.CATALOG.write_text(
            json.dumps({"revision": "rev", "models": [self.row]})
        )

    def test_stream_is_a_distinct_option_and_never_replaces_the_resident_run(self):
        self.enable_stream()
        self.args.limits = [51, 35, 34]
        budgets.run(self.args)
        with self.args.csv.open() as f:
            a, b, c = csv.DictReader(f)
        self.assertEqual(
            [r["stream_status"] for r in (a, b, c)],
            ["verified", "verified", "over-limit"],
        )
        self.assertEqual(
            [r["status"] for r in (a, b, c)], ["verified", "no-plan", "no-plan"]
        )
        self.assertEqual(a["arena_bytes"], "50")
        self.assertNotEqual(a["pack_sha256"], a["stream_pack_sha256"])
        self.assertEqual(b["output_sha256"], "")
        self.assertEqual(b["stream_output_sha256"], self.row["output_sha256"])
        self.assertEqual(c["stream_arena_bytes"], "35")
        self.assertEqual(c["pressure"], "layout")
        self.assertEqual(self.execute.call_count, 4)
        self.assertEqual(self.compile.call_count, 6)

    def test_unavailable_stream_and_input_pressure(self):
        self.args.stream = "stream"
        self.args.limits = [8, 7]
        budgets.run(self.args)
        with self.args.csv.open() as f:
            a, b = csv.DictReader(f)
        self.assertEqual(a["stream_status"], "unsupported")
        self.assertEqual(b["stream_pack_sha256"], "")
        self.assertEqual(a["pressure"], "input-equals-limit")
        self.assertEqual(b["pressure"], "input-exceeds-limit")
        self.assertEqual(a["input_bytes"], "8")
        self.assertEqual(a["largest_output_bytes"], "3")
        self.assertEqual(self.compile.call_count, 4)
        io = {"input_bytes": 1, "outputs": [{"bytes": 7}, {"bytes": 5}]}
        self.assertEqual(budgets.pressure(6, io), "largest-output-exceeds-limit")
        self.assertEqual(budgets.pressure(7, io), "largest-output-equals-limit")
        self.assertEqual(budgets.pressure(8, io), "layout")

    def test_stream_budget_works_without_a_pair_and_counts_repeated_reads(self):
        self.args.stream = "stream-budget"
        self.args.limits = [55, 30, 29]
        budgets.run(self.args)
        with self.args.csv.open() as f:
            a, b, c = csv.DictReader(f)
        self.assertEqual(a["stream_plan"], "stream-budget")
        self.assertEqual(a["input_read_bytes"], "8")
        self.assertEqual(a["stream_input_read_bytes"], "10")
        self.assertEqual(a["stream_input_reads"], "2")
        self.assertEqual(b["status"], "no-plan")
        self.assertEqual(b["stream_status"], "verified")
        self.assertEqual(c["stream_status"], "no-plan")
        self.assertEqual(c["stream_input_read_bytes"], "")
        self.assertEqual(c["stream_output_sha256"], "")
        self.assertEqual(self.execute.call_count, 4)

    def test_nearby_keeps_failed_target_and_the_actual_replay_limit(self):
        self.args.stream = "stream-budget"
        self.args.limits = [29]
        self.args.nearby_steps = 4
        budgets.run(self.args)
        with self.args.csv.open() as f:
            (row,) = csv.DictReader(f)
        self.assertEqual((row["status"], row["stream_status"]), ("no-plan", "no-plan"))
        self.assertEqual((row["arena_bytes"], row["stream_arena_bytes"]), ("", ""))
        self.assertEqual(row["nearby_plan"], "stream-budget")
        self.assertEqual(row["nearby_compile_bytes"], "65")
        self.assertEqual(row["nearby_arena_bytes"], "30")
        self.assertEqual(row["nearby_extra_bytes"], "1")
        self.assertEqual(row["nearby_live_bytes"], "29")
        self.assertEqual(row["nearby_pack_sha256"], budgets.sha(bytes(30)))
        self.assertEqual(row["nearby_output_sha256"], self.row["output_sha256"])
        self.assertEqual(self.compile.call_count, 6)
        self.assertEqual(self.execute.call_count, 4)

    def test_another_limit_can_reveal_a_fit_without_reclassifying_a_miss(self):
        self.args.limits = [51, 70]
        self.args.nearby_steps = 1

        def nonmonotonic(*args, **kwargs):
            if kwargs.get("arena_limit") == 51:
                raise subprocess.CalledProcessError(
                    1,
                    [args[0], "compile-espdl-budget"],
                    stderr="Error: no supported band plan fits 51 bytes (ordinary plan uses 101)",
                )
            return self.make_pack(*args, **kwargs)

        self.compile.side_effect = nonmonotonic
        budgets.run(self.args)
        with self.args.csv.open() as f:
            a, b = csv.DictReader(f)
        self.assertEqual(a["status"], "no-plan")
        self.assertEqual(a["nearby_compile_bytes"], "70")
        self.assertEqual(a["nearby_extra_bytes"], "0")
        self.assertEqual(b["status"], "verified")
        self.assertEqual(b["nearby_plan"], "")
        self.assertEqual(self.compile.call_count, 4)

    def test_nearby_preserves_plain_stream_and_separates_input_pressure(self):
        self.enable_stream()
        self.args.limits = [7, 36]
        self.args.nearby_steps = 1
        budgets.run(self.args)
        with self.args.csv.open() as f:
            a, b = csv.DictReader(f)
        self.assertEqual(a["stream_status"], "over-limit")
        self.assertEqual(a["nearby_plan"], "stream")
        self.assertEqual(a["nearby_compile_bytes"], "")
        self.assertEqual(a["nearby_extra_bytes"], "28")
        self.assertEqual(b["nearby_extra_bytes"], "")
        io = {"input_bytes": 8, "outputs": [{"bytes": 3}]}
        self.assertEqual(budgets.pressure(7, io), "input-exceeds-limit")
        self.assertEqual(budgets.pressure(7, io, streamed=True), "layout")
        self.assertEqual(
            budgets.pressure(3, io, streamed=True), "largest-output-equals-limit"
        )

    def test_nearby_does_not_hide_a_replay_mismatch(self):
        self.args.limits = [49]
        self.args.nearby_steps = 1

        def fail_extra(host, command, pack, x, y):
            self.predict(host, command, pack, x, y)
            if pack.stat().st_size == 50:
                y.write_bytes(b"bad")

        self.execute.side_effect = fail_extra
        with self.assertRaisesRegex(ValueError, "output differs"):
            budgets.run(self.args)
        self.assertFalse(self.args.csv.exists())

    def test_invalid_probe_counts_do_not_compile(self):
        for steps in (-1, 33):
            self.args.nearby_steps = steps
            with self.assertRaisesRegex(ValueError, "--nearby-steps"):
                budgets.run(self.args)
        self.assertFalse(self.compile.called)

    def test_interface_drift_aborts_before_host_replay(self):
        self.enable_stream()

        def compile_with_drift(*args, **kwargs):
            pack, meta, report = self.make_pack(*args, **kwargs)
            if args[3] == mode:
                meta.update(drift)
            return pack, meta, report

        self.compile.side_effect = compile_with_drift
        for mode, drift, message in [
            ("stream", {"streams_input": False}, "input mode"),
            ("budget", {"input_bytes": 16}, "input_bytes"),
            (
                "small",
                {"outputs": [{"bytes": 3, "element_bytes": 1, "exponent": -4}]},
                "outputs",
            ),
            ("full", {"rounding": "HalfUp"}, "rounding"),
            ("full", {"stateful": True}, "stateful"),
            ("stream", {"outputs": [{"bytes": 2}]}, "catalog"),
        ]:
            with self.subTest(mode=mode, drift=drift):
                with self.assertRaisesRegex(ValueError, message):
                    budgets.run(self.args)
                self.assertFalse(self.args.csv.exists())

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
