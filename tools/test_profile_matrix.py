"""Fail a matrix with missing inputs, unverifiable logs, or mixed builds."""

import csv
import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from inference_profile import validate
from prepare_profile_photo import example
from profile_matrix import (
    benchmark_markdown,
    captures,
    collect,
    compare_matrices,
    coverage,
    estimate_categories,
    matrix_dataset,
    memory_peaks,
    pattern_hashes,
    real_inputs,
    run_matrix,
    shape_costs,
    shape_variant,
    show_coverage,
    staged_target,
    summarize,
)
from run_profile_matrix import attach_full_runs, run, run_one, workloads
from test_verify_profile import paired_fixture, reference_uart, uart
from verify_espdl_catalog import CATALOG
from verify_profile import reuse


class MatrixTests(unittest.TestCase):
    def test_tuning_limits_fail_before_preparation(self):
        args = Namespace(
            jobs=1, timeout=60, rounds=3, tune=False, max_arena_bytes=100,
            min_worker_stack_bytes=None, max_pack_bytes=None, max_regret_pct=None,
        )
        with self.assertRaisesRegex(ValueError, "require --tune"):
            run(args)
        args.tune = True
        for value in (-1, float("nan"), float("inf")):
            args.max_regret_pct = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "nonnegative|finite"):
                run(args)

    def test_every_catalog_export_has_the_expected_real_inputs(self):
        models = json.loads(CATALOG.read_text())["models"]
        pins = real_inputs(CATALOG.parent)
        self.assertEqual(set(pins), {m["model_sha256"] for m in models})
        for model in models:
            name = Path(model["path"]).stem
            real = pins[model["model_sha256"]]
            expected = {"audio_a.wav", "audio_b.wav", "audio_c.wav"} if name.startswith("sv_tdnn_") else {"photo"}
            self.assertCountEqual([label for label, _ in real.values()], expected, name)
            for digest, (_, output) in real.items():
                self.assertRegex(digest, "^[0-9a-f]{64}$")
                self.assertRegex(output, "^[0-9a-f]{64}$")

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

    def test_coverage_checks_a_partial_series_even_without_fixed(self):
        cases = coverage([self.model], self.pins, self.series[1:], 2)["s3"]
        self.assertEqual((cases["verified"], cases["expected"]), (4, 5))
        self.assertEqual((cases["real_verified"], cases["real_expected"]), (1, 1))
        self.assertEqual(cases["missing"], {self.model["path"]: ["fixed"]})
        with self.assertRaisesRegex(ValueError, "duplicate input"):
            coverage([self.model], self.pins, self.series[1:] + self.series[1:2], 2)
        self.series[-1][1]["output_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "photo differs"):
            coverage([self.model], self.pins, self.series[-1:], 2)

    def test_coverage_requires_uart_and_does_not_count_an_orphan_checkpoint(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("profile_matrix.selected_models", return_value=[self.model]),
            patch("profile_matrix.real_inputs", return_value=self.pins),
        ):
            root = Path(tmp)
            args = Namespace(sources=[root], cores=2, json=True)
            (root / "nomi.checkpoint").write_text("partial")
            with redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as stopped:
                show_coverage(args)
            self.assertEqual(stopped.exception.code, 1)
            empty = json.loads(out.getvalue())
            self.assertFalse(empty["complete"])
            self.assertEqual(empty["chips"]["s3"]["verified"], 0)
            self.assertEqual(len(empty["chips"]["s3"]["missing"][self.model["path"]]), 5)
            self.write(root)
            with redirect_stdout(io.StringIO()) as out:
                show_coverage(args)
            self.assertTrue(json.loads(out.getvalue())["complete"])
            log = root / self.photo / "espdl.log"
            original = log.read_bytes()
            log.write_text("incomplete")
            with self.assertRaisesRegex(ValueError, "completion marker"):
                show_coverage(args)
            log.write_bytes(original)
            (root / "failure.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "failed measurement"):
                show_coverage(args)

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

    def test_markdown_counts_clips_for_the_gate_but_weights_exports_for_the_mean(self):
        photos = self.measure()
        photo = next(r for r in photos if r["real"])
        clips = [
            dict(photo, chip="p4", model="speech.espdl", model_sha256="f" * 64,
                 input=f"{i}.wav", speedup=x, staged_speedup=x, espdl_staged_us=x * 130)
            for i, x in enumerate([1, 4, 16])
        ]
        groups = {"s3": photos, "p4": clips}
        table = benchmark_markdown(groups, 4)
        self.assertIn("| Combined | 1 / 2 | 2.000× | 2.000× | 2 / 4 |", table)
        self.assertIn("| P4 | 1 / 1 | 4.000× | 4.000× | 2 / 3 |", table)
        self.assertEqual(table.count(".wav`"), 3)
        self.assertNotIn("fixed", table)
        self.assertIn("0.130 | 0.520 | 4.000×", table)
        self.assertIn("| Combined | 1 / 2 | 2.000× | 2.000× | 4 |", benchmark_markdown(groups, 0))
        self.assertNotIn("Combined", benchmark_markdown({"s3": photos}, 0))
        for key in ("host_sha256", "emulator_sha256", "rounds", "plan", "cores"):
            with self.subTest(key=key):
                mixed = {"p4": [dict(r, **{key: "other"}) for r in clips], "s3": photos}
                self.assertNotIn("Combined", benchmark_markdown(mixed, 0))

    def test_estimates_count_absent_categories_and_preserve_model_weights(self):
        rows = self.measure()
        photo = next(row for row in rows if row["real"])
        reports = {(photo["model_sha256"], self.photo): self.series[-1]}
        # The photo uses 120 us of a 140 us instrumented frame for the
        # convolution. All three clips spend zero time in this category.
        for clip in "abc":
            row = dict(photo, model_sha256="f" * 64, input_sha256=clip * 64, input=clip, speedup=0.9)
            rows.append(row)
            report = paired_fixture()
            report["graph"]["ops"][0] = {"Copy": {}}
            reports[row["model_sha256"], row["input_sha256"]] = (Path(clip), report)
        by_name = {r["category"]: r for r in estimate_categories(rows, reports, 2)}
        conv = by_name["Conv 3x3 depthwise"]
        self.assertEqual((conv["models"], conv["affected_models"], conv["estimated_wins"]), (2, 1, 1))
        self.assertEqual((conv["example_input"], conv["example_op"], conv["example_us"]), ("photo", 0, 120))
        self.assertAlmostEqual(conv["mean_share_pct"], 50 * 120 / 140)
        self.assertAlmostEqual(conv["measured_speedup"], 0.9**0.5)
        self.assertAlmostEqual(conv["estimated_speedup"], (0.9 * 140 / 80) ** 0.5)

    def test_shapes_weight_models_once_and_report_aggregate_work_per_guest_cycle(self):
        rows = self.measure()
        photo = next(r for r in rows if r["real"])
        reports = {}
        # The photo runs two identical operations. Three clips share the
        # same geometry, but only the first two have a lookup table.
        for index, name in enumerate(("photo", "a", "b", "c")):
            row = photo if not index else dict(photo, model_sha256="f" * 64, input_sha256=name * 64, input=name)
            if index:
                rows.append(row)
            report = paired_fixture()
            attrs = report["graph"]["ops"][0]["Conv"]
            attrs.update(stride=[1, 1], pad=[1, 1], shifts={"len": 4}, lut=None)
            if index in (1, 2):
                attrs["lut"] = {"start": index * 1024, "len": 256}
            if not index:
                report["graph"]["ops"][1] = deepcopy(report["graph"]["ops"][0])
            for frame in report["nomi"]["samples"]:
                if frame["kind"] == "ops" and index == 2:
                    frame["ops_us"][0] = 0
            reports[row["model_sha256"], row["input_sha256"]] = (Path(name), report)
        costs = shape_costs(rows, reports)
        direct, table = [r for r in costs if r["category"] == "Conv 3x3 depthwise"]
        self.assertEqual((direct["shape"], direct["models"], direct["affected_models"]),
                         ("1x1x4->4 s1x1", 2, 2))
        self.assertEqual((direct["calls"], direct["macs_per_call"], direct["zero_us_calls"]), (3, 4, 0))
        self.assertAlmostEqual(direct["macs_per_cycle"], 12 / (160 * direct["total_us"]))
        self.assertAlmostEqual(direct["mean_share_pct"], 50 * (direct["total_us"] - 80) / 140)
        self.assertIn("activation=none", direct["variant"])
        self.assertIn("activation=compact", table["variant"])
        self.assertEqual((table["calls"], table["zero_us_calls"]), (2, 1))
        self.assertIsNone(table["macs_per_cycle"])
        self.assertAlmostEqual(table["mean_share_pct"], 50 * 120 / (140 * 3))
        self.assertEqual((table["example_input"], table["example_op"], table["example_us"]), ("a", 0, 120))
        self.assertLess(sum(r["mean_share_pct"] for r in costs), 100)

    def test_shape_variants_distinguish_relu_and_both_lookup_layouts(self):
        spans = [None, {"start": 0, "len": 0}, {"start": 0, "len": 256}, {"start": 3, "len": 1021}]
        self.assertEqual([shape_variant({"lut": span}) for span in spans],
                         ["activation=none", "activation=relu", "activation=compact", "activation=interleaved"])
        with self.assertRaisesRegex(ValueError, "unknown activation"):
            shape_variant({"lut": {"start": 1, "len": 0}})

    def test_html_groups_real_inputs_and_links_to_the_matching_case(self):
        # The log's free-form model label must not replace the pinned name.
        for index, (path, report) in enumerate(self.series[:2]):
            report = deepcopy(report)
            digest = "89"[index] * 64
            report["input_sha256"] = report["nomi"]["input_sha256"] = report["espdl"]["input_sha256"] = digest
            self.pins["e" * 64][digest] = (f"clip-{index}", "c" * 64)
            for frame in report["nomi"]["samples"]:
                if frame["cores"] == 2:
                    if frame["kind"] == "clean":
                        frame["us"] *= 2 ** (index + 1)
                    if frame["kind"] == "ops":
                        frame["ops_us"][0] += index * 10
            self.series.append((Path(digest), report))
        rows = self.measure()
        inputs = {(r["model_sha256"], r["input_sha256"]): (p, r) for p, r in self.series}
        data = matrix_dataset(rows, inputs, None, estimate_categories(rows, inputs, 2))
        self.assertEqual((data["pairs"], data["inputs"], data["real"]), (1, 7, 3))
        self.assertAlmostEqual(data["ratio"], 0.5)
        model, = data["models"]
        self.assertEqual(model["name"], "model")
        self.assertAlmostEqual(model["clean"], 240)
        self.assertEqual([s["input"] for s in model["inputs"][:3]], ["clip-0", "clip-1", "photo"])
        self.assertEqual(data["priorities"][0][-3:], ["model", 0, "clip-1"])
        self.assertEqual(model["inputs"][1]["moved"], 0)
        self.assertEqual(model["inputs"][1]["moved_delta"], 10)

    def options(self, root):
        return Namespace(
            sources=[root],
            top=1,
            cores=2,
            chip="s3",
            filter="model.espdl",
            min_speedup=0,
            min_staged_speedup=0,
            min_win_rate=0,
            max_arena_bytes=None,
            max_pack_bytes=None,
            min_worker_stack_bytes=None,
            csv=root / "matrix.csv",
            html=None,
            baseline=None,
            require_new_firmware=False,
            allow_plan_change=False,
            max_regression_pct=None,
            estimate_op_speedup=None,
            estimates_csv=None,
            shapes_csv=None,
            markdown=None,
        )

    def test_staged_target_catches_one_slow_clip_and_ignores_synthetic_inputs(self):
        common = {"chip": "p4", "model": "speech", "real": True, "espdl_staged_us": 1200}
        rows = [
            dict(common, input="first", nomi_staged_us=500, staged_speedup=2.4),
            dict(common, input="second", nomi_staged_us=1200, staged_speedup=1.0),
            dict(common, input="edges", real=False, nomi_staged_us=2400, staged_speedup=0.5),
        ]
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertIsNone(staged_target(rows, 1.0, 1))
            self.assertIn("1/2 real inputs below 1.2x", staged_target(rows, 1.2, 1))
        self.assertIn("speech second", output.getvalue())
        self.assertIn("save 0.200 ms incl. input", output.getvalue())
        self.assertNotIn("edges", output.getvalue())

    def test_staged_gate_preserves_evidence_and_rejects_invalid_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            self.write(root)
            args = self.options(root)
            catalog = root / "catalog.json"
            catalog.write_text(json.dumps({"models": [self.model]}))
            with (
                patch("profile_matrix.CATALOG", catalog),
                patch("profile_matrix.real_inputs", return_value=self.pins),
            ):
                for value in (-1, float("nan"), float("inf")):
                    args.min_staged_speedup = value
                    with self.assertRaisesRegex(ValueError, "--min-staged-speedup"):
                        run_matrix(args)
                self.assertFalse(args.csv.exists())
                args.min_staged_speedup = 1.1
                args.markdown = root / "results.md"
                with self.assertRaisesRegex(ValueError, "1/1 real inputs below 1.1x"):
                    run_matrix(args)
                self.assertIn("| S3 | 0 / 1 | 1.000× | 1.000× | 0 / 1 |", args.markdown.read_text())
                args.csv = None
                with self.assertRaises(FileExistsError):
                    run_matrix(args)
                args.csv = root / "matrix.csv"
                rows = list(csv.DictReader(args.csv.read_text().splitlines()))
                self.assertEqual(len(rows), 5)
                self.assertEqual(float(rows[0]["staged_speedup"]), 1.0)

    def test_comparison_requires_unchanged_reference_and_matching_protocol(self):
        rows = self.measure()
        baseline = {(r["model_sha256"], r["input_sha256"]): (p, r) for p, r in self.series}
        other = deepcopy(baseline)
        with self.assertRaisesRegex(ValueError, "same Nomi firmware"):
            compare_matrices(rows, baseline, other, False, True)
        r = other["e" * 64, self.photo][1]
        for record, key, new in (
            (r["espdl"], "firmware_sha256", "0" * 64),
            (r["espdl"], "target", {}),
            (r, "emulator_sha256", "0" * 64),
            (r, "op_sha256", []),
        ):
            with patch.dict(record, {key: new}), self.assertRaises(ValueError):
                compare_matrices(rows, baseline, other, True, False)
        with self.assertRaisesRegex(ValueError, "incomparable matrix inputs"):
            compare_matrices(rows, baseline, {}, True, False)

    def test_repacking_uses_staged_times_and_skips_operator_matching(self):
        rows = self.measure()
        baseline = {(r["model_sha256"], r["input_sha256"]): (p, r) for p, r in self.series}
        for _, r in baseline.values():
            r["graph"]["ops"][0] = {"Attention": {"wide": False}}
        other = deepcopy(baseline)
        for _, r in other.values():
            r["pack_sha256"] = "7" * 64
            # The large, unchanged calculation must not mask the lookup delta.
            r["graph"]["ops"][0] = {"BlockedKeyValueAttention": {"wide": False}}
            for frame in r["nomi"]["samples"]:
                frame["input_us"] += 8
                if frame["kind"] == "ops":
                    frame["ops_us"][1] -= 4
        with self.assertRaisesRegex(ValueError, "pack or plan"):
            compare_matrices(rows, baseline, other, False, False)
        compare_matrices(rows, baseline, other, True, False)
        for r in rows:
            self.assertEqual(
                (r["comparison"], r["before_us"], r["after_us"]),
                ("incl. input", 130, 138),
            )
            self.assertEqual((r["changed_category"], r["category_change_us"]), ("Wide.Lookup", -4))
            self.assertEqual(r["changed_op"], "")
            self.assertFalse(r["ranges_overlap"])

    def test_baseline_verifies_both_log_sets_before_checking_synthetic_regressions(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            old, new = root / "old", root / "new"
            old.mkdir()
            new.mkdir()
            self.write(old)
            for _, report in self.series:
                report["nomi"]["firmware_sha256"] = "2" * 64
            self.write(new)
            # Change the fixed sample only. Both its report and UART must agree.
            directory = new / self.series[0][0]
            path = directory / "report.json"
            r = json.loads(path.read_text())
            for frame in r["nomi"]["samples"]:
                if frame["cores"] == 2 and frame["kind"] == "clean":
                    frame["us"] += 12
            path.write_text(json.dumps(r))
            catalog = root / "catalog.json"
            catalog.write_text(json.dumps({"models": [self.model]}))
            args = self.options(new)
            args.max_regression_pct = 9.9
            args.require_new_firmware = True
            with (
                patch("profile_matrix.CATALOG", catalog),
                patch("profile_matrix.real_inputs", return_value=self.pins),
            ):
                with self.assertRaisesRegex(ValueError, "require --baseline"):
                    run_matrix(args)
                args.baseline = [old]
                args.html = root / "matrix.html"
                with self.assertRaisesRegex(ValueError, "nomi UART"):
                    run_matrix(args)
                self.assertFalse(args.csv.exists())
                self.assertFalse(args.html.exists())
                log = directory / "nomi.log"
                lines = log.read_text()
                for t in (120, 121, 115):
                    lines = lines.replace(f"kind=clean us={t} ", f"kind=clean us={t + 12} ")
                log.write_text(lines)
                directory.rename(new / "unrelated-name")
                with self.assertRaisesRegex(ValueError, "fixed.*10.000%"):
                    run_matrix(args)
                rows = list(csv.DictReader(args.csv.read_text().splitlines()))
                fixed = next(r for r in rows if r["input"] == "fixed")
                self.assertEqual((fixed["comparison"], fixed["change_us"]), ("clean", "12"))
                data, = json.loads(
                    args.html.read_text().split('id="captures" type="application/json">', 1)[1].split("</script>", 1)[0]
                )
                self.assertEqual(data["inputs"], 5)
                model, = data["models"]
                self.assertEqual(model["comparison"]["percent"], 0)
                self.assertEqual(model["inputs"][1]["comparison"]["percent"], 10)
                args.html = None
                args.csv = None
                args.max_regression_pct = 10
                run_matrix(args)
                (old / self.photo / "nomi.log").unlink()
                with self.assertRaises((ValueError, FileNotFoundError)):
                    run_matrix(args)

    def test_memory_limits_cover_synthetic_cases_and_the_selected_core_count(self):
        rows = self.measure()
        edge = next(row for row in rows if row["input"] == "edges")
        edge["worker_free_bytes"] = 1
        limits = {"arena_bytes": edge["arena_bytes"], "pack_bytes": edge["pack_bytes"], "worker_free_bytes": 2}
        arena, pack, stack = memory_peaks(rows, limits)
        self.assertEqual((arena["missed"], pack["missed"]), (0, 0))
        self.assertEqual((stack["input"], stack["bytes"], stack["missed"]), ("edges", 1, 1))
        single = collect([self.model], self.pins, self.series, 1)
        self.assertEqual([m["field"] for m in memory_peaks(single, limits)], ["arena_bytes", "pack_bytes"])

    def test_over_budget_matrix_preserves_measured_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            self.write(root)
            catalog = root / "catalog.json"
            catalog.write_text(json.dumps({"models": [self.model]}))
            args = self.options(root)
            args.html = root / "memory.html"
            args.max_pack_bytes = -1
            with (
                patch("profile_matrix.CATALOG", catalog),
                patch("profile_matrix.real_inputs", return_value=self.pins),
            ):
                with self.assertRaisesRegex(ValueError, "nonnegative"):
                    run_matrix(args)
                self.assertFalse(args.html.exists())
                args.max_pack_bytes = args.max_arena_bytes = 0
                args.min_worker_stack_bytes = 4097
                with self.assertRaisesRegex(ValueError, "worker_free_bytes.*5/5 inputs below 4097 B"):
                    run_matrix(args)
                rows = list(csv.DictReader(args.csv.read_text().splitlines()))
                self.assertEqual(int(rows[0]["pack_bytes"]), self.series[0][1]["graph"]["file_bytes"])
                text = args.html.read_text().split('type="application/json">')[1].split("</script>")[0]
                data, = json.loads(text)
                self.assertEqual([m["missed"] for m in data["memory"]], [5, 5, 5])

    def test_thresholds_after_validation_and_exclusive_csv(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            self.write(root)
            catalog = root / "catalog.json"
            catalog.write_text(json.dumps({"models": [self.model]}))
            args = self.options(root)
            args.min_speedup, args.min_win_rate = 1.2, 0.9
            args.estimates_csv = root / "estimates.csv"
            args.shapes_csv = root / "shapes.csv"
            with (
                patch("profile_matrix.CATALOG", catalog),
                patch("profile_matrix.real_inputs", return_value=self.pins),
            ):
                with self.assertRaisesRegex(ValueError, "requires --estimate-op-speedup"):
                    run_matrix(args)
                for factor in (1, 0, -1, float("nan"), float("inf")):
                    args.estimate_op_speedup = factor
                    with self.assertRaisesRegex(ValueError, "greater than 1"):
                        run_matrix(args)
                args.estimate_op_speedup = 2
                with patch.object(args, "html", args.csv), self.assertRaisesRegex(ValueError, "distinct"):
                    run_matrix(args)
                with patch.object(args, "estimates_csv", args.csv), self.assertRaisesRegex(ValueError, "distinct"):
                    run_matrix(args)
                with patch.object(args, "shapes_csv", args.csv), self.assertRaisesRegex(ValueError, "distinct"):
                    run_matrix(args)
                with patch.object(args, "markdown", args.csv), self.assertRaisesRegex(ValueError, "distinct"):
                    run_matrix(args)
                # The estimate exceeds the target. The measured result must still fail.
                with self.assertRaisesRegex(ValueError, "target missed on s3"):
                    run_matrix(args)
                predictions = list(csv.DictReader(args.estimates_csv.read_text().splitlines()))
                self.assertEqual(predictions[0]["category"], "Conv 3x3 depthwise")
                self.assertAlmostEqual(float(predictions[0]["estimated_speedup"]), 1.75)
                shapes = list(csv.DictReader(args.shapes_csv.read_text().splitlines()))
                self.assertEqual(shapes[0]["shape"], "1x1x4")
                self.assertAlmostEqual(float(shapes[0]["mean_share_pct"]), 100 * 120 / 140)
                self.assertEqual(shapes[0]["macs_per_cycle"], "")
                args.shapes_csv = None
                self.assertEqual(len(list(csv.DictReader(args.csv.read_text().splitlines()))), 5)
                with self.assertRaises(FileExistsError):
                    run_matrix(args)
                args.estimates_csv = None
                with self.assertRaises(FileExistsError):
                    run_matrix(args)
                args.csv = root / "invalid.csv"
                args.min_speedup = float("nan")
                with self.assertRaisesRegex(ValueError, "finite"):
                    run_matrix(args)
                args.min_speedup = args.min_win_rate = 0
                args.markdown = root / "invalid.md"
                (root / self.photo / "report.json").unlink()
                with self.assertRaisesRegex(ValueError, "missing photo"):
                    run_matrix(args)
                self.assertFalse(args.csv.exists())
                self.assertFalse(args.markdown.exists())

    def test_real_capture_reuse_requires_the_same_bytes_and_golden_output(self):
        data = b"real"
        self.photo = sha256(data).hexdigest()
        r = self.series[-1][1]
        r["input_sha256"] = r["nomi"]["input_sha256"] = r["espdl"]["input_sha256"] = self.photo
        self.series[-1] = (Path(self.photo), r)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary, src = root / "firmware", root / "photo"
            binary.write_bytes(b"build")
            src.write_bytes(data)
            build = sha256(binary.read_bytes()).hexdigest()
            r["nomi"]["firmware_sha256"] = r["espdl"]["firmware_sha256"] = build
            r["host_sha256"] = r["emulator_sha256"] = build
            self.write(root)
            args = Namespace(
                esp_emu="esp-emu",
                chip="s3",
                model=Path(r["model"]),
                input=src,
                host=binary,
                image=binary,
                reference_image=binary,
                output=root / "copy",
                cores="both",
                check_ops=True,
                reference_ops=True,
                rounds=3,
                plan="full",
            )
            pin = (self.photo, r["output_sha256"])
            with patch("verify_profile.shutil.which", return_value=str(binary)):
                reuse(args, root / self.photo, self.model, real_pin=pin)
                self.assertTrue((args.output / "report.json").exists())
                args.output = root / "rejected"
                with self.assertRaisesRegex(ValueError, "output_sha256"):
                    reuse(args, root / self.photo, self.model, real_pin=(self.photo, "0" * 64))
                src.write_bytes(b"fake")
                with self.assertRaisesRegex(ValueError, "pinned input"):
                    reuse(args, root / self.photo, self.model, real_pin=pin)
                self.assertFalse(args.output.exists())

    def test_attach_full_runs_uses_verified_inputs_and_requires_one_capture_per_case(self):
        task = Namespace(model=Path(self.model["path"]), cores="both")
        tasks = [(task, self.model, self.pins[self.model["model_sha256"]])]
        fixed, *_, photo = self.series
        attach_full_runs(tasks, reversed(self.series))
        self.assertEqual(task.reuse_full, [fixed[0], photo[0]])
        with self.assertRaisesRegex(ValueError, "incomplete full"):
            attach_full_runs(tasks, self.series[1:])
        with self.assertRaisesRegex(ValueError, "duplicate full"):
            attach_full_runs(tasks, self.series + [photo])
        with patch.dict(photo[1], {"plan": "small"}), self.assertRaisesRegex(ValueError, "expected full"):
            attach_full_runs(tasks, self.series)
        task.cores = 2
        with self.assertRaisesRegex(ValueError, "different --cores"):
            attach_full_runs(tasks, self.series)

    def test_preflight_verifies_the_export_and_tensor_before_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / self.model["path"]
            model.parent.mkdir(parents=True)
            model.write_bytes(b"export")
            tensor = root / "input"
            tensor.write_bytes(b"real")
            digest = sha256(model.read_bytes()).hexdigest()
            self.model.update(native=True, host_plans=["full"], model_sha256=digest)
            args = Namespace(upstream=root, plan="full", output=root / "matrix", reuse_from=None)
            args.reuse_reference = root / "references"
            pins = {digest: {sha256(tensor.read_bytes()).hexdigest(): ("photo", "c" * 64)}}
            with patch("run_profile_matrix.image_input", return_value=tensor):
                tasks = workloads(args, [self.model], pins)
                self.assertEqual(len({t.output for t, _, _ in tasks}), 5)
                for task, _, _ in tasks:
                    self.assertEqual(task.reuse_reference, args.reuse_reference / task.output.name)
                tuning = Namespace(**(vars(args) | {"tune": True, "chip": "s3", "output": root / "tune"}))
                tuning.reuse_from = root / "previous"
                (tuning.reuse_from / "s3-model").mkdir(parents=True)
                (task, export, held_out), = workloads(tuning, [self.model], pins)
                self.assertEqual(task.reuse_reference, args.reuse_reference / "s3-model")
                self.assertEqual(task.holdout, [tensor])
                self.assertEqual(task.output, tuning.output / "s3-model")
                self.assertEqual(task.reuse_from, tuning.reuse_from / "s3-model")
                self.assertEqual((export, held_out), (self.model, pins[digest]))
                with (
                    patch(
                        "run_profile_matrix.capture",
                        return_value=dict(self.series[-1][1], model_sha256=digest),
                    ),
                    self.assertRaisesRegex(ValueError, "pinned input or output"),
                ):
                    run_one(*tasks[-1])
                tensor.write_bytes(b"other")
                args.output = root / "bad"
                with self.assertRaisesRegex(ValueError, "raw tensor"):
                    workloads(args, [self.model], pins)
                model.write_bytes(b"wrong")
                with self.assertRaisesRegex(ValueError, "catalog export"):
                    workloads(args, [self.model], pins)

    def test_explicit_crops_and_missing_bus(self):
        upstream, bus = Path("/upstream"), Path("bus.jpg")
        rec = Path("models/pp_ocr_v6/models/p4/pp_ocr_v6_rec_s16.espdl")
        self.assertEqual(example(rec, upstream, bus), (bus, (630, 432, 749, 456)))
        with self.assertRaisesRegex(ValueError, "bus"):
            example(rec, upstream, None)
        face = Path("models/human_face_detect/models/s3/human_face_detect_mnp_s8_v1.espdl")
        source, crop = example(face, upstream, None)
        self.assertEqual((source.name, crop), ("bill1.jpg", (65, 20, 245, 200)))
