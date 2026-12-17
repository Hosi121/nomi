"""Host-only tests for profile-driven pack selection."""

import csv
import io
import json
import subprocess
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from int8_inputs import pattern_bytes
from profile_tune import compile_candidates, plans_for, tune
from run_profile_matrix import run_one, summarize_selections
from test_verify_profile import fixture
from verify_profile import sha


class TuningTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.args = Namespace(
            model=root / "model.espdl",
            host=root / "host",
            image=root / "image",
            reference_image=root / "reference",
            chip="s3",
            holdout=[root / "real.i8"],
            plans=["small", "full", "stream"],
            reuse_full=None,
            reuse_from=None,
            output=root / "profile",
            max_regret_pct=5,
            max_arena_bytes=None,
            min_worker_stack_bytes=None,
            max_pack_bytes=None,
        )
        for path in (self.args.model, self.args.host, self.args.image, self.args.reference_image):
            path.write_bytes(path.name.encode())
        self.args.holdout[0].write_bytes(b"real")
        self.fixed = pattern_bytes("fixed", 4, 1)
        self.assertNotEqual(self.fixed, b"real")
        self.measurements = []
        self.exported = []
        self.alter = lambda run, report: None

    @staticmethod
    def graph(plan):
        graph = fixture()["graph"]
        if plan == "stream":
            graph.update(streams_input=True, arena_bytes=400)
        return graph

    @staticmethod
    def packed(plan):
        return (b"s" if plan == "stream" else b"f") * 80

    def compile(self, host, model, chip, plan, work, *, arena_limit=None):
        path = work / "model.q8"
        path.write_bytes(self.packed(plan))
        return path, self.graph(plan), {}

    def measure(self, run):
        self.assertEqual(run.pattern, "fixed")
        data = run.input.read_bytes() if run.input else self.fixed
        self.measurements.append((run.plan, data, bool(run.reference_image)))
        r = fixture()
        r.update(
            plan=run.plan,
            graph=self.graph(run.plan),
            pack_sha256=sha(self.packed(run.plan)),
            input_sha256=sha(data),
            model_sha256=sha(run.model.read_bytes()),
            host_sha256=sha(run.host.read_bytes()),
        )
        r["nomi"]["firmware_sha256"] = sha(run.image.read_bytes())
        if run.reference_image:
            r["espdl"] = {"firmware_sha256": sha(run.reference_image.read_bytes())}
        if run.plan == "stream":
            for row in r["nomi"]["samples"]:
                row.update(input_us=0, us=row["us"] + 2)
        self.alter(run, r)
        return r

    def run_selection(self):
        def export(params, report, decision):
            self.exported.append((params.export, report["plan"], decision))

        with (
            redirect_stdout(io.StringIO()),
            patch("profile_tune.compile_pack", self.compile),
            patch("profile_tune.capture", self.measure),
            patch("profile_tune.export_selection", export),
        ):
            return tune(self.args)

    def test_only_distinct_packs_are_measured_and_reference_is_shared_per_input(self):
        self.assertEqual(self.run_selection(), ("stream", 2))
        self.assertEqual(
            self.measurements,
            [
                ("full", self.fixed, True),
                ("full", b"real", True),
                ("stream", self.fixed, False),
                ("stream", b"real", False),
            ],
        )
        [(path, plan, record)] = self.exported
        self.assertEqual((path, plan), (self.args.output / "selected", "stream"))
        self.assertEqual(record["reference_plan"], "full")
        self.assertEqual(record["reference_firmware_sha256"], sha(b"reference"))
        self.assertEqual(record["equivalent_plans"], {"small": "full"})
        self.assertEqual(record["holdouts"][0]["input_sha256"], sha(b"real"))
        self.assertEqual(record["holdouts"][0]["full_arena_bytes"], 512)
        self.assertGreater(record["holdouts"][0]["full_us"], record["holdouts"][0]["selected_us"])

    def test_static_limits_exclude_impossible_boot_and_retry_a_tighter_plan(self):
        original = self.graph

        def sizes(plan):
            meta = original(plan)
            if plan == "full":
                meta["arena_bytes"] = (8 << 20) + 1
            if plan == "small":
                meta["file_bytes"] = 16 << 20
            return meta

        self.graph = sizes
        self.args.plans = None
        self.args.max_arena_bytes = 600
        self.assertEqual(self.run_selection(), ("budget", 2))
        self.assertEqual(self.measurements, [("budget", self.fixed, True), ("budget", b"real", True)])
        decision = self.exported[0][2]
        self.assertEqual([r["plan"] for r in decision["not_measured"]], ["full", "small"])
        self.assertEqual(decision["reference_plan"], "budget")

        self.measurements.clear()
        self.args.plans = ["full", "small"]
        with self.assertRaisesRegex(ValueError, "no plan fits"):
            self.run_selection()
        self.assertFalse(self.measurements)
        self.args.plans = ["budget"]
        self.args.max_arena_bytes = None
        with self.assertRaisesRegex(ValueError, "--max-arena-bytes"):
            self.run_selection()

    def test_default_fallback_keeps_runnable_comparison_outside_user_budget(self):
        self.args.plans = None
        self.args.max_arena_bytes = 400
        original = self.graph
        self.graph = lambda plan: {**original(plan), "arena_bytes": 400 if plan == "budget" else 512}
        self.packed = lambda plan: (b"b" if plan == "budget" else b"f") * 80
        self.assertEqual(self.run_selection(), ("budget", 2))
        self.assertEqual([r[0] for r in self.measurements], ["full", "full", "budget", "budget"])
        self.assertFalse(self.exported[0][2]["holdouts"][0]["full_eligible"])

    def test_default_fallback_measures_row_input_when_resident_budget_fails(self):
        self.args.plans = None
        self.args.max_arena_bytes = 408
        original = self.compile
        graph = self.graph
        self.graph = lambda plan: graph("stream" if plan == "stream-budget" else plan)
        self.packed = lambda plan: (b"s" if plan == "stream-budget" else b"f") * 80

        def compile_plan(host, model, chip, plan, work, *, arena_limit):
            if plan == "budget":
                raise subprocess.CalledProcessError(
                    1, ["host", "compile-espdl-budget"],
                    stderr="Error: no supported band plan fits 408 bytes (ordinary plan uses 512)\n",
                )
            return original(host, model, chip, plan, work, arena_limit=arena_limit)

        self.compile = compile_plan
        self.assertEqual(self.run_selection(), ("stream-budget", 2))
        self.assertEqual([m[0] for m in self.measurements], ["full"] * 2 + ["stream-budget"] * 2)
        record = self.exported[0][2]
        self.assertEqual(record["reference_plan"], "full")
        self.assertEqual(record["not_measured"], [{"plan": "budget", "reason": "no-plan", "compile_arena_bytes": 408}])
        self.assertFalse(record["holdouts"][0]["full_eligible"])

    def test_fallback_compares_both_budget_modes_when_pack_limit_excludes_ordinary_plans(self):
        self.args.plans = None
        self.args.max_arena_bytes = 512
        self.args.max_pack_bytes = 70
        original = self.graph

        def sizes(plan):
            meta = original(plan)
            if plan in ("budget", "stream-budget"):
                meta.update(file_bytes=64, arena_bytes=400, streams_input=plan == "stream-budget")
            return meta

        self.graph = sizes
        self.packed = lambda plan: {"budget": b"b" * 64, "stream-budget": b"s" * 64}.get(plan, b"f" * 80)
        self.run_selection()
        self.assertEqual([m[0] for m in self.measurements], ["full"] * 2 + ["budget"] * 2 + ["stream-budget"] * 2)

    def test_explicit_plans_and_impossible_limits_never_start_extra_emulators(self):
        self.args.plans = ["full", "small"]
        self.args.max_arena_bytes = 400
        with self.assertRaisesRegex(ValueError, "no compiled configuration"):
            self.run_selection()
        self.assertFalse(self.measurements)
        self.assertFalse(self.exported)
        self.args.plans = None
        self.args.max_arena_bytes = 512
        with patch.object(self, "compile", wraps=self.compile) as calls:
            self.run_selection()
            self.assertEqual([c.args[3] for c in calls.call_args_list], ["full", "small"])

    def test_only_the_reference_plan_rechecks_saved_espdl_logs(self):
        saved = self.args.output.parent / "saved"
        saved.mkdir()
        self.args.reuse_reference = saved
        paths = []

        def record(run, report):
            paths.append(run.reuse_reference)
            if run.reuse_reference:
                report["reused_reference"] = {"report_sha256": sha(run.reuse_reference.name.encode())}

        self.alter = record
        self.run_selection()
        self.assertEqual(paths, [saved / "full/fixed", saved / "full/holdout-1", None, None])
        sources = self.exported[0][2]["reused_references"]
        self.assertEqual(sources[sha(b"real")]["report_sha256"], sha(b"holdout-1"))
        self.assertEqual(sources[sha(self.fixed)]["report_sha256"], sha(b"fixed"))
        self.args.reference_image = None
        with self.assertRaisesRegex(ValueError, "--reference-image"):
            self.run_selection()

    def test_recheck_tune_reuses_only_completed_cases_and_resumes_one_pair(self):
        root = self.args.model.parent
        previous = root / "earlier"
        self.args.reuse_from = previous
        source = sha(self.args.model.read_bytes())
        catalog = root / "catalog.json"
        model = {"path": "s3/model.espdl", "model_sha256": source, "host_plans": self.args.plans}
        catalog.write_text(json.dumps({"models": [model]}))
        pins = {source: {sha(b"real"): ("photo", "e" * 64)}}
        for name in ("full/fixed", "stream/holdout-1"):
            (previous / name).mkdir(parents=True)
            (previous / name / "report.json").touch()
        paused = previous / "full/holdout-1"
        paused.mkdir()
        (paused / "nomi.checkpoint").touch()
        reused, resumed = [], []

        def recheck(run, path, row, *, real_pin):
            self.assertEqual(row, model)
            reused.append((path, real_pin))
            return self.measure(run)

        def inspect(run, record):
            if getattr(run, "resume_from", None):
                resumed.append(run.resume_from)

        self.alter = inspect
        with (
            patch("profile_tune.CATALOG", catalog),
            patch("profile_tune.real_inputs", return_value=pins),
            patch("profile_tune.reuse", recheck),
        ):
            self.assertEqual(self.run_selection(), ("stream", 2))
            self.assertEqual(reused, [
                (previous / "full/fixed", None),
                (previous / "stream/holdout-1", (sha(b"real"), "e" * 64)),
            ])
            self.assertEqual(resumed, [paused])
            self.assertEqual(len(self.measurements), 4)
            (previous / "full/fixed/failure.json").touch()
            self.args.output = root / "retry"
            with self.assertRaisesRegex(ValueError, "failed capture"):
                self.run_selection()
            self.assertEqual(len(self.measurements), 4)
            self.args.holdout[0].write_bytes(b"fake")
            with self.assertRaisesRegex(ValueError, "unpinned holdout"):
                self.run_selection()
            self.assertEqual(len(self.exported), 1)

    def test_catalog_selection_requires_every_real_input_and_pinned_output(self):
        root = self.args.model.parent
        self.args.tune = True
        catalog = root / "catalog.json"
        model = {
            "model_sha256": sha(b"model.espdl"), "path": "models/s3/model.espdl",
            "host_plans": self.args.plans, "output_sha256": "c" * 64,
        }
        catalog.write_text(json.dumps({"models": [model]}))
        pins = {sha(b"real"): ("photo", "c" * 64)}
        tasks = [(self.args, model, pins)]
        with (
            redirect_stdout(io.StringIO()),
            patch("profile_tune.CATALOG", catalog),
            patch("profile_tune.real_inputs", return_value={model["model_sha256"]: pins}),
            patch("profile_tune.compile_pack", self.compile),
            patch("verify_profile.compile_pack", self.compile),
            patch("profile_tune.capture", self.measure),
        ):
            pins[sha(b"more")] = ("another", "d" * 64)
            with self.assertRaisesRegex(ValueError, "incomplete pinned holdouts"):
                run_one(*tasks[0])
            self.assertFalse(self.measurements)
            del pins[sha(b"more")]
            pins[sha(b"real")] = ("photo", "e" * 64)
            with self.assertRaisesRegex(ValueError, "pinned output"):
                run_one(*tasks[0])
            self.assertFalse(self.args.output.exists())
            pins[sha(b"real")] = ("photo", "c" * 64)
            self.assertEqual(run_one(*tasks[0]), "selected stream 2c")
            summarize_selections(tasks, root / "choices.csv")
            with (root / "choices.csv").open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual((row["plan"], row["input"], row["configurations"]), ("stream", "photo", "4"))
            self.assertEqual(float(row["regret_pct"]), 0)
            self.assertEqual(row["arena_saved_bytes"], "112")
            self.assertEqual(row["full_eligible"], "True")
            (self.args.output / "selected/model.q8").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "selected pack changed"):
                summarize_selections(tasks, root / "bad.csv")
            self.assertFalse((root / "bad.csv").exists())

    def test_missing_resident_plan_allows_explicit_stream_budget_candidate(self):
        self.args.plans = ["budget", "stream-budget"]
        supported = {"host_plans": ["full", "small"]}
        with self.assertRaisesRegex(ValueError, "max-arena-bytes"):
            plans_for(self.args, supported)
        self.args.max_arena_bytes = 408
        plans = plans_for(self.args, supported)
        self.assertEqual(plans, self.args.plans)
        no_fit = subprocess.CalledProcessError(
            1, ["host", "compile-espdl-budget"],
            stderr="Error: no supported band plan fits 408 bytes (ordinary plan uses 512)\n",
        )

        def compile_one(host, model, chip, plan, work, *, arena_limit):
            self.assertEqual(arena_limit, 408)
            if plan == "budget":
                raise no_fit
            return self.compile(host, model, chip, "stream", work)

        with redirect_stdout(io.StringIO()), patch("profile_tune.compile_pack", compile_one):
            candidates, aliases, skipped = compile_candidates(self.args, plans)
            self.assertEqual([plan for plan, _ in candidates.values()], ["stream-budget"])
            self.assertFalse(aliases)
            self.assertEqual(skipped, [{"plan": "budget", "reason": "no-plan", "compile_arena_bytes": 408}])
            no_fit.cmd[1] = "compile-espdl-stream-budget"
            with self.assertRaises(subprocess.CalledProcessError):
                compile_candidates(self.args, plans)

    def test_fit_only_skips_over_limit_boots_and_keeps_verified_holdout(self):
        self.args.fit_only = True
        self.args.tune = True
        with self.assertRaisesRegex(ValueError, "--fit-only needs"):
            self.run_selection()
        self.args.max_arena_bytes = 400
        root = self.args.model.parent
        catalog = root / "catalog.json"
        model = {
            "model_sha256": sha(b"model.espdl"), "path": "models/s3/model.espdl",
            "host_plans": self.args.plans, "output_sha256": "c" * 64,
        }
        catalog.write_text(json.dumps({"models": [model]}))
        pins = {sha(b"real"): ("photo", "c" * 64)}
        tasks = [(self.args, model, pins)]
        with (
            redirect_stdout(io.StringIO()),
            patch("profile_tune.CATALOG", catalog),
            patch("profile_tune.real_inputs", return_value={model["model_sha256"]: pins}),
            patch("profile_tune.compile_pack", self.compile),
            patch("verify_profile.compile_pack", self.compile),
            patch("profile_tune.capture", self.measure),
        ):
            self.assertEqual(run_one(*tasks[0]), "selected stream 2c")
            self.assertEqual(self.measurements, [("stream", self.fixed, True), ("stream", b"real", True)])
            record = self.args.output / "selected/selection.json"
            result = json.loads(record.read_text())
            self.assertEqual(result["reference_plan"], "stream")
            self.assertTrue(result["limits"]["fit_only"])
            self.assertEqual([p["plan"] for p in result["not_measured"]], ["full", "small"])
            summarize_selections(tasks, root / "choices.csv")
            with (root / "choices.csv").open() as stream:
                row, = csv.DictReader(stream)
            for key in ("full_us", "full_arena_bytes", "full_eligible", "arena_saved_bytes", "full_over_selected"):
                self.assertEqual(row[key], "")
            result["holdouts"][0]["full_us"] = 1
            record.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "inconsistent full baseline"):
                summarize_selections(tasks, root / "bad.csv")

    def test_fit_only_rejects_oversized_pack_before_boot(self):
        self.args.fit_only = True
        self.args.max_pack_bytes = 79
        with self.assertRaisesRegex(ValueError, "no compiled configuration"):
            self.run_selection()
        self.assertFalse(self.measurements)
        self.assertFalse(self.exported)

    def test_invalid_plans_or_holdouts_do_not_start_the_emulator(self):
        with self.assertRaisesRegex(ValueError, "unsupported plan"):
            plans_for(self.args, {"host_plans": ["full", "small"]})
        self.args.plans = ["full", "full"]
        with self.assertRaisesRegex(ValueError, "distinct plans"):
            self.run_selection()
        self.args.plans = None
        self.assertEqual(plans_for(self.args, None), ["full", "small"])
        for data, message in ((b"x", "input bytes"), (self.fixed, "repeated")):
            self.args.holdout[0].write_bytes(data)
            with self.assertRaisesRegex(ValueError, message):
                self.run_selection()
        self.args.holdout = []
        with self.assertRaisesRegex(ValueError, "requires --holdout"):
            self.run_selection()
        self.assertEqual(self.measurements, [])

    def test_drift_or_different_outputs_cannot_publish(self):
        for key in ("input_sha256", "pack_sha256", "output_sha256", "host_sha256", "model_sha256"):

            def alter(run, r, key=key):
                if run.plan == "stream" and run.input:
                    r[key] = "9" * 64

            self.alter = alter
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.run_selection()

        def change_reference(run, r):
            if run.reference_image and run.input:
                r["espdl"]["firmware_sha256"] = "9" * 64

        self.alter = change_reference
        with self.assertRaisesRegex(ValueError, "reference changed"):
            self.run_selection()
        self.assertFalse(self.exported)
