"""Host-only tests for profile-driven pack selection."""

import io
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from int8_inputs import pattern_bytes
from profile_tune import plans_for, tune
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

    def compile(self, host, model, chip, plan, work):
        path = work / "model.q8"
        path.write_bytes(self.packed(plan))
        return path, self.graph(plan), {}

    def measure(self, run):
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
