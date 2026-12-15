"""The parity score includes only complete, independently identified cases."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import profile_holdout as h


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        spec, self.pins = h.fixtures()
        self.sources = {Path(row["file"]).stem: row for row in spec["models"]}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def sample(self, name, pattern):
        e = self.pins["s3"][name]
        size = h.math.prod(self.sources[name]["shape"])
        target = {**h.TARGETS["s3"], "chip": "s3", "idf": "v5.5.2", "flash": "dio/80m", "tick_hz": 100, "opt": "perf"}
        return {
            "chip": "s3",
            "model": name + ".espdl",
            "model_sha256": e.get("original", e.get("compatible")),
            "input_sha256": h.sha(h.pattern_bytes(pattern, size, 1)),
            "output_sha256": e["output_sha256"][pattern],
            "emulator": "1.5.0",
            "emulator_sha256": self.pins["emulator_sha256"],
            "cores": [2],
            "checks": ["host", "ESP-DL flash"],
            "nomi": {"target": target, "firmware_sha256": "a" * 64},
            "espdl": {"target": target, "firmware_sha256": "b" * 64},
            "host_sha256": "c" * 64,
            "pack_sha256": "d" * 64,
            "op_sha256": [],
            "placement": {},
            "plan": "full",
            "rounds": 3,
            "graph": {
                "input_bytes": size,
                "input_element_bytes": 1,
                "rounding": "HalfUp",
                "outputs": [{"bytes": n, "element_bytes": 1} for n in e["bytes"]],
            },
        }

    def test_inventory_and_partial_runs_never_shrink_the_denominator(self):
        spec, pins = h.fixtures()
        rows = h.summarize(self.root, spec, pins)
        self.assertEqual(len(rows), 20)
        self.assertEqual({r["status"] for r in rows}, {"pending"})
        for name in ["alexa", "hey_jarvis"]:
            for pattern in h.PATTERNS:
                folder = self.root / "s3" / name / pattern
                folder.mkdir(parents=True)
                (folder / "report.json").touch()
            with patch.object(h, "load", side_effect=lambda p: self.sample(p.parent.name, p.name)):
                if name == "alexa":
                    (self.root / "s3" / name / "random/report.json").unlink()
                row = h.assess(self.root, "s3", self.sources[name], pins, {}, 3)
                self.assertEqual(row["status"], "pending")
                self.assertEqual(row["nomi_us"], "")
                self.assertIn("random" if name == "alexa" else "high", row["detail"])

    def test_rejects_an_unpinned_model_or_missing_output_before_credit(self):
        name = "u2netp"
        entry = self.pins["s3"][name]
        source = self.sources[name]
        report = self.sample(name, "fixed")

        def validate():
            return h.check_sample(report, "s3", name, source, entry, self.pins, "fixed")

        self.assertEqual(validate(), "original")
        for key in ("model_sha256", "input_sha256", "output_sha256", "emulator_sha256"):
            with patch.dict(report, {key: "0" * 64}), self.assertRaises(ValueError):
                validate()
        report["graph"]["outputs"].pop()
        with self.assertRaisesRegex(ValueError, "layout"):
            validate()

    def test_branch_requires_both_scores_and_agreement_on_every_intermediate(self):
        def probe(*codes):
            return {"bytes": len(codes), "sha256": h.sha(bytes(c & 255 for c in codes))}

        for a, b, label in [(63, 124, "low"), (64, 1, "high")]:
            mask = 64 if a < 64 else 0
            tail = [probe(v) for v in (mask, -b, a - b, a - b if mask else 0, a if mask else b)]
            ref = [probe(a, b), probe(a, b), *tail]
            report = {
                "output_sha256": tail[-1]["sha256"],
                "nomi": {"probes": {"2": [probe(a), probe(b), *tail]}},
                "espdl": {
                    "modules": ["Sigmoid", "Split", "HardSigmoid", "Mul", "Add", "Mul", "Add"],
                    "probes": {"2": ref},
                },
            }
            h.branch(report, label)
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                h.branch(report, "high" if label == "low" else "low")
            ref[2] = probe(64 - mask)
            with self.assertRaisesRegex(ValueError, "intermediate"):
                h.branch(report, label)

    def test_memory_failure_must_be_present_in_target_log(self):
        entry = self.pins["s3"]["u2netp"]
        r = self.sample("u2netp", "fixed")
        r["graph"]["arena_bytes"] = 27136000
        (self.root / "failure.json").write_text(json.dumps({"stage": "nomi", "capture": r}))
        log = self.root / "nomi.log"
        log.touch()
        with self.assertRaisesRegex(ValueError, "evidence"):
            h.failed_case(self.root, "s3", entry, "fixed")
        log.write_text("cannot allocate 27136000 arena bytes")
        self.assertIn("exceeds PSRAM", h.failed_case(self.root, "s3", entry, "fixed"))

    def test_a_model_cannot_mix_plans_or_engine_builds(self):
        seen = {}
        for key in [("s3", "espdl"), ("s3", "nomi"), ("s3", "alexa"), "host_sha256"]:
            h.remember(seen, key, 1)
            h.remember(seen, key, 1)
            with self.assertRaisesRegex(ValueError, "changed"):
                h.remember(seen, key, 2)
