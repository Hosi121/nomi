"""Holdout sources and exports must remain independently identifiable."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import prepare_profile_holdout as prepare


class PrepareTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def test_identical_bytes_under_another_name_are_not_a_substitute(self):
        source = self.root / "one.onnx"
        source.write_bytes(b"source")
        row = {"file": source.name, "sha256": prepare.file_sha(source)}
        spec = {"models": [row]}
        self.assertEqual(prepare.read_source(source, spec), (row, b"source"))
        other = self.root / "two.onnx"
        other.write_bytes(source.read_bytes())
        with self.assertRaisesRegex(ValueError, "unknown"):
            prepare.read_source(other, spec)
        source.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "digest"):
            prepare.read_source(source, spec)

    def test_plaintext_length_and_provenance_are_checked_before_writing(self):
        destination = self.root / "out/one.espdl"
        model = b"EDL2" + bytes(4) + (3).to_bytes(4, "little") + bytes(4) + b"abc"
        for invalid in [model[1:], model[:-1], model + b"!", b"EDL2\1" + model[5:]]:
            with self.assertRaisesRegex(ValueError, "EDL2"):
                prepare.save_export(destination, invalid, {})
        self.assertFalse(destination.exists())
        prepare.save_export(destination, model, {"chip": "s3"})
        meta = destination.with_suffix(".json")
        self.assertEqual(destination.read_bytes(), model)
        self.assertEqual(
            json.loads(meta.read_text()),
            {"chip": "s3", "model_sha256": hashlib.sha256(model).hexdigest()},
        )
        with self.assertRaisesRegex(ValueError, "new"):
            prepare.save_export(destination, model, {"chip": "p4"})
        destination.unlink()
        with self.assertRaisesRegex(ValueError, "new"):
            prepare.save_export(destination, model, {"chip": "p4"})
        self.assertFalse(destination.exists())

    def test_fixture_has_ten_distinct_sources_and_two_cases_per_task(self):
        from collections import Counter

        rows = json.loads(prepare.SPEC.read_text())["models"]
        self.assertEqual(len(rows), 10)
        self.assertEqual(len({row["sha256"] for row in rows}), 10)
        self.assertEqual(len({Path(row["file"]).stem for row in rows}), 10)
        self.assertEqual(list(Counter(row["task"] for row in rows).values()), [2] * 5)


if __name__ == "__main__":
    unittest.main()
