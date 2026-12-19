"""Check the fixed-window work and the number of generated tokens."""

import hashlib
import io
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import whisper_profile as whisper


class WhisperProfile(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.output = self.path / "round-1-2c" / "guest.bin"
        self.output.parent.mkdir()
        self.text = "確認".encode()
        self.payload = struct.pack("<8sIIII", b"NWHOUT01", 2, len(self.text), 7, 50257)
        self.report = {
            "model": "whisper",
            "samples": [
                {
                    "round": r,
                    "cores": 2,
                    "elapsed_us": 10_000_000,
                    "stages": {
                        **{
                            name: {"elapsed_us": 1_000_000}
                            for name in whisper.dense_macs()
                        },
                        "decoder": {"visits": 3, "elapsed_us": 3000},
                        "vocabulary": {"visits": 2, "elapsed_us": 4000},
                    },
                }
                for r in (1, 2)
            ],
        }
        self.store(self.payload + self.text)

    def store(self, data):
        self.output.write_bytes(data)
        self.report["sha256"] = {"output.bin": hashlib.sha256(data).hexdigest()}

    def test_dense_work_counts_and_guest_phase_costs(self):
        self.assertEqual(
            whisper.dense_macs(),
            {
                "encoder_projections": 3_538_944_000,
                "encoder_attention": 6_912_000_000,
                "encoder_mlp": 7_077_888_000,
                "cross_projections": 1_769_472_000,
            },
        )
        count = whisper.predictions(self.report, self.path)
        self.assertEqual(count, 2)
        sample, base = self.report["samples"]
        base["stages"]["encoder_attention"]["elapsed_us"] += 3000
        log = io.StringIO()
        with redirect_stdout(log):
            whisper.display(count, sample, base, (160, {"projection": 120}))
        text = log.getvalue()
        self.assertIn("19,298,304,000", text)
        self.assertIn("40.0% of round 1", text)
        self.assertIn("-3.00", text)
        self.assertIn("1.50 ms decoder + 2.00 ms vocabulary", text)
        self.assertIn("120.000 MMAC/s -> 160.819 s", text)

    def test_check_every_boot_and_require_complete_timings(self):
        later = self.report["samples"][1]["stages"]
        later["vocabulary"]["visits"] = 1
        with self.assertRaisesRegex(ValueError, "vocabulary visits"):
            whisper.predictions(self.report, self.path)
        later["vocabulary"]["visits"] = 2
        del later["encoder_mlp"]
        with self.assertRaisesRegex(ValueError, "encoder_mlp"):
            whisper.predictions(self.report, self.path)

    def test_invalid_outputs_and_model(self):
        self.output.write_bytes(self.payload)
        with self.assertRaisesRegex(ValueError, "match"):
            whisper.predictions(self.report, self.path)
        for raw in (
            b"",
            self.payload,
            b"BADMAGIC" + self.payload[8:] + self.text,
            self.payload + self.text + b"!",
            self.payload + b"\xff" * len(self.text),
            struct.pack("<8sII", b"NWHOUT01", 0, 0),
            struct.pack("<8sII", b"NWHOUT01", 225, 0) + bytes(225 * 4),
        ):
            with self.subTest(raw=raw[:20]), self.assertRaises(ValueError):
                self.store(raw)
                whisper.predictions(self.report, self.path)
        self.report["model"] = "vilt"
        with self.assertRaisesRegex(ValueError, "Whisper capture"):
            whisper.predictions(self.report, self.path)

    def test_terminal_budget_without_eot(self):
        self.store(struct.pack("<8sII", b"NWHOUT01", 224, 0) + bytes(224 * 4))
        for boot in self.report["samples"]:
            boot["stages"]["vocabulary"]["visits"] = 224
        self.assertEqual(whisper.predictions(self.report, self.path), 224)
