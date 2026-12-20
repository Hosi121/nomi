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
        later["decoder"]["visits"] = 2
        with self.assertRaisesRegex(ValueError, "Whisper decoder"):
            whisper.predictions(self.report, self.path)
        later["decoder"]["visits"] = 3
        later["vocabulary"]["visits"] = 1
        with self.assertRaisesRegex(ValueError, "vocabulary visits"):
            whisper.predictions(self.report, self.path)
        later["vocabulary"]["visits"] = 2
        del later["encoder_mlp"]
        with self.assertRaisesRegex(ValueError, "encoder_mlp"):
            whisper.predictions(self.report, self.path)

    def test_audio_costs_reconcile_with_one_boot_without_exposing_text(self):
        boot = self.report["samples"][0]
        boot["stages"]["frontend"] = {"elapsed_us": 100}
        boot["stages"]["encoder"] = {"elapsed_us": 250}
        costs = whisper.breakdown(2, boot)
        self.assertEqual(
            costs,
            {
                "predictions": 2,
                "passes": 2,
                "batches": 0,
                "shared": 0,
                "replay": False,
                "audio_us": 4_000_350,
                "decoder": {"elapsed_us": 3000},
                "vocabulary": {"elapsed_us": 4000},
                "other_us": 5_992_650,
            },
        )
        boot["elapsed_us"] = 4_007_349
        with self.assertRaisesRegex(ValueError, "inference interval"):
            whisper.breakdown(2, boot)

    def test_file_reads_are_disjoint_per_prediction(self):
        sample = self.report["samples"][0]
        for name in ("decoder", "vocabulary"):
            sample["stages"][name].update(
                read_us=2500,
                model_us=2000,
                read_bytes=400,
                model_bytes=350,
                write_bytes=10,
            )
        log = io.StringIO()
        with redirect_stdout(log):
            whisper.display(2, sample, None)
        self.assertIn("decoder 175 1.00 25 0.25 5", " ".join(log.getvalue().split()))
        step = whisper.breakdown(2, sample)["decoder"]
        self.assertEqual((step["other_bytes"], step["other_us"]), (50, 500))

    def test_decoder_replay_counts_only_cross_projections(self):
        self.report.update(model="whisper-replay", bytes={"input.bin": 2_304_008})
        for sample in self.report["samples"]:
            sample["input_read"] = 2_304_008
            phases = sample["stages"]
            for name in list(phases):
                if name.startswith("encoder"):
                    del phases[name]
            phases["load_audio"] = {
                "visits": 1,
                "elapsed_us": 500,
                "read_bytes": 2_304_008,
            }
        count = whisper.predictions(self.report, self.path)
        log = io.StringIO()
        with redirect_stdout(log):
            whisper.display(count, sample, None)
        self.assertIn("decoder replay", log.getvalue())
        costs = whisper.breakdown(count, sample)
        self.assertTrue(costs["replay"])
        self.assertEqual(costs["audio_us"], 1_000_500)
        self.assertIn("1,769,472,000 nominal dense MACs", log.getvalue())
        self.assertNotIn("encoder_attention", log.getvalue())
        phases["frontend"] = {"elapsed_us": 2000}
        with self.assertRaisesRegex(ValueError, "replay stages"):
            whisper.predictions(self.report, self.path)
        del phases["frontend"]
        sample["input_read"] -= 4
        with self.assertRaisesRegex(ValueError, "input reads"):
            whisper.predictions(self.report, self.path)
        self.report["bytes"]["input.bin"] -= 1
        with self.assertRaisesRegex(ValueError, "positions"):
            whisper.predictions(self.report, self.path)
        self.report["model"] = "whisper"
        with self.assertRaisesRegex(ValueError, "PCM inference"):
            whisper.predictions(self.report, self.path)

    def test_compare_all_ffn_tiles_in_every_boot(self):
        self.assertFalse(whisper.verify_ffn(self.report))
        for sample in self.report["samples"]:
            sample["stages"]["encoder_mlp"]["visits"] = 156
            for name in ("up", "down", "dense_up", "dense_down", "verify"):
                sample["stages"]["ffn_" + name] = {
                    "visits": 304 if name == "verify" else 152,
                    "elapsed_us": 200_000 if name.startswith("dense") else 150_000,
                }
        self.assertTrue(whisper.verify_ffn(self.report))
        costs = whisper.breakdown(2, self.report["samples"][0])
        self.assertEqual(costs["verified_tiles"], 152)
        self.assertEqual(costs["ffn_us"]["dense_up"], 200_000)
        self.assertNotIn("audio_us", costs)
        log = io.StringIO()
        with redirect_stdout(log):
            whisper.display(2, self.report["samples"][0], None)
        text = log.getvalue()
        self.assertIn("9,216,000 GELU", text)
        self.assertIn("2,304,000 residual", text)
        self.assertIn("-25.00%", text)
        self.assertNotIn("MMAC/s", text)
        self.assertIn("+0.100 s", text)
        stages = self.report["samples"][1]["stages"]
        stages["encoder_mlp"]["visits"] -= 1
        with self.assertRaisesRegex(ValueError, "encoder_mlp"):
            whisper.verify_ffn(self.report)
        stages["encoder_mlp"]["visits"] += 1
        stages["ffn_verify"]["visits"] -= 1
        with self.assertRaisesRegex(ValueError, "ffn_verify"):
            whisper.verify_ffn(self.report)
        stages["ffn_verify"]["visits"] += 1
        stages["ffn_down"]["read_us"] = 1
        with self.assertRaisesRegex(ValueError, "I/O at ffn_down"):
            whisper.verify_ffn(self.report)
        self.report["samples"][1]["stages"] = {}
        with self.assertRaisesRegex(ValueError, "across boots"):
            whisper.verify_ffn(self.report)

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
            boot["stages"]["decoder"]["visits"] = 225
        self.assertEqual(whisper.predictions(self.report, self.path), 224)

    def test_reloaded_audio_requires_every_layer_file_and_head(self):
        self.assertFalse(whisper.verify_audio(self.report))
        for sample in self.report["samples"]:
            stages = sample["stages"]
            stages["cross_projections"].update(visits=7, write_bytes=0)
            stages["ffn_verify"] = {"visits": 304}
            for phase in ("up", "down", "dense_up", "dense_down"):
                stages["ffn_" + phase] = {"visits": 152, "elapsed_us": 10}
            stages["kv_verify"] = {"visits": 36, "elapsed_us": 10, "read_bytes": 0}
        check = stages["kv_verify"]
        for size in [0, 384_000 * 18, 336_384 * 36, 336_384 * 35 + 384_000]:
            stages["cross_projections"]["write_bytes"] = size
            check["read_bytes"] = size
            self.assertTrue(whisper.verify_audio(self.report))
        self.assertEqual(whisper.breakdown(2, sample)["verified_planes"], 36)
        for key, value in [
            ("visits", 35),
            ("elapsed_us", 0),
            ("model_bytes", 1),
            ("write_bytes", 384000),
            ("read_bytes", 336384 * 35),
            ("read_bytes", 0),
        ]:
            stages["kv_verify"] = {**check, key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                whisper.verify_audio(self.report)
        del stages["kv_verify"]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            whisper.verify_audio(self.report)

    def test_replay_continuations_reject_the_first_wrong_token(self):
        # One phrase occurs twice. Its first two suggestions win, its
        # third loses to EOT. Include the losing prediction in the count.
        ids = (1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 50257)
        self.assertEqual(whisper.repeat_plan(ids), (11, 1))
        self.assertEqual(whisper.repeat_plan((*ids[:11], 50257)), (11, 1))
        self.assertEqual(whisper.repeat_plan((1, 2, 3, 4, 5, 6)), (6, 0))
        self.store(struct.pack("<8sII14I", b"NWHOUT01", len(ids), 0, *ids))
        for boot in self.report["samples"]:
            stages = boot["stages"]
            stages["decoder"].update(visits=12, elapsed_us=30_000)
            stages["decoder_repeat"] = {"visits": 1, "elapsed_us": 12_000}
            stages["vocabulary"].update(visits=14, elapsed_us=32_000)
            stages["vocabulary_group"] = {"visits": 1, "elapsed_us": 10_000}
        count = whisper.predictions(self.report, self.path)
        log = io.StringIO()
        with redirect_stdout(log):
            whisper.display(count, self.report["samples"][0], None)
        output = log.getvalue()
        self.assertIn("12 decoder passes for 14 predictions", output)
        self.assertIn("2 proposed inputs matched", output)
        self.assertIn("3.00 ms decoder + 3.00 ms vocabulary", output)
        stages["vocabulary_group"]["visits"] = 2
        with self.assertRaisesRegex(ValueError, "vocabulary group"):
            whisper.predictions(self.report, self.path)
        del stages["vocabulary_group"]
        self.assertEqual(whisper.predictions(self.report, self.path), count)
        stages["decoder"]["visits"] += 1
        with self.assertRaisesRegex(ValueError, "decoder batches"):
            whisper.predictions(self.report, self.path)
        del stages["decoder_repeat"]
        with self.assertRaisesRegex(ValueError, "Whisper decoder"):
            whisper.predictions(self.report, self.path)

    def test_overlapping_phrases_and_the_last_prediction(self):
        self.assertEqual(whisper.repeat_plan([5] * 224), (8, 54))
        ids = (0,) * 5 + (1,)
        self.assertEqual(whisper.repeat_plan(ids), (6, 0))
        self.assertEqual(whisper.repeat_plan((*range(218), 1, 2, 3, 4, 5, 6)), (222, 1))

    def test_long_batches_stop_at_the_first_wrong_token_on_each_chip(self):
        # Confirm four inputs at the start of a repeated phrase, then
        # reject a later proposal at EOT. Only P4 opens a second long pass.
        ids = (*range(30), *range(21), 50256)
        self.store(struct.pack("<8sII52I", b"NWHOUT01", 52, 0, *ids))
        for chip, wide in (("esp32s3", 1), ("esp32p4", 2)):
            self.report["chip"] = chip
            for boot in self.report["samples"]:
                stages = boot["stages"]
                stages["decoder"].update(visits=35)
                stages["decoder_repeat"] = {"visits": 1, "elapsed_us": 5000}
                stages["decoder_repeat_wide"] = {"visits": wide, "elapsed_us": 12000}
                stages["vocabulary"].update(visits=52)
                stages["vocabulary_group"] = {"visits": 5, "elapsed_us": 7000}
            count = whisper.predictions(self.report, self.path)
            self.assertEqual(count, 52)
            work = whisper.breakdown(count, self.report["samples"][0])
            self.assertEqual(work["passes"], 35 + wide)
            self.assertEqual(work["batches"], 1 + wide)
            self.assertEqual(work["decoder"]["elapsed_us"], 20000)
            self.assertEqual(work["vocabulary"]["elapsed_us"], 11000)
            stages["decoder_repeat_wide"]["visits"] += 1
            with self.assertRaisesRegex(ValueError, "decoder batches"):
                whisper.predictions(self.report, self.path)
            stages["decoder_repeat_wide"]["visits"] = wide
            stages["vocabulary_group"]["visits"] = 6
            with self.assertRaisesRegex(ValueError, "vocabulary group"):
                whisper.predictions(self.report, self.path)
            # Each schedule is valid on its own. A capture has one firmware.
            del stages["decoder_repeat_wide"]
            stages["decoder_repeat"]["visits"] = 5
            stages["vocabulary_group"]["visits"] = 5
            with self.assertRaisesRegex(ValueError, "inconsistent Whisper decoder"):
                whisper.predictions(self.report, self.path)

    def test_cycle_replay_covers_short_tail_and_ends_early(self):
        self.assertEqual(whisper._repeat_trace([5] * 224, 16), (8, 2, 9, 54))
        self.assertEqual(whisper._repeat_trace([5] * 224, 12), (8, 3, 9, 54))
        self.assertEqual(whisper._repeat_trace([5] * 20 + [50257], 12), (7, 2, 1, 4))
        stages = {
            "decoder": {"visits": 8},
            "decoder_repeat": {"visits": 2, "elapsed_us": 5000},
            "decoder_repeat_wide": {"visits": 1, "elapsed_us": 5000},
            "vocabulary_group": {"visits": 3, "elapsed_us": 5000},
        }
        ids = [5] * 20 + [50257]
        whisper.check_repeats(stages, ids, "esp32p4")
        with self.assertRaisesRegex(ValueError, "decoder target"):
            whisper.check_repeats(stages, ids, "unrecorded")
        stages["decoder_repeat_other"] = {"visits": 1, "elapsed_us": 2}
        with self.assertRaisesRegex(ValueError, "decoder batches"):
            whisper.check_repeats(stages, ids, "esp32p4")
        del stages["decoder_repeat_other"]
        stages["decoder_repeat_wide"]["elapsed_us"] = 0
        with self.assertRaisesRegex(ValueError, "decoder batches"):
            whisper.check_repeats(stages, ids, "esp32p4")
