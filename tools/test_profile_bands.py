import copy
import csv
import io
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from profile_bands import differences, run_bands
from test_verify_profile import fixture


def conv(height, pad, width=1):
    return {"Conv": {
        "hwc": [height, width, 4], "kernel": [3, 3], "stride": [1, 1], "pad": [pad, 1],
        "groups": 4, "shifts": {"len": 4, "start": 128},
        "dst": {"start": 12, "len": (height + 2 * pad - 2) * width * 4},
    }}


class BandTests(unittest.TestCase):
    def setUp(self):
        self.full = fixture()
        self.full["graph"]["ops"][0] = conv(5, 1)
        self.split = copy.deepcopy(self.full)
        self.split.update(
            plan="budget", pack_sha256="1" * 64, compile_arena_bytes=512,
            full_host={"pack_sha256": self.full["pack_sha256"], "arena_bytes": 512, "ops": 2},
        )
        self.split["graph"]["ops"] = [conv(3, 1), conv(5, 0)]
        for r in self.split["nomi"]["samples"]:
            if r["kind"] == "ops":
                r["ops_us"] = [60, 65] if r["trial"] == 3 else [1, 1]

    def test_counts_halos_and_one_real_timing_frame(self):
        row, = differences(self.full, self.split, 2)
        self.assertEqual(row["before_trial"], 3)
        self.assertEqual(row["before_us"], 120)
        self.assertEqual(row["delta_us"], 5)
        self.assertEqual(row["delta_calls"], 1)
        self.assertEqual(row["before_valid_macs"], 13 * 4)
        self.assertEqual(row["after_valid_macs"], (7 + 9) * 4)

    def test_layout_changes_keep_both_unmatched_shapes(self):
        self.split["graph"]["ops"] = [conv(3, 1, 2), conv(5, 0, 2)]
        added, gone = differences(self.full, self.split, 2)
        self.assertEqual(added["delta_us"], 125)
        self.assertIsNone(added["before_first_op"])
        self.assertEqual(gone["delta_us"], -120)
        self.assertIsNone(gone["after_first_op"])

    def test_tracks_reused_low_resolution_dots_and_packed_halfword_filters(self):
        def pair(h):
            return [
                {"JoinedPointwise": {
                    "spatial": [h, 8], "channels": [16, 8, 0, 0], "upsample": 1,
                    "shifts": {"len": 16}, "dst": {"len": h * 8 * 16},
                }},
                {"Wide": {"PackedConv3x3": {
                    "hwc": [h, 8, 16], "stride": 1, "shifts": {"len": 8},
                }}},
            ]

        self.full["graph"]["ops"] = pair(4)
        self.split["graph"]["ops"] = pair(2)
        rows = {row["category"]: row for row in differences(self.full, self.split, 2)}
        joined, wide = rows["JoinedPointwise"], rows["Wide.PackedConv3x3 3x3"]
        self.assertEqual(joined["geometry"], "w8 c16+8->16 upsample=1")
        self.assertEqual(joined["delta_valid_macs"], -2 * 8 * 16 * (8 + 16 // 4))
        self.assertEqual(wide["delta_valid_macs"], (4 - 10) * 22 * 16 * 8)

    def test_accepts_two_budgets_only_with_common_full_pack_and_firmware(self):
        other = copy.deepcopy(self.split)
        other["compile_arena_bytes"] = 576
        other["pack_sha256"] = "9" * 64
        self.assertEqual(differences(self.split, other, 2)[0]["delta_us"], 0)
        for field, value, error in [
            ("full_host", {**other["full_host"], "pack_sha256": "5" * 64}, "full packs"),
            ("nomi", {**other["nomi"], "firmware_sha256": "e" * 64}, "firmware"),
            ("input_sha256", "d" * 64, "input_sha256"),
            ("isolated", {}, "whole run"),
        ]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                differences(self.split, {**other, field: value}, 2)
        del other["op_sha256"]
        with self.assertRaisesRegex(ValueError, "check-ops"):
            differences(self.full, other, 2)

    def test_csv_exclusive_and_staging_is_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = Namespace(csv=root / "bands.csv", baseline=root, candidate=root, cores=2, top=1)
            out = io.StringIO()
            with patch("profile_bands.load", side_effect=[self.full, self.split] * 2), redirect_stdout(out):
                run_bands(args)
                with self.assertRaises(FileExistsError):
                    run_bands(args)
            with args.csv.open() as f:
                row, = csv.DictReader(f)
            self.assertEqual(row["delta_valid_macs"], "12")
            self.assertIn("clean incl. input 0.130 ms", out.getvalue())
            self.assertIn("1 -> 2 calls", out.getvalue())
