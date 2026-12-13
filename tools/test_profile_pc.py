"""PC sampling is optional and must not affect the verified timing record."""

import copy
import hashlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from inference_profile import parse_uart, validate
from profile_pc import sample_operator, sampled_functions
from test_verify_profile import fixture, uart


def histogram():
    return {
        "name": "esp_emu_pc_histogram",
        "args": {
            "samples": [
                {"pc": "0x0040", "fn": "nomi_layer", "n": 45},
                {"pc": "0x0044", "fn": "nomi_layer", "n": 35},
                {"pc": "0x0080", "fn": "memcpy", "n": 60},
                {"pc": "0x1000", "n": 1},
            ]
        },
    }


class PcTests(unittest.TestCase):
    def test_rank_retained_counts_and_keep_peak_instruction(self):
        rows = sampled_functions([{"name": "main"}, histogram()])
        self.assertEqual(
            [r["symbol"] for r in rows], ["nomi_layer", "memcpy", "0x1000"]
        )
        self.assertEqual(rows[0]["retained_samples"], 80)
        self.assertEqual(rows[0]["retained_pcs"], 2)
        self.assertEqual(rows[0]["peak_pc"], "0x0040")
        self.assertEqual(rows[0]["peak_samples"], 45)

    def test_reject_absent_duplicate_or_malformed_samples(self):
        for events in [[], [histogram()] * 2, {}, [1]]:
            with self.assertRaises(ValueError):
                sampled_functions(events)
        for data in [{"pc": "0x44"}, {"pc": "garbage"}, {"n": True}, {"n": -1}]:
            h = histogram()
            h["args"]["samples"][0].update(data)
            with self.assertRaises(ValueError):
                sampled_functions([h])

    def test_replay_has_independent_times_but_must_verify(self):
        report = fixture()
        log = "\n".join(
            line
            for line in uart().splitlines()
            if "cores=2" not in line and "op=1" not in line
        ).replace("d" * 64, "c" * 64)
        # Discard the second core's op lines as well.
        log = (
            log.split("probe cores=1")[0]
            + f"probe cores=1 op=0 bytes=4 hash={'c' * 64}\nI (42) nomi: profile done"
        )
        report.update(
            cores=[1],
            checks=["host", "host prefix"],
            op_sha256=["c" * 64],
            isolated={
                "index": 25,
                "source_pack_sha256": "1" * 64,
                "source_input_sha256": "2" * 64,
            },
            nomi={**parse_uart(log), "firmware_sha256": "3" * 64},
            emulator_sha256=hashlib.sha256(b"binary").hexdigest(),
        )
        meta = report["graph"]
        meta.update(ops=meta["ops"][:1], input_bytes=meta["arena_bytes"])
        original = copy.deepcopy(validate(report))
        replay = log.replace("us=200 ", "us=400 ")

        def run(cmd, *, stdout, **kwargs):
            stdout.write(("application ELF #1 is its build\n" + replay).encode())
            cmd[cmd.index("--trace") + 1].write_text(json.dumps([histogram()]))
            return Namespace(returncode=0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.elf").write_bytes(b"elf")
            (root / "emu").write_bytes(b"binary")
            args = Namespace(
                output=root / "capture",
                esp_emu="emu",
                chip="s3",
                pc_period=7,
                timeout=10,
            )
            args.output.mkdir()
            with (
                patch("profile_pc.shutil.which", return_value=str(root / "emu")),
                patch("profile_pc.subprocess.run", side_effect=run),
                redirect_stdout(io.StringIO()),
            ):
                sample_operator(args, root, report)
                self.assertEqual(report, original)
                self.assertNotIn("400", (args.output / "pc.csv").read_text())
                self.assertEqual(
                    json.loads((args.output / "pc.json").read_text())["period_ticks"], 7
                )
                args.output = root / "corrupt"
                args.output.mkdir()
                replay = replay.replace("c" * 64, "7" * 64)
                with self.assertRaisesRegex(ValueError, "divergent operator"):
                    sample_operator(args, root, report)
                self.assertFalse((args.output / "pc.csv").exists())
