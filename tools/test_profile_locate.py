"""Diagnostics may compare hashes even when the capture cannot be timed."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from inference_profile import load, parse_uart
from profile_locate import locate
from test_verify_profile import paired_fixture, reference_uart, uart


def write_capture(path, *, failed=False, ambiguous=False, ref_image="9", corrupt=False):
    path.mkdir()
    report = paired_fixture()
    input_hash = ("6" if failed else "b") * 64
    report["input_sha256"] = input_hash
    nomi = uart().replace("b" * 64, input_hash)
    if not ambiguous:
        nomi = nomi.replace("op=1 bytes=4 hash=" + "d" * 64, "op=1 bytes=4 hash=" + "8" * 64)
        report["op_sha256"][1] = "8" * 64
    ref = reference_uart().replace("b" * 64, input_hash)
    if failed:
        ref = ref.replace("8" * 64, "5" * 64).replace("c" * 64, "4" * 64)
        report["checks"].remove("ESP-DL flash")
    if corrupt:
        ref = ref.replace("4" * 64, "3" * 64, 1)
    for name, log, firmware in (("nomi", nomi, "1"), ("espdl", ref, ref_image)):
        (path / f"{name}.log").write_text(log)
        report[name] = {**parse_uart(log), "firmware_sha256": firmware * 64}
    if failed:
        record = {"capture": report, "stage": "espdl", "error": "output mismatch"}
        (path / "failure.json").write_text(json.dumps(record))
    else:
        (path / "report.json").write_text(json.dumps(report))


class LocateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.control = Path(tmp.name) / "control"
        self.suspect = Path(tmp.name) / "suspect"
        self.out = Path(tmp.name) / "diagnostic.csv"

    def test_recover_only_diagnostics_for_a_divergent_reference(self):
        write_capture(self.control)
        write_capture(self.suspect, failed=True)
        text = io.StringIO()
        with redirect_stdout(text), self.assertRaisesRegex(ValueError, "timing remains invalid"):
            locate(self.control, self.suspect, self.out)
        self.assertIn("ESP-DL #1 Mul / Nomi #1 Wide.Lookup", text.getvalue())
        self.assertIn("ESP-DL #0 = Nomi #0", text.getvalue())
        with self.out.open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([r["status"] for r in rows], ["equal", "different"] * 2)
        self.assertEqual((rows[1]["nomi_sha256"], rows[1]["espdl_sha256"]), ("8" * 64, "5" * 64))
        self.assertFalse(any("us" == k or k.endswith("_us") for k in rows[0]))
        self.assertFalse((self.suspect / "report.json").exists())
        with self.assertRaisesRegex(ValueError, "timing invalid"):
            load(self.suspect)
        with redirect_stdout(io.StringIO()), self.assertRaises(FileExistsError):
            locate(self.control, self.suspect, self.out)

    def test_ambiguous_and_unmatched_outputs_cannot_be_diagnosed(self):
        write_capture(self.control, ambiguous=True)
        write_capture(self.suspect, failed=True)
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "diagnosis only"):
            locate(self.control, self.suspect, self.out)
        with self.out.open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual({r["control_match"] for r in rows}, {"ambiguous", "unmatched"})
        self.assertTrue(all(r["status"] == "unknown" and not r["nomi_op"] for r in rows))

    def test_reject_changed_firmware_and_logs(self):
        write_capture(self.control)
        write_capture(self.suspect, failed=True, ref_image="a")
        with self.assertRaisesRegex(ValueError, "incomparable ESP-DL firmware"):
            locate(self.control, self.suspect, self.out)
        (self.suspect / "espdl.log").write_text(reference_uart())
        with self.assertRaisesRegex(ValueError, "UART and failure.json disagree"):
            locate(self.control, self.suspect, self.out)
        self.assertFalse(self.out.exists())

    def test_reject_repeated_input_or_unstable_reference_frames(self):
        write_capture(self.control)
        write_capture(self.suspect, failed=True, corrupt=True)
        with self.assertRaisesRegex(ValueError, "different input"):
            locate(self.control, self.control, self.out)
        with self.assertRaisesRegex(ValueError, "output mismatch"):
            locate(self.control, self.suspect, self.out)
        self.assertFalse(self.out.exists())
