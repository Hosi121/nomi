"""Check the weight pipeline against the same logit reference on every boot."""

import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import profile_llm as profile

SETTINGS = """CONFIG_IDF_TARGET="esp32s3"
CONFIG_NOMI_SD_WEIGHT_CACHE_MIB=0
CONFIG_NOMI_GENERATE_TOKENS=3
CONFIG_NOMI_PREFILL_BATCH=5
CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ=160
CONFIG_SPIRAM_SPEED=40
"""

UART = """[INFO cli::run] SD card: card.img (32 MiB, read-only)
[INFO cli::run] Starting emulation (chip=esp32s3, batch_size=50000)
I (3) boot: chip revision: v0.0
I (32) esp_psram: Speed: 40MHz
I (120) cpu_start: cpu freq: 160000000 Hz
I (140) nomi: LLM start model=4096 arena=2048 io=512 prefill=128 setup_us=20
I (141) nomi: step=0 token=1 model_bytes=4200 reads=9 elapsed_us=900 read_us=500 yield_us=10 other_us=390 request_us=950
I (143) nomi: step=1 token=2 model_bytes=4096 reads=8 elapsed_us=600 read_us=400 yield_us=20 other_us=180 request_us=2350
I (144) nomi: step=2 token=0 model_bytes=4096 reads=8 elapsed_us=700 read_us=440 yield_us=20 other_us=240 request_us=3450
I (145) nomi: weight pipeline jobs=21 free_stack=800
I (145) nomi: heap since boot: psram_total=8388608 psram_min_free=8300000 internal_total=50000 internal_min_free=42000
I (145) nomi: LLM PASS tokens=3 logits=9 mismatches=0 max_abs=0.0000000 status=0 bit_differences=0
"""


class LlmProfileTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for name in profile.VARIANTS:
            dest = self.folder / name
            dest.mkdir()
            (dest / "merged-binary.bin").write_bytes(name.encode())
            (dest / "sdkconfig").write_text(
                SETTINGS + ("CONFIG_NOMI_DUAL_CORE=y\n" if name == "candidate" else "")
            )
        self.settings = profile.configuration(self.folder)
        self.log = self.folder / "verification.log"
        self.log.write_text(UART)

    def test_clean_inference_excludes_reference_io(self):
        result = profile.sample(self.log, self.settings, "candidate")
        self.assertEqual(result["first_us"], 950)
        self.assertEqual(result["decode_us"], 650)
        self.assertEqual(result["inference_us"], 2200)
        self.assertEqual(result["internal_upper_bytes"], 8000)
        self.assertEqual(result["free_stack"], 800)
        self.assertEqual(result["read_us"], 1340)
        with self.assertRaisesRegex(ValueError, "unexpected worker"):
            profile.sample(self.log, self.settings, "baseline")

    def test_breakdown_uses_all_steps_and_excludes_setup_and_checks(self):
        a = profile.sample(self.log, self.settings, "candidate")
        b = deepcopy(a)
        b["steps"][1].update(elapsed_us=800, read_us=600, model_bytes=4200)
        means = dict(profile.step_breakdown([a, b]))
        first, later = means["first step"], means["decode/token"]
        self.assertEqual(first["elapsed_us"], 900)
        self.assertEqual(first["model_bytes"], 4200)
        self.assertEqual(later["elapsed_us"], 700)
        self.assertEqual(later["read_us"], 470)
        self.assertAlmostEqual(later["read_pct"], 47000 / 700)
        self.assertEqual(later["model_bytes"], 4122)
        self.assertEqual(later["yield_us"] + later["other_us"], 230)
        for step in a["steps"][1:]:
            step.update(read_us=0, other_us=step["elapsed_us"] - step["yield_us"], reads=0, model_bytes=0)
        self.assertEqual(dict(profile.step_breakdown([a]))["decode/token"]["read_pct"], 0)

    def test_rejects_tolerated_rounding_and_inconsistent_or_failed_boot(self):
        for old, new in [
            ("bit_differences=0", "bit_differences=1"),
            ("bit_differences=0", ""),
            ("logits=9", "logits=0"),
            ("logits=9", "logits=5"),
            ("tokens=3", "tokens=2"),
            ("LLM start", "task_wdt: fault\nnomi: LLM start"),
            ("LLM PASS", "LLM FAIL"),
            ("step=1", "step=0"),
            ("token=0", "token=3"),
            ("other_us=180", "other_us=181"),
            ("read_us=400", "read_us=400 read_us=400"),
            ("request_us=2350", "request_us=1500"),
            ("jobs=21", "jobs=0"),
            ("psram_total=8388608", "psram_total=1"),
            ("160000000", "240000000"),
            ("Speed: 40MHz", "Speed: 80MHz"),
            ("read-only", "read-write"),
        ]:
            with self.subTest(change=(old, new)), self.assertRaises(ValueError):
                self.log.write_text(UART.replace(old, new))
                profile.sample(self.log, self.settings, "candidate")
        with self.assertRaises(ValueError):
            self.log.write_text(UART + UART)
            profile.sample(self.log, self.settings, "candidate")

    def test_nonmedian_boot_must_also_match(self):
        result = profile.sample(self.log, self.settings, "candidate")
        for change in ("token", "model_bytes"):
            with self.subTest(field=change), self.assertRaisesRegex(ValueError, "traffic"):
                changed = deepcopy(result)
                changed["steps"][1][change] -= 1
                profile.compare({"baseline": [result] * 3, "candidate": [result, changed, result]})
        changed = deepcopy(result)
        changed["steps"][0]["reads"] *= 2
        groups = {"baseline": [result], "candidate": [changed]}
        self.assertEqual(profile.compare(groups)["decode_us"]["speedup"], 1)

    def test_only_the_predicted_first_step_and_memory_savings_are_allowed(self):
        ref = profile.sample(self.log, self.settings, "candidate")
        new = deepcopy(ref)
        new["steps"][0]["model_bytes"] -= 48
        new["start"]["prefill"] -= 64
        new["start"]["arena"] -= 16
        groups = {"baseline": [ref] * 3, "candidate": [new] * 3}
        expected = (48, 64, 16)
        self.assertEqual(profile.compare(groups, expected)["first_us"]["speedup"], 1)
        self.assertEqual(new["steps"][0]["model_bytes"], 4152)
        for wrong in [profile.NO_SAVINGS, (49, 64, 16), (48, 63, 16), (48, 64, 17), (-1, 0, 0)]:
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                profile.compare(groups, wrong)
        for key in ("model", "io"):
            bad = deepcopy(new)
            bad["start"][key] -= 1
            with self.assertRaisesRegex(ValueError, "memory"):
                profile.compare({"baseline": [ref], "candidate": [bad]}, expected)
        for step, key in ((1, "model_bytes"), (0, "model_bytes"), (2, "token")):
            bad = deepcopy(new)
            bad["steps"][step][key] += 1
            with self.assertRaisesRegex(ValueError, "traffic"):
                profile.compare({"baseline": [ref] * 3, "candidate": [new, bad, new]}, expected)

    def test_changed_sdk_options_are_not_a_worker_comparison(self):
        (self.folder / "candidate/sdkconfig").write_text(SETTINGS.replace("BATCH=5", "BATCH=3"))
        with self.assertRaisesRegex(ValueError, "SDK settings"):
            profile.configuration(self.folder)

    def test_compare_two_verified_captures_without_repeating_boots(self):
        card = self.folder / "card"
        card.write_bytes(b"same card")
        both = SETTINGS + "CONFIG_NOMI_DUAL_CORE=y\n"
        (self.folder / "baseline/sdkconfig").write_text(both)

        def capture(name, *, reads=4200, rounds=2):
            args = argparse.Namespace(
                folder=self.folder / name,
                baseline=self.folder / "baseline",
                candidate=self.folder / "candidate",
                sd=card, esp_emu="test-emu", timeout=10, rounds=rounds, resume_from=None,
                expect_saved_bytes=(4200 - reads, 0, 0),
            )

            def run(cmd, check):
                boot = Path(cmd[2])
                text = UART
                if boot.parent.name == "candidate":
                    text = text.replace("model_bytes=4200", f"model_bytes={reads}")
                (boot / "verification.log").write_text(text)

            with (
                patch.object(profile.shutil, "which", return_value=str(self.log)),
                patch.object(profile.subprocess, "run", side_effect=run),
            ):
                profile.capture(args)
            return args.folder

        earlier = capture("earlier")
        (self.folder / "candidate/merged-binary.bin").write_bytes(b"new")
        later = capture("later", reads=4100)
        result = profile.compare_captures(earlier, later, (100, 0, 0))
        self.assertEqual(result["expected_savings_bytes"], [100, 0, 0])
        for side, path in (("baseline", earlier), ("candidate", later)):
            self.assertEqual(result["firmware"][side], profile.digest(path / side / "merged-binary.bin"))
        with self.assertRaisesRegex(ValueError, "traffic"):
            profile.compare_captures(earlier, later)
        with self.assertRaisesRegex(ValueError, "rounds"):
            profile.compare_captures(earlier, capture("short", rounds=1))
        for variant in profile.VARIANTS:
            (self.folder / variant / "sdkconfig").write_text(both.replace("BATCH=5", "BATCH=3"))
        with self.assertRaisesRegex(ValueError, "SDK configurations"):
            profile.compare_captures(earlier, capture("settings"))
        self.log.write_bytes(b"new emulator")
        with self.assertRaisesRegex(ValueError, "emulator_sha256"):
            profile.compare_captures(earlier, capture("emulator"))
        card.write_bytes(b"other card")
        with self.assertRaisesRegex(ValueError, "sd_sha256"):
            profile.compare_captures(earlier, capture("card2"))
        # Check even the unused variant in each source before taking endpoints.
        summary = later / "summary.json"
        saved = json.loads(summary.read_text())
        saved["medians"]["first_us"]["candidate"] += 1
        summary.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "summary changed"):
            profile.compare_captures(earlier, later)
        (earlier / "candidate/boot-2/verification.log").write_text(UART + "\n")
        with self.assertRaisesRegex(ValueError, "evidence changed"):
            profile.compare_captures(earlier, later)

    def test_real_capture_and_offline_recheck_paths(self):
        card = self.folder / "card"
        card.write_bytes(b"read only test fixture")
        args = argparse.Namespace(
            folder=self.folder / "out",
            baseline=self.folder / "baseline",
            candidate=self.folder / "candidate",
            sd=card,
            esp_emu="test-emu",
            timeout=10,
            rounds=2,
            resume_from=None,
            expect_saved_bytes=profile.NO_SAVINGS,
            csv=self.folder / "steps.csv",
            breakdown=True,
            min_worker_stack_bytes=512,
            max_regression_pct=0,
        )

        def run(cmd, check):
            self.assertTrue(check)
            self.assertIn("--fail-on-reset", cmd)
            self.assertEqual(cmd[cmd.index("--sd") + 1], str(card))
            boot = Path(cmd[2])
            text = UART
            if boot.parent.name == "baseline":
                text = "\n".join(line for line in text.splitlines() if "weight pipeline" not in line)
            (boot / "verification.log").write_text(text)

        with (
            patch.object(profile.shutil, "which", return_value=str(self.log)),
            patch.object(profile.subprocess, "run", side_effect=run) as mocked,
        ):
            report = profile.capture(args)
            self.assertEqual(mocked.call_count, 4)
        stored = json.loads((args.folder / "summary.json").read_text())
        self.assertEqual(report, profile.audit(args.folder))
        self.assertEqual(report, stored)
        with redirect_stdout(io.StringIO()) as output:
            profile.display(report, args)
            self.assertIn("decode/token", output.getvalue())
            self.assertIn("PSRAM peak <= 88,608 B", output.getvalue())
            args.csv = None
            args.min_worker_stack_bytes = 801
            with self.assertRaisesRegex(ValueError, "stack"):
                profile.display(report, args)
            args.min_worker_stack_bytes = 512
            timing = stored["medians"]["decode_us"]
            timing.update(baseline=1_074_567, candidate=1_074_567.5, change_pct=0.00004653)
            with self.assertRaisesRegex(ValueError, "decode_us"):
                profile.display(stored, args)
            self.assertIn("+0.00% (+0.5 us)", output.getvalue())
        self.assertEqual(len((self.folder / "steps.csv").read_text().splitlines()), 13)
        for filename in ("candidate/boot-2/verification.log", "baseline/merged-binary.bin", "manifest.json"):
            path = args.folder / filename
            data = path.read_bytes()
            path.write_bytes(data + b" ")
            with self.assertRaises(ValueError):
                profile.audit(args.folder)
            with self.assertRaises(ValueError):
                profile.progress(args.folder)
            path.write_bytes(data)

        with redirect_stdout(io.StringIO()) as output:
            profile.progress(args.folder)
        self.assertIn("4/4 verified boots", output.getvalue())

        # Only the last worker boot was interrupted. The first three must
        # be rechecked in order before launching the single missing boot.
        args.resume_from = args.folder
        args.folder = self.folder / "resumed"
        (args.resume_from / "summary.json").unlink()
        last = args.resume_from / "candidate/boot-2"
        (last / "boot.json").unlink()
        (last / "verification.log").write_text("booting")
        with (
            patch.object(profile.sys, "argv", ["profile_llm.py", "progress", str(args.resume_from)]),
            redirect_stdout(io.StringIO()) as output,
        ):
            profile.main()
        self.assertIn("3/4 verified boots", output.getvalue())
        self.assertIn("baseline 2  9 exact logits  first 0.000950 s", output.getvalue())
        self.assertNotIn("candidate 2", output.getvalue())
        self.assertNotIn("speedup", output.getvalue())
        self.assertFalse((args.resume_from / "summary.json").exists())
        # Even a self-consistent boot must belong to the same workload.
        first = args.resume_from / "candidate/boot-1"
        record = (first / "boot.json").read_bytes()
        (first / "verification.log").write_text(UART.replace("token=2", "token=1"))
        changed = profile.boot_record(args.resume_from, "candidate", 1, report["manifest"])
        (first / "boot.json").write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "token IDs"):
            profile.progress(args.resume_from)
        (first / "verification.log").write_text(UART)
        (first / "boot.json").write_bytes(record)
        with (
            patch.object(profile.shutil, "which", return_value=str(self.log)),
            patch.object(profile.subprocess, "run", side_effect=run) as mocked,
        ):
            self.assertEqual(profile.capture(args), report)
            mocked.assert_called_once()
            self.assertEqual(Path(mocked.call_args.args[0][2]), args.folder / "candidate/boot-2")
        self.assertEqual((last / "verification.log").read_text(), "booting")
        for invalid in ("nomi: LLM FAIL", UART.replace("bit_differences=0", "bit_differences=1")):
            (last / "verification.log").write_text(invalid)
            with self.assertRaises(ValueError):
                profile.verified_prefix(args.resume_from, report["manifest"])
            with self.assertRaises(ValueError):
                profile.progress(args.resume_from)
        (last / "verification.log").write_text("")
        (args.resume_from / "candidate/boot-1/boot.json").unlink()
        with self.assertRaisesRegex(ValueError, "gap"):
            profile.verified_prefix(args.resume_from, report["manifest"])
        with self.assertRaisesRegex(ValueError, "different capture"):
            profile.verified_prefix(args.resume_from, {**report["manifest"], "sd_sha256": "different"})


if __name__ == "__main__":
    unittest.main()
