"""Rebuild SD measurements from the actual boot logs and output bytes."""

import csv
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import bench_model_sd as bench
import profile_latency as latency
import profile_sd as profile
import profile_sd_pc as pc

UART = """I (10) nomi: starting model=depth
I (20) nomi: phase=attention visits=2 elapsed_us=600 read_us=30 write_us=0
I (20) nomi: phase=feed_forward visits=2 elapsed_us=380 read_us=10 write_us=5
I (20) nomi: cores=2 parallel_jobs=3
I (20) nomi: file=0 read_bytes=100 write_bytes=0 read_us=32 write_us=0
I (20) nomi: file=1 read_bytes=12 write_bytes=0 read_us=8 write_us=0
I (20) nomi: file=2 read_bytes=0 write_bytes=6 read_us=0 write_us=5
I (20) nomi: model=depth rc=0 elapsed_us=1000 peak_rust_heap=32 model_read=100 input_read=12 output_written=6
I (20) nomi: model output ready
"""


class PhaseTraffic(unittest.TestCase):
    def test_model_traffic_is_part_of_read_traffic(self):
        log = UART.replace(
            "phase=attention",
            "phase=attention read_bytes=92 write_bytes=0 model_bytes=80 model_us=22",
        ).replace(
            "phase=feed_forward",
            "phase=feed_forward read_bytes=20 write_bytes=6 model_bytes=20 model_us=10",
        )
        run = bench.measurement(log, "depth", 2)
        old = bench.measurement(UART, "depth", 2)
        for sample in (old, run):
            sample.update(cores=2, round=1)
        phase = next(profile.phase_rows(run, old))
        self.assertEqual(phase["model_bytes"], 80)
        self.assertEqual(phase["read_bytes"], 92)
        self.assertEqual(phase["file_us"], 30)
        self.assertIsNone(phase["delta_model_bytes"])
        for before, after in [
            ("model_bytes=80", "model_bytes=93"),
            ("model_bytes=20", "model_bytes=19"),
            ("model_us=10", "model_us=11"),
            ("model_us=22", "model_us=21"),
            ("read_bytes=92", "read_bytes=91"),
            ("write_bytes=6 model_bytes", "write_bytes=7 model_bytes"),
            ("write_bytes=6 model_bytes", "model_bytes"),
        ]:
            with self.subTest(after=after), self.assertRaises(ValueError):
                bench.measurement(log.replace(before, after), "depth", 2)


class LatencyBudget(unittest.TestCase):
    def test_rate_rounds_up_and_allows_a_fixed_boot_on_the_boundary(self):
        self.assertEqual(latency.required_factor([100], [70], 60), 2.334)
        self.assertIsNone(latency.required_factor([100], [40], 60))
        self.assertEqual(latency.required_factor([200, 100, 300], [200, 0, 0], 100), 2)
        self.assertEqual(latency.required_factor([100, 201], [0, 101], 101), 50.5)
        self.assertIsNone(latency.required_factor([100, 201], [0, 100], 100))

    def test_reorder_boots_after_scaling_and_count_each_callback_once(self):
        def boot(total, time):
            return {
                "elapsed_us": total,
                "stages": {
                    "compute": {"elapsed_us": time + 10, "read_us": 10, "write_us": 0}
                },
                "files": [{"read_us": 10, "write_us": 5}],
            }

        samples = [boot(100, 10), boot(120, 100), boot(130, 80)]
        # At 2x, sort 95,70,90 anew. The original middle boot is now fastest.
        self.assertEqual(
            list(latency.scenarios(samples, 90)),
            [("compute", 90, 50, 2.0), ("all file I/O", 82.5, 35, 1.667)],
        )
        del samples[0]["stages"]["compute"]
        self.assertEqual(next(latency.scenarios(samples, 90)), ("compute", 90, 50, 2.0))
        samples[1]["elapsed_us"] = 50
        with self.assertRaisesRegex(ValueError, "exceed"):
            list(latency.scenarios(samples, 90))


class Captures(unittest.TestCase):
    def test_interactive_comparison_authenticates_everything_except_the_budget(self):
        def request(budget, payload=b"points"):
            data = b"ESAMSEQ1" + (3).to_bytes(4, "little") + budget.to_bytes(4, "little") + b"ESAMEMB1" + payload
            path = self.root / str(budget)
            path.write_bytes(data)
            return path, {
                "model": "promptsam", "chip": "esp32p4",
                "sdkconfig_sha256": "a" * 64, "emulator_sha256": "b" * 64,
                "firmware_sha256": "c" * 64,
                "sha256": {"model.bin": "d" * 64, "input.bin": hashlib.sha256(data).hexdigest(), "output.bin": "e" * 64},
                "bytes": {"model.bin": 64, "input.bin": len(data), "output.bin": 12},
                "samples": [
                    {"cores": 2, "stages": {
                        "first_query": {"visits": 1, "elapsed_us": 103},
                        "next_query": {"visits": 2, "elapsed_us": duration},
                    }} for duration in (81, 90, 190)
                ],
            }

        a, before = request(0)
        b, after = request(1024)
        with self.assertRaisesRegex(ValueError, "input.bin"):
            profile.compare_inputs(before, after)
        self.assertEqual(profile.compare_inputs(before, after, prompt_inputs=[a, b]), [0, 1024])
        self.assertEqual(profile.query_times(after, 2), {"first_query": 103, "next_query": 45})
        with self.assertRaisesRegex(ValueError, "original interactive"):
            profile.compare_inputs(before, after, prompt_inputs=[b, a])
        c, changed = request(2048, b"POINTS")
        with self.assertRaisesRegex(ValueError, "outside"):
            profile.compare_inputs(before, changed, prompt_inputs=[a, c])
        for field in ("firmware_sha256", "sdkconfig_sha256", "emulator_sha256"):
            with self.assertRaises(ValueError):
                profile.compare_inputs(before, {**after, field: "f" * 64}, prompt_inputs=[a, b])
        with self.assertRaises(ValueError):
            profile.compare_inputs(before, after, True, [a, b])
        after["samples"][1]["stages"]["next_query"]["visits"] = 1
        with self.assertRaisesRegex(ValueError, "incomplete"):
            profile.compare_inputs(before, after, prompt_inputs=[a, b])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.capture = self.root / "saved"
        for name in (
            "model.bin",
            "input.bin",
            "merged-binary.bin",
            "sdkconfig",
            "output.bin",
        ):
            (self.root / name).write_bytes(name[:6].encode())
        self.calls = []

    def emulate(self, args, **_):
        cores = int(args[args.index("--cores") + 1])
        self.calls.append(cores)
        base = Path(args[3]) / ("esp32p4" if cores == 1 else "esp32p4-2c")
        base.with_suffix(".log").write_text(UART.replace("cores=2", f"cores={cores}"))
        base.with_suffix(".bin").write_bytes(b"output")
        return subprocess.CompletedProcess(args, 0)

    def run_bench(self, run=None, extra=()):
        cmd = [
            "bench_model_sd.py",
            "depth",
            self.root,
            "esp32p4",
            self.root,
            "--rounds",
            "2",
            "--esp-emu",
            sys.executable,
            "--capture",
            self.capture,
            *extra,
        ]
        stdout = io.StringIO()
        self.stderr = io.StringIO()
        with (
            patch.object(sys, "argv", list(map(str, cmd))),
            patch.object(bench.subprocess, "run", side_effect=run or self.emulate),
            redirect_stdout(stdout),
            redirect_stderr(self.stderr),
        ):
            bench.main()
        return json.loads(stdout.getvalue())

    def test_saved_build_keeps_its_config_after_the_build_directory_moves(self):
        source = self.root / "original"
        source.mkdir()
        config = source / "sdkconfig"
        config.write_bytes((self.root / "sdkconfig").read_bytes())
        (source / "merged-binary.bin").write_bytes(b"before")
        options = "NOMI_MODELS:STRING=depth\nNOMI_MODEL_IO_PROFILE:BOOL=ON\n"
        (self.root / "CMakeCache.txt").write_text(options)
        (source / "CMakeCache.txt").write_text(f"SDKCONFIG:FILEPATH={config}\n" + options)
        expected = bench.settings(source)

        saved = source.rename(self.root / "archived")
        extra = ["--baseline-build", saved]
        with self.assertRaises(SystemExit):
            self.run_bench(extra=extra)
        self.assertIn(str(config), self.stderr.getvalue())
        self.assertFalse(self.calls)
        self.assertFalse(self.capture.exists())

        (saved / "CMakeCache.txt").write_text(options)
        self.assertEqual(bench.settings(saved), expected)
        report = self.run_bench(extra=extra)
        self.assertEqual(report["sdkconfig_sha256"], expected["sdkconfig_sha256"])
        self.assertEqual(profile.load(self.capture / "baseline")["options"], expected["options"])

    def test_alternate_firmware_and_resume_each_verified_boot(self):
        baseline = self.root / "original"
        baseline.mkdir()
        (baseline / "merged-binary.bin").write_bytes(b"before")
        (baseline / "sdkconfig").write_bytes(b"different")
        extra = ["--baseline-build", baseline]
        with self.assertRaises(SystemExit):
            self.run_bench(extra=extra)
        self.assertEqual(self.calls, [])
        (baseline / "sdkconfig").write_bytes((self.root / "sdkconfig").read_bytes())
        order = []

        def run(args, **kwargs):
            order.append((Path(args[3]) / "merged-binary.bin").read_bytes())
            if len(order) == 4:
                raise subprocess.CalledProcessError(1, args)
            return self.emulate(args, **kwargs)

        with self.assertRaises(subprocess.CalledProcessError):
            self.run_bench(run, extra)
        saved = self.capture / "candidate"
        self.assertEqual(len(list(saved.glob("failed-round-1-2c-*"))), 1)
        cmd = ["profile_sd.py", str(self.capture), "--progress"]
        with (
            patch.object(sys, "argv", cmd),
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()),
        ):
            profile.main()
            self.assertIn("2/4 verified", out.getvalue())
            self.assertIn("1/4 verified", out.getvalue())
            cmd.pop()
            with self.assertRaises(SystemExit):
                profile.main()
            self.assertNotIn("paired rounds", out.getvalue())
        result = self.run_bench(run, extra)
        self.assertEqual(order, [b"before", b"merged"] * 2 + [b"merged"] + [b"before", b"merged"] * 2)
        self.assertEqual(self.calls, [1, 1, 2, 2, 2, 2, 1, 1])
        self.assertEqual(result, bench.load_capture(saved))
        before = bench.load_capture(self.capture / "baseline")
        profile.compare_inputs(before, result)
        self.assertEqual(before["paired_firmware"], result["paired_firmware"])
        self.assertNotEqual(before["firmware_sha256"], result["firmware_sha256"])
        # Even if a build changes on just one side, never mix old samples
        # from a different pair with the replacement.
        (self.root / "merged-binary.bin").write_bytes(b"new")
        with self.assertRaises(SystemExit):
            self.run_bench(extra=extra)
        self.assertEqual(len(self.calls), 8)

    def test_pair_model_archives_in_one_firmware_with_a_common_reference(self):
        original = self.root / "old.bin"
        extra = ["--baseline-model", original, "--cores", "2"]
        with self.assertRaises(SystemExit):
            self.run_bench(extra=extra)
        original.write_bytes(b"original")
        read = []

        def run(args, **kwargs):
            work = Path(args[3])
            read.append((work / "model.bin").read_bytes())
            self.assertEqual((work / "input.bin").resolve(), self.root / "input.bin")
            return self.emulate(args, **kwargs)

        result = self.run_bench(run, extra)
        self.assertEqual(read, [b"original", b"model."] * 2)
        before, after = profile.capture_paths(self.capture)
        baseline = bench.load_capture(before)
        self.assertEqual(baseline["firmware_sha256"], result["firmware_sha256"])
        self.assertEqual(baseline["paired_models"], result["paired_models"])
        self.assertEqual(baseline["bytes"]["model.bin"], 8)
        self.assertEqual(result["bytes"]["model.bin"], 6)
        cmd = ["profile_sd.py", str(self.capture)]
        with (
            patch.object(sys, "argv", cmd),
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
        ):
            with self.assertRaises(SystemExit):
                profile.main()
            self.assertIn("--allow-model-change", err.getvalue())
            cmd.append("--allow-model-change")
            profile.main()
            self.assertIn("paired rounds", out.getvalue())
            self.assertIn("model archives differ", out.getvalue())
        self.run_bench(run, extra)
        original.write_bytes(b"replaced")
        with self.assertRaises(SystemExit):
            self.run_bench(run, extra)
        self.assertEqual(len(read), 4)
        info = bench.read_manifest(after)
        info["paired_models"] = {}
        (after / "manifest.json").write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError, "paired model"):
            profile.capture_paths(self.capture)

    def test_pair_rejects_archive_mutation_during_baseline(self):
        original = self.root / "old.bin"
        original.write_bytes(b"original")

        def change(args, **kwargs):
            original.write_bytes(b"replaced")
            return self.emulate(args, **kwargs)

        with self.assertRaisesRegex(ValueError, "fixture changed"):
            self.run_bench(change, ["--baseline-model", original])
        self.assertEqual(len(self.calls), 1)

    def make_pair(self, emulate=None):
        baseline = self.root / "original"
        baseline.mkdir()
        (baseline / "merged-binary.bin").write_bytes(b"before")
        (baseline / "sdkconfig").write_bytes((self.root / "sdkconfig").read_bytes())
        self.run_bench(emulate, ["--baseline-build", baseline, "--cores", "2", "--rounds", "3"])

    def test_paired_deltas_are_distinct_from_the_regression_limit(self):
        # Two wins, but the middle boot of each distribution is slower after the change.
        times = iter([1100, 1400, 1300, 1200, 1800, 1500])

        def run(args, **kwargs):
            result = self.emulate(args, **kwargs)
            elapsed = next(times)
            log = Path(args[3]) / "esp32p4-2c.log"
            log.write_text(
                UART.replace("elapsed_us=1000", f"elapsed_us={elapsed}")
                .replace("elapsed_us=600", f"elapsed_us={elapsed - 400}")
            )
            return result

        self.make_pair(run)
        csv_file, html = self.root / "pair.csv", self.root / "pair.html"
        cmd = ["profile_sd.py", self.capture, "--csv", csv_file, "--html", html,
               "--max-regression-pct", "0"]
        with (
            patch.object(sys, "argv", list(map(str, cmd))),
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
            self.assertRaises(SystemExit),
        ):
            profile.main()
        self.assertIn("slowed by 7.692%", err.getvalue())
        self.assertIn("Faster in 2/3 paired rounds", out.getvalue())
        self.assertIn("-300/-100/+300 us", out.getvalue())
        rows = {r["phase"]: r for r in csv.DictReader(csv_file.read_text().splitlines())}
        self.assertEqual(rows["attention"]["delta_wall_us"], "100")
        self.assertEqual(rows["attention"]["paired_median_us"], "-100")
        self.assertEqual(rows["feed_forward"]["paired_faster"], "0")
        text = html.read_text()
        ids = re.findall(r' id="([^"]+)"', text)
        self.assertEqual(len(set(ids)), len(ids))
        data = json.loads(text.split('type="application/json">')[1].split("</script>")[0])
        self.assertEqual(data["profiles"][0]["paired"]["paired_faster"], 2)
        self.assertEqual(data["profiles"][0]["phases"][0]["paired_rounds"], 3)

    def test_paired_root_rejects_wrong_firmware_roles_or_schedule(self):
        self.make_pair()
        before, after = profile.capture_paths(self.capture)
        cmd = ["profile_sd.py", str(self.capture), "--baseline", str(before)]
        with (
            patch.object(sys, "argv", cmd),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as err,
        ):
            profile.main()
        self.assertEqual(err.exception.code, 2)
        manifest = after / "manifest.json"
        info = bench.read_manifest(after)
        manifest.write_text("[]")
        with self.assertRaisesRegex(ValueError, "unknown SD capture"):
            profile.capture_paths(self.capture)
        for change in (
            {"paired_firmware": {}}, {"rounds": 2}, {"firmware_sha256": "invalid"},
            {"firmware_sha256": bench.read_manifest(before)["firmware_sha256"]},
        ):
            manifest.write_text(json.dumps({**info, **change}))
            with self.assertRaisesRegex(ValueError, "paired"):
                profile.capture_paths(self.capture)
        manifest.write_text(json.dumps(info))
        before.rename(self.root / "moved")
        after.rename(before)
        (self.root / "moved").rename(after)
        with self.assertRaisesRegex(ValueError, "paired firmware"):
            profile.capture_paths(self.capture)

    def test_paired_phases_require_both_sides_of_the_same_round_and_core(self):
        def boot(r, us, cores=2):
            stages = {"qk": {"elapsed_us": us}} if us else {}
            return {"round": r, "cores": cores, "elapsed_us": 100 + us, "stages": stages}

        after = {"samples": [boot(1, 23), boot(2, 11), boot(1, 99, 1)]}
        before = {"samples": [boot(2, 0), boot(1, 27)]}
        stats = profile.paired_timings(after, before, 2)
        self.assertEqual(stats[None]["paired_median_us"], 3.5)
        self.assertEqual(stats["qk"]["paired_rounds"], 1)
        self.assertEqual(stats["qk"]["paired_median_us"], -4)
        before["samples"][1] = boot(1, 0)
        self.assertIsNone(profile.paired_timings(after, before, 2)["qk"]["paired_max_us"])
        with self.assertRaisesRegex(ValueError, "schedule"):
            profile.paired_timings(after, before, 1)

    def test_pc_replays_are_separate_and_require_matching_firmware_and_output(self):
        clean = self.run_bench()
        elf = self.root / "app.elf"
        elf.write_bytes(b"symbols")
        extra = ["--pc-elf", elf, "--pc-period", "11"]
        cores = []
        trace = b'[\n{"name":"esp_emu_pc_histogram","args":{"samples":[{"pc":"0x20","n":12}]}}\n]\n'

        def emulate(cmd, **kwargs):
            if "--trace" in cmd:
                self.assertIn("--exit-on", cmd)
                log = UART.replace("elapsed_us=1000", "elapsed_us=2000").replace(
                    "cores=2", f"cores={cores[-1]}"
                )
                kwargs["stdout"].write((confirmation + log).encode())
                Path(cmd[cmd.index("--trace") + 1]).write_bytes(trace)
            elif cmd[0] == "mcopy" and cmd[-2] == "::OUTPUT.BIN":
                Path(cmd[-1]).write_bytes(result)
            elif cmd[0] == "mcopy" and cmd[-1] == "::CORES.TXT":
                cores.append(int(Path(cmd[-2]).read_text()))
            else:
                self.assertIn(cmd[0], ("mkfs.fat", "mcopy"))
            return subprocess.CompletedProcess(cmd, 0)

        result = b"output"
        confirmation = ""
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            self.run_bench(emulate, extra)
        confirmation = "application ELF #1 is its build\n"
        result = b"broken"
        with self.assertRaisesRegex(ValueError, "disagrees with host"):
            self.run_bench(emulate, extra)
        self.assertFalse((self.capture / "pc-1c").exists())
        result = b"output"
        self.assertEqual(self.run_bench(emulate, extra), clean)
        self.assertEqual(self.run_bench(emulate, extra), clean)
        self.assertEqual(cores, [1, 1, 1, 2])
        self.assertEqual(bench.load_capture(self.capture), clean)
        with (
            patch.object(sys, "argv", ["profile_sd.py", str(self.capture), "--pc-top", "1"]),
            redirect_stdout(io.StringIO()) as output,
        ):
            profile.main()
        self.assertEqual(output.getvalue().count("Separate PC replay every 11 ticks"), 2)
        self.assertIn("0x20", output.getvalue())
        for name in ("guest.log", "guest.bin", "histogram.json", "pc.csv"):
            path = self.capture / "pc-2c" / name
            data = path.read_bytes()
            path.write_bytes(data + b" ")
            with self.assertRaises(ValueError):
                self.run_bench(emulate, extra)
            path.write_bytes(data)
        elf.write_bytes(b"other build")
        with self.assertRaisesRegex(ValueError, "changed SD PC evidence"):
            self.run_bench(emulate, extra)

    def test_pc_trace_must_finish_and_contain_one_histogram(self):
        event = b'{"name":"esp_emu_pc_histogram"}\n'
        for data in (b"[]", event, event * 2 + b"]\n"):
            with self.assertRaises(ValueError):
                pc.histogram(io.BytesIO(data))

    def test_resume_only_complete_boots(self):
        def fail(args, **kwargs):
            if len(self.calls) == 1:
                raise InterruptedError
            return self.emulate(args, **kwargs)

        with self.assertRaises(InterruptedError):
            self.run_bench(fail)
        with self.assertRaises(FileNotFoundError):
            bench.load_capture(self.capture)
        progress = io.StringIO()
        with (
            patch.object(sys, "argv", ["profile_sd.py", "--progress", str(self.capture)]),
            redirect_stdout(progress),
        ):
            profile.main()
        self.assertIn("1/4 verified  1 failed attempts", progress.getvalue())
        self.assertIn("round-1-1c  0.001000 s", progress.getvalue())
        self.assertNotIn("median", progress.getvalue().lower())
        report = self.run_bench()
        self.assertIn("verified 4/4 round-2-1c", self.stderr.getvalue())
        self.assertEqual(self.calls, [1, 2, 2, 1])
        self.assertEqual(bench.load_capture(self.capture), report)
        self.assertEqual(self.run_bench(), report)
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(report["median_elapsed_us"], {"1": 1000, "2": 1000})
        for name in (
            "model.bin",
            "input.bin",
            "merged-binary.bin",
            "sdkconfig",
            "output.bin",
        ):
            path = self.root / name
            original = path.read_bytes()
            path.write_bytes(b"changed")
            with self.assertRaises(SystemExit):
                self.run_bench()
            path.write_bytes(original)
        self.assertEqual(len(self.calls), 4)

    def test_progress_checks_saved_outputs_and_cannot_apply_acceptance_limits(self):
        self.run_bench()
        with (
            patch.object(sys, "argv", [
                "profile_sd.py", str(self.capture), "--progress", "--max-heap-bytes", "0",
            ]),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            profile.main()
        self.assertEqual(error.exception.code, 2)
        (self.capture / "round-1-2c" / "guest.bin").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "disagrees"):
            profile.progress(self.capture)

    def test_recovered_allocation_only_on_a_nonrepresentative_boot(self):
        warning = (
            "\x1b[33mW (66371) nomi: allocation_failed phase=conv_3x3 bytes=696320 "
            "align=4 free_psram=1104512 largest_psram=655360\x1b[0m\n"
        )

        def run(args, **kwargs):
            result = self.emulate(args, **kwargs)
            if self.calls == [1, 2, 2]:
                log = Path(args[3]) / "esp32p4-2c.log"
                log.write_text(UART.replace("I (20) nomi: cores", warning + "I (20) nomi: cores"))
            return result

        report = self.run_bench(run)
        self.assertEqual(profile.representative(report, 2)[0]["round"], 1)
        cmd = ["profile_sd.py", str(self.capture), "--cores", "2"]
        with (
            patch.object(sys, "argv", cmd),
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
        ):
            profile.main()
            self.assertIn("allocation failed in conv_3x3, 696,320 B", out.getvalue())
            self.assertIn("largest block 655,360 B", out.getvalue())
            cmd.append("--reject-allocation-failures")
            with self.assertRaises(SystemExit):
                profile.main()
            self.assertIn("round 2 recorded 1 allocation warning", err.getvalue())
            cmd[3] = "1"
            profile.main()
            summary = self.root / "summary.json"
            summary.write_text(json.dumps(report))
            cmd[1] = str(summary)
            with self.assertRaises(SystemExit):
                profile.main()
            self.assertIn("needs a raw capture", err.getvalue())

        sample = report["samples"][2]
        log = self.capture / "round-2-2c" / "guest.log"
        log.write_text(warning.replace("bytes=696320", ""))
        with self.assertRaisesRegex(ValueError, "changed UART"):
            profile.allocation_warnings(self.capture, sample)
        with self.assertRaisesRegex(ValueError, "malformed allocation"):
            profile.allocation_warnings(self.capture, {**sample, "uart_sha256": bench.digest(log)})

    def test_allocation_gate_requires_profiled_uart(self):
        def run(args, **kwargs):
            result = self.emulate(args, **kwargs)
            log = Path(args[3]) / "esp32p4-2c.log"
            log.write_text("\n".join(
                line for line in UART.splitlines() if "phase=" not in line and "file=" not in line
            ))
            return result

        self.run_bench(run, ["--cores", "2"])
        cmd = ["profile_sd.py", str(self.capture), "--reject-allocation-failures"]
        with (
            patch.object(sys, "argv", cmd),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as err,
            self.assertRaises(SystemExit),
        ):
            profile.main()
        self.assertIn("require NOMI_MODEL_IO_PROFILE", err.getvalue())

    def test_replay_requires_original_uart_summary_output_and_manifest(self):
        self.run_bench()
        folder = self.capture / "round-2-2c"
        for name in ("guest.log", "sample.json", "guest.bin"):
            path = folder / name
            original = path.read_bytes()
            path.write_bytes(original + b"changed")
            with self.assertRaises(ValueError):
                bench.load_capture(self.capture)
            with self.assertRaises(ValueError):
                self.run_bench()
            path.write_bytes(original)
        path = self.capture / "manifest.json"
        path.write_text(path.read_text().replace("esp32p4", "esp32s3"))
        with self.assertRaisesRegex(ValueError, "changed"):
            bench.load_capture(self.capture)

    def test_bad_boot_is_never_published(self):
        def wrong_output(args, **kwargs):
            child = self.emulate(args, **kwargs)
            (Path(args[3]) / "esp32p4.bin").write_bytes(b"wrong!")
            return child

        with self.assertRaisesRegex(ValueError, "disagrees"):
            self.run_bench(wrong_output)
        self.assertFalse(list(self.capture.glob("round-*")))
        (folder,) = self.capture.glob("failed-round-1-1c-*")
        self.assertEqual((folder / "guest.bin").read_bytes(), b"wrong!")
        failure = json.loads((folder / "failure.json").read_text())
        self.assertEqual(failure["error"], "ValueError")
        self.assertIn("disagrees", failure["reason"])
        self.assertNotIn("elapsed_us", failure)
        self.assertFalse((folder / "sample.json").exists())

    def test_failed_retry_retains_only_the_current_uart_and_monitor_error(self):
        # Rounds alternate 1, 2, 2, 1. Abort the second two-core boot
        # after it replaces the UART but before it can extract an output.
        def fail(args, **kwargs):
            if len(self.calls) < 2:
                return self.emulate(args, **kwargs)
            base = Path(args[3]) / "esp32p4-2c"
            self.assertFalse(base.with_suffix(".log").exists())
            self.assertFalse(base.with_suffix(".bin").exists())
            base.with_suffix(".log").write_bytes(b"task_wdt: core 0\xff\n")
            raise subprocess.CalledProcessError(1, args, stderr=b"model verification failed\n")

        for attempt in (1, 2):
            with self.assertRaises(subprocess.CalledProcessError):
                self.run_bench(fail)
            self.assertIn("model verification failed", self.stderr.getvalue())
            self.assertIn("failed SD boot saved", self.stderr.getvalue())
            self.assertFalse((self.capture / "round-2-2c").exists())
            failures = list(self.capture.glob("failed-round-2-2c-*"))
            self.assertEqual(len(failures), attempt)
            for folder in failures:
                self.assertFalse((folder / "guest.bin").exists())
                self.assertEqual((folder / "guest.log").read_bytes(), b"task_wdt: core 0\xff\n")
                record = json.loads((folder / "failure.json").read_text())
                self.assertEqual([record["round"], record["cores"], record["returncode"]], [2, 2, 1])
                self.assertEqual(set(record["sha256"]), {"guest.log", "runner.log"})
                for name, digest in record["sha256"].items():
                    self.assertEqual(bench.digest(folder / name), digest)
        report = self.run_bench()
        self.assertIn("retrying round-2-2c after 2 failed", self.stderr.getvalue())
        self.assertEqual(self.calls, [1, 2, 2, 1])
        self.assertEqual(report, bench.load_capture(self.capture))
        self.assertEqual(len(report["samples"]), 4)
        self.assertEqual(len(list(self.capture.glob("failed-*"))), 2)

    def test_matching_output_cannot_hide_a_watchdog_warning(self):
        def watchdog(args, **kwargs):
            child = self.emulate(args, **kwargs)
            with (Path(args[3]) / "esp32p4.log").open("a") as uart:
                uart.write("task_wdt: core 0\n")
            return child

        with self.assertRaisesRegex(ValueError, "task watchdog"):
            self.run_bench(watchdog)
        (folder,) = self.capture.glob("failed-round-1-1c-*")
        self.assertEqual((folder / "guest.bin").read_bytes(), b"output")
        self.assertIn("task_wdt:", (folder / "guest.log").read_text())
        self.assertFalse(list(self.capture.glob("round-*")))

    def test_validate_every_boot_in_json(self):
        report = self.run_bench()
        path = self.root / "report.json"
        path.write_text(json.dumps(report))
        self.assertEqual(profile.load(path), profile.load(self.capture))
        for field in ("elapsed_us", "parallel_jobs"):
            changed = deepcopy(report)
            changed["samples"][-1][field] = -1
            path.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                profile.load(path)
        shortened = deepcopy(report)
        shortened["samples"].pop()
        path.write_text(json.dumps(shortened))
        with self.assertRaisesRegex(ValueError, "cover"):
            profile.load(path)
        report["median_elapsed_us"]["1"] += 10
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "medians"):
            profile.load(path)

    def test_reject_incompatible_baselines(self):
        report = self.run_bench()
        for key in ("model", "chip", "emulator_sha256", "sdkconfig_sha256", "options"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                profile.compare_inputs(report, {**report, key: "other"})
        for name in ("cache.bin", "input.bin", "output.bin", "model.bin"):
            other = deepcopy(report)
            other["sha256"][name] = "a" * 64
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                profile.compare_inputs(report, other)
            if name == "model.bin":
                with redirect_stdout(io.StringIO()):
                    profile.compare_inputs(report, other, allow_model_change=True)

    def test_check_budget_per_selected_core_and_export_on_failure(self):
        self.run_bench()
        csv_file = self.root / "budget.csv"
        cmd = ["profile_sd", str(self.capture), "--cores", "2", "--max-median-us", "1000"]
        err = io.StringIO()
        out = io.StringIO()
        with patch.object(sys, "argv", cmd), redirect_stderr(err), redirect_stdout(out):
            profile.main()
            cmd[-1] = "999"
            cmd.extend(["--csv", str(csv_file)])
            with self.assertRaises(SystemExit) as failure:
                profile.main()
            self.assertEqual(failure.exception.code, 1)
            self.assertIn("2 cores exceeded the 999 us median budget by 1 us", err.getvalue())
            self.assertNotIn("1 cores", err.getvalue())
            self.assertIn("+ attention", out.getvalue())
            self.assertTrue(csv_file.read_text().startswith("cores,"))
            cmd[-3] = "0"
            with self.assertRaises(SystemExit) as invalid:
                profile.main()
            self.assertEqual(invalid.exception.code, 2)

    def test_read_budget_checks_every_selected_boot_and_keeps_the_comparison(self):
        report = self.run_bench()
        candidate = self.root / "candidate.json"
        for s in report["samples"]:
            # Round one is representative. Only round two exceeds its budget.
            reads = 200 if s["cores"] == 1 else 99 + s["round"]
            s["model_read"] = reads
            s["files"][0].update(read_bytes=reads, calls=7, seeks=2)
            s["files"].reverse()
        candidate.write_text(json.dumps(report))
        sheet = self.root / "files.csv"
        cmd = [
            "profile_sd", str(candidate), "--baseline", str(self.capture), "--cores", "2",
            "--max-model-read-bytes", "101",
        ]
        err = io.StringIO()
        with patch.object(sys, "argv", cmd), redirect_stderr(err), redirect_stdout(io.StringIO()):
            profile.main()
            cmd[-1] = "100"
            cmd.extend(["--files-csv", str(sheet)])
            with self.assertRaises(SystemExit) as failed:
                profile.main()
            self.assertEqual(failed.exception.code, 1)
            self.assertIn("2 cores read 101 B from model.bin in round 2", err.getvalue())
            self.assertNotIn("200 B", err.getvalue())
            cmd[-3] = "-1"
            with self.assertRaises(SystemExit) as invalid:
                profile.main()
            self.assertEqual(invalid.exception.code, 2)
        with sheet.open() as stream:
            model, source, output = list(csv.DictReader(stream))
        self.assertEqual([r["file"] for r in (model, source, output)], ["0", "1", "2"])
        self.assertEqual(model["round"], "1")
        self.assertEqual(model["calls"], "7")
        self.assertEqual(model["delta_calls"], "")
        self.assertEqual(model["delta_read_bytes"], "0")
        self.assertEqual(output["baseline_write_bytes"], "6")

    def test_files_csv_requires_counters_in_every_selected_representative(self):
        report = self.run_bench()
        for s in report["samples"]:
            if s["cores"] == 2:
                del s["files"], s["stages"]
        source = self.root / "without-files.json"
        source.write_text(json.dumps(report))
        sheet = self.root / "files.csv"
        cmd = ["profile_sd", str(source), "--files-csv", str(sheet)]
        err = io.StringIO()
        with patch.object(sys, "argv", cmd), redirect_stderr(err), redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as failed:
                profile.main()
            self.assertEqual(failed.exception.code, 1)
            self.assertIn("missing per-file counters for 2 cores", err.getvalue())
            self.assertFalse(sheet.exists())
            cmd.extend(["--cores", "1"])
            profile.main()
            self.assertTrue(sheet.exists())

    def test_file_rows_keep_missing_files_distinct_from_zero_bytes(self):
        def boot(index, count):
            return {"cores": 2, "round": index, "files": [
                {"file": 0, "read_bytes": count, "calls": index},
                {"file": index + 3, "write_bytes": 0},
            ]}

        model, old, new = profile.file_rows(boot(2, 0), boot(1, 10))
        self.assertEqual(model["delta_read_bytes"], -10)
        self.assertEqual(model["delta_calls"], 1)
        self.assertIsNone(old["write_bytes"])
        self.assertEqual(old["baseline_write_bytes"], 0)
        self.assertEqual(new["write_bytes"], 0)
        self.assertIsNone(new["delta_write_bytes"])
        self.assertFalse(list(profile.file_rows({"files": []}, None)))

    def test_csv_uses_the_boot_nearest_each_median(self):
        current = self.run_bench()
        previous = self.root / "previous.json"
        csv_path = self.root / "rows.csv"
        for sample in current["samples"]:
            phase = sample["stages"]["attention"]
            phase["elapsed_us"] -= 100
            phase["read_us"] -= 15
            sample["elapsed_us"] -= 100
        current["median_elapsed_us"] = {"1": 900, "2": 900}
        previous.write_text(json.dumps(current))
        cmd = [
            "profile_sd.py",
            self.capture,
            "--baseline",
            previous,
            "--cores",
            "2",
            "--csv",
            csv_path,
            "--max-regression-pct",
            "10",
        ]
        stderr = io.StringIO()
        with (
            patch.object(sys, "argv", list(map(str, cmd))),
            redirect_stderr(stderr),
            redirect_stdout(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            profile.main()
        self.assertIn("slowed by 11.111%", stderr.getvalue())
        with csv_path.open() as stream:
            attention, mlp = list(csv.DictReader(stream))
        self.assertEqual(attention["phase"], "attention")
        self.assertEqual(attention["cores"], "2")
        self.assertEqual(attention["delta_wall_us"], "100")
        self.assertEqual(attention["delta_file_us"], "15")
        self.assertEqual(attention["delta_outside_us"], "85")
        self.assertEqual(mlp["delta_outside_us"], "0")

    def test_median_is_not_a_synthetic_boot(self):
        samples = [{"cores": 1, "elapsed_us": t} for t in [2, 40, 90, 3]]
        chosen, median, n = profile.representative({"samples": samples}, 1)
        self.assertEqual((median, n), (21.5, 4))
        self.assertIn(chosen["elapsed_us"], (3, 40))

    def test_whisper_rtf_uses_unpadded_input_and_time_median(self):
        report = self.run_bench()
        self.assertNotIn("audio", profile.overview(report, 2))
        report["model"] = "whisper"
        report["bytes"]["input.bin"] = 66_538
        # A second read does not add any audio to the clip.
        for row in report["samples"]:
            row["input_read"] = 133_076
            row["elapsed_us"] = (2 * row["round"] - 1) * 2_079_313
        audio = profile.overview(report, 2)["audio"]
        self.assertEqual(audio["samples"], 33_269)
        self.assertEqual(audio["seconds"], 2.0793125)
        self.assertAlmostEqual(audio["rtf"], 4.158626 / 2.0793125)
        previous = deepcopy(report)
        for row in previous["samples"]:
            row["elapsed_us"] *= 2
        output = io.StringIO()
        with redirect_stdout(output):
            profile.display(report, 2, previous)
        self.assertIn("Audio 2.0793125 s (33,269 samples at 16 kHz)", output.getvalue())
        self.assertIn("30 s encoder window, RTF 4.000 -> 2.000", output.getvalue())

    def test_whisper_vocabulary_queries_do_not_count_as_audio(self):
        report = self.run_bench()
        report["model"] = "whisper"
        report["options"] = {"NOMI_MODELS": "whisper,nomi-whisper/classifier-bench"}
        for n in (25, 6):
            size = 8 + n * (1 + 384 * 4)
            report["bytes"].update({"input.bin": size, "output.bin": n * 4})
            for run in report["samples"]:
                run["input_read"] = size
            summary = profile.overview(report, 2)
            self.assertNotIn("audio", summary)
            self.assertEqual(summary["classifier_queries"], n)
            output = io.StringIO()
            with redirect_stdout(output):
                profile.display(report, 2, None)
            self.assertIn(f"vocabulary only, {n} queries", output.getvalue())
            self.assertNotIn("RTF", output.getvalue())
        # A speech recording may have these same input and output sizes.
        classifier = deepcopy(report)
        report["samples"][0]["input_read"] += 8
        with self.assertRaisesRegex(ValueError, "classifier reads"):
            profile.overview(report, 2)
        for run in report["samples"]:
            run["input_read"] = size + 8
        self.assertEqual(profile.overview(report, 2)["audio"]["samples"], size // 2)
        with self.assertRaisesRegex(ValueError, "classifier workload"):
            profile.compare_inputs(classifier, report)

    def test_whisper_duration_matches_pcm16_limits(self):
        report = {"model": "whisper", "bytes": {"input.bin": 960_000}}
        self.assertEqual(profile.whisper_audio(report, 30_000_000)["rtf"], 1)
        report["bytes"]["input.bin"] = 2
        self.assertEqual(profile.whisper_audio(report, 125)["rtf"], 2)
        for size in (0, 1, 33_269, 960_002):
            report["bytes"]["input.bin"] = size
            with self.assertRaisesRegex(ValueError, "PCM16"):
                profile.whisper_audio(report, 1)

    def test_offline_report_keeps_raw_and_json_sources_distinct(self):
        before = self.run_bench()
        previous = self.root / "previous.json"
        html = self.root / "timing.html"
        for s in before["samples"]:
            s["stages"]["</script><script>bad"] = s["stages"].pop("attention")
        previous.write_text(json.dumps(before))
        cmd = [
            "profile_sd.py",
            self.capture,
            "--baseline",
            previous,
            "--cores",
            "2",
            "--html",
            html,
        ]
        with (
            patch.object(sys, "argv", list(map(str, cmd))),
            redirect_stdout(io.StringIO()),
        ):
            profile.main()
        text = html.read_text()
        self.assertNotIn("</script><script>bad", text)
        self.assertNotIn("{{DATA}}", text)
        self.assertNotIn("nomi: starting model", text)
        data = json.loads(
            text.split('type="application/json">')[1].split("</script>")[0]
        )
        self.assertTrue(data["current"]["checked"])
        self.assertFalse(data["baseline"]["checked"])
        self.assertEqual(data["current"]["files"], before["sha256"])
        self.assertEqual(len(data["profiles"]), 1)
        p = data["profiles"][0]
        self.assertEqual(p["cores"], 2)
        self.assertEqual(p["current"]["median_us"], 1000)
        self.assertEqual(len(p["current"]["boots"]), 2)
        self.assertEqual(len(p["current"]["files"]), 3)
        rows = {r["phase"]: r for r in p["phases"]}
        self.assertEqual(rows["attention"]["outside_us"], 570)
        self.assertEqual(rows["feed_forward"]["delta_file_us"], 0)
        self.assertIsNone(rows["</script><script>bad"]["wall_us"])
        self.assertIsNone(rows["attention"]["delta_wall_us"])
        with self.assertRaises(FileExistsError):
            profile.export_html(html, before, None, [1, 2], False, False)

    def test_html_uses_the_same_representative_and_all_boot_peaks(self):
        report = self.run_bench()
        samples = [s for s in report["samples"] if s["cores"] == 1]
        samples[0]["elapsed_us"] = 1600
        samples[1]["peak_rust_heap"] = 71
        data = profile.overview(report, 1)
        self.assertEqual(data["median_us"], 1300)
        self.assertEqual(data["round"], profile.representative(report, 1)[0]["round"])
        self.assertEqual([b["peak_rust_heap"] for b in data["boots"]], [32, 71])
        for sample in samples:
            del sample["files"], sample["stages"]
        self.assertEqual(profile.overview(report, 1)["files"], [])

    def test_peak_limit_includes_the_slowest_boot(self):
        report = self.run_bench()
        report["samples"][-1]["peak_rust_heap"] = 42
        report["samples"][-1]["elapsed_us"] = 2000
        report["median_elapsed_us"]["1"] = 1500
        path = self.root / "report.json"
        path.write_text(json.dumps(report))
        stderr = io.StringIO()
        cmd = ["profile_sd.py", str(path), "--max-heap-bytes", "41"]
        with (
            patch.object(sys, "argv", cmd),
            redirect_stdout(io.StringIO()),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit),
        ):
            profile.main()
        self.assertIn("42 B of Rust heap", stderr.getvalue())

    def test_phase_heap_requires_complete_consistent_counters(self):
        def with_peaks(a, b):
            return UART.replace("visits=2 elapsed_us=600", f"visits=2 {a} elapsed_us=600").replace(
                "visits=2 elapsed_us=380", f"visits=2 {b} elapsed_us=380"
            )

        peak = "peak_rust_heap=32"
        log = with_peaks(peak, "peak_rust_heap=0")
        sample = bench.measurement(log, "depth", 2)
        self.assertEqual(sample["stages"]["attention"]["peak_rust_heap"], 32)
        self.assertEqual(sample["stages"]["feed_forward"]["peak_rust_heap"], 0)
        for a, b in [
            (peak, ""), (peak, "peak_rust_heap=-1"), (peak, "peak_rust_heap=33"),
            ("peak_rust_heap=31", "peak_rust_heap=27"), ("peak_rust_heap=x", ""),
            (peak + " peak_rust_heap=?", peak),
        ]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                bench.measurement(with_peaks(a, b), "depth", 2)

    def test_phase_heap_keeps_zero_and_missing_distinct_and_finds_peak_boot(self):
        report = self.run_bench()
        old = deepcopy(report)
        for source in (report, old):
            for s in source["samples"]:
                s["stages"]["attention"]["peak_rust_heap"] = 0 if source is report else 17
                s["stages"]["feed_forward"]["peak_rust_heap"] = 32
        last = report["samples"][-1]
        last["stages"]["attention"]["peak_rust_heap"] = last["peak_rust_heap"] = 68
        mode = last["cores"]
        current = self.root / "current.json"
        previous = self.root / "previous.json"
        sheet = self.root / "phase.csv"
        html = self.root / "phase.html"
        current.write_text(json.dumps(report))
        previous.write_text(json.dumps(old))
        cmd = ["profile_sd.py", current, "--baseline", previous, "--cores", mode,
               "--csv", sheet, "--html", html]
        out = io.StringIO()
        with patch.object(sys, "argv", list(map(str, cmd))), redirect_stdout(out):
            profile.main()
        self.assertIn(f"Reached in round {last['round']} during attention", out.getvalue())
        with sheet.open() as stream:
            table = {r["phase"]: r for r in csv.DictReader(stream)}
        self.assertEqual(table["attention"]["peak_rust_heap"], "0")
        self.assertEqual(table["attention"]["delta_peak_rust_heap"], "-17")
        self.assertEqual(table["feed_forward"]["delta_peak_rust_heap"], "0")
        data = json.loads(html.read_text().split('type="application/json">')[1].split("</script>")[0])
        rows = {r["phase"]: r for r in data["profiles"][0]["phases"]}
        self.assertEqual(rows["attention"]["delta_peak_rust_heap"], -17)
        legacy = deepcopy(last)
        for phase in legacy["stages"].values():
            del phase["peak_rust_heap"]
        for row in profile.phase_rows(last, legacy):
            self.assertIsNone(row["baseline_peak_rust_heap"])
            self.assertIsNone(row["delta_peak_rust_heap"])

    def test_missing_phases_are_not_timed_as_zero(self):
        sample = self.run_bench()["samples"][0]
        old = deepcopy(sample)
        old["stages"]["other"] = old["stages"].pop("attention")
        rows = {r["phase"]: r for r in profile.phase_rows(sample, old)}
        self.assertIsNone(rows["other"]["delta_wall_us"])
        self.assertIsNone(rows["attention"]["delta_wall_us"])
        self.assertEqual(rows["feed_forward"]["delta_wall_us"], 0)

    def test_temporary_traffic_counts_repeated_io_and_excludes_cache(self):
        def boot(cores, number, read, write):
            return {
                "cores": cores, "round": number,
                "files": [
                    {"file": 3, "read_bytes": read, "write_bytes": 1},
                    {"file": 7, "read_bytes": 0, "write_bytes": write},
                    {"file": 8, "read_bytes": 4096, "write_bytes": 0},
                ],
            }

        samples = [boot(2, 1, 0, 1), boot(1, 1, 99, 100), boot(2, 2, 9, 2)]
        report = {"samples": samples}
        self.assertEqual(profile.scratch_traffic(report, 2), (12, 2))
        self.assertEqual(profile.scratch_traffic(report, 1), (200, 1))
        samples[0]["files"][0]["file"] = 9
        with self.assertRaisesRegex(ValueError, "unknown SD file ID"):
            profile.scratch_traffic(report, 2)
        del samples[0]["files"]
        with self.assertRaisesRegex(ValueError, "every boot"):
            profile.scratch_traffic(report, 2)
        self.assertEqual(profile.scratch_traffic(report, 1), (200, 1))

    def test_scratch_pricing_uses_every_boot_but_times_one_real_run(self):
        def run(cores, total, size, cost):
            return {
                "cores": cores, "elapsed_us": total,
                "files": [
                    {"file": i, "written_extent": n, "read_us": t, "write_us": 0}
                    for i, n, t in [(3, 6, cost), (4, size, 8), (5, 3, 8), (8, 1, 40)]
                ],
            }

        report = {"samples": [
            run(1, 101, 95, 72), run(2, 101, 3, 9), run(2, 99, 3, 52), run(2, 104, 4, 12)
        ]}
        options = profile.scratch_choices(report, 2)
        self.assertEqual(
            [(o["bytes"], o["files"], o["file_us"]) for o in options],
            [(0, (), 0), (3, (5,), 8), (6, (3,), 9), (7, (4, 5), 16),
             (9, (3, 5), 17), (13, (3, 4, 5), 25)],
        )
        with redirect_stdout(io.StringIO()) as log:
            profile.display_scratch(report, 2, 7)
        self.assertIn("TMP4, TMP5", log.getvalue())
        del report["samples"][-1]["files"][0]["written_extent"]
        self.assertIsNone(profile.scratch_choices(report, 2))
        with self.assertRaisesRegex(ValueError, "written_extent"):
            profile.display_scratch(report, 2, 7)

    def test_scratch_capacity_uses_the_end_of_writes_even_for_rewrites_or_gaps(self):
        for size in [5, 950]:
            line = f"file=3 read_bytes=0 write_bytes=10 read_us=0 write_us=1 written_extent={size}"
            sample = bench.measurement(
                UART.replace("nomi: model=depth", f"nomi: {line}\nI (20) nomi: model=depth"),
                "depth", 2,
            )
            report = {"samples": [dict(sample, cores=2)]}
            self.assertEqual(profile.scratch_choices(report, 2)[-1]["bytes"], size)

    def test_reject_inconsistent_profiles(self):
        for change in (
            ("starting model=depth", "starting model=other"),
            ("starting model=depth", "ready"),
            ("file=1", "file=1 calls=-1"),
            ("file=1", "file=1 seeks=-2"),
            ("file=1", "file=1 seeks=2 calls=1"),
            ("file=1", "file=1 written_extent=-1"),
            ("file=1", "file=1 written_extent=30"),
            ("file=2", "file=2 written_extent=0"),
            ("read_us=32", "read_us=53"),
            ("parallel_jobs=3", "parallel_jobs=-1"),
            ("cores=2", "cores=1"),
            ("model_read=100", "model_read=101"),
            ("file=0", "file=1"),
            ("visits=2", "visits=0"),
            ("phase=feed_forward", "phase=attention"),
            ("elapsed_us=600", "elapsed_us=700"),
            ("elapsed_us=600", "elapsed_us=10"),
            ("read_us=30", "read_us=31"),
            ("model=depth rc=0", "model=other rc=0"),
            ("rc=0", "rc=1 rc=0"),
            ("model output ready", "failed"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bench.measurement(UART.replace(*change), "depth", 2)
        with self.assertRaises(ValueError):
            bench.measurement(UART * 2, "depth", 2)
        plain = "\n".join(
            s for s in UART.splitlines() if "phase=" not in s and "file=" not in s
        )
        self.assertEqual(bench.measurement(plain, "depth", 2)["elapsed_us"], 1000)

    def test_staged_reads_and_model_stream_are_disjoint(self):
        counters = (
            "file=0 calls=6 stream_buffer=8192 stream_bytes=75 stream_calls=3"
            " stream_us=17 stream_max_us=9 staged_calls=2 staged_bytes=25"
            " staged_prefix=19 staged_us=15 staged_max_us=8"
        )
        log = UART.replace("file=0", counters)
        staged = bench.measurement(log, "depth", 2)
        old = bench.measurement(UART, "depth", 2)
        for sample in (old, staged):
            sample.update(cores=2, round=1)
        model = next(profile.file_rows(staged, old))
        self.assertEqual(model["staged_prefix"], 19)
        self.assertEqual(model["staged_bytes"], 25)
        self.assertEqual(model["staged_max_us"], 8)
        self.assertIsNone(model["baseline_staged_us"])
        self.assertIsNone(model["delta_staged_us"])
        for source, bad in [
            ("calls=6", "calls=4"),
            ("calls=6", ""),
            ("staged_calls=2", "staged_calls=0"),
            ("staged_bytes=25", "staged_bytes=26"),
            ("staged_prefix=19", "staged_prefix=26"),
            ("staged_prefix=19", "staged_prefix=1"),
            ("staged_prefix=19", ""),
            ("staged_us=15", "staged_us=16"),
            ("staged_max_us=8", "staged_max_us=7"),
            ("staged_max_us=8", "staged_max_us=16"),
            ("staged_max_us=8", "staged_max_us=-1"),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.measurement(log.replace(source, bad), "depth", 2)

    def test_staged_budget_requires_all_selected_boots_including_slow_outliers(self):
        report = self.run_bench()
        candidate = self.root / "candidate.json"
        for s in report["samples"]:
            if s["cores"] == 2:
                s["files"][0].update(
                    calls=3, staged_calls=2, staged_bytes=50, staged_prefix=33,
                    staged_us=20, staged_max_us=9 + s["round"],
                )
                s["files"].reverse()
        candidate.write_text(json.dumps(report))
        cmd = [
            "profile_sd", str(candidate), "--cores", "2",
            "--max-staged-model-read-us", "11",
        ]
        err, out = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", cmd), redirect_stderr(err), redirect_stdout(out):
            profile.main()
            self.assertIn("Staged reads within file 0, 2 calls", out.getvalue())
            self.assertIn("Longest staged model.bin read 11 us in round 2", out.getvalue())
            cmd[-1] = "10"
            with self.assertRaises(SystemExit) as failed:
                profile.main()
            self.assertEqual(failed.exception.code, 1)
            self.assertIn("2 cores staged model.bin read took 11 us", err.getvalue())
            cmd[-1] = "-1"
            with self.assertRaises(SystemExit) as invalid:
                profile.main()
            self.assertEqual(invalid.exception.code, 2)
            cmd[-1] = "100"
            cmd[3] = "1"
            with self.assertRaises(SystemExit) as missing:
                profile.main()
            self.assertEqual(missing.exception.code, 1)
            self.assertIn("missing staged model reads for 1 cores", err.getvalue())

    def test_model_stream_is_a_subset_of_model_reads(self):
        source = "file=0"
        stream = (
            "file=0 calls=4 stream_buffer=8192 stream_bytes=75 stream_calls=3"
            " stream_us=17 stream_max_us=9"
        )
        log = UART.replace(source, stream)
        measured = bench.measurement(log, "depth", 2)
        before = bench.measurement(UART, "depth", 2)
        self.assertEqual(measured["files"][0]["read_us"], 32)
        for sample in (before, measured):
            sample.update(cores=2, round=1)
        model = next(profile.file_rows(measured, before))
        self.assertEqual(model["stream_bytes"], 75)
        self.assertIsNone(model["delta_stream_us"])
        fallback = "file=0 stream_buffer=0 stream_bytes=0 stream_calls=0 stream_us=0 stream_max_us=0"
        bench.measurement(UART.replace(source, fallback), "depth", 2)
        for change in [
            ("stream_calls=3", "stream_calls=5"),
            ("stream_calls=3", "stream_calls=0"),
            ("stream_buffer=8192", "stream_buffer=0"),
            ("stream_bytes=75", "stream_bytes=101"),
            ("stream_us=17", "stream_us=34"),
            ("stream_max_us=9", "stream_max_us=18"),
            ("stream_max_us=9", "stream_max_us=5"),
            ("stream_max_us=9", ""),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                bench.measurement(log.replace(*change), "depth", 2)
        with self.assertRaises(ValueError):
            bench.measurement(
                UART.replace("file=1", fallback.replace("file=0", "file=1")), "depth", 2
            )

    def test_reject_boot_faults_even_if_the_final_bytes_match(self):
        cold = "rst:0x1 (POWERON)\n" + UART
        self.assertEqual(bench.measurement(cold, "depth", 2)["elapsed_us"], 1000)
        for fault in (
            "rst:0x3 (SW_RESET)",
            "E (12) task_wdt: Task watchdog got triggered",
            "Guru Meditation Error",
            "Core 0 register dump:",
        ):
            log = cold.replace("I (20)", fault + "\nI (20)", 1)
            with (
                self.subTest(fault=fault),
                self.assertRaisesRegex(ValueError, "UART line 3"),
            ):
                bench.measurement(log, "depth", 2)
        with self.assertRaisesRegex(ValueError, "restart"):
            bench.measurement("rst:0x1\n" + cold, "depth", 2)


if __name__ == "__main__":
    unittest.main()
