"""Compare P4 firmware on the same read-only QA cards, checking each answer through EOS."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def fields(line):
    return {key: int(value) for key, value in re.findall(r"\b(\w+)=(\d+)(?=\s|$)", line)}


def sample(log, expected):
    steps = []
    start = heap = passed = None
    resident = None
    for line in log.read_text(errors="replace").splitlines():
        if "nomi: step=" in line:
            steps.append(fields(line))
        elif "nomi: LLM start " in line:
            start = fields(line)
        elif "nomi: resident weight bytes=" in line:
            resident = fields(line)["bytes"]
        elif "nomi: heap since boot:" in line:
            heap = fields(line)
        elif "nomi: LLM PASS " in line:
            passed = fields(line)
    if (not start or not heap or not passed or passed.get("status") != 0
            or passed.get("mismatches") != 0 or passed.get("tokens") != len(steps)):
        raise ValueError(f"{log}: incomplete or failed verification")
    if passed.get("logits") != 0:
        raise ValueError(f"{log}: remove LOGITS.F32 from timing cards")
    ids = [s["token"] for s in steps]
    if ids[:len(expected)] != expected:
        raise ValueError(f"{log}: expected IDs through EOS {expected}, got {ids[:len(expected)]}")
    if [s["step"] for s in steps] != list(range(len(steps))):
        raise ValueError(f"{log}: missing or repeated steps")
    times = [s["request_us"] for s in steps]
    if times[0] <= 0 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError(f"{log}: invalid request clock")
    return dict(first_us=steps[0]["request_us"], eos_us=steps[len(expected)-1]["request_us"],
                psram_upper_bytes=heap["psram_total"] - heap["psram_min_free"],
                internal_upper_bytes=heap["internal_total"] - heap["internal_min_free"],
                model_file_bytes=start["model"], resident_bytes=resident or 0, ids=ids)


def run(build, card, dest, expected, emu, timeout):
    dest.mkdir()
    (dest / "merged-binary.bin").symlink_to(build.resolve())
    cmd = [sys.executable, str(ROOT / "tools/check_qemu.py"), str(dest), "--esp-emu", emu,
           "--chip", "esp32p4", "--psram-mib", "32", "--sd", str(card.resolve()),
           "--timeout", str(timeout), "--marker", "nomi: LLM PASS"]
    with (dest / "runner.log").open("w") as output, subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
        try:
            for line in process.stdout:
                output.write(line)
                if "nomi: step=" in line:
                    token = fields(line)
                    i = token["step"]
                    if i < len(expected) and token["token"] != expected[i]:
                        raise ValueError(f"{dest.name}: token {i} was {token['token']}, expected {expected[i]}")
                    if i == 0 or i + 1 == len(expected):
                        event = "EOS" if i + 1 == len(expected) else "first token"
                        print(f"{dest.name}  {event} at {token['request_us']/1e6:.2f} s", flush=True)
            if process.wait():
                raise ValueError(f"emulator failed, see {dest / 'runner.log'}")
        finally:
            if process.poll() is None:
                # Let check_qemu's finally block stop the emulator process group.
                process.send_signal(signal.SIGINT)
    return sample(dest / "verification.log", expected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, default=ROOT / "tests/fixtures/qwen_qa.json")
    p.add_argument("--baseline", type=Path, required=True, help="Baseline merged firmware binary")
    p.add_argument("--candidate", type=Path, required=True, help="Candidate merged firmware binary")
    p.add_argument("--cards", type=Path, required=True, nargs="+", help="One SD image per question, in manifest order")
    p.add_argument("--out", type=Path, required=True, help="New directory for UART logs and summary.json")
    p.add_argument("--jobs", type=int, default=2, help="Number of emulator processes")
    p.add_argument("--esp-emu", default="esp-emu", help="Emulator executable or wrapper")
    p.add_argument("--timeout", type=int, default=14400, help="Wall-clock time limit per run in seconds")
    args = p.parse_args()
    questions = json.loads(args.cases.read_text())["questions"]
    if args.jobs < 1 or args.timeout < 1 or len(args.cards) != len(questions):
        p.error("provide one card per question and positive --jobs and --timeout")
    for q in questions:
        expected = q["expected_ids"]
        if not expected or expected[-1] in expected[:-1]:
            p.error(f"{q['question']}: expected_ids must end at the first EOS")
    for path in [args.baseline, args.candidate, *args.cards]:
        if not path.is_file():
            p.error(f"missing {path}")
    args.out.mkdir(parents=True, exist_ok=False)
    # Pin the builds once. Developers can rebuild either source tree while the queue runs.
    builds = {}
    hashes = {}
    for label, path in [("baseline", args.baseline), ("candidate", args.candidate)]:
        snapshot = args.out / f"{label}.bin"
        shutil.copyfile(path, snapshot)
        builds[label] = snapshot
        hashes[label] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    results = [{"question": q["question"]} for q in questions]
    failures = []
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = {}
        for i, (q, card) in enumerate(zip(questions, args.cards)):
            for label, build in builds.items():
                dest = args.out / f"{label}-q{i+1}"
                future = pool.submit(run, build, card, dest, q["expected_ids"], args.esp_emu, args.timeout)
                jobs[future] = i, label, dest
        for future in as_completed(jobs):
            i, label, dest = jobs[future]
            try:
                result = future.result()
            except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
                failures.append(str(dest))
                print(f"{dest}: {exc}", file=sys.stderr, flush=True)
                continue
            results[i][label] = result
            print(f"{label} Q{i+1}  first {result['first_us']/1e6:.2f} s  EOS {result['eos_us']/1e6:.2f} s", flush=True)
    if failures:
        raise SystemExit(f"Failed runs: {', '.join(failures)}")
    for row in results:
        a, b = row["baseline"], row["candidate"]
        for key in ("model_file_bytes", "resident_bytes", "ids"):
            if a[key] != b[key]:
                raise SystemExit(f"{row['question']}: {key} differs")
        row["eos_reduction_percent"] = 100 * (1 - b["eos_us"] / a["eos_us"])
    report = {"firmware_sha256": hashes, "questions": results}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
