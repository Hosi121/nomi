"""Measure greedy generation through the recorded Qwen EOS with and without prompt lookup."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
MEMORY = re.compile(r"(\d+) B inference arena \((\d+) B KV\), (\d+) B I/O buffer, (\d+) B prefill scratch, (\d+) B in (\d+) reads")


def generate(binary, pack, prompt, expected, draft, cap, eos):
    command = [binary, "stream-generate", pack, ",".join(map(str, prompt)), str(cap), "64"]
    if draft:
        command.extend(["--prompt-lookup", str(draft)])
    command.extend(["--eos-id", str(eos)])
    with tempfile.TemporaryFile(mode="w+") as diagnostics:
        start = time.perf_counter_ns()
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=diagnostics, text=True) as proc:
            first = proc.stdout.readline()
            first_at = end = time.perf_counter_ns()
            ids = [int(first)] if first else []
            for line in proc.stdout:
                end = time.perf_counter_ns()
                ids.append(int(line))
            status = proc.wait()
        diagnostics.seek(0)
        log = diagnostics.read()
    if status:
        raise RuntimeError(log)
    if ids != expected:
        raise ValueError(f"Expected {expected}, got {ids}")
    match = MEMORY.search(log)
    if not match:
        raise ValueError(log)
    record = dict(zip(("arena_bytes", "kv_bytes", "io_buffer_bytes", "scratch_bytes",
                       "model_bytes_read", "read_calls"), map(int, match.groups())))
    if draft and len(ids) > 1:
        match = re.search(r"lookup rounds=(\d+) proposed=(\d+) accepted=(\d+) history_and_draft_bytes=(\d+)", log)
        if not match:
            raise ValueError(log)
        record.update(zip(("decode_rounds", "proposed", "accepted", "history_and_draft_bytes"), map(int, match.groups())))
    return record, dict(first_ms=(first_at-start)/1e6, decode_ms=(end-first_at)/1e6, total_ms=(end-start)/1e6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/release/nomi-host"))
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    cases = json.loads((ROOT/"tests/fixtures/qwen_qa.json").read_text())
    with args.pack.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != cases["pack_sha256"]:
        parser.error("checkpoint differs from tests/fixtures/qwen_qa.json")
    report = dict(pack_sha256=digest, draft_limit=3, prefill_batch=64, generation_cap=16, questions=[])
    for case in cases["questions"]:
        ids, expected = case["prompt_ids"], case["expected_ids"]
        # Same prefill and classifier in both modes. The first-token run also warms the file cache.
        eos = expected[-1]
        first, _ = generate(args.binary, args.pack, ids, expected[:1], 0, 1, eos)
        row = dict(question=case["question"], generated=len(expected), prefill_read_bytes=first["model_bytes_read"])
        for i in range(args.repeats):
            for draft in ((0, 3) if i % 2 == 0 else (3, 0)):
                label = "lookup" if draft else "greedy"
                counters, timing = generate(args.binary, args.pack, ids, expected, draft, report["generation_cap"], eos)
                counters["decode_read_bytes"] = counters["model_bytes_read"] - first["model_bytes_read"]
                if label not in row:
                    row[label] = dict(counters=counters, times=[])
                if row[label]["counters"] != counters:
                    raise ValueError("read counts or memory use changed between repetitions")
                row[label]["times"].append(timing)
        baseline, lookup = (row[label]["counters"] for label in ("greedy", "lookup"))
        for key in ("arena_bytes", "kv_bytes", "scratch_bytes", "io_buffer_bytes"):
            if baseline[key] != lookup[key]:
                raise ValueError(f"{case['question']}: {key} differs")
        if lookup["decode_rounds"] + lookup["accepted"] != len(expected) - 1:
            raise ValueError("verified prefixes do not account for every generated ID")
        report["questions"].append(row)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
