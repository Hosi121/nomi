"""Run an ESP-IDF QEMU app until it prints a success marker or reaches a timeout."""
import argparse
from pathlib import Path
import selectors
import os
import signal
import subprocess
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("build", type=Path)
p.add_argument("--marker", default="nomi: PASS")
p.add_argument("--timeout", type=float, default=600)
p.add_argument("--psram-mib", type=int, choices=[2, 4, 8, 16, 32])
args = p.parse_args()
build = args.build.resolve()
project = Path(__file__).resolve().parents[1] / "examples/esp-idf"
cmd = ["idf.py", "-C", str(project), "-B", str(build), "qemu"]
if args.psram_mib:
    cmd.append(f"--qemu-extra-args=-m {args.psram_mib}M")
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
deadline = time.monotonic() + args.timeout
pending = b""
try:
    with selectors.DefaultSelector() as events, (build / "verification.log").open("wb") as log:
        events.register(proc.stdout, selectors.EVENT_READ)
        while time.monotonic() < deadline:
            if not events.select(timeout=min(1, max(0, deadline - time.monotonic()))):
                continue
            chunk = os.read(proc.stdout.fileno(), 16384)
            if not chunk:
                raise SystemExit(f"QEMU exited before {args.marker!r}; see {log.name}")
            log.write(chunk)
            log.flush()
            pending += chunk
            lines = pending.split(b"\n")
            pending = lines.pop()
            for raw in lines:
                line = raw.decode(errors="replace").strip()
                if args.marker in line:
                    print(line, flush=True)
                    raise SystemExit(0)
                if "nomi:" in line:
                    print(line, flush=True)
                if (line.startswith("E (") and "nomi:" in line) or "nomi: FAIL" in line or "YOLO FAIL" in line or "Guru Meditation" in line:
                    raise SystemExit(f"verification failed, see {log.name}")
        raise SystemExit(f"QEMU timed out; see {log.name}")
finally:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
