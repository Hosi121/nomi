"""Run an ESP-IDF app in QEMU or esp-emu until it prints a success marker or reaches a timeout."""
import argparse
import os
import selectors
import signal
import subprocess
import sys
import time
from pathlib import Path


def stop(signum, _frame):
    raise SystemExit(128 + signum)


signal.signal(signal.SIGTERM, stop)

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("build", type=Path)
p.add_argument("--marker", default="nomi: PASS")
p.add_argument("--timeout", type=float, default=600)
p.add_argument("--psram-mib", type=int, choices=[2, 4, 8, 16, 32])
p.add_argument("--esp-emu", metavar="EXECUTABLE", help="Use esp-emu with a merged-binary.bin from idf.py merge-bin")
p.add_argument("--chip", choices=["esp32s3","esp32p4"])
p.add_argument("--rom", type=Path)
p.add_argument("--efuse", type=Path)
sd_mode = p.add_mutually_exclusive_group()
sd_mode.add_argument("--sd-writable", type=Path, help="Mount a writable private card image in esp-emu")
sd_mode.add_argument("--sd", type=Path, help="Mount a read-only raw SD card image in esp-emu")
p.add_argument("--live-uart", action="store_true", help="Forward UART bytes immediately, including partial lines")
p.add_argument("--fail-on-reset", action="store_true", help="Fail if the app crashes or restarts during verification")
p.add_argument("--reject-marker", help="Stop when another firmware protocol responds")
args = p.parse_args()
build = args.build.resolve()
project = Path(__file__).resolve().parents[1] / "examples/esp-idf"
if args.esp_emu:
    if not args.chip:
        p.error("--esp-emu requires --chip")
    cmd = [args.esp_emu, "--chip", args.chip, "--firmware", str(build / "merged-binary.bin")]
    for flag, val in [("--rom",args.rom),("--efuse",args.efuse),("--sd",str(args.sd)+",ro" if args.sd else args.sd_writable)]:
        if val:
            cmd.extend([flag,str(val)])
    if args.psram_mib:
        cmd.extend(["--psram-size",f"{args.psram_mib}M"])
else:
    if args.chip or args.rom or args.efuse or args.sd or args.sd_writable:
        p.error("--chip, --rom, --efuse and --sd require --esp-emu")
    cmd = ["idf.py", "-C", str(project), "-B", str(build), "qemu"]
    if args.psram_mib:
        cmd.append(f"--qemu-extra-args=-m {args.psram_mib}M")
deadline = time.monotonic() + args.timeout
pending = b""
booted = False
watchdog = False
# A profile runs a standalone emulator. Keep it in the caller's process
# group so a cancelled catalog cannot leave detached simulators behind.
separate_group = not (args.esp_emu and args.fail_on_reset)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=separate_group)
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
            if args.live_uart:
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
            pending += chunk
            lines = pending.split(b"\n")
            pending = lines.pop()
            for raw in lines:
                line = raw.decode(errors="replace").strip()
                if args.reject_marker and args.reject_marker in line:
                    raise SystemExit(f"unexpected firmware response: {line}; see {log.name}")
                if args.fail_on_reset:
                    # A nonfatal task watchdog also prints a register dump.
                    # Keep the log so the verifier can diagnose this frame.
                    watchdog |= "task_wdt: Task watchdog got triggered" in line
                    crash = any(text in line for text in ("Illegal instruction", "abort() was called",
                                                         "Stack canary watchpoint", "panic'ed"))
                    crash |= "register dump:" in line and not watchdog
                    if crash or (booted and line.startswith("rst:")):
                        raise SystemExit(f"firmware crashed or restarted: {line}; see {log.name}")
                    booted |= line.startswith("rst:") or "nomi:" in line
                if args.marker in line:
                    if not args.live_uart:
                        print(line, flush=True)
                    raise SystemExit(0)
                if not args.live_uart and "nomi:" in line:
                    print(line, flush=True)
                if (line.startswith("E (") and "nomi:" in line) or "nomi: FAIL" in line or "YOLO FAIL" in line or "LLM FAIL" in line or "Guru Meditation" in line:
                    raise SystemExit(f"verification failed, see {log.name}")
        raise SystemExit(f"QEMU timed out; see {log.name}")
finally:
    try:
        if separate_group:
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if separate_group:
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
        proc.wait()
