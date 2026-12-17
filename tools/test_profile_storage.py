"""A restart must not expose a completion record ahead of its UART and output."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import profile_storage as storage


class DisposableCard(unittest.TestCase):
    def test_tools_can_reopen_the_card_and_share_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            with storage.disposable_card(tmp, 4096) as path:
                self.assertEqual(path.stat().st_size, 4096)
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import sys; open(sys.argv[1], 'r+b').write(b'sd')",
                        str(path),
                    ],
                    check=True,
                )
                self.assertEqual(path.read_bytes()[:2], b"sd")
            self.assertEqual(list(Path(tmp).iterdir()), [])

    @unittest.skipUnless(
        sys.platform == "linux" and Path("/proc/self/fd").is_dir(),
        "requires Linux procfs",
    )
    def test_abrupt_exit_leaves_no_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = """
import os, sys
from profile_storage import disposable_card
with disposable_card(sys.argv[1], 1 << 26) as path:
    assert path.stat().st_nlink == 0
    os._exit(19)
"""
            result = subprocess.run(
                [sys.executable, "-c", script, tmp],
                cwd=Path(storage.__file__).parent,
                check=False,
            )
            self.assertEqual(result.returncode, 19)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_named_fallback_cleans_up_even_on_failure(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sys, "platform", "other"),
        ):
            with (
                self.assertRaisesRegex(OSError, "interrupted"),
                storage.disposable_card(tmp, 4096) as path,
            ):
                self.assertEqual(path.parent, Path(tmp))
                self.assertEqual(path.stat().st_size, 4096)
                raise OSError("interrupted")
            self.assertEqual(list(Path(tmp).iterdir()), [])


class CaptureStorage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.capture = self.root / "run"
        self.capture.mkdir()
        self.log = self.capture / "nomi.log"
        self.log.write_bytes(b"verified UART\n")
        self.report = self.capture / "report.json"

    def test_report_appears_only_after_evidence_and_marker_are_synced(self):
        flushed = []
        fsync = os.fsync
        replace = Path.replace

        def sync(fd):
            flushed.append(os.fstat(fd).st_ino)
            fsync(fd)

        def commit(pending, target):
            self.assertEqual(target, self.report)
            self.assertFalse(target.exists())
            self.assertIn(self.log.stat().st_ino, flushed)
            self.assertIn(pending.stat().st_ino, flushed)
            return replace(pending, target)

        with (
            patch.object(os, "fsync", side_effect=sync),
            patch.object(Path, "replace", commit),
        ):
            storage.publish_record(self.report, '{"verified": true}\n')
        self.assertTrue(json.loads(self.report.read_text())["verified"])
        if hasattr(os, "O_DIRECTORY"):
            self.assertEqual(self.capture.stat().st_ino, flushed[-1])

    def test_failed_evidence_sync_retains_uart_and_never_publishes(self):
        with (
            patch.object(os, "fsync", side_effect=OSError("I/O error")),
            self.assertRaisesRegex(OSError, "I/O error"),
        ):
            storage.publish_record(self.report, "{}")
        self.assertEqual(list(self.capture.iterdir()), [self.log])
        self.assertEqual(self.log.read_bytes(), b"verified UART\n")

    def test_failed_marker_sync_leaves_checkpoint_for_retry(self):
        checkpoint = self.capture / "nomi.checkpoint"
        storage.publish_record(checkpoint, "old request")
        with (
            patch.object(storage, "sync_capture"),
            patch.object(os, "fsync", side_effect=OSError("disk full")),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            storage.publish_record(self.report, "{}")
        self.assertEqual(set(self.capture.iterdir()), {self.log, checkpoint})
        self.assertEqual(checkpoint.read_text(), "old request")

    def test_failed_boot_flush_leaves_no_reusable_directory(self):
        destination = self.root / "round-1-2c"
        with (
            patch.object(os, "fsync", side_effect=OSError("sync failed")),
            self.assertRaisesRegex(OSError, "sync failed"),
        ):
            storage.publish_folder(self.capture, destination)
        self.assertFalse(destination.exists())
        storage.publish_folder(self.capture, destination)
        self.assertEqual((destination / self.log.name).read_bytes(), b"verified UART\n")
