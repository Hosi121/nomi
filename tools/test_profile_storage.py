"""A restart must not expose a completion record ahead of its UART and output."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import profile_storage as storage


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
