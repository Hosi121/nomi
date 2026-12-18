"""Check the shape, cost and phase boundaries used in the Depth profile."""

import hashlib
import io
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import depth_profile as depth


def boot(skip):
    times = {
        "embedding": 5,
        "projection": 20,
        "attention": 45,
        "feed_forward": 29 if skip else 34,
        "depth_head": 10,
    }
    if skip:
        times["skip"] = 5
    return {
        "elapsed_us": 209688158,
        "stages": {
            name: {"elapsed_us": t, "read_us": 0, "write_us": 0}
            for name, t in times.items()
        },
    }


class DepthProfile(unittest.TestCase):
    def test_network_cost_includes_the_class_token_and_rounds_each_axis(self):
        work = depth.counts(518, 518)
        self.assertEqual(sum(work.values()), 57_633_767_040)
        self.assertEqual(work["attention"], 2 * 1370**2 * 64 * 6 * 12)
        self.assertEqual(work["feed_forward"], 2 * 1370 * 384 * 1536 * 12)
        self.assertEqual(depth.counts(14, 28)["decoder"], 16_744_704)
        self.assertEqual(depth.counts(14, 28), depth.counts(28, 14))

    def test_match_the_input_bytes_and_source_resolution(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "input.bin"
            data = struct.pack("<8s4I", b"NDRGB001", 3, 2, 518, 518) + bytes(18)
            path.write_bytes(data)
            sizes = {"input.bin": len(data), "output.bin": 24, "model.bin": 98_847_436}
            report = {
                "model": "depth",
                "bytes": sizes,
                "sha256": {"input.bin": hashlib.sha256(data).hexdigest()},
            }
            self.assertEqual(depth.geometry(report, path), (3, 2, 518, 518))
            path.write_bytes(data[:-1] + b"x")
            with self.assertRaisesRegex(ValueError, "disagrees"):
                depth.geometry(report, path)
            path.write_bytes(data)
            sizes["output.bin"] = 518**2 * 4
            with self.assertRaisesRegex(ValueError, "geometry"):
                depth.geometry(report, path)
            with self.assertRaisesRegex(ValueError, "Depth request"):
                depth.geometry({**report, "model": "attention"}, path)

    def test_combine_only_when_phase_boundaries_changed(self):
        old, new = boot(False), boot(True)
        work = depth.counts(518, 518)
        self.assertEqual(
            depth.costs(old, work, combine=True), depth.costs(new, work, combine=True)
        )
        new["stages"]["skip"]["read_us"] = 3
        row = depth.costs(new, work, combine=False)["decoder"]
        self.assertEqual(row, (work["decoder"], 15, 12))
        log = io.StringIO()
        with redirect_stdout(log):
            depth.display((512, 512, 518, 518), new, old)
        self.assertIn("274.85 nominal MMAC/s", log.getvalue())
        self.assertIn("ffn+decoder", log.getvalue())
        del new["stages"]["attention"]
        with self.assertRaisesRegex(ValueError, "missing Depth phase"):
            depth.costs(new, work, combine=False)
