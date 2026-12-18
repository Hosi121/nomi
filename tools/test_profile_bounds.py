import unittest
from importlib.util import find_spec

from profile_bounds import analyze, distance, head_bounds


class DistanceTests(unittest.TestCase):
    def test_clamping_and_holes(self):
        lut = bytearray(512)
        self.assertEqual(distance(lut, 21), 0)
        lut[88] = 1
        self.assertEqual(distance(lut, 3), 712)
        lut[510] = 1
        self.assertEqual(distance(lut, 21), 511 << 21)
        lut[-1] = 1
        self.assertEqual(distance(lut, 0), 2**32 - 1)
        for table, shift in [(lut[:511], 0), (lut, -1), (lut, 22)]:
            with self.assertRaises(ValueError):
                distance(table, shift)


def vector(x, y):
    return bytes((x & 255, y & 255)) + bytes(62)


def blocked(a, b):
    return bytes(v for pair in zip(a, b) for v in pair * 8) * 4


@unittest.skipUnless(find_spec("numpy"), "optional NumPy dependency")
class BoundTests(unittest.TestCase):
    def test_exact_edge_and_incomplete_key_tail(self):
        q = vector(127, -128) * 129
        k = blocked(vector(127, -128), bytes(64)) + blocked(vector(-128, 127), vector(-128, 127)) + bytes(64)
        for gap, hit in [(65025, True), (65026, False), (2**32 - 1, False)]:
            rows = list(head_bounds(q, k, gap))
            self.assertEqual([r["width"] for r in rows], [16, 32, 64])
            for r in rows:
                self.assertEqual(r["checks"], 129 * 64 // r["width"])
                self.assertEqual(r["blocks"], 2 * r["checks"])
                self.assertEqual(r["skip"], r["checks"] if hit else 0)
                self.assertEqual(r["skip"], r["oracle"])
                self.assertEqual(r["dots_per_check"], r["width"] if hit else 0)

    def test_joint_maximum_need_not_exist(self):
        q = vector(1, -1) * 128
        k = blocked(vector(10, 0), bytes(64)) + blocked(vector(6, 0), vector(0, -6))
        for r in head_bounds(q, k, 4):
            self.assertEqual(r["skip"], 0)
            self.assertEqual(r["oracle"], r["checks"])

    def test_subsets_use_only_the_previous_panel_peak(self):
        q = vector(1, 0) * 128
        k = bytes(4096) + blocked(vector(10, 0), vector(10, 0))[:1024] + bytes(3072)
        for r in head_bounds(q, k, 1):
            self.assertEqual(r["oracle"], 0)

    def test_heads_use_private_keys_and_only_supported_tables_are_eligible(self):
        q = vector(1, 0) * 256
        k = blocked(vector(10, 0), bytes(64)) + bytes(3 * 4096)
        size = len(k)
        attrs = {
            "width": 64, "wide": False, "heads": 2, "index_shift": 0, "dst": {"len": size},
            "qkv": [{"start": i * size, "len": size} for i in range(3)],
            "score_table": {"start": 1, "len": 512},
        }
        op = {"BlockedKeyValueAttention": attrs}
        arena = q + k + bytes(size)
        table = bytearray(513)
        table[1] = 127
        rows = list(analyze(op, table, arena))
        self.assertEqual([r["skip"] for r in rows if r["eligible"]], [128, 0])
        table[300] = 1
        self.assertFalse(any(r["eligible"] for r in analyze(op, table, arena)))
        with self.assertRaisesRegex(ValueError, "span"):
            list(analyze(op, table, arena[:-1]))
