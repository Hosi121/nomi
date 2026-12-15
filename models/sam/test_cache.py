"""Check FastSAM input construction and exhaustive response comparison."""

import struct
import unittest

import cache
import numpy as np


def saved(windows, bits):
    prefix = struct.pack("<8sII", b"SAMMSK01", 32, len(windows))
    data = b"".join(struct.pack("<4H", *w) for w in windows) + bits
    value = 0x811C9DC5
    for byte in prefix + data:
        value = (value ^ byte) * 0x01000193 & 0xFFFFFFFF
    return prefix + struct.pack("<I", value) + data


class Cache(unittest.TestCase):
    def test_strip_prompts_and_preserve_point_order(self):
        rgb = bytes(32 * 32 * 3)
        points = [(3, 5), (1, 28)]
        point_bytes = struct.pack("<4I", 3, 5, 1, 28)
        expected = struct.pack("<8sI", b"SAMENC01", 32) + rgb
        one = struct.pack("<8sI", b"SAMRGB01", 32) + point_bytes[:8] + rgb
        two = struct.pack("<8sII", b"SAMRGB02", 32, 2) + point_bytes + rgb
        self.assertEqual(cache.encode(one), expected)
        self.assertEqual(cache.encode(two), expected)
        with self.assertRaises(ValueError):
            cache.encode(two[:-1])
        data = saved([], b"")
        request = cache.decode(data, points)
        self.assertEqual(
            request,
            two[:16].replace(b"SAMRGB02", b"SAMDEC01") + data[16:20] + point_bytes,
        )
        self.assertEqual(cache.check_masks(data, []), (1024, 0))
        for invalid in ([], [(32, 0)], [(0, -1)]):
            with self.assertRaises(ValueError):
                cache.decode(data, invalid)

    def test_overlaps_are_checked_even_behind_a_higher_priority_mask(self):
        data = saved([(1, 3, 1, 1), (1, 3, 1, 1)], bytes([3, 6]))
        first = np.zeros((32, 32), dtype=bool)
        second = first.copy()
        first[3, 8:10] = True
        second[3, 9:11] = True
        self.assertEqual(cache.check_masks(data, [first, second]), (1024, 2))
        with self.assertRaisesRegex(ValueError, "first at x=9 y=3"):
            cache.check_masks(data, [second, first])
        second[3, 9] = False
        with self.assertRaisesRegex(
            ValueError, "1 differing point responses, first at x=10 y=3"
        ):
            cache.check_masks(data, [first, second])

    def test_reject_invalid_cache(self):
        data = saved([(3, 31, 1, 1)], b"\x80")
        for bad in (
            data[:-1],
            data[:-1] + b"\x81",
            data + b"\x00",
            saved([(4, 0, 1, 1)], b"\x01"),
            saved([(0, 0, 0, 1)], b""),
        ):
            with self.assertRaises(ValueError):
                cache.inspect_cache(bad)
