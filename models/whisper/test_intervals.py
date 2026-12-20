"""Exercise the archive conversion independently of the checkpoint and tokenizer."""

import struct
import unittest

import numpy as np

import intervals as packing


def source(bits):
    high = b"".join(
        (bits[i : i + packing.TILE] >> 8).astype("u1").T.tobytes()
        for i in range(0, len(bits), packing.TILE)
    )
    start = 12 + 2 * packing.ENTRY.size
    return b"".join(
        (
            struct.pack("<8sI", b"NWHISP03", 2),
            packing.ENTRY.pack(b"mel", start, 4),
            packing.ENTRY.pack(packing.EMBED, start + 4, bits.nbytes),
            b"test",
            high,
            bits.astype("u1").tobytes(),
        )
    )


class Intervals(unittest.TestCase):
    def test_both_signs_all_magnitudes_and_short_tile(self):
        n = packing.TILE + 1
        codes = np.arange(n * packing.D, dtype="<u2").reshape(n, -1)
        words = (codes & 0x3FFF) | ((codes & 0x4000) << 1)
        original = source(words)
        np.testing.assert_array_equal(
            packing.original(packing.archive(original, b"NWHISP03")[packing.EMBED]),
            words,
        )
        packed = packing.convert(original)
        self.assertEqual(len(packed) - len(original), 72 + 66)
        self.assertEqual(packing.verify(original, packed), words.size)

    def test_all_zero_and_damaged_members(self):
        original = source(np.zeros((3, packing.D), "<u2"))
        packed = packing.convert(original)
        self.assertEqual(packing.verify(original, packed), 3 * packing.D)
        for index in (12 + 3 * 72, 12 + 3 * 72 + 4, -67, -66):
            damaged = bytearray(packed)
            damaged[index] ^= 1
            with self.subTest(index=index), self.assertRaises(ValueError):
                packing.verify(original, damaged)
        for bad in (b"", packed[:13], packed, original[:-1]):
            with self.assertRaises(ValueError):
                packing.convert(bad)

    def test_refuse_unrepresentable_weights(self):
        for code in (0x4000, 0xC000, 0x7C00, 0xFE00):
            with self.subTest(code=code), self.assertRaises(ValueError):
                packing.convert(source(np.full((1, packing.D), code, "<u2")))


if __name__ == "__main__":
    unittest.main()
