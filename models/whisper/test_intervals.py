"""Exercise the archive conversion independently of the checkpoint and tokenizer."""

import struct
import unittest

import intervals as packing
import numpy as np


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

    def test_decoder_encoding_covers_all_exact_codes_including_negative_zero(self):
        mag = np.arange(16384, dtype="<u2")
        raw = np.concatenate((mag, mag | 0x8000)).astype("<u2").tobytes()
        encoded = packing.compact(raw)
        self.assertEqual(len(encoded), 32768 * 15 // 8)
        self.assertEqual(packing.verify_matrix(raw, encoded), 32768)
        damaged = bytearray(encoded)
        damaged[-1] ^= 128
        with self.assertRaisesRegex(ValueError, "changed decoder"):
            packing.verify_matrix(raw, damaged)
        with self.assertRaisesRegex(ValueError, "wrong decoder"):
            packing.verify_matrix(raw, encoded[:-1])
        for bad in (b"", raw[:-1], bytes([0, 64]) * 16, bytes([0, 192]) * 16):
            with self.assertRaises(ValueError):
                packing.compact(bad)
        with self.assertRaisesRegex(ValueError, "missing or malformed"):
            packing.convert(source(np.zeros((1, packing.D), "<u2")), pack_decoder=True)

    def test_packed_archive_checks_all_32_matrices_and_keeps_audio_keys(self):
        # Use the real matrix shapes. Give each one a different coefficient
        # so a directory permutation cannot pass a byte comparison.
        self.assertEqual(len(packing.DECODER), 32)
        self.assertEqual(sum(packing.DECODER.values()), 8257536)
        src = source(np.full((2, packing.D), 0x8000, "<u2"))
        members = packing.archive(src, b"NWHISP03")
        for i, (name, size) in enumerate(packing.DECODER.items()):
            members[name] = struct.pack("<H", 0x8000 + i) * size
        members[b"decoder.blocks.0.cross_attn.key.weight"] = b"raw key"
        start = 12 + len(members) * packing.ENTRY.size
        directory = bytearray(struct.pack("<8sI", b"NWHISP03", len(members)))
        for name, data in members.items():
            directory.extend(packing.ENTRY.pack(name, start, len(data)))
            start += len(data)
        raw = bytes(directory) + b"".join(members.values())
        packed = packing.convert(raw, pack_decoder=True)
        self.assertEqual(len(raw) - len(packed), 1032054)
        self.assertEqual(packed[:8], b"NWHISP05")
        self.assertEqual(packing.verify(raw, packed), 8257536 + 2 * packing.D)
        damaged = bytearray(packed)
        # The interval table and the unchanged audio key follow the matrices.
        damaged[-66 - len(b"raw key") - 1] ^= 128
        with self.assertRaisesRegex(ValueError, "changed decoder matrix"):
            packing.verify(raw, damaged)

    def test_refuse_unrepresentable_weights(self):
        for code in (0x4000, 0xC000, 0x7C00, 0xFE00):
            with self.subTest(code=code), self.assertRaises(ValueError):
                packing.convert(source(np.full((1, packing.D), code, "<u2")))


if __name__ == "__main__":
    unittest.main()
