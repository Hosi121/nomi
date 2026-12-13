import struct
import unittest

from profile_sweep import check_sweep, lookup_table, round_shift, sweep_data


class SweepTests(unittest.TestCase):
    def test_int8_lookup_covers_all_columns_compact_relu_and_the_scalar_tail(self):
        def sweep(bank, start, size):
            pack = struct.pack("<8s16xIII", b"NOMIQ801", 1, 1, len(bank)).ljust(64, b"\0") + bank
            op = {"Lut": {
                "src": {"start": 0, "len": 257},
                "dst": {"start": 257, "len": 257},
                "table": {"start": start, "len": size},
            }}
            info, values, expected = sweep_data(op, "HalfUp", pack, bytes(514))
            self.assertEqual(info["domain"], 256)
            self.assertEqual(values[:257], bytes((i + 128) % 256 for i in range(257)))
            return expected

        bank = bytes((i * (2 * j + 1) + 13 * j) % 256 for i in range(256) for j in range(4))
        for column in range(4):
            compact = bytes(bank[4 * (i ^ 128) + column] for i in range(256))
            self.assertEqual(sweep(bank, column, 1021), compact + compact[:1])
            self.assertEqual(sweep(compact, 0, 256), compact + compact[:1])
        self.assertEqual(sweep(b"", 0, 0), bytes(128) + bytes(range(128)) + b"\0")
        with self.assertRaisesRegex(ValueError, "word bank"):
            sweep(bank[:-1], 0, 1021)
        with self.assertRaisesRegex(ValueError, "compact"):
            sweep(bank, 769, 256)

    def test_prelu_exercises_signed_slopes_and_shifts_in_every_lane(self):
        data = struct.pack("<8s16xIII", b"NOMIQ801", 1, 1, 4).ljust(64, b"\0") + bytes([5, 1, 255, 128])
        count = 257 * 3
        params = {
            "src": {"start": 2, "len": count},
            "dst": {"start": 2 + count, "len": count},
            "alpha": {"start": 1, "len": 3},
            "positive": -1,
            "negative": 1,
        }
        op = {"PRelu": params}
        original = b"z" * (2 + 2 * count)
        info, values, expected = sweep_data(op, "HalfEven", data, original)
        self.assertEqual(values[:2] + values[2 + count :], b"z" * (2 + count))
        for i in range(3):
            self.assertEqual(len(set(values[2 + i : 2 + count : 3])), 256)
        self.assertEqual(struct.unpack_from("3b", expected), (-64, 64, 127))
        self.assertEqual(struct.unpack_from("3b", expected, 127 * 3), (0, 0, 2))
        self.assertEqual(expected[255 * 3 : 256 * 3], bytes([127, 64, 127]))
        self.assertEqual(expected[-3:], expected[:3])
        _, _, up = sweep_data(op, "HalfUp", data, original)
        self.assertEqual((expected[125 * 3 + 1], up[125 * 3 + 1]), (1, 1))
        self.assertEqual((expected[126 * 3 + 1], up[126 * 3 + 1]), (0, 1))
        with self.assertRaisesRegex(ValueError, "pixel 126 channel 1 with x=-1"):
            i = 126 * 3 + 1
            check_sweep(info, expected, expected[:i] + b"\1" + expected[i + 1 :])
        params["src"]["len"] = params["dst"]["len"] = 255 * 3
        with self.assertRaisesRegex(ValueError, "256 pixels"):
            sweep_data(op, "HalfUp", data, original)
        params["alpha"]["start"] += 1
        with self.assertRaisesRegex(ValueError, "invalid PReLU slopes"):
            sweep_data(op, "HalfEven", data, original)

    def test_rotary_keys_reorder_only_full_groups_and_report_the_original_pair(self):
        # Identity rotation with a one-row remainder in every head.
        tokens = 1025
        count = 2 * tokens * 64
        data = struct.pack("<8s16xIII", b"NOMIQ801", 1, 1, count).ljust(64, b"\0")
        data += b"\x01\x00" * (tokens * 32) + bytes(tokens * 64)
        rotation = {
            "src": {"start": 0, "len": count},
            "dst": {"start": count, "len": count},
            "cos": {"start": 0, "len": tokens * 64},
            "sin": {"start": tokens * 64, "len": tokens * 64},
            "width": 64,
            "shift": 0,
        }
        op = {"Transformer": {"RotaryKeys": rotation}}
        info, snapshot, expected = sweep_data(op, "HalfEven", data, bytes(2 * count))
        for base in (0, tokens * 64):
            for start in range(base, base + 1024 * 64, 1024):
                rows = [snapshot[i:i + 64] for i in range(start, start + 1024, 64)]
                self.assertEqual(expected[start:start + 1024], b"".join(bytes(col) for col in zip(*rows)))
            end = base + tokens * 64
            self.assertEqual(expected[end - 64:end], snapshot[end - 64:end])
        mismatch = bytearray(expected)
        mismatch[tokens * 64 + 32 * 16 + 5] ^= 1
        with self.assertRaisesRegex(ValueError, "row 1030 column 32"):
            check_sweep(info, expected, mismatch)

    def test_rotary_covers_pairs_and_wraps_the_coefficient_rows(self):
        data = struct.pack("<8s4x12xIII", b"NOMIQ801", 1, 1, 16).ljust(64, b"\0")
        data += struct.pack("<8h", 0, 1, 2, -2, -32768, 0, 0, 0)
        rotation = {
            "src": {"start": 1, "len": 131072},
            "dst": {"start": 131073, "len": 131072},
            "cos": {"start": 0, "len": 8},
            "sin": {"start": 8, "len": 8},
            "width": 4,
            "shift": 1,
        }
        op = {"Transformer": {"Rotary": rotation}}
        info, snapshot, expected = sweep_data(op, "HalfEven", data, bytes(262145))
        pairs = {(snapshot[i], snapshot[i + 2]) for p in range(1, 131073, 4) for i in (p, p + 1)}
        self.assertEqual(len(pairs), 65536)
        self.assertEqual(struct.unpack_from("<8b", expected), (-128, -64, 127, -64, -128, 127, -126, 125))
        self.assertEqual(struct.unpack_from("<4b", expected, 8), (-128, -64, 127, -62))
        with self.assertRaisesRegex(ValueError, r"row 0 column 3 with pair \(-128, -127\)"):
            check_sweep(info, expected, expected[:3] + b"\0" + expected[4:])
        rotation["width"] = 3
        with self.assertRaisesRegex(ValueError, "rotary geometry"):
            sweep_data(op, "HalfEven", data, bytes(262145))

    def test_clipping_is_signed_and_inclusive(self):
        clip = {
            "src": {"start": 0, "len": 131072},
            "dst": {"start": 131072, "len": 131072},
            "low": -371,
            "high": 41,
        }
        op = {"Tensor": {"Clip": clip}}
        meta, _, expected = sweep_data(op, "HalfEven", b"", bytes(262144))
        self.assertEqual(meta["domain"], 65536)
        for x in (-32768, -372, -371, -370, 0, 40, 41, 42, 32767):
            value = struct.unpack_from("<h", expected, (x + 32768) * 2)[0]
            self.assertEqual(value, min(max(-371, x), 41))
        clip["high"] = -372
        with self.assertRaisesRegex(ValueError, "invalid clip bounds"):
            sweep_data(op, "HalfEven", b"", bytes(262144))

    def test_signed_rounding_and_saturation(self):
        self.assertEqual([round_shift(x, 1, "HalfEven") for x in [-5, -3, -1, 1, 3]], [-2, -2, 0, 0, 2])
        self.assertEqual([round_shift(x, 1, "HalfUp") for x in [-5, -3, -1, 1, 3]], [-2, -1, 0, 1, 2])
        op = {
            "Wide": {
                "Requant": {
                    "src": {"start": 2, "len": 257},
                    "dst": {"start": 259, "len": 514},
                    "input16": False,
                    "output16": True,
                    "shift": -8,
                }
            }
        }
        meta, snapshot, expected = sweep_data(op, "HalfUp", b"", bytes([1]) * 773)
        self.assertEqual((meta["domain"], meta["samples"]), (256, 257))
        self.assertEqual(snapshot[:4], b"\x01\x01\x80\x81")
        self.assertEqual(snapshot[258:260], b"\x80\x01")
        self.assertEqual(expected[510:], b"\x00\x7f\x00\x80")
        with self.assertRaisesRegex(ValueError, "sample 256 with x=-128"):
            check_sweep(meta, expected, expected[:-1] + b"\x00")
        with self.assertRaisesRegex(ValueError, "output bytes"):
            check_sweep(meta, expected, expected[:-2])

    def test_full_square_recovers_values_lost_by_float32(self):
        src = {"start": 0, "len": 131072}
        op = {
            "Wide": {
                "Binary": {
                    "left": src,
                    "right": {"Tensor": src},
                    "dst": {"start": src["len"], "len": src["len"]},
                    "kind": "Mul",
                    "factor": 1 / 65536,
                }
            }
        }
        meta, _, expected = sweep_data(op, "HalfEven", b"", bytes(262144))
        self.assertEqual(meta["domain"], 65536)
        for x in [-8194, 8194]:
            self.assertEqual(struct.unpack_from("<h", expected, (x + 32768) * 2)[0], 1025)
        op["Wide"]["Binary"]["right"] = {"Constant": src}
        with self.assertRaisesRegex(ValueError, "identical operands"):
            sweep_data(op, "HalfEven", b"", bytes(262144))

    def test_lookup_ties_endpoints_and_parameter_bounds(self):
        data = struct.pack("<8s4x12xIII", b"NOMIQ801", 1, 1, 6).ljust(64, b"\0") + struct.pack(
            "<3h", -9, 0, 19
        )
        table = {"start": 0, "len": 6}
        op = {
            "Wide": {
                "Lookup": {
                    "src": {"start": 0, "len": 131072},
                    "dst": {"start": 131072, "len": 131072},
                    "table": table,
                }
            }
        }
        for mode, first_tie in [("HalfEven", -9), ("HalfUp", 0)]:
            _, _, output = sweep_data(op, mode, data, bytes(262144))
            values = struct.unpack("<65536h", output)
            self.assertEqual((values[0], values[16384], values[49152], values[-1]), (-9, first_tie, 19, 19))
        with self.assertRaisesRegex(ValueError, "parameter bank"):
            lookup_table(data[:-1], table)
        with self.assertRaisesRegex(ValueError, "lookup bounds"):
            lookup_table(data, {"start": 2, "len": 6})
        invalid = op["Wide"]["Lookup"]
        invalid["dst"]["start"] -= 1
        with self.assertRaisesRegex(ValueError, "overlap"):
            sweep_data(op, "HalfUp", data, bytes(262144))
        invalid["dst"]["len"] = invalid["src"]["len"] = 131070
        with self.assertRaisesRegex(ValueError, "need 65536"):
            sweep_data(op, "HalfUp", data, bytes(262144))


if __name__ == "__main__":
    unittest.main()
