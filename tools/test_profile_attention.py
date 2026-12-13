"""Cross-layout comparisons must account for every byte of the operator snapshot."""

import copy
import hashlib
import struct
import unittest

from inference_profile import comparable
from profile_pack import attention_layout
from test_verify_profile import fixture


def snapshot(name, wide=False):
    heads, tokens, pitch = 2, 19, 48 if wide else 32
    size = heads * tokens * pitch
    spans = [{"start": 16 + i * size, "len": size} for i in range(4)]
    attrs = {"qkv": spans[:3], "dst": spans[3], "heads": heads, "width": pitch // (2 if wide else 1), "wide": wide}
    data = bytearray((i * 37 + i // 13) % 256 for i in range(4 * size + 16))
    for h in range(heads):
        v = spans[2]["start"] + h * tokens * pitch
        k = spans[1]["start"] + h * tokens * pitch
        if name != "Attention":
            # Emit complete 16-byte vectors in channel group, token order.
            data[v : v + tokens * pitch] = b"".join(
                data[u : u + 16]
                for c in range(0, pitch, 16)
                for u in range(v + c, v + tokens * pitch, pitch)
            )
        if name == "BlockedKeyValueAttention":
            data[k : k + 16 * pitch] = bytes(
                data[k + t * pitch + c] for c in range(pitch) for t in range(16)
            )
    bank = bytes(range(32))
    pack = struct.pack("<8s16xIII", b"NOMIQ801", 1, 4, len(bank)).ljust(64, b"\0") + bank
    return {name: attrs}, pack, data


def report(op, pack, data):
    result = fixture()
    result["graph"]["ops"] = [op]
    result["graph"]["arena_bytes"] = result["graph"]["input_bytes"] = len(data)
    result["input_sha256"] = hashlib.sha256(data).hexdigest()
    result["pack_sha256"] = hashlib.sha256(next(iter(op)).encode() + pack).hexdigest()
    result["isolated"] = {
        "index": 5,
        "source_pack_sha256": result["pack_sha256"],
        "source_input_sha256": "9" * 64,
        "attention": attention_layout(op, pack, data),
    }
    return result


class AttentionLayoutTests(unittest.TestCase):
    def test_require_layout_opt_in_and_evidence_on_both_sides(self):
        for wide, layout in [(False, "BlockedKeyValueAttention"), (False, "BlockedAttention"), (True, "BlockedAttention")]:
            with self.subTest(wide=wide, layout=layout):
                a = report(*snapshot("Attention", wide))
                b = report(*snapshot(layout, wide))
                self.assertNotEqual(a["input_sha256"], b["input_sha256"])
                with self.assertRaisesRegex(ValueError, "scope"):
                    comparable(a, b)
                self.assertFalse(comparable(a, b, True))
                self.assertFalse(comparable(b, a, True))
                old = copy.deepcopy(b)
                del old["isolated"]["attention"]
                self.assertTrue(comparable(b, old))
                with self.assertRaisesRegex(ValueError, "scope"):
                    comparable(a, old, True)

    def test_check_unused_bytes_key_tail_value_bank_and_source(self):
        a = report(*snapshot("Attention"))
        op, pack, data = snapshot("BlockedKeyValueAttention")
        attrs = op["BlockedKeyValueAttention"]
        q, k, v = (s["start"] for s in attrs["qkv"])
        for offset in (0, q, k, k + 16 * 32, v, v + attrs["dst"]["len"] - 1, len(data) - 1):
            bad = data.copy()
            bad[offset] ^= 1
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "scope"):
                comparable(a, report(op, pack, bad), True)
        with self.assertRaisesRegex(ValueError, "scope"):
            comparable(a, report(op, pack[:-1] + b"x", data), True)
        b = report(op, pack, data)
        b["isolated"]["source_input_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "scope"):
            comparable(a, b, True)
        b = report(op, pack, data)
        b["input_sha256"] = a["input_sha256"]
        with self.assertRaisesRegex(ValueError, "attention layout"):
            comparable(a, b, True)

    def test_decline_aliased_truncated_and_unsupported_layouts(self):
        op, pack, data = snapshot("BlockedKeyValueAttention")
        attrs = op["BlockedKeyValueAttention"]
        with self.assertRaisesRegex(ValueError, "spans"):
            attention_layout(op, pack, data[:100])
        attrs["qkv"][1] = attrs["qkv"][0]
        with self.assertRaisesRegex(ValueError, "private K"):
            attention_layout(op, pack, data)
        attrs["qkv"][2] = attrs["qkv"][0]
        with self.assertRaisesRegex(ValueError, "private V"):
            attention_layout(op, pack, data)
        with self.assertRaisesRegex(ValueError, "private K"):
            attention_layout(*snapshot("BlockedKeyValueAttention", True))
